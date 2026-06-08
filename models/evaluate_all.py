import pandas as pd
import numpy as np
import logging
import os
import sys
import joblib
from sklearn.ensemble import HistGradientBoostingClassifier

# Configure logging
LOG_FILE = os.path.join(os.path.dirname(__file__), 'metrics.log')
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler(LOG_FILE),
        logging.StreamHandler(sys.stdout)
    ]
)
logger = logging.getLogger('evaluate_all')

FILENAME = os.path.join(os.path.dirname(__file__), '..', 'data', 'BTC_USDT_1h_2020_to_now.csv')

def load_data():
    if not os.path.exists(FILENAME):
        logger.error(f"Error: File {FILENAME} not found.")
        sys.exit(1)

    logger.info("1. Loading historical data...")
    df = pd.read_csv(FILENAME, index_col='timestamp', parse_dates=True)
    logger.info(f"Loaded {len(df)} rows.")
    return df

def engineer_features(df):
    logger.info("2. Calculating advanced technical indicators and features...")

    # Basic Returns
    df['returns'] = df['close'].pct_change()
    df['log_returns'] = np.log(df['close'] / df['close'].shift(1))

    # Moving Averages (Common across models)
    for window in [5, 10, 20, 50, 100, 200]:
        df[f'SMA_{window}'] = df['close'].rolling(window=window).mean()
        df[f'EMA_{window}'] = df['close'].ewm(span=window, adjust=False).mean()

    # Distance from Moving Averages
    df['dist_SMA_20'] = (df['close'] - df['SMA_20']) / df['SMA_20']
    df['dist_SMA_50'] = (df['close'] - df['SMA_50']) / df['SMA_50']

    # RSI
    delta = df['close'].diff()
    gain = (delta.where(delta > 0, 0)).rolling(window=14).mean()
    loss = (-delta.where(delta < 0, 0)).rolling(window=14).mean()
    df['RSI'] = 100 - (100 / (1 + gain / loss))

    # MACD
    exp1 = df['close'].ewm(span=12, adjust=False).mean()
    exp2 = df['close'].ewm(span=26, adjust=False).mean()
    df['MACD'] = exp1 - exp2
    df['Signal_Line'] = df['MACD'].ewm(span=9, adjust=False).mean()
    df['MACD_Histogram'] = df['MACD'] - df['Signal_Line']

    # Bollinger Bands
    window_bb = 20
    std_dev = 2
    df['BB_Middle'] = df['close'].rolling(window=window_bb).mean()
    rolling_std = df['close'].rolling(window=window_bb).std()
    df['BB_Upper'] = df['BB_Middle'] + (rolling_std * std_dev)
    df['BB_Lower'] = df['BB_Middle'] - (rolling_std * std_dev)
    df['BB_Width'] = (df['BB_Upper'] - df['BB_Lower']) / df['BB_Middle']
    df['BB_Position'] = (df['close'] - df['BB_Lower']) / (df['BB_Upper'] - df['BB_Lower'])

    # ATR (Average True Range)
    high_low = df['high'] - df['low']
    high_close = np.abs(df['high'] - df['close'].shift())
    low_close = np.abs(df['low'] - df['close'].shift())
    ranges = pd.concat([high_low, high_close, low_close], axis=1)
    true_range = np.max(ranges, axis=1)
    df['ATR'] = true_range.rolling(14).mean()
    df['ATR_pct'] = df['ATR'] / df['close']

    # Rolling Volatility
    df['volatility_10'] = df['returns'].rolling(window=10).std()
    df['volatility_24'] = df['returns'].rolling(window=24).std()

    # Lagged Features
    for lag in [1, 2, 3, 5, 8]:
        df[f'return_lag_{lag}'] = df['returns'].shift(lag)

    # Time Features
    df['hour'] = df.index.hour
    df['day_of_week'] = df.index.dayofweek

    # --- NEW INDICATORS TO IMPROVE PERFORMANCE ---

    # 1. Stochastic Oscillator (%K and %D)
    low_14 = df['low'].rolling(window=14).min()
    high_14 = df['high'].rolling(window=14).max()
    df['Stoch_K'] = 100 * ((df['close'] - low_14) / (high_14 - low_14))
    df['Stoch_D'] = df['Stoch_K'].rolling(window=3).mean()

    # 2. Ichimoku Cloud
    # Tenkan-sen (Conversion Line): (9-period high + 9-period low)/2
    period9_high = df['high'].rolling(window=9).max()
    period9_low = df['low'].rolling(window=9).min()
    df['Tenkan_sen'] = (period9_high + period9_low) / 2

    # Kijun-sen (Base Line): (26-period high + 26-period low)/2
    period26_high = df['high'].rolling(window=26).max()
    period26_low = df['low'].rolling(window=26).min()
    df['Kijun_sen'] = (period26_high + period26_low) / 2

    # Senkou Span A (Leading Span A): (Conversion Line + Base Line)/2
    df['Senkou_Span_A'] = ((df['Tenkan_sen'] + df['Kijun_sen']) / 2).shift(26)

    # Senkou Span B (Leading Span B): (52-period high + 52-period low)/2
    period52_high = df['high'].rolling(window=52).max()
    period52_low = df['low'].rolling(window=52).min()
    df['Senkou_Span_B'] = ((period52_high + period52_low) / 2).shift(26)

    # Removed Chikou Span calculation to prevent look-ahead bias

    return df

def define_targets(df, horizon=6, target_move=0.008):
    logger.info(f"3. Creating dynamic targets for Long/Short/Cash (Horizon: {horizon}, Target Move: {target_move})...")
    future_returns = df['close'].shift(-horizon) / df['close'] - 1

    conditions = [
        (future_returns >= target_move),
        (future_returns <= -target_move)
    ]
    choices = [1, -1]
    df['target'] = np.select(conditions, choices, default=0)

    df.dropna(inplace=True)
    return df

def train_models(df):
    logger.info("4. Preparing data and training models...")

    # Exclude non-feature columns
    exclude_cols = ['target', 'open', 'high', 'low', 'close', 'volume', 'BB_Middle', 'BB_Upper', 'BB_Lower']
    features = [col for col in df.columns if col not in exclude_cols]

    X = df[features]
    y = df['target']

    split_idx = int(len(df) * 0.8)
    X_train, X_test = X.iloc[:split_idx], X.iloc[split_idx:]
    y_train, y_test = y.iloc[:split_idx], y.iloc[split_idx:]

    logger.info(f"Training on {len(X_train)} samples with {len(features)} features. Testing on {len(X_test)} samples.")

    models = {}

    # 1. Baseline Model (similar to learn.py / ultimate_bot.py settings)
    logger.info("Training Baseline Model (HistGradientBoostingClassifier, lr=0.05, max_iter=200)...")
    baseline_model = HistGradientBoostingClassifier(learning_rate=0.05, max_iter=200, random_state=42)
    baseline_model.fit(X_train, y_train)
    models['Baseline Model'] = baseline_model

    # 2. Advanced Model (similar to advanced_model.py, slightly tuned)
    logger.info("Training Advanced Model (HistGradientBoostingClassifier, lr=0.03, max_iter=300)...")
    advanced_model = HistGradientBoostingClassifier(
        learning_rate=0.03,
        max_iter=300,
        max_leaf_nodes=63,
        min_samples_leaf=40,
        l2_regularization=0.1,
        random_state=42
    )
    advanced_model.fit(X_train, y_train)
    models['Advanced Model'] = advanced_model

    # 3. Super Model (Newly tuned to use the extra features efficiently)
    logger.info("Training Super Model (HistGradientBoostingClassifier, lr=0.02, max_iter=500)...")
    super_model = HistGradientBoostingClassifier(
        learning_rate=0.02,
        max_iter=500,
        max_leaf_nodes=127,
        min_samples_leaf=30,
        l2_regularization=0.2,
        random_state=42
    )
    super_model.fit(X_train, y_train)
    models['Super Model'] = super_model

    return models, X_test, y_test, df.iloc[split_idx:]

import itertools

def evaluate_strategies(models, X_test, df_test, horizon=6):
    logger.info("\n5. Running Backtest Simulations for all models...")

    # Optimization space
    confidences = [0.48, 0.50, 0.53, 0.55]
    take_profits = [0.015, 0.02, 0.025]
    stop_losses = [0.01, 0.015, 0.02]
    exchange_fee = 0.001

    all_results = {}

    for model_name, model in models.items():
        logger.info(f"\n--- Evaluating {model_name} ---")

        # Get probabilities safely
        classes = list(model.classes_)
        short_idx = classes.index(-1) if -1 in classes else None
        long_idx = classes.index(1) if 1 in classes else None

        probs = model.predict_proba(X_test)
        prob_short = probs[:, short_idx] if short_idx is not None else np.zeros(len(X_test))
        prob_long = probs[:, long_idx] if long_idx is not None else np.zeros(len(X_test))

        model_results = []

        for CONF, TP, SL in itertools.product(confidences, take_profits, stop_losses):
            capital = 1.0
            in_position = False
            position_type = None
            entry_price = 0
            bars_in_trade = 0
            winning_trades = 0
            losing_trades = 0

            for i in range(len(X_test)):
                current_close = df_test['close'].iloc[i]
                current_high = df_test['high'].iloc[i]
                current_low = df_test['low'].iloc[i]

                if in_position:
                    bars_in_trade += 1
                    exit_trade = False
                    trade_return = 0

                    if position_type == 'long':
                        if current_high >= entry_price * (1 + TP):
                            trade_return = TP - (exchange_fee * 2)
                            exit_trade = True
                        elif current_low <= entry_price * (1 - SL):
                            trade_return = -SL - (exchange_fee * 2)
                            exit_trade = True
                        elif bars_in_trade >= horizon:
                            trade_return = (current_close / entry_price - 1) - (exchange_fee * 2)
                            exit_trade = True

                    elif position_type == 'short':
                        if current_low <= entry_price * (1 - TP):
                            trade_return = TP - (exchange_fee * 2)
                            exit_trade = True
                        elif current_high >= entry_price * (1 + SL):
                            trade_return = -SL - (exchange_fee * 2)
                            exit_trade = True
                        elif bars_in_trade >= horizon:
                            trade_return = (1 - current_close / entry_price) - (exchange_fee * 2)
                            exit_trade = True

                    if exit_trade:
                        capital *= (1 + trade_return)
                        if trade_return > 0: winning_trades += 1
                        else: losing_trades += 1
                        in_position = False
                        position_type = None
                        bars_in_trade = 0

                if not in_position:
                    if prob_long[i] >= CONF:
                        in_position = True
                        position_type = 'long'
                        entry_price = current_close
                    elif prob_short[i] >= CONF:
                        in_position = True
                        position_type = 'short'
                        entry_price = current_close

            total_trades = winning_trades + losing_trades
            win_rate = (winning_trades / total_trades * 100) if total_trades > 0 else 0

            if total_trades > 30:
                model_results.append({
                    'Model': model_name,
                    'Conf': CONF, 'TP': TP, 'SL': SL,
                    'Trades': total_trades, 'WinRate': win_rate, 'Capital': capital
                })

        all_results[model_name] = pd.DataFrame(model_results)

    return all_results

if __name__ == '__main__':
    df = load_data()
    df = engineer_features(df)
    # Using the advanced target horizon of 6 hours and 0.8% target move
    df = define_targets(df, horizon=6, target_move=0.008)
    logger.info(f"Features and targets computed. Data shape: {df.shape}")

    models, X_test, y_test, df_test = train_models(df)
    logger.info("Models trained successfully.")

    all_results = evaluate_strategies(models, X_test, df_test, horizon=6)

    logger.info("\n==================================================================")
    logger.info("6. FINAL RESULTS COMPARISON")
    logger.info("==================================================================")

    best_overall_capital = 0
    best_overall_model = ""
    best_overall_config = {}

    for model_name, results_df in all_results.items():
        if results_df.empty:
            logger.info(f"No valid strategies found for {model_name}.")
            continue

        results_df = results_df.sort_values(by='Capital', ascending=False)
        top_result = results_df.iloc[0]

        logger.info(f"\n{model_name} Top 5 Strategies:")
        logger.info(f"{'Conf':<6} | {'TP':<6} | {'SL':<6} | {'Trades':<6} | {'Win Rate':<9} | {'CAPITAL':<8}")
        logger.info("-" * 65)
        for _, row in results_df.head(5).iterrows():
            logger.info(f"{row['Conf']:<6.2f} | {row['TP']*100:>4.1f}% | {row['SL']*100:>4.1f}% | {row['Trades']:<6.0f} | {row['WinRate']:>5.2f}%    | {row['Capital']:.4f}")

        if top_result['Capital'] > best_overall_capital:
            best_overall_capital = top_result['Capital']
            best_overall_model = model_name
            best_overall_config = top_result

    market_start = df_test['close'].iloc[0]
    market_end = df_test['close'].iloc[-1]
    market_return = market_end / market_start

    logger.info("\n==================================================================")
    logger.info(f"Market Capital (Buy & Hold): {market_return:.4f}")
    logger.info(f"🏆 BEST OVERALL MODEL: {best_overall_model}")
    logger.info(f"Capital: {best_overall_capital:.4f} | Win Rate: {best_overall_config['WinRate']:.2f}% | Trades: {best_overall_config['Trades']}")
    logger.info(f"Best Config -> Conf: {best_overall_config['Conf']:.2f}, TP: {best_overall_config['TP']*100:.1f}%, SL: {best_overall_config['SL']*100:.1f}%")
    logger.info("==================================================================")

    # Save the best model
    if best_overall_model:
        best_model_obj = models[best_overall_model]
        model_filename = os.path.join(os.path.dirname(__file__), 'best_model.joblib')
        joblib.dump(best_model_obj, model_filename)
        logger.info(f"💾 Best model saved to: {model_filename}")

    logger.info("🚀 Full Model Evaluation Pipeline Complete!")
