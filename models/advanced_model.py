import pandas as pd
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
import itertools
import os

FILENAME = os.path.join(os.path.dirname(__file__), '..', 'data', 'BTC_USDT_1h_2020_to_now.csv')

if not os.path.exists(FILENAME):
    print(f"❌ Error: File {FILENAME} not found.")
    exit()

print("1. Loading historical data...")
df = pd.read_csv(FILENAME, index_col='timestamp', parse_dates=True)

# ==========================================
# 2. ADVANCED FEATURE ENGINEERING
# ==========================================
print("2. Calculating advanced technical indicators and features...")

# Basic Returns
df['returns'] = df['close'].pct_change()
df['log_returns'] = np.log(df['close'] / df['close'].shift(1))

# Moving Averages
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

# ==========================================
# 3. DYNAMIC TARGET CREATION
# ==========================================
print("3. Creating dynamic targets for Long/Short/Cash...")
horizon = 6        # Holding period: 6 hours
target_move = 0.008 # 0.8% move target

future_returns = df['close'].shift(-horizon) / df['close'] - 1

conditions = [
    (future_returns >= target_move),
    (future_returns <= -target_move)
]
choices = [1, -1]
df['target'] = np.select(conditions, choices, default=0)

df.dropna(inplace=True)

# ==========================================
# 4. MODEL TRAINING
# ==========================================
features = [col for col in df.columns if col not in ['target', 'open', 'high', 'low', 'close', 'volume', 'BB_Middle', 'BB_Upper', 'BB_Lower']]
X = df[features]
y = df['target']

split_idx = int(len(df) * 0.8)
X_train, X_test = X.iloc[:split_idx], X.iloc[split_idx:]
y_train, y_test = y.iloc[:split_idx], y.iloc[split_idx:]

print(f"4. Training Advanced ML Model on {len(X_train)} samples with {len(features)} features...")
model = HistGradientBoostingClassifier(
    learning_rate=0.03,
    max_iter=300,
    max_leaf_nodes=63,
    min_samples_leaf=40,
    l2_regularization=0.1,
    random_state=42
)
model.fit(X_train, y_train)

# ==========================================
# 5. BACKTESTING ENGINE
# ==========================================
print("\n5. Running Advanced Backtest Simulation...")
probs = model.predict_proba(X_test)
prob_short = probs[:, 0]
prob_long = probs[:, 2]

# Optimization space
confidences = [0.48, 0.50, 0.53, 0.55]
take_profits = [0.015, 0.02, 0.025]
stop_losses = [0.01, 0.015, 0.02]
exchange_fee = 0.001

results = []
print("Evaluating strategy combinations...")

for CONF, TP, SL in itertools.product(confidences, take_profits, stop_losses):
    capital = 1.0
    in_position = False
    position_type = None
    entry_price = 0
    bars_in_trade = 0
    winning_trades = 0
    losing_trades = 0

    for i in range(len(X_test)):
        current_close = df['close'].iloc[split_idx + i]
        current_high = df['high'].iloc[split_idx + i]
        current_low = df['low'].iloc[split_idx + i]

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
        results.append({
            'Conf': CONF, 'TP': TP, 'SL': SL,
            'Trades': total_trades, 'WinRate': win_rate, 'Capital': capital
        })

if results:
    results_df = pd.DataFrame(results).sort_values(by='Capital', ascending=False)

    print("-" * 65)
    print(f"{'Conf':<6} | {'TP':<6} | {'SL':<6} | {'Trades':<6} | {'Win Rate':<9} | {'CAPITAL':<8}")
    print("-" * 65)

    for _, row in results_df.head(10).iterrows():
        print(f"{row['Conf']:<6.2f} | {row['TP']*100:>4.1f}% | {row['SL']*100:>4.1f}% | {row['Trades']:<6.0f} | {row['WinRate']:>5.2f}%    | {row['Capital']:.4f}")

market_start = df['close'].iloc[split_idx]
market_end = df['close'].iloc[-1]
print("-" * 65)
print(f"Market Capital (Buy & Hold): {market_end / market_start:.4f}")

print("\n🚀 Super ML Model training & evaluation complete!")