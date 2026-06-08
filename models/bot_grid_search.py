import pandas as pd
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
import itertools
import os

FILENAME = os.path.join(os.path.dirname(__file__), '..', 'data', 'BTC_USDT_1h_2020_to_now.csv')

if not os.path.exists(FILENAME):
    print(f"❌ Ошибка: Файл {FILENAME} не найден.")
    exit()

print("1. Загружаем данные и считаем индикаторы...")
df = pd.read_csv(FILENAME, index_col='timestamp', parse_dates=True)

df['returns'] = df['close'].pct_change()
df['SMA_10'] = df['close'].rolling(window=10).mean()
df['SMA_50'] = df['close'].rolling(window=50).mean()
df['EMA_20'] = df['close'].ewm(span=20, adjust=False).mean()

delta = df['close'].diff()
gain = (delta.where(delta > 0, 0)).rolling(window=14).mean()
loss = (-delta.where(delta < 0, 0)).rolling(window=14).mean()
df['RSI'] = 100 - (100 / (1 + gain / loss))

exp1 = df['close'].ewm(span=12, adjust=False).mean()
exp2 = df['close'].ewm(span=26, adjust=False).mean()
df['MACD'] = exp1 - exp2
df['Signal_Line'] = df['MACD'].ewm(span=9, adjust=False).mean()

high_low = df['high'] - df['low']
high_close = np.abs(df['high'] - df['close'].shift())
low_close = np.abs(df['low'] - df['close'].shift())
ranges = pd.concat([high_low, high_close, low_close], axis=1)
df['ATR'] = np.max(ranges, axis=1).rolling(14).mean()

print("2. Размечаем цели (Лонг, Шорт, Забор)...")
horizon = 4        
target_move = 0.006 
future_returns = df['close'].shift(-horizon) / df['close'] - 1

conditions = [
    (future_returns >= target_move),  
    (future_returns <= -target_move)   
]
choices = [1, -1]
df['target'] = np.select(conditions, choices, default=0)
df.dropna(inplace=True)

print("3. Обучаем модель...")
features = ['open', 'high', 'low', 'close', 'volume', 'returns', 'SMA_10', 'SMA_50', 'EMA_20', 'RSI', 'MACD', 'Signal_Line', 'ATR']
X = df[features]
y = df['target']

split_idx = int(len(df) * 0.8)
X_train, X_test = X.iloc[:split_idx], X.iloc[split_idx:]
y_train, y_test = y.iloc[:split_idx], y.iloc[split_idx:]

model = HistGradientBoostingClassifier(learning_rate=0.05, max_iter=200, random_state=42)
model.fit(X_train, y_train)

# Безопасное извлечение вероятностей
classes = list(model.classes_)
short_idx = classes.index(-1) if -1 in classes else None
long_idx = classes.index(1) if 1 in classes else None

probs = model.predict_proba(X_test)
prob_short = probs[:, short_idx] if short_idx is not None else np.zeros(len(X_test))
prob_long = probs[:, long_idx] if long_idx is not None else np.zeros(len(X_test))

# ==========================================
# 4. ПОИСК ИДЕАЛЬНОЙ СТРАТЕГИИ (GRID SEARCH)
# ==========================================
print("\n🚀 Запускаем симуляцию десятков стратегий...\n")

# Что мы будем тестировать:
confidences = [0.45, 0.50, 0.55, 0.60]   # Пороги уверенности
take_profits = [0.01, 0.02, 0.03]        # Тейк-профиты (1%, 2%, 3%)
stop_losses = [0.005, 0.01, 0.015]       # Стоп-лоссы (0.5%, 1%, 1.5%)

exchange_fee = 0.001 
results = []

# Перебираем все возможные комбинации
for CONF, TP, SL in itertools.product(confidences, take_profits, stop_losses):
    capital = 1.0 
    in_position = False
    position_type = None
    entry_price = 0
    bars_in_trade = 0
    winning_trades = 0
    losing_trades = 0

    for i in range(len(X_test)):
        current_close = X_test['close'].iloc[i]
        current_high = X_test['high'].iloc[i]
        current_low = X_test['low'].iloc[i]
        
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
    
    # Сохраняем результат только если было больше 20 сделок (отсекаем случайности)
    if total_trades > 20:
        results.append({
            'Conf': CONF, 'TP': TP, 'SL': SL, 
            'Trades': total_trades, 'WinRate': win_rate, 'Capital': capital
        })

# Сортируем результаты по итоговому капиталу (от лучшего к худшему)
results_df = pd.DataFrame(results).sort_values(by='Capital', ascending=False)

print("-" * 65)
print(f"{'Порог':<6} | {'Take Profit':<12} | {'Stop Loss':<10} | {'Сделок':<6} | {'Win Rate':<9} | {'КАПИТАЛ':<8}")
print("-" * 65)

for _, row in results_df.head(10).iterrows(): # Выводим Топ-10 настроек
    print(f"{row['Conf']:<6.2f} | {row['TP']*100:>5.1f}%       | {row['SL']*100:>4.1f}%      | {row['Trades']:<6.0f} | {row['WinRate']:>5.2f}%    | {row['Capital']:.4f}")

market_start = X_test['close'].iloc[0]
market_end = X_test['close'].iloc[-1]
print("-" * 65)
print(f"Итоговый капитал рынка: {market_end / market_start:.4f}")