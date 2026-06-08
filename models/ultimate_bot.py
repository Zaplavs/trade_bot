import pandas as pd
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
import matplotlib.pyplot as plt
import os

FILENAME = os.path.join(os.path.dirname(__file__), '..', 'data', 'BTC_USDT_1h_2020_to_now.csv')

if not os.path.exists(FILENAME):
    print(f"❌ Ошибка: Файл {FILENAME} не найден.")
    exit()

print("1. Загружаем данные...")
df = pd.read_csv(FILENAME, index_col='timestamp', parse_dates=True)

# ==========================================
# 2. ИНДИКАТОРЫ (Добавим ATR для волатильности)
# ==========================================
print("2. Считаем индикаторы...")
df['returns'] = df['close'].pct_change()
df['SMA_10'] = df['close'].rolling(window=10).mean()
df['SMA_50'] = df['close'].rolling(window=50).mean()
df['EMA_20'] = df['close'].ewm(span=20, adjust=False).mean()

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

# True Range (ATR) - измеряет силу свечей
high_low = df['high'] - df['low']
high_close = np.abs(df['high'] - df['close'].shift())
low_close = np.abs(df['low'] - df['close'].shift())
ranges = pd.concat([high_low, high_close, low_close], axis=1)
true_range = np.max(ranges, axis=1)
df['ATR'] = true_range.rolling(14).mean()

# ==========================================
# 3. НОВАЯ ЦЕЛЬ: ЛОНГ (1), ШОРТ (-1), КЭШ (0)
# ==========================================
print("3. Размечаем цели (Лонг, Шорт, Забор)...")
horizon = 4        # Смотрим вперед на 4 часа
target_move = 0.006 # Ищем движение больше 0.6%

future_returns = df['close'].shift(-horizon) / df['close'] - 1

# Условия:
conditions = [
    (future_returns >= target_move),   # Цена сильно вырастет -> Лонг
    (future_returns <= -target_move)   # Цена сильно упадет -> Шорт
]
choices = [1, -1] # 1 = Long, -1 = Short
# Если ни то, ни другое, ставим 0 (Кэш)
df['target'] = np.select(conditions, choices, default=0)

df.dropna(inplace=True)

# ==========================================
# 4. ПОДГОТОВКА И ОБУЧЕНИЕ
# ==========================================
features = ['open', 'high', 'low', 'close', 'volume', 'returns', 'SMA_10', 'SMA_50', 'EMA_20', 'RSI', 'MACD', 'Signal_Line', 'ATR']
X = df[features]
y = df['target']

split_idx = int(len(df) * 0.8)
X_train, X_test = X.iloc[:split_idx], X.iloc[split_idx:]
y_train, y_test = y.iloc[:split_idx], y.iloc[split_idx:]

print(f"Обучаем модель на {len(X_train)} свечах...")
# Модель сама поймет, что классов 3 (-1, 0, 1)
model = HistGradientBoostingClassifier(learning_rate=0.05, max_iter=200, random_state=42)
model.fit(X_train, y_train)

# ==========================================
# 5. ПРЕДСКАЗАНИЕ И ПРАВИЛА ТОРГОВЛИ
# ==========================================
print("\nЗапускаем продвинутый симулятор с Тейк-профитом и Стоп-лоссом...")
# Получаем вероятности для всех трех классов.
# model.classes_ выглядит так: [-1, 0, 1]
probs = model.predict_proba(X_test)
prob_short = probs[:, 0] # Вероятность, что надо шортить
prob_long = probs[:, 2]  # Вероятность, что надо лонговать

# НАСТРОЙКИ СТРАТЕГИИ
CONFIDENCE = 0.52       # Порог уверенности (нашли в прошлом тесте)
TAKE_PROFIT = 0.015     # Тейк-профит 1.5%
STOP_LOSS = 0.01        # Стоп-лосс 1.0%
EXCHANGE_FEE = 0.001    # Комиссия 0.1%

capital = 1.0 
capital_history = []
in_position = False
position_type = None  # 'long' или 'short'
entry_price = 0
bars_in_trade = 0

winning_trades = 0
losing_trades = 0

for i in range(len(X_test)):
    current_close = X_test['close'].iloc[i]
    current_high = X_test['high'].iloc[i]
    current_low = X_test['low'].iloc[i]
    
    # 1. ЛОГИКА ЗАКРЫТИЯ ПОЗИЦИИ (Проверяем TP, SL или время)
    if in_position:
        bars_in_trade += 1
        exit_trade = False
        trade_return = 0
        
        if position_type == 'long':
            # Сработал Тейк-Профит
            if current_high >= entry_price * (1 + TAKE_PROFIT):
                trade_return = TAKE_PROFIT - (EXCHANGE_FEE * 2)
                exit_trade = True
            # Сработал Стоп-Лосс
            elif current_low <= entry_price * (1 - STOP_LOSS):
                trade_return = -STOP_LOSS - (EXCHANGE_FEE * 2)
                exit_trade = True
            # Вышло время (прошло horizon часов), закрываем по рынку
            elif bars_in_trade >= horizon:
                trade_return = (current_close / entry_price - 1) - (EXCHANGE_FEE * 2)
                exit_trade = True
                
        elif position_type == 'short':
            # Тейк-Профит для шорта (цена упала)
            if current_low <= entry_price * (1 - TAKE_PROFIT):
                trade_return = TAKE_PROFIT - (EXCHANGE_FEE * 2)
                exit_trade = True
            # Стоп-Лосс для шорта (цена выросла)
            elif current_high >= entry_price * (1 + STOP_LOSS):
                trade_return = -STOP_LOSS - (EXCHANGE_FEE * 2)
                exit_trade = True
            # Вышло время
            elif bars_in_trade >= horizon:
                trade_return = (1 - current_close / entry_price) - (EXCHANGE_FEE * 2)
                exit_trade = True
                
        if exit_trade:
            capital *= (1 + trade_return)
            if trade_return > 0: winning_trades += 1
            else: losing_trades += 1
            in_position = False
            position_type = None
            bars_in_trade = 0
            
    # 2. ЛОГИКА ОТКРЫТИЯ ПОЗИЦИИ
    if not in_position:
        if prob_long[i] >= CONFIDENCE:
            in_position = True
            position_type = 'long'
            entry_price = current_close
        elif prob_short[i] >= CONFIDENCE:
            in_position = True
            position_type = 'short'
            entry_price = current_close
            
    capital_history.append(capital)

# ==========================================
# 6. ИТОГИ
# ==========================================
total_trades = winning_trades + losing_trades
win_rate = (winning_trades / total_trades * 100) if total_trades > 0 else 0

market_start = X_test['close'].iloc[0]
market_end = X_test['close'].iloc[-1]
market_return = market_end / market_start

print(f"\n--- СТАТИСТИКА БОТА 3.0 ---")
print(f"Сделок: {total_trades} (Прибыльных: {winning_trades}, Убыточных: {losing_trades})")
print(f"Win Rate: {win_rate:.2f}%")
print(f"Итоговый капитал рынка: {market_return:.4f}")
print(f"Итоговый капитал бота: {capital:.4f}")

plt.figure(figsize=(14, 7))
plt.plot(X_test.index, X_test['close'] / market_start, label='Рынок (Купил и держи)', color='orange', alpha=0.6)
plt.plot(X_test.index, capital_history, label='Ultimate ML Бот (Лонг/Шорт + TP/SL)', color='green', linewidth=2)
plt.title('Бэктест Бота 3.0: Зарабатываем на падениях')
plt.legend()
plt.grid(True)
plt.show()