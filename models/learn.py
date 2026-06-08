import pandas as pd
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
import matplotlib.pyplot as plt
import os

# Имя твоего файла с данными
FILENAME = os.path.join(os.path.dirname(__file__), '..', 'data', 'BTC_USDT_1h_2020_to_now.csv')

if not os.path.exists(FILENAME):
    print(f"❌ Ошибка: Файл {FILENAME} не найден в текущей папке.")
    exit()

print("1. Загружаем исторические данные...")
df = pd.read_csv(FILENAME, index_col='timestamp', parse_dates=True)

# ==========================================
# 2. СОЗДАНИЕ ПРИЗНАКОВ (FEATURE ENGINEERING)
# ==========================================
print("2. Рассчитываем технические индикаторы...")
df['returns'] = df['close'].pct_change()
df['SMA_10'] = df['close'].rolling(window=10).mean()
df['SMA_50'] = df['close'].rolling(window=50).mean()
df['EMA_20'] = df['close'].ewm(span=20, adjust=False).mean()

# RSI (Индекс относительной силы)
delta = df['close'].diff()
gain = (delta.where(delta > 0, 0)).rolling(window=14).mean()
loss = (-delta.where(delta < 0, 0)).rolling(window=14).mean()
df['RSI'] = 100 - (100 / (1 + gain / loss))

# MACD
exp1 = df['close'].ewm(span=12, adjust=False).mean()
exp2 = df['close'].ewm(span=26, adjust=False).mean()
df['MACD'] = exp1 - exp2
df['Signal_Line'] = df['MACD'].ewm(span=9, adjust=False).mean()

# Волатильность
df['volatility'] = df['returns'].rolling(window=10).std()

# ==========================================
# 3. УМНАЯ ЦЕЛЬ (SMART TARGET)
# ==========================================
print("3. Размечаем цели для обучения...")
horizon = 3        # Удерживаем сделку 3 часа
fee_threshold = 0.005 # Ищем движения больше 0.5% (чтобы окупить комиссии)

# Вырастет ли цена на 0.5% через 3 часа?
future_returns = df['close'].shift(-horizon) / df['close'] - 1
df['target'] = (future_returns >= fee_threshold).astype(int)

# Удаляем пустые значения, появившиеся из-за индикаторов
df.dropna(inplace=True)

# ==========================================
# 4. ПОДГОТОВКА И ОБУЧЕНИЕ
# ==========================================
features = ['open', 'high', 'low', 'close', 'volume', 'returns', 'SMA_10', 'SMA_50', 'EMA_20', 'RSI', 'MACD', 'Signal_Line', 'volatility']
X = df[features]
y = df['target']

# Разделяем данные: 80% на обучение, 20% на экзамен (бэктест)
split_idx = int(len(df) * 0.8)
X_train, X_test = X.iloc[:split_idx], X.iloc[split_idx:]
y_train, y_test = y.iloc[:split_idx], y.iloc[split_idx:]

print("4. Обучаем ML-модель (HistGradientBoosting)...")
model = HistGradientBoostingClassifier(learning_rate=0.05, max_iter=200, random_state=42)
model.fit(X_train, y_train)

# ==========================================
# 5. БЭКТЕСТ И ПОИСК ЛУЧШЕГО ПОРОГА
# ==========================================
print("\n5. Запускаем симуляцию торгов на тестовых данных...")
# Получаем вероятности роста (от 0.0 до 1.0)
probs = model.predict_proba(X_test)[:, 1]

# Пороги уверенности, которые мы хотим проверить
thresholds_to_test = [0.51, 0.52, 0.53, 0.54, 0.55, 0.57, 0.60, 0.65]
exchange_fee = 0.001  # Комиссия биржи Binance (0.1% за сделку)

print("-" * 75)
print(f"{'Порог':<8} | {'Сделок':<8} | {'Win Rate':<10} | {'Итог. Капитал БОТА':<20}")
print("-" * 75)

best_threshold = 0
best_capital = 0
best_capital_history = []

for threshold in thresholds_to_test:
    signals = (probs >= threshold).astype(int)
    
    capital = 1.0 
    in_position = False
    exit_index = 0
    winning_trades = 0
    losing_trades = 0
    capital_history = []
    
    for i in range(len(X_test)):
        current_price = X_test['close'].iloc[i]
        
        # Логика ЗАКРЫТИЯ позиции (если прошло 3 часа)
        if in_position and i == exit_index:
            sell_price = current_price * (1 - exchange_fee) # Платим комиссию за продажу
            trade_return = (sell_price / entry_price) - 1
            capital *= (1 + trade_return)
            
            if trade_return > 0:
                winning_trades += 1
            else:
                losing_trades += 1
                
            in_position = False
            
        # Логика ОТКРЫТИЯ позиции (если сигнал и мы не в сделке)
        if not in_position and signals[i] == 1 and i < len(X_test) - horizon:
            entry_price = current_price * (1 + exchange_fee) # Платим комиссию за покупку
            exit_index = i + horizon
            in_position = True
            
        capital_history.append(capital)
            
    # Подсчет статистики для текущего порога
    total_trades = winning_trades + losing_trades
    win_rate = (winning_trades / total_trades * 100) if total_trades > 0 else 0
    
    print(f"{threshold:<8.2f} | {total_trades:<8} | {win_rate:>5.2f}%    | {capital:.4f}")
    
    # Запоминаем лучшую настройку
    if capital > best_capital:
        best_capital = capital
        best_threshold = threshold
        best_capital_history = capital_history

# Считаем, сколько заработал бы просто "ходлер" (Купил и держи)
market_start = X_test['close'].iloc[0]
market_end = X_test['close'].iloc[-1]
market_return = market_end / market_start

print("-" * 75)
print(f"Итоговый капитал рынка (если просто держать Биткоин): {market_return:.4f}")
print(f"🏆 Лучший порог: {best_threshold:.2f} (Капитал: {best_capital:.4f})")

# ==========================================
# 6. ОТРИСОВКА ГРАФИКА ДЛЯ ЛУЧШЕГО ПОРОГА
# ==========================================
plt.figure(figsize=(14, 7))
plt.plot(X_test.index, X_test['close'] / market_start, label=f'Рынок (Купил и держи): {market_return:.2f}x', color='orange', alpha=0.7)
plt.plot(X_test.index, best_capital_history, label=f'ML Бот (Порог {best_threshold:.2f}): {best_capital:.2f}x', color='blue', linewidth=2)

plt.title('Лучший результат Бэктеста: ML Бот против Рынка (с учетом комиссий 0.1%)')
plt.xlabel('Дата')
plt.ylabel('Рост капитала (1.0 = Начальный баланс)')
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()