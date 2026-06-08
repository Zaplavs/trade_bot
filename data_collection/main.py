import ccxt
import pandas as pd

# 1. Инициализируем биржу (возьмем Binance для примера)
exchange = ccxt.binance({
    'enableRateLimit': True, # Обязательная настройка, чтобы биржа не забанила IP за спам
})

# 2. Настройки запроса
symbol = 'BTC/USDT'  # Торговая пара
timeframe = '1h'     # Таймфрейм (1 час). Можно '1m', '15m', '1d'
limit = 1000         # Количество свечей (Binance отдает максимум 1000 за один запрос)

print(f"Скачиваем данные для {symbol} на таймфрейме {timeframe}...")

# 3. Делаем запрос к бирже
# fetch_ohlcv возвращает список списков: [[время, открытие, максимум, минимум, закрытие, объем], ...]
ohlcv = exchange.fetch_ohlcv(symbol, timeframe, limit=limit)

# 4. Преобразуем "сырые" данные в DataFrame (таблицу) с помощью Pandas
# Pandas - лучший друг дата-саентиста, с ним легко манипулировать данными
df = pd.DataFrame(ohlcv, columns=['timestamp', 'open', 'high', 'low', 'close', 'volume'])

# 5. Приводим данные в порядок
# Переводим timestamp (время в миллисекундах) в нормальный вид (год-месяц-день часы:минуты)
df['timestamp'] = pd.to_datetime(df['timestamp'], unit='ms')

# Делаем колонку со временем индексом (это важно для алгоритмов временных рядов)
df.set_index('timestamp', inplace=True)

# Выводим структуру таблицы в консоль, чтобы убедиться, что все ок
print("\nПервые 3 строки данных:")
print(df.head(3))
print("\nПоследние 3 строки данных:")
print(df.tail(3))

import os

# 6. Сохраняем в файл для машинного обучения
data_dir = os.path.join(os.path.dirname(__file__), '..', 'data')
os.makedirs(data_dir, exist_ok=True)
filename = os.path.join(data_dir, f"{symbol.replace('/', '_')}_{timeframe}_data.csv")
df.to_csv(filename)

print(f"\nУспех! Скачано {len(df)} свечей. Данные сохранены в файл: {filename}")