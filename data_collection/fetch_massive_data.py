import ccxt
import pandas as pd
import time

# 1. Подключаемся к Binance
exchange = ccxt.binance({
    'enableRateLimit': True, # Обязательно! Включает встроенную защиту от бана по IP
})

symbol = 'BTC/USDT'
timeframe = '1h'

# 2. Задаем дату старта (можешь изменить на любую нужную)
start_date = '2020-01-01T00:00:00Z'
# Переводим понятную дату в формат timestamp (миллисекунды)
since = exchange.parse8601(start_date)

all_ohlcv = []
print(f"🚀 Начинаем массовый сбор данных {symbol} начиная с {start_date}...\n")

# 3. Запускаем бесконечный цикл, который будет качать данные порциями
while True:
    try:
        # Делаем запрос: дай 1000 свечей, начиная с метки 'since'
        ohlcv = exchange.fetch_ohlcv(symbol, timeframe, since=since, limit=1000)

        # Если биржа вернула пустой список, значит мы дошли до текущего момента. Останавливаемся!
        if len(ohlcv) == 0:
            print("\n✅ Достигнут конец истории (текущий момент).")
            break

        # Добавляем скачанный "кусок" в общую корзину
        all_ohlcv.extend(ohlcv)

        # 4. Обновляем метку времени для следующего запроса
        # Берем время самой последней скачанной свечи и добавляем 1 миллисекунду,
        # чтобы в следующем запросе не качать эту же свечу дважды.
        last_candle_time = ohlcv[-1][0]
        since = last_candle_time + 1

        # Выводим прогресс в консоль, чтобы видеть, что процесс идет
        last_date_readable = exchange.iso8601(last_candle_time).split('T')[0]
        print(f"Скачано: {len(all_ohlcv)} свечей. Обработана история до: {last_date_readable}")

        # Небольшая искусственная пауза, чтобы быть максимально "вежливыми" с сервером биржи
        time.sleep(0.5)

    except Exception as e:
        print(f"⚠️ Ошибка при скачивании (возможно сбой сети): {e}")
        print("Ждем 10 секунд и пробуем снова...")
        time.sleep(10)

# 5. Упаковываем все собранные данные в таблицу (DataFrame)
df = pd.DataFrame(all_ohlcv, columns=['timestamp', 'open', 'high', 'low', 'close', 'volume'])

# Приводим время в человеческий вид
df['timestamp'] = pd.to_datetime(df['timestamp'], unit='ms')
df.set_index('timestamp', inplace=True)

# Убираем дубликаты строк (на всякий случай, если биржа отдала что-то криво)
df = df[~df.index.duplicated(keep='first')]

import os

# 6. Сохраняем в огромный файл
data_dir = os.path.join(os.path.dirname(__file__), '..', 'data')
os.makedirs(data_dir, exist_ok=True)
filename = os.path.join(data_dir, f"{symbol.replace('/', '_')}_{timeframe}_2020_to_now.csv")
df.to_csv(filename)

print(f"\n🎉 Готово! Всего собрано {len(df)} строк исторических данных.")
print(f"Данные сохранены в файл: {filename}")