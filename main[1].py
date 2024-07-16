
import yfinance as yf
import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense
import alpaca_trade_api as tradeapi
import datetime
import threading
import schedule
import time
import os

# Alpaca API credentials
alpaca_api_key = os.getenv('ALPACA_API_KEY')
alpaca_secret_key = os.getenv('ALPACA_SECRET_KEY')
alpaca_base_url = 'https://paper-api.alpaca.markets'

# List of symbols to trade
symbols = ['AAPL', 'MSFT', 'GOOG', 'NVDA', 'AMZN', 'META', 'GOOGL', 'AVGO', 'LLY', 'JPM', 'XOM', 'TSLA', 'UNH', 'V', 
           'PG', 'OST', 'MA', 'JNJ', 'HD', 'MRK', 'ABBV', 'NFLX', 'MT', 'BAC']

# Connect to Alpaca
alpaca = tradeapi.REST(alpaca_api_key, alpaca_secret_key, alpaca_base_url, api_version='v2')

def get_historical_data(symbol, days=60):
    end = datetime.datetime.now()
    start = end - datetime.timedelta(days=days)
    df = yf.download(symbol, start=start, end=end)
    return df

def preprocess_data(df):
    df = df[['Close']]
    scaler = MinMaxScaler(feature_range=(0, 1))
    scaled_data = scaler.fit_transform(df)
    return scaled_data, scaler

def create_dataset(data, time_step=1):
    X, Y = [], []
    for i in range(len(data) - time_step - 1):
        a = data[i:(i + time_step), 0]
        X.append(a)
        Y.append(data[i + time_step, 0])
    return np.array(X), np.array(Y)

def build_lstm_model(input_shape):
    model = Sequential()
    model.add(LSTM(50, return_sequences=True, input_shape=input_shape))
    model.add(LSTM(50, return_sequences=False))
    model.add(Dense(25))
    model.add(Dense(1))
    model.compile(optimizer='adam', loss='mean_squared_error')
    return model

def train_lstm_model(model, X_train, y_train, epochs=1, batch_size=1):
    model.fit(X_train, y_train, epochs=epochs, batch_size=batch_size, verbose=1)
    return model

def make_prediction(model, data, scaler):
    data = data.reshape((data.shape[0], data.shape[1], 1))
    prediction = model.predict(data)
    prediction = scaler.inverse_transform(prediction)
    return prediction

def place_order_alpaca(symbol, qty, side, order_type='market', time_in_force='gtc'):
    order = alpaca.submit_order(
        symbol=symbol,
        qty=qty,
        side=side,
        type=order_type,
        time_in_force=time_in_force
    )
    return order

def calculate_contracts(price, balance, allocation_perc=0.01):
    allocation = balance * allocation_perc
    contracts = int(allocation // price)
    return contracts

def is_market_open():
    clock = alpaca.get_clock()
    return clock.is_open

def trade_symbol(symbol):
    # Check if the market is open
    if not is_market_open():
        print(f"Market is closed. Skipping trading for {symbol}.")
        return

    # Fetch and preprocess data
    df = get_historical_data(symbol)
    scaled_data, scaler = preprocess_data(df)

    # Create dataset for LSTM
    time_step = 60
    X, Y = create_dataset(scaled_data, time_step)
    X = X.reshape((X.shape[0], X.shape[1], 1))

    # Build and train LSTM model
    model = build_lstm_model((X.shape[1], 1))
    model = train_lstm_model(model, X, Y)

    # Make prediction for the next day
    last_60_days = scaled_data[-60:]
    prediction = make_prediction(model, last_60_days, scaler)
    predicted_price = prediction[-1][0]

    # Get account balance
    account = alpaca.get_account()
    balance = float(account.cash)

    # Get the latest close price
    latest_close = df['Close'].iloc[-1]

    # Decide whether to buy or sell
    if predicted_price > latest_close:
        print(f"Placing a buy order for {symbol}")
        contracts = calculate_contracts(latest_close, balance)
        if contracts > 0:
            place_order_alpaca(symbol, contracts, 'buy')
    elif predicted_price < latest_close:
        print(f"Placing a sell order for {symbol}")
        contracts = calculate_contracts(latest_close, balance)
        if contracts > 0:
            place_order_alpaca(symbol, contracts, 'sell')

def trade():
    threads = []
    for symbol in symbols:
        thread = threading.Thread(target=trade_symbol, args=(symbol,))
        threads.append(thread)
        thread.start()

    for thread in threads:
        thread.join()

def job():
    if is_market_open():
        trade()

def run_scheduler():
    schedule.every().day.at("09:30").do(job)
    schedule.every().day.at("16:00").do(schedule.clear)

    while True:
        schedule.run_pending()
        time.sleep(1)

if __name__ == "__main__":
    run_scheduler()
