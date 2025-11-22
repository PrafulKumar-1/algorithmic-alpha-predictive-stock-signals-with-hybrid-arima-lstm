import pandas as pd
import numpy as np
import yfinance as yf
from datetime import datetime, timedelta
from statsmodels.tsa.arima.model import ARIMA
from sklearn.preprocessing import MinMaxScaler
from sklearn.model_selection import train_test_split
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense
import matplotlib.pyplot as plt

# 1. Data Acquisition and Preparation
def get_stock_data(ticker, start_date, end_date):
    """Fetches stock data from Yahoo Finance."""
    try:
        data = yf.download(ticker, start=start_date, end=end_date)
        return data
    except Exception as e:
        print(f"Error fetching data for {ticker}: {e}")
        return None

def create_synthetic_sentiment(df):
    """Creates synthetic sentiment scores based on price changes."""
    df['Sentiment'] = 0.0
    df['Sentiment'] = np.where(df['Close'].diff() > 0, 0.5, df['Sentiment'])
    df['Sentiment'] = np.where(df['Close'].diff() < 0, -0.5, df['Sentiment'])
    df['Sentiment'] = df['Sentiment'].fillna(0) #Fill NaN from diff()
    return df

def prepare_data(df, feature_columns=['Close', 'Sentiment'], lstm_lookback=60):
    """Prepares data for ARIMA and LSTM models."""
    df = df[feature_columns].copy()
    scaler = MinMaxScaler()
    df[feature_columns] = scaler.fit_transform(df[feature_columns])

    # LSTM Data Preparation
    X, y = [], []
    for i in range(lstm_lookback, len(df)):
        X.append(df[feature_columns].iloc[i-lstm_lookback:i].values)
        y.append(df['Close'].iloc[i])
    X, y = np.array(X), np.array(y)

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, shuffle=False)

    return df, X_train, X_test, y_train, y_test, scaler

# 2. Model Building
def build_lstm_model(input_shape):
    """Builds an LSTM model."""
    model = Sequential()
    model.add(LSTM(50, return_sequences=True, input_shape=input_shape))
    model.add(LSTM(50, return_sequences=False))
    model.add(Dense(25))
    model.add(Dense(1))
    model.compile(optimizer='adam', loss='mean_squared_error')
    return model

def train_lstm_model(model, X_train, y_train, epochs=10, batch_size=32):
    """Trains the LSTM model."""
    model.fit(X_train, y_train, epochs=epochs, batch_size=batch_size, verbose=0)
    return model

def train_arima_model(data):
    """Trains an ARIMA model."""
    try:
        model = ARIMA(data, order=(5,1,0)) #Example order, can be optimized
        model_fit = model.fit()
        return model_fit
    except Exception as e:
        print(f"ARIMA model training failed: {e}")
        return None

# 3. Prediction and Signal Generation
def predict_lstm(model, X_test):
    """Predicts using the LSTM model."""
    return model.predict(X_test)

def predict_arima(model, steps):
    """Predicts using the ARIMA model."""
    return model.forecast(steps=steps)

def generate_signals(lstm_predictions, arima_predictions, actual_values, threshold=0.01):
    """Generates buy/sell signals based on predictions."""
    signals = []
    for i in range(len(lstm_predictions)):
        combined_prediction = (lstm_predictions[i][0] + arima_predictions[i]) / 2
        price_change = (combined_prediction - actual_values[i]) / actual_values[i]

        if price_change > threshold:
            signals.append('Buy')
        elif price_change < -threshold:
            signals.append('Sell')
        else:
            signals.append('Hold')
    return signals

# 4. Main Execution
if __name__ == "__main__":
    # Define parameters
    ticker = "AAPL"
    start_date = datetime(2020, 1, 1)
    end_date = datetime(2021, 1, 1)
    lstm_lookback = 60
    arima_forecast_steps = len(yf.download(ticker, start=datetime(2021,1,1), end=datetime(2021,1,1)+timedelta(days=30))) #Predict for the next 30 days

    # Data Acquisition and Preparation
    stock_data = get_stock_data(ticker, start_date, end_date)
    if stock_data is None or stock_data.empty:
        print("Failed to retrieve stock data. Exiting.")
        exit()

    stock_data = create_synthetic_sentiment(stock_data)
    processed_data, X_train, X_test, y_train, y_test, scaler = prepare_data(stock_data, lstm_lookback=lstm_lookback)

    # Model Training
    lstm_model = build_lstm_model((X_train.shape[1], X_train.shape[2]))
    lstm_model = train_lstm_model(lstm_model, X_train, y_train)

    #Train ARIMA on the training data only
    arima_model = train_arima_model(processed_data['Close'].iloc[:-len(X_test)])

    if arima_model is None:
        print("ARIMA model training failed. Exiting.")
        exit()

    # Predictions
    lstm_predictions = predict_lstm(lstm_model, X_test)
    arima_predictions = predict_arima(arima_model, steps=len(X_test))

    # Invert Scaling
    lstm_predictions = scaler.inverse_transform(np.concatenate((np.zeros((len(lstm_predictions), 1)), lstm_predictions), axis=1))[:,1]
    #The ARIMA model returns scaled values, so inverse transform them.
    arima_predictions = scaler.inverse_transform(np.concatenate((np.zeros((len(arima_predictions), 1)), arima_predictions.reshape(-1,1)), axis=1))[:,1]
    y_test_original = scaler.inverse_transform(np.concatenate((np.zeros((len(y_test), 1)), y_test.reshape(-1,1)), axis=1))[:,1]

    # Signal Generation
    signals = generate_signals(lstm_predictions, arima_predictions, y_test_original)

    # Output
    results_df = pd.DataFrame({'Actual': y_test_original, 'LSTM Prediction': lstm_predictions, 'ARIMA Prediction': arima_predictions, 'Signal': signals})
    print(results_df)

    # Plotting (Optional)
    plt.figure(figsize=(12, 6))
    plt.plot(y_test_original, label='Actual Prices')
    plt.plot(lstm_predictions, label='LSTM Predictions')
    plt.plot(arima_predictions, label='ARIMA Predictions')
    plt.title('Stock Price Prediction')
    plt.xlabel('Time')
    plt.ylabel('Price')
    plt.legend()
    plt.show()