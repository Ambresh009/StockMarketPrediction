import yfinance as yf
import pandas as pd
from yahoo_fin import stock_info as si

# List of stock symbols
#symbols = ["JYOTHYLAB.NS", "KARURVYSYA.NS", "ZOMATO.NS", "TTML.NS"]
symbols=['HDFCBANK.NS']
# Define the date range
end_date = pd.to_datetime("today")
start_date = end_date - pd.DateOffset(years=1)

# Fetch historical data and additional metrics
stock_data = {}
financial_metrics = []

for symbol in symbols:
    # Fetch historical data
    data = yf.download(symbol, start=start_date, end=end_date)
    stock_data[symbol] = data

    

# Save historical data to CSV files
for symbol, df in stock_data.items():
    df.to_csv(f'./dataset/{symbol}_historical_data.csv')

# Save financial metrics to a CSV file
metrics_df = pd.DataFrame(financial_metrics)
metrics_df.to_csv('financial_metrics.csv', index=False)

print("Historical data and financial metrics fetched and saved to CSV files.")















'''import yfinance as yf
import pandas as pd

# List of stock symbols
symbols = ["JYOTHYLAB.NS", "KARURVYSYA.NS", "ZOMATO.NS","TTML.NS"]

# Define the date range
end_date = pd.to_datetime("today")
start_date = end_date - pd.DateOffset(years=1)

# Fetch historical data
stock_data = {}
for symbol in symbols:
    data = yf.download(symbol, start=start_date, end=end_date)
    stock_data[symbol] = data

# Save to CSV files
for symbol, df in stock_data.items():
    df.to_csv(f'{symbol}_historical_data.csv')

print("Historical data fetched and saved to CSV files.")'''

'''# List of stock symbols
symbols = ["TATA TELE"]

# Define the date range
end_date = pd.to_datetime("today")
start_date = end_date - pd.DateOffset(years=1)

# Fetch historical data
stock_data = {}
for symbol in symbols:
    data = yf.download(symbol, start=start_date, end=end_date)
    stock_data[symbol] = data

# Save to CSV files
for symbol, df in stock_data.items():
    df.to_csv(f'{symbol}_historical_data.csv')

print("Historical data fetched and saved to CSV files.")'''
