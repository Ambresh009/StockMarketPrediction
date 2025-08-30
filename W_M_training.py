import yfinance as yf
import pandas as pd
from yahoo_fin import stock_info as si
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, r2_score
import matplotlib.pyplot as plt
import numpy as np
import pickle

# Load the dataset
df = pd.read_csv('./dataset/SUZLON.NS_historical_data.csv', parse_dates=['Date'], index_col='Date')

# Drop rows with missing values
df.dropna(inplace=True)

# Resample to weekly data
df_weekly = df.resample('W').agg({
    'Open': 'first',
    'High': 'max',
    'Low': 'min',
    'Close': 'last',
    'Adj Close': 'last',
    'Volume': 'sum'
}).dropna()

# Resample to monthly data
df_monthly = df.resample('M').agg({
    'Open': 'first',
    'High': 'max',
    'Low': 'min',
    'Close': 'last',
    'Adj Close': 'last',
    'Volume': 'sum'
}).dropna()

# Convert relevant columns to numeric
numeric_columns = ['Open', 'High', 'Low', 'Adj Close', 'Volume']
for col in numeric_columns:
    df_weekly[col] = pd.to_numeric(df_weekly[col], errors='coerce')
    df_monthly[col] = pd.to_numeric(df_monthly[col], errors='coerce')

# Drop rows with any remaining missing values after conversion
df_weekly.dropna(inplace=True)
df_monthly.dropna(inplace=True)

# Define features and target for weekly data
X_weekly = df_weekly[numeric_columns]
y_weekly = df_weekly['Close']

# Split the data for weekly predictions
X_train_weekly, X_test_weekly, y_train_weekly, y_test_weekly = train_test_split(X_weekly, y_weekly, test_size=0.2, random_state=42)

# Standardize the features for weekly data
scaler_weekly = StandardScaler()
X_train_weekly_scaled = scaler_weekly.fit_transform(X_train_weekly)
X_test_weekly_scaled = scaler_weekly.transform(X_test_weekly)

filename = './models/SUZLON_W__RF_ST_model.pkl'
with open(filename,'wb') as f:
    pickle.dump(scaler_weekly,f)

# Initialize and train the model for weekly data
model_weekly = RandomForestRegressor(n_estimators=100, random_state=42)
model_weekly.fit(X_train_weekly_scaled, y_train_weekly)

filename = './models/SUZLON_W__RF_model.pkl'
with open(filename,'wb') as f:
    pickle.dump(model_weekly,f) 
# Make predictions for weekly data
y_pred_weekly = model_weekly.predict(X_test_weekly_scaled)

# Evaluate the model for weekly data
mse_weekly = mean_squared_error(y_test_weekly, y_pred_weekly)
r2_weekly = r2_score(y_test_weekly, y_pred_weekly)

print(f'Weekly Data - Mean Squared Error: {mse_weekly}')
print(f'Weekly Data - R^2 Score: {r2_weekly}')

# Predict the next week's closing price
latest_data_weekly = X_weekly.iloc[-1, :].values.reshape(1, -1)
latest_data_weekly_scaled = scaler_weekly.transform(latest_data_weekly)
next_week_pred = model_weekly.predict(latest_data_weekly_scaled)

print(f'Next predicted weekly closing price: {next_week_pred[0]}')

# Plot the actual vs predicted values for the weekly testing set
plt.figure(figsize=(14, 7))
plt.plot(np.arange(len(y_test_weekly)), y_test_weekly, color='blue', label='Actual Testing Data')
plt.plot(np.arange(len(y_test_weekly)), y_pred_weekly, color='red', linestyle='--', label='Predicted Testing Data')
plt.axhline(y=next_week_pred, color='r', linestyle='-', label='Next Predicted Weekly Closing Price')
plt.title('Weekly Data - Testing Set: Actual vs Predicted Close Prices')
plt.xlabel('Samples')
plt.ylabel('Close Price')
plt.legend()
plt.show()

# Define features and target for monthly data
X_monthly = df_monthly[numeric_columns]
y_monthly = df_monthly['Close']

# Split the data for monthly predictions
X_train_monthly, X_test_monthly, y_train_monthly, y_test_monthly = train_test_split(X_monthly, y_monthly, test_size=0.2, random_state=42)

# Standardize the features for monthly data
scaler_monthly = StandardScaler()
X_train_monthly_scaled = scaler_monthly.fit_transform(X_train_monthly)
X_test_monthly_scaled = scaler_monthly.transform(X_test_monthly)

filename = './models/SUZLON_M__RF_ST_model.pkl'
with open(filename,'wb') as f:
    pickle.dump(scaler_monthly,f)

# Initialize and train the model for monthly data
model_monthly = RandomForestRegressor(n_estimators=5, random_state=42)
model_monthly.fit(X_train_monthly_scaled, y_train_monthly)

filename = './models/SUZLON_M__RF_model.pkl'
with open(filename,'wb') as f:
    pickle.dump(model_monthly,f) 
# Make predictions for monthly data
y_pred_monthly = model_monthly.predict(X_test_monthly_scaled)

# Evaluate the model for monthly data
mse_monthly = mean_squared_error(y_test_monthly, y_pred_monthly)
r2_monthly = r2_score(y_test_monthly, y_pred_monthly)

print(f'Monthly Data - Mean Squared Error: {mse_monthly}')
print(f'Monthly Data - R^2 Score: {r2_monthly}')

# Predict the next month's closing price
latest_data_monthly = X_monthly.iloc[-1, :].values.reshape(1, -1)
latest_data_monthly_scaled = scaler_monthly.transform(latest_data_monthly)
next_month_pred = model_monthly.predict(latest_data_monthly_scaled)

print(f'Next predicted monthly closing price: {next_month_pred[0]}')

# Plot the actual vs predicted values for the monthly testing set
plt.figure(figsize=(14, 7))
plt.plot(np.arange(len(y_test_monthly)), y_test_monthly, color='blue', label='Actual Testing Data')
plt.plot(np.arange(len(y_test_monthly)), y_pred_monthly, color='red', linestyle='--', label='Predicted Testing Data')
plt.axhline(y=next_month_pred, color='r', linestyle='-', label='Next Predicted Monthly Closing Price')
plt.title('Monthly Data - Testing Set: Actual vs Predicted Close Prices')
plt.xlabel('Samples')
plt.ylabel('Close Price')
plt.legend()
plt.show()
