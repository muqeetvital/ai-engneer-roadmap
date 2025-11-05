# Day 02: EDA and visualization# %% [markdown]# Load data and quick cleaning# %%import pandas as pdimport numpy as npimport matplotlib.pyplot as pltimport seaborn as snsfrom statsmodels.tsa.arima.model import ARIMAfrom sklearn.linear_model import LinearRegression# demo dataframedf = pd.DataFrame({    "age":[25,30,None,22,40],    "salary":[50000,60000,55000,None,120000],    "dept":["eng","eng","hr","eng","hr"]})print(df)# %% [markdown]# Cleaning# %%df['age'] = df['age'].fillna(df['age'].median())df['salary'] = df['salary'].fillna(df['salary'].median())print(df.describe())# %% [markdown]# Visualization# %%sns.histplot(df['age'])plt.title("Age distribution")plt.show()# %% [markdown]# Feature engineering# %%df['senior'] = (df['age'] >= 30).astype(int)print(df)# %% [markdown]# Time-series forecasting demo (Day 2: ML for Time Series)

# %%
# create a date index so we can treat salary as a tiny time series example
df['date'] = pd.date_range(start='2022-01-31', periods=len(df), freq='M')
df_ts = df.set_index('date').sort_index()

# ensure salary is numeric and ready
series = df_ts['salary'].astype(float)

# ARIMA demo (simple small-order model) and forecast next 3 periods
try:
    arima_model = ARIMA(series, order=(1,1,0))
    arima_fit = arima_model.fit()
    arima_forecast = arima_fit.forecast(steps=3)
    print("ARIMA forecast:\n", arima_forecast)
except Exception as e:
    print("ARIMA modeling failed (small demo):", e)
    arima_forecast = pd.Series([np.nan]*3, index=pd.date_range(series.index[-1] + pd.offsets.MonthEnd(1), periods=3, freq='M'))

# Simple Linear Regression on time index as baseline forecast
X = np.arange(len(series)).reshape(-1,1)
y = series.values
lr = LinearRegression().fit(X, y)
X_future = np.arange(len(series), len(series)+3).reshape(-1,1)
lr_pred = lr.predict(X_future)
future_index = pd.date_range(series.index[-1] + pd.offsets.MonthEnd(1), periods=3, freq='M')
print("Linear Regression forecast:\n", pd.Series(lr_pred, index=future_index))

# Plot observed + forecasts
plt.figure()
plt.plot(series.index, series.values, marker='o', label='observed (salary)')
plt.plot(future_index, arima_forecast.values, marker='o', linestyle='--', label='ARIMA forecast')
plt.plot(future_index, lr_pred, marker='x', linestyle='--', label='LinearReg forecast')
plt.legend()
plt.title("Salary forecasting (demo)")
plt.show()

# %% [markdown]
# End: Save cleaned CSV for next days

# %%
df.to_csv("data/cleaned.csv", index=False)