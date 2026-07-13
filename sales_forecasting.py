import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


df = pd.read_csv("historical_sales.csv")

print(df.head())

print("\nDataset Shape:")
print(df.shape)

print("\nDataset Information:")
df.info()

print("\nMissing Values:")
print(df.isnull().sum())

print("\nDuplicate Rows:")
print(df.duplicated().sum())

print("\nStatistical Summary:")
print(df.describe())

df["Date"] = pd.to_datetime(df["Date"])

df = df.sort_values("Date")

print(df.info())
print(df.head())

plt.figure(figsize=(12, 6))

plt.plot(
    df["Date"],
    df["Sales"],
    marker="o"
)

plt.xlabel("Date")
plt.ylabel("Sales")
plt.title("Historical Sales Trend")
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig(
    "historical_sales_trend.png",
    dpi=300,
    bbox_inches="tight"
)
plt.show()

import numpy as np

df["Time"] = np.arange(len(df))

print(df.head())
print(df.tail())


X = df[["Time"]]
y = df["Sales"]

split_index = int(len(df) * 0.8)

X_train = X[:split_index]
X_test = X[split_index:]

y_train = y[:split_index]
y_test = y[split_index:]

print("Training Data:", len(X_train))
print("Testing Data:", len(X_test))

model = LinearRegression()

model.fit(X_train, y_train)

print("Model training completed successfully!")

y_pred = model.predict(X_test)

results = pd.DataFrame({
    "Date": df["Date"][split_index:],
    "Actual Sales": y_test,
    "Predicted Sales": y_pred
})

print("\nActual vs Predicted Sales:")
print(results)

mae = mean_absolute_error(y_test, y_pred)

rmse = np.sqrt(mean_squared_error(y_test, y_pred))

r2 = r2_score(y_test, y_pred)

print("\nModel Evaluation:")
print("MAE:", round(mae, 2))
print("RMSE:", round(rmse, 2))
print("R² Score:", round(r2, 4))

df["Month"] = df["Date"].dt.month

print(df[["Date", "Sales", "Time", "Month"]].head(15))

month_dummies = pd.get_dummies(
    df["Month"],
    prefix="Month",
    drop_first=True,
    dtype=int
)

X_improved = pd.concat(
    [df[["Time"]], month_dummies],
    axis=1
)

print("\nImproved Model Features:")
print(X_improved.head())

X_train_improved = X_improved[:split_index]
X_test_improved = X_improved[split_index:]

improved_model = LinearRegression()

improved_model.fit(X_train_improved, y_train)

y_pred_improved = improved_model.predict(X_test_improved)

X_train_improved = X_improved[:split_index]
X_test_improved = X_improved[split_index:]

improved_model = LinearRegression()

improved_model.fit(X_train_improved, y_train)

y_pred_improved = improved_model.predict(X_test_improved)

mae_improved = mean_absolute_error(y_test, y_pred_improved)

rmse_improved = np.sqrt(
    mean_squared_error(y_test, y_pred_improved)
)

r2_improved = r2_score(y_test, y_pred_improved)

print("\nImproved Model Evaluation:")
print("MAE:", round(mae_improved, 2))
print("RMSE:", round(rmse_improved, 2))
print("R² Score:", round(r2_improved, 4))


plt.figure(figsize=(12, 6))

plt.plot(
    df["Date"][split_index:],
    y_test,
    marker="o",
    label="Actual Sales"
)

plt.plot(
    df["Date"][split_index:],
    y_pred_improved,
    marker="o",
    label="Predicted Sales"
)

plt.xlabel("Date")
plt.ylabel("Sales")
plt.title("Actual vs Predicted Sales")
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig(
    "actual_vs_predicted.png",
    dpi=300,
    bbox_inches="tight"
)
plt.show()

future_dates = pd.date_range(
    start="2026-01-01",
    periods=12,
    freq="MS"
)

future_df = pd.DataFrame({
    "Date": future_dates
})

future_df["Time"] = np.arange(
    len(df),
    len(df) + 12
)

future_df["Month"] = future_df["Date"].dt.month

print("\nFuture Data:")
print(future_df)

future_month_dummies = pd.get_dummies(
    future_df["Month"],
    prefix="Month",
    drop_first=True,
    dtype=int
)

X_future = pd.concat(
    [future_df[["Time"]], future_month_dummies],
    axis=1
)

X_future = X_future.reindex(
    columns=X_improved.columns,
    fill_value=0
)

future_predictions = improved_model.predict(X_future)

future_df["Predicted Sales"] = future_predictions.round(2)

print("\n2026 Sales Forecast:")
print(future_df[["Date", "Predicted Sales"]])


plt.figure(figsize=(12, 6))

plt.plot(
    df["Date"],
    df["Sales"],
    marker="o",
    label="Historical Sales"
)

plt.plot(
    future_df["Date"],
    future_df["Predicted Sales"],
    marker="o",
    linestyle="--",
    label="2026 Forecast"
)

plt.xlabel("Date")
plt.ylabel("Sales")
plt.title("Historical Sales and 2026 Forecast")
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig(
    "sales_forecast_2026.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()

future_df[["Date", "Predicted Sales"]].to_csv(
    "sales_forecast_2026.csv",
    index=False
)

print("\n2026 sales forecast saved as sales_forecast_2026.csv")