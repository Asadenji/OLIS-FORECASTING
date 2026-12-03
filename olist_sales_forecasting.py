

import pandas as pd

orders = pd.read_csv("dataset/olist_orders_dataset.csv")
payments = pd.read_csv("dataset/olist_order_payments_dataset.csv")

orders['order_purchase_timestamp'] = pd.to_datetime(
    orders['order_purchase_timestamp'],
    errors='coerce'
)

order_payments = payments.groupby('order_id', as_index=False)['payment_value'].sum()

sales = orders.merge(order_payments, on='order_id', how='inner')

sales = sales[sales['order_status'] == 'delivered'].copy()

sales = sales.dropna(subset=['order_purchase_timestamp'])

monthly_revenue = sales.set_index(
    'order_purchase_timestamp'
).resample('MS')['payment_value'].sum().reset_index()

monthly_revenue.columns = ['Month', 'Revenue']

print(monthly_revenue)
import matplotlib.pyplot as plt

plt.figure(figsize=(12, 6))

plt.plot(
    monthly_revenue['Month'],
    monthly_revenue['Revenue'],
    marker='o'
)

plt.title('Monthly E-Commerce Revenue Trend')
plt.xlabel('Month')
plt.ylabel('Revenue (R$)')
plt.xticks(rotation=45)
plt.grid(True)

plt.tight_layout()
plt.show()




from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import numpy as np

monthly_revenue = monthly_revenue.sort_values('Month').reset_index(drop=True)

monthly_revenue['Month_Index'] = np.arange(len(monthly_revenue))

X = monthly_revenue[['Month_Index']]
y = monthly_revenue['Revenue']

split = int(len(monthly_revenue) * 0.8)

X_train = X[:split]
X_test = X[split:]

y_train = y[:split]
y_test = y[split:]

model = LinearRegression()

model.fit(X_train, y_train)

predictions = model.predict(X_test)

mae = mean_absolute_error(y_test, predictions)
rmse = np.sqrt(mean_squared_error(y_test, predictions))
r2 = r2_score(y_test, predictions)

print("Model Evaluation")
print("----------------")
print("MAE:", round(mae, 2))
print("RMSE:", round(rmse, 2))
print("R2 Score:", round(r2, 4))


comparison = pd.DataFrame({
    'Actual Revenue': y_test.values,
    'Predicted Revenue': predictions
})

print("\nActual vs Predicted Revenue:")
print(comparison.round(2))


last_revenue = y_train.iloc[-1]

baseline_predictions = np.full(len(y_test), last_revenue)

baseline_mae = mean_absolute_error(y_test, baseline_predictions)

print("\nBaseline Model MAE:", round(baseline_mae, 2))
print("Linear Regression MAE:", round(mae, 2))


window = 3

moving_avg_predictions = []

history = list(y_train)

for actual in y_test:
    prediction = np.mean(history[-window:])
    moving_avg_predictions.append(prediction)
    history.append(actual)

moving_avg_mae = mean_absolute_error(
    y_test, moving_avg_predictions
)

print("\nMoving Average MAE:", round(moving_avg_mae, 2))

plt.figure(figsize=(12, 6))

plt.plot(monthly_revenue['Month'].iloc[split:], y_test,
         marker='o', label='Actual Revenue')

plt.plot(monthly_revenue['Month'].iloc[split:], predictions,
         marker='o', label='Linear Regression')

plt.plot(monthly_revenue['Month'].iloc[split:], moving_avg_predictions,
         marker='o', label='Moving Average')

plt.title('Actual vs Predicted Monthly Revenue')
plt.xlabel('Month')
plt.ylabel('Revenue (R$)')
plt.xticks(rotation=45)
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()
plt.savefig("model_comparison.png", dpi=300, bbox_inches="tight")

next_month_forecast = np.mean(monthly_revenue['Revenue'].tail(3))

next_month = monthly_revenue['Month'].max() + pd.DateOffset(months=1)

print("\nNext Month Forecast")
print("-------------------")
print("Month:", next_month.strftime('%B %Y'))
print("Predicted Revenue: R$", round(next_month_forecast, 2))




plt.figure(figsize=(12, 6))

plt.plot(
    monthly_revenue['Month'],
    monthly_revenue['Revenue'],
    marker='o',
    label='Historical Revenue'
)

plt.scatter(
    next_month,
    next_month_forecast,
    color='red',
    s=100,
    label='September Forecast'
)

plt.title('Monthly Revenue Forecast')
plt.xlabel('Month')
plt.ylabel('Revenue (R$)')
plt.legend()
plt.grid(True)
plt.xticks(rotation=45)
plt.tight_layout()
plt.show()
plt.savefig("revenue_forecast.png", dpi=300, bbox_inches="tight")