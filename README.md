# Olist Monthly Sales Forecasting
## Project Overview
This project analyzes historical sales data from the Brazilian Olist e-commerce dataset and forecasts monthly revenue using simple predictive methods.
## Objectives
- Clean and preprocess historical sales data.
- Analyze monthly revenue trends.
- Build and compare forecasting methods.
- Evaluate prediction accuracy using Mean Absolute Error (MAE).
- Forecast revenue for the next month.
## Tools & Technologies
- Python
- Pandas
- NumPy
- Matplotlib
- Scikit-learn
## Project Workflow
1. Loaded Olist orders and payment datasets.
2. Cleaned date values and handled missing timestamps.
3. Aggregated payment values into monthly revenue.
4. Visualized historical revenue trends.
5. Built and evaluated three forecasting methods:
   - Baseline Forecast
   - Linear Regression
   - 3-Month Moving Average
6. Compared predictions using MAE.
7. Generated a September 2018 revenue forecast.
## Model Evaluation
| Forecasting Method | MAE |
|---|---:|
| Baseline | 71,407.96 |
| 3-Month Moving Average | 76,553.87 |
| Linear Regression | 298,564.59 |
The Baseline method achieved the lowest MAE among the three methods.
## Forecast Result
**Predicted September 2018 Revenue: R$ 1,008,469.61**
The forecast uses the average revenue of the previous three months.
## Dataset
Brazilian E-Commerce Public Dataset by Olist:
https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce
## Project Structure
```text
OLIS FORECASTING/
├── dataset/
│   └── Olist CSV files
├── olist_sales_forecasting.py
└── README.md
```
## Conclusion
This project demonstrates a basic end-to-end sales forecasting workflow, including data preprocessing, trend analysis, predictive modeling, model evaluation, and revenue forecasting.
**Note:** The dataset contains a limited number of monthly observations, so the forecast should be treated as an exploratory estimate rather than a reliable long-term prediction.