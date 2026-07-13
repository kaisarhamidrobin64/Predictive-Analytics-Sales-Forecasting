# 📈 Predictive Analytics – Sales Forecasting

This project focuses on using historical sales data to analyze past trends and forecast future sales using Python and machine learning.

The project started with a simple Linear Regression model using only time as a feature. After evaluating the initial model, I found that it could capture the overall trend but failed to represent monthly seasonal patterns effectively. To improve the model, I added month-based seasonal features and retrained it.

The improved model achieved significantly better performance and was then used to forecast monthly sales for 2026.

## 🎯 Project Objectives

- Clean and preprocess historical sales data
- Analyze historical sales trends
- Build a baseline predictive model
- Evaluate model performance using regression metrics
- Improve the model through feature engineering
- Capture monthly seasonality in sales data
- Compare actual and predicted sales
- Forecast future monthly sales for 2026
- Visualize historical trends and future predictions

## 🛠️ Tools and Technologies

- Python
- Pandas
- NumPy
- Matplotlib
- Scikit-learn
- PyCharm

## 📊 Dataset

The dataset contains 60 months of historical sales data from January 2021 to December 2025.

Main columns:

- `Date` – Monthly date
- `Sales` – Historical sales value

Additional features were created during the analysis:

- `Time` – Sequential time index for capturing the long-term trend
- `Month` – Month extracted from the date
- Month dummy variables – Used to capture monthly seasonality

## 🔄 Project Workflow

1. Loaded the historical sales dataset
2. Explored the dataset structure and summary statistics
3. Checked for missing values and duplicate records
4. Converted the Date column to datetime format
5. Visualized the historical sales trend
6. Created a Time feature for trend analysis
7. Split the data chronologically into training and testing sets
8. Built a baseline Linear Regression model
9. Evaluated the baseline model
10. Identified that the model was not capturing monthly seasonality
11. Added month-based seasonal features using one-hot encoding
12. Trained an improved Linear Regression model
13. Evaluated and compared the improved model
14. Visualized actual vs predicted sales
15. Forecasted monthly sales for 2026

## 📉 Baseline Model Performance

The first model used only the `Time` feature.

- **MAE:** 4060.87
- **RMSE:** 4325.09
- **R² Score:** -1.1065

The negative R² score indicated that the baseline model was not performing well on the test data. Although it captured the overall upward trend, it could not properly represent monthly fluctuations.

## 🚀 Improved Model Performance

To improve the model, monthly seasonal features were added using one-hot encoding.

The improved model achieved:

- **MAE:** 1480.26
- **RMSE:** 1772.79
- **R² Score:** 0.6461

The results show a significant improvement after adding seasonality to the model.

## 🔮 2026 Sales Forecast

The improved model was used to forecast monthly sales for 2026.

| Month | Predicted Sales |
|---|---:|
| January | 62,044.05 |
| February | 62,007.55 |
| March | 62,559.05 |
| April | 65,102.30 |
| May | 64,760.55 |
| June | 65,944.55 |
| July | 65,142.05 |
| August | 62,970.30 |
| September | 59,442.55 |
| October | 58,055.30 |
| November | 60,750.05 |
| December | 63,838.05 |

The forecast suggests an overall upward long-term sales trend with recurring monthly fluctuations.

## 📈 Visualizations

### Historical Sales Trend

![Historical Sales Trend](historical_sales_trend.png)

### Actual vs Predicted Sales

![Actual vs Predicted Sales](actual_vs_predicted.png)

### Historical Sales and 2026 Forecast

![2026 Sales Forecast](sales_forecast_2026.png)

## 💡 Key Learnings

Through this project, I learned that building a predictive model is not only about training an algorithm. Model evaluation is equally important.

The initial model performed poorly because it only considered the long-term time trend. After analyzing the results and adding monthly seasonal features, the model performance improved significantly.

This project helped me understand:

- Historical trend analysis
- Time-based feature engineering
- Linear Regression
- Train-test splitting for time-based data
- MAE, RMSE, and R² evaluation metrics
- One-hot encoding for seasonal features
- Model improvement based on evaluation results
- Future trend forecasting
- Data visualization

## 📁 Project Files

- `historical_sales.csv` – Historical sales dataset
- `sales_forecasting.py` – Complete Python analysis and forecasting code
- `historical_sales_trend.png` – Historical sales trend visualization
- `actual_vs_predicted.png` – Actual vs predicted sales visualization
- `sales_forecast_2026.png` – Historical sales and 2026 forecast visualization
- `sales_forecast_2026.csv` – 2026 monthly sales forecast

## 👤 Author

**Kaisar Hamid Robin**

Aspiring Data Analyst | Economics Student | Learning Python, SQL, Excel and Power BI
