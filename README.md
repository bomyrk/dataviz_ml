# Victor Ogunkunle: Interactive Dashboard

This dashboard shows the Rain in Australia data and predicts whether it will rain tomorrow.

## What is needed

1. Toyo's cleaned data file, weather_clean.csv. Put it in a folder called data in the main project folder.
2. Leonel's trained model file, xgboost.joblib. Put it in a folder called models in the main project folder. If the file is missing, the dashboard has a button that trains the model in about a minute.

## How to run it

Open a terminal in the main project folder and run:

    pip install streamlit plotly xgboost scikit-learn pandas joblib
    streamlit run dashboard/dashboard.py

The dashboard opens in a web browser.

## What the dashboard shows

The filters on the left are for choosing locations, years and months. They change the charts in the Data Exploration and Rain Patterns tabs.

Data Preparation shows how the raw data was checked and cleaned: the validation checks, missing values by column and location, outlier caps for each measurement, and the train, validation and test split with the class imbalance comparison.

Data Exploration has seven interactive charts: rainy vs dry days, rainfall by location on a map, temperature trends by city, seasonal patterns, climate zones grouped with K-Means, weather records, and a model that predicts the maximum temperature.

Rain Patterns has three charts: a scatter plot of two measurements coloured by rain tomorrow, the rain rate for each group such as cloud cover, and a histogram with a range slider.

Rain over time shows the daily mean rainfall with 7-day and 30-day rolling averages, with a date range slider.

The Rain Predictor takes today's weather and gives the chance of rain tomorrow.

Model Performance compares Logistic Regression, LinearSVC and XGBoost on the same 2016 to 2017 test data, with a scores table, a bar chart and ROC and precision-recall curves. For the best model, a slider changes the decision threshold and updates the confusion matrix, the scores and the ROC curve. It also shows which features the model relies on most.

SHAP Interaction explains the model's predictions with an interactive SHAP summary plot, a dependence plot where you pick the feature and the interaction colour, and a global feature importance chart.
