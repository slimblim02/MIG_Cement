# MIG Cement – Demand Forecasting and Inventory Optimisation

## Project Overview

This project focuses on forecasting cement demand across multiple construction sites using machine learning. It aims to improve inventory management, reduce stock shortages, minimise material waste and support procurement decisions through data-driven insights.

## Business Objectives

- Forecast cement demand at site level for the next eight weeks.
- Target a Mean Absolute Percentage Error (MAPE) of 15% or less.
- Improve scheduled-pour readiness to 98%.
- Improve inventory utilisation by 20%.
- Reduce material write-offs by 30%.
- Support procurement through forecast-driven reorder recommendations.

## Tools and Technologies

- Python
- Pandas and NumPy
- SQLite and SQL
- LightGBM
- Scikit-learn
- Matplotlib
- Plotly and Dash
- Jupyter Notebook
- Git and GitHub

## Project Methodology

### 1. Data Collection and Preparation

- Extracted cement demand data from an SQLite database.
- Performed data cleaning and quality validation.
- Examined missing values, duplicates and data consistency.
- Prepared historical consumption and inventory data for modelling.

### 2. Exploratory Data Analysis (EDA)

- Analysed cement consumption patterns across construction sites.
- Examined demand trends and seasonality.
- Investigated stock shortages and delayed scheduled pours.
- Evaluated inventory levels and operational performance.

### 3. Feature Engineering

Created relevant features to improve forecasting performance, including:

- Historical consumption lag features.
- Rolling averages and standard deviations.
- Calendar and seasonal features.
- Planned cement pours.
- Rainfall and temperature variables.

### 4. Machine Learning

LightGBM Regressor was used to forecast cement consumption at site level.

The model evaluation considered:

- Mean Absolute Error (MAE)
- Root Mean Squared Error (RMSE)
- Mean Absolute Percentage Error (MAPE)

### 5. Inventory Optimisation

Developed a forecast-driven inventory simulation to support:

- Stock shortage identification.
- Inventory projections.
- Reorder alerts.
- Recommended delivery quantities and dates.
- Unmet demand monitoring.
- Silo capacity utilisation.

### 6. Interactive Dashboard

Developed an interactive Plotly Dash dashboard to help site managers and procurement teams monitor:

- Cement demand forecasts.
- Inventory projections.
- Reorder recommendations.
- Stockout risks.
- Key performance indicators.

## Project Structure

- notebooks/ — Data exploration, validation, modelling and feature engineering.
- src/ — Python scripts for data loading, forecasting, evaluation and dashboard development.
- .gitignore — Excludes datasets and unnecessary generated files.

## Business Value

The project demonstrates how machine learning and predictive analytics can support proactive procurement, improve inventory planning, reduce operational disruptions and enable informed business decisions.

## Limitations and Future Improvements

- Validate forecasting performance using additional historical data.
- Monitor model performance over time.
- Incorporate real-time inventory and supplier delivery information.
- Automate model retraining and procurement alerts.

## Data Availability

Raw datasets, processed data and generated model artifacts are excluded from this repository. These may be required to reproduce the analysis and run the dashboard.

## Author

Mercy Berezi

Data Science | Machine Learning | Predictive Analytics | Business Intelligence
