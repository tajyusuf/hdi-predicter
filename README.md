# Human Development Index Predictor

A Flask-based machine learning project that predicts a country's Human Development Index score using life expectancy, expected years of schooling, mean years of schooling, and GNI per capita.

## Project Features

- Local HDI dataset loading and cleaning
- Missing value handling with mean imputation
- Linear Regression model training
- R-squared, MAE, and MSE evaluation
- Pickle model serialization
- Flask home, prediction, and visualization pages
- Matplotlib and Seaborn charts: heatmap, distributions, scatter plot, strip plot, and box plot

## Setup

```powershell
python -m venv .venv
.\.venv\Scripts\activate
pip install -r requirements.txt
```

## Train the Model

```powershell
python train_model.py
```

This creates:

- `models/hdi_model.pkl`
- `reports/cleaned_hdi_2021.csv`
- `reports/model_metrics.csv`
- chart images in `static/images/`

## Run the Flask App

```powershell
python app.py
```

Open `http://127.0.0.1:5000` in a browser.

## Dataset Columns Used

- `Life Expectancy at Birth (2021)`
- `Expected Years of Schooling (2021)`
- `Mean Years of Schooling (2021)`
- `Gross National Income Per Capita (2021)`
- Target: `Human Development Index (2021)`

## HDI Categories

- Very High: HDI >= 0.800
- High: HDI >= 0.700 and < 0.800
- Medium: HDI >= 0.550 and < 0.700
- Low: HDI < 0.550

## Conceptual Database Design

The application design follows the entities in the provided ERD:

- User and session records for application access
- Country metadata
- Dataset upload metadata
- HDI input data
- ML model training details
- HDI predictions
- Visualization reports

The current implementation focuses on the required Flask and machine learning workflow. The same entities can be added later with SQLite or MySQL if persistent user/session storage is required.
