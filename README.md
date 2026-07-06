<div align="center">

# 🌍 Human Development Index Predictor

**Predict a country's HDI using life expectancy, education, and income indicators — powered by Flask & Machine Learning.**

[![Python](https://img.shields.io/badge/Python-3.9%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![Flask](https://img.shields.io/badge/Flask-Web%20App-000000?logo=flask&logoColor=white)](https://flask.palletsprojects.com/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-Linear%20Regression-F7931E?logo=scikitlearn&logoColor=white)](https://scikit-learn.org/)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](#license)
[![Status](https://img.shields.io/badge/Status-Active-brightgreen.svg)]()

</div>

---

## 📖 Overview

The **Human Development Index Predictor** is a Flask-based machine learning web application that estimates a country's **HDI (Human Development Index)** score from four key socioeconomic indicators:

- 🧬 Life Expectancy at Birth
- 🎓 Expected Years of Schooling
- 📚 Mean Years of Schooling
- 💰 Gross National Income (GNI) per Capita

It combines data cleaning, model training, evaluation, and interactive visualizations into a single lightweight app.

---

## ✨ Features

| Category | Details |
|---|---|
| 🧹 **Data Processing** | Local HDI dataset loading, cleaning, and missing-value handling via mean imputation |
| 🤖 **Modeling** | Linear Regression trained on real HDI indicators |
| 📊 **Evaluation** | R², MAE, and MSE metrics computed and saved |
| 💾 **Serialization** | Trained model saved as a `.pkl` file for fast reuse |
| 🌐 **Web App** | Flask routes for home, prediction, and visualization pages |
| 📈 **Visual Analytics** | Heatmaps, distributions, scatter plots, strip plots, and box plots via Matplotlib & Seaborn |

---

## 🗂️ Table of Contents

- [Overview](#-overview)
- [Features](#-features)
- [Project Structure](#-project-structure)
- [Getting Started](#-getting-started)
- [Training the Model](#-training-the-model)
- [Running the App](#-running-the-app)
- [Dataset Columns](#-dataset-columns-used)
- [HDI Categories](#-hdi-categories)
- [Database Design](#-conceptual-database-design)
- [License](#-license)

---

## 🚀 Getting Started

### Prerequisites
- Python 3.9+
- pip

### Installation

```bash
python -m venv .venv
.\.venv\Scripts\activate      # On Windows
source .venv/bin/activate     # On macOS/Linux

pip install -r requirements.txt
```

---

## 🧠 Training the Model

Run the training script to preprocess data, fit the model, and generate reports:

```bash
python train_model.py
```

This creates:

```
models/hdi_model.pkl              # Serialized trained model
reports/cleaned_hdi_2021.csv      # Cleaned dataset
reports/model_metrics.csv         # Evaluation metrics
static/images/                    # Generated chart images
```

---

## 🌐 Running the App

```bash
python app.py
```

Then open your browser at:

```
http://127.0.0.1:5000
```

---

## 📊 Dataset Columns Used

| Column | Description |
|---|---|
| `Life Expectancy at Birth (2021)` | Average life expectancy at birth |
| `Expected Years of Schooling (2021)` | Expected years of schooling |
| `Mean Years of Schooling (2021)` | Mean years of schooling completed |
| `Gross National Income Per Capita (2021)` | GNI per capita |
| **Target →** `Human Development Index (2021)` | The value being predicted |

---

## 🏷️ HDI Categories

| Category | Range |
|---|---|
| 🟢 **Very High** | HDI ≥ 0.800 |
| 🔵 **High** | 0.700 ≤ HDI < 0.800 |
| 🟡 **Medium** | 0.550 ≤ HDI < 0.700 |
| 🔴 **Low** | HDI < 0.550 |

---

## 🗃️ Conceptual Database Design

The application design follows the entities defined in the project ERD:

- 👤 User and session records for application access
- 🌍 Country metadata
- 📤 Dataset upload metadata
- 📥 HDI input data
- 🧪 ML model training details
- 🔮 HDI predictions
- 📈 Visualization reports

> **Note:** The current implementation focuses on the core Flask + ML workflow. These entities can later be persisted using **SQLite** or **MySQL** if user/session storage is required.

---

## 📄 License

This project is open source. Add your preferred license (e.g., MIT) here.

---

<div align="center">

Made with 🧠 + 🐍 by **[tajyusuf](https://github.com/tajyusuf)**

</div>
