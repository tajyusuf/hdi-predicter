from __future__ import annotations

import pickle
import os
from pathlib import Path

import matplotlib

BASE_DIR = Path(__file__).resolve().parent
os.environ.setdefault("MPLCONFIGDIR", str(BASE_DIR / ".matplotlib"))
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline


DATASET_PATH = BASE_DIR / "Human Development Index - Full.csv"
MODEL_PATH = BASE_DIR / "models" / "hdi_model.pkl"
IMAGE_DIR = BASE_DIR / "static" / "images"
REPORT_DIR = BASE_DIR / "reports"

FEATURE_COLUMNS = {
    "life_expectancy": "Life Expectancy at Birth (2021)",
    "expected_schooling": "Expected Years of Schooling (2021)",
    "mean_schooling": "Mean Years of Schooling (2021)",
    "gni_per_capita": "Gross National Income Per Capita (2021)",
}
TARGET_COLUMN = "Human Development Index (2021)"


def classify_hdi(score: float) -> str:
    if score >= 0.800:
        return "Very High"
    if score >= 0.700:
        return "High"
    if score >= 0.550:
        return "Medium"
    return "Low"


def load_clean_data() -> pd.DataFrame:
    df = pd.read_csv(DATASET_PATH)
    selected_columns = [
        "Country",
        "Human Development Groups",
        "UNDP Developing Regions",
        "HDI Rank (2021)",
        TARGET_COLUMN,
        *FEATURE_COLUMNS.values(),
    ]
    data = df[selected_columns].copy()
    for column in [TARGET_COLUMN, *FEATURE_COLUMNS.values()]:
        data[column] = pd.to_numeric(data[column], errors="coerce")

    data = data.dropna(subset=[TARGET_COLUMN])
    data["Human Development Groups"] = data["Human Development Groups"].fillna(
        data[TARGET_COLUMN].apply(classify_hdi)
    )
    data["UNDP Developing Regions"] = data["UNDP Developing Regions"].fillna("Other")
    return data


def build_visualizations(data: pd.DataFrame) -> None:
    IMAGE_DIR.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid", palette="viridis")

    renamed = data.rename(
        columns={
            TARGET_COLUMN: "HDI Score",
            FEATURE_COLUMNS["life_expectancy"]: "Life Expectancy",
            FEATURE_COLUMNS["expected_schooling"]: "Expected Schooling",
            FEATURE_COLUMNS["mean_schooling"]: "Mean Schooling",
            FEATURE_COLUMNS["gni_per_capita"]: "GNI Per Capita",
            "Human Development Groups": "HDI Group",
        }
    )
    feature_names = ["Life Expectancy", "Expected Schooling", "Mean Schooling", "GNI Per Capita"]

    plt.figure(figsize=(9, 6))
    corr = renamed[[*feature_names, "HDI Score"]].corr()
    sns.heatmap(corr, annot=True, cmap="YlGnBu", fmt=".2f", linewidths=0.5)
    plt.title("Correlation Matrix for HDI Indicators")
    plt.tight_layout()
    plt.savefig(IMAGE_DIR / "correlation_heatmap.png", dpi=160)
    plt.close()

    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    for axis, column in zip(axes.flat, [*feature_names[:3], "HDI Score"]):
        sns.histplot(renamed[column], kde=True, ax=axis, color="#0f766e")
        axis.set_title(f"Distribution of {column}")
    plt.tight_layout()
    plt.savefig(IMAGE_DIR / "distribution_plots.png", dpi=160)
    plt.close()

    plt.figure(figsize=(10, 6))
    sns.scatterplot(
        data=renamed,
        x="GNI Per Capita",
        y="HDI Score",
        hue="HDI Group",
        size="Life Expectancy",
        sizes=(30, 220),
        alpha=0.75,
    )
    plt.title("GNI Per Capita vs HDI Score")
    plt.tight_layout()
    plt.savefig(IMAGE_DIR / "scatter_plot.png", dpi=160)
    plt.close()

    plt.figure(figsize=(12, 6))
    sns.stripplot(
        data=renamed,
        x="HDI Group",
        y="Life Expectancy",
        order=["Low", "Medium", "High", "Very High"],
        jitter=0.25,
        alpha=0.8,
    )
    plt.title("Life Expectancy Across HDI Groups")
    plt.tight_layout()
    plt.savefig(IMAGE_DIR / "strip_plot.png", dpi=160)
    plt.close()

    plt.figure(figsize=(10, 6))
    sns.boxplot(
        data=renamed,
        x="HDI Group",
        y="Mean Schooling",
        order=["Low", "Medium", "High", "Very High"],
        color="#5eead4",
    )
    plt.title("Mean Years of Schooling by HDI Group")
    plt.tight_layout()
    plt.savefig(IMAGE_DIR / "schooling_boxplot.png", dpi=160)
    plt.close()


def train_model() -> dict:
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    data = load_clean_data()
    X = data[list(FEATURE_COLUMNS.values())]
    y = data[TARGET_COLUMN]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="mean")),
            ("model", LinearRegression()),
        ]
    )
    pipeline.fit(X_train, y_train)
    predictions = pipeline.predict(X_test)

    metrics = {
        "r2_score": round(float(r2_score(y_test, predictions)), 4),
        "mae": round(float(mean_absolute_error(y_test, predictions)), 4),
        "mse": round(float(mean_squared_error(y_test, predictions)), 4),
        "training_rows": int(len(X_train)),
        "testing_rows": int(len(X_test)),
        "total_rows": int(len(data)),
    }

    model_bundle = {
        "pipeline": pipeline,
        "feature_columns": FEATURE_COLUMNS,
        "target_column": TARGET_COLUMN,
        "metrics": metrics,
        "feature_means": X.mean(numeric_only=True).to_dict(),
        "countries": data[
            [
                "Country",
                "Human Development Groups",
                TARGET_COLUMN,
                *FEATURE_COLUMNS.values(),
            ]
        ].sort_values("Country").to_dict(orient="records"),
    }

    with MODEL_PATH.open("wb") as file:
        pickle.dump(model_bundle, file)

    build_visualizations(data)
    pd.DataFrame([metrics]).to_csv(REPORT_DIR / "model_metrics.csv", index=False)
    data.to_csv(REPORT_DIR / "cleaned_hdi_2021.csv", index=False)
    return metrics


if __name__ == "__main__":
    result = train_model()
    print("Model trained and saved to", MODEL_PATH)
    print(result)
