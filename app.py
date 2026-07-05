from __future__ import annotations

import pickle
from pathlib import Path

import pandas as pd
from flask import Flask, render_template, request

from train_model import MODEL_PATH, classify_hdi, train_model


BASE_DIR = Path(__file__).resolve().parent
app = Flask(__name__)


def load_model_bundle() -> dict:
    if not MODEL_PATH.exists():
        train_model()
    with MODEL_PATH.open("rb") as file:
        return pickle.load(file)


MODEL_BUNDLE = load_model_bundle()


def clamp_hdi(score: float) -> float:
    return max(0.0, min(1.0, score))


@app.route("/")
def home():
    return render_template("index.html", metrics=MODEL_BUNDLE["metrics"])


@app.route("/predict", methods=["GET", "POST"])
def predict():
    prediction = None
    form_values = {}

    if request.method == "POST":
        form_values = {
            "life_expectancy": float(request.form["life_expectancy"]),
            "expected_schooling": float(request.form["expected_schooling"]),
            "mean_schooling": float(request.form["mean_schooling"]),
            "gni_per_capita": float(request.form["gni_per_capita"]),
        }
        input_frame = pd.DataFrame(
            [
                {
                    MODEL_BUNDLE["feature_columns"]["life_expectancy"]: form_values[
                        "life_expectancy"
                    ],
                    MODEL_BUNDLE["feature_columns"]["expected_schooling"]: form_values[
                        "expected_schooling"
                    ],
                    MODEL_BUNDLE["feature_columns"]["mean_schooling"]: form_values[
                        "mean_schooling"
                    ],
                    MODEL_BUNDLE["feature_columns"]["gni_per_capita"]: form_values[
                        "gni_per_capita"
                    ],
                }
            ]
        )
        score = clamp_hdi(float(MODEL_BUNDLE["pipeline"].predict(input_frame)[0]))
        prediction = {
            "score": round(score, 3),
            "category": classify_hdi(score),
        }

    countries = MODEL_BUNDLE["countries"][:]
    return render_template(
        "predict.html",
        prediction=prediction,
        form_values=form_values,
        countries=countries,
        metrics=MODEL_BUNDLE["metrics"],
    )


@app.route("/visualizations")
def visualizations():
    charts = [
        {
            "title": "Correlation Matrix",
            "file": "correlation_heatmap.png",
            "description": "Shows how strongly each input indicator relates to the HDI score.",
        },
        {
            "title": "Distribution Plots",
            "file": "distribution_plots.png",
            "description": "Displays the spread of life expectancy, schooling, and HDI values.",
        },
        {
            "title": "Scatter Plot",
            "file": "scatter_plot.png",
            "description": "Compares GNI per capita against HDI score with group-level color coding.",
        },
        {
            "title": "Strip Plot",
            "file": "strip_plot.png",
            "description": "Compares life expectancy values across HDI categories.",
        },
        {
            "title": "Schooling Box Plot",
            "file": "schooling_boxplot.png",
            "description": "Summarizes mean years of schooling for Low, Medium, High, and Very High groups.",
        },
    ]
    return render_template("visualizations.html", charts=charts)


if __name__ == "__main__":
    app.run(debug=True, use_reloader=False)
