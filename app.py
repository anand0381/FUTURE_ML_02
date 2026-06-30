"""Flask web application for training, visualizing, and predicting with the ML model."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Dict, List

from flask import Flask, flash, redirect, render_template, request, send_from_directory, url_for
from werkzeug.utils import secure_filename

from predict import predict_from_form
from train import main as train_main
from utils import (
    BASE_DIR,
    OUTPUTS_DIR,
    UPLOADS_DIR,
    get_feature_types,
    load_training_metadata,
    train_models,
)

app = Flask(__name__)
app.secret_key = "future-interns-machine-learning-task-2"
app.config["UPLOAD_FOLDER"] = str(UPLOADS_DIR)
app.config["MAX_CONTENT_LENGTH"] = 16 * 1024 * 1024


@app.errorhandler(404)
def page_not_found(_error: Exception):
    """Render a friendly error page for missing routes."""
    return render_template("error.html", message="The requested page was not found."), 404


@app.errorhandler(500)
def internal_server_error(_error: Exception):
    """Render a friendly error page when an unexpected error occurs."""
    return render_template("error.html", message="A server error occurred. Please try again."), 500


@app.route("/")
def home() -> str:
    """Render the home page with a professional landing section and upload form."""
    metadata = load_training_metadata()
    return render_template("index.html", metadata=metadata)


@app.route("/train", methods=["GET", "POST"])
def train_route():
    """Train a new model from an uploaded dataset or the default dataset file."""
    if request.method == "POST":
        uploaded_file = request.files.get("dataset")
        dataset_path = None
        if uploaded_file and uploaded_file.filename:
            filename = secure_filename(uploaded_file.filename)
            upload_path = UPLOADS_DIR / filename
            uploaded_file.save(upload_path)
            dataset_path = str(upload_path)
        try:
            train_models(dataset_path=dataset_path)
            flash("Training completed successfully. The model and charts are ready.", "success")
        except Exception as exc:  # pragma: no cover - defensive rendering
            flash(f"Training failed: {exc}", "danger")
        return redirect(url_for("results"))

    return redirect(url_for("home"))


@app.route("/predict", methods=["GET", "POST"])
def predict_route():
    """Allow users to submit a new sample and receive a prediction."""
    metadata = load_training_metadata()
    feature_types = get_feature_types(metadata)

    if request.method == "POST":
        try:
            result = predict_from_form(dict(request.form))
            flash("Prediction completed successfully.", "success")
            return render_template(
                "predict.html",
                metadata=metadata,
                feature_types=feature_types,
                result=result,
            )
        except Exception as exc:  # pragma: no cover - defensive rendering
            flash(f"Prediction failed: {exc}", "danger")

    return render_template("predict.html", metadata=metadata, feature_types=feature_types, result=None)


@app.route("/results")
def results() -> str:
    """Display the training summary and comparison metrics."""
    metadata = load_training_metadata()
    comparison = []
    summary_path = OUTPUTS_DIR / "training_summary.json"
    if summary_path.exists():
        import json
        with summary_path.open("r", encoding="utf-8") as handle:
            comparison = json.load(handle).get("comparison", [])

    return render_template("results.html", metadata=metadata, comparison=comparison)


@app.route("/comparison")
def comparison() -> str:
    """Display a table comparing all trained models."""
    comparison = []
    comparison_path = OUTPUTS_DIR / "model_comparison.csv"
    import pandas as pd
    if comparison_path.exists():
        comparison = pd.read_csv(comparison_path).to_dict(orient="records")
    return render_template("comparison.html", comparison=comparison)


@app.route("/charts")
def charts() -> str:
    """Display the generated EDA and model performance charts."""
    metadata = load_training_metadata()
    chart_files = metadata.get("chart_paths", [])
    return render_template("charts.html", chart_files=chart_files)


@app.route("/outputs/<path:filename>")
def serve_output(filename: str):
    """Serve chart images from the outputs directory."""
    return send_from_directory(OUTPUTS_DIR, filename)


@app.route("/download-results")
def download_results():
    """Download the most recent prediction results as a CSV file."""
    prediction_file = OUTPUTS_DIR / "last_predictions.csv"
    if not prediction_file.exists():
        flash("No prediction data has been generated yet.", "warning")
        return redirect(url_for("predict"))
    return send_from_directory(OUTPUTS_DIR, prediction_file.name, as_attachment=True)


if __name__ == "__main__":
    app.run(debug=True, host="0.0.0.0", port=5000)
