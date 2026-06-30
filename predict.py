"""Prediction helpers for loading the trained model and scoring user-provided input."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List

import joblib
import pandas as pd

from utils import BEST_MODEL_PATH, LOGGER, load_training_metadata, save_predictions


def load_model(model_path: str | None = None):
    """Load the best trained pipeline from disk."""
    path = Path(model_path) if model_path else BEST_MODEL_PATH
    if not path.is_absolute():
        path = Path(__file__).resolve().parent / path
    if not path.exists():
        raise FileNotFoundError("No trained model has been saved yet. Please train the model first.")
    return joblib.load(path)


def predict_from_row(model, input_row: Dict[str, Any], metadata: Dict[str, Any]) -> Dict[str, Any]:
    """Predict a single row using the trained model."""
    feature_columns = metadata.get("feature_columns", [])
    input_frame = pd.DataFrame([input_row])
    missing_columns = [column for column in feature_columns if column not in input_frame.columns]
    if missing_columns:
        for column in missing_columns:
            input_frame[column] = None
    input_frame = input_frame[feature_columns]
    prediction = model.predict(input_frame)[0]
    probability = None
    if hasattr(model, "predict_proba"):
        try:
            probability = float(model.predict_proba(input_frame)[0, 1])
        except Exception as exc:  # pragma: no cover - defensive logic
            LOGGER.warning("Probability estimation failed: %s", exc)

    target_mapping = metadata.get("target_mapping", {})
    if target_mapping:
        reverse_mapping = {value: key for key, value in target_mapping.items()}
        predicted_label = reverse_mapping.get(int(prediction), int(prediction))
    else:
        predicted_label = int(prediction)

    return {
        "prediction": predicted_label,
        "probability": probability,
    }


def predict_from_form(form_data: Dict[str, str]) -> Dict[str, Any]:
    """Convert form input into a prediction result."""
    metadata = load_training_metadata()
    if not metadata:
        raise FileNotFoundError("Training metadata is missing. Please train a model first.")

    model = load_model(metadata.get("best_model_path"))
    normalized_row: Dict[str, Any] = {}
    for key, value in form_data.items():
        field_value = value.strip()
        if not field_value:
            continue
        normalized_row[key] = field_value

    result = predict_from_row(model, normalized_row, metadata)
    save_predictions([result["prediction"]])
    return result
