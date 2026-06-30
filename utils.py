"""Utility functions for dataset loading, preprocessing, model training, and reporting."""

from __future__ import annotations

import json
import logging
import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder, OneHotEncoder, StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

BASE_DIR = Path(__file__).resolve().parent
DATASET_DIR = BASE_DIR / "dataset"
MODELS_DIR = BASE_DIR / "models"
OUTPUTS_DIR = BASE_DIR / "outputs"
UPLOADS_DIR = BASE_DIR / "uploads"
LOG_FILE = OUTPUTS_DIR / "app.log"
METADATA_PATH = MODELS_DIR / "training_metadata.json"
BEST_MODEL_PATH = MODELS_DIR / "best_model.joblib"
TRAINING_SUMMARY_PATH = OUTPUTS_DIR / "training_summary.json"
MODEL_COMPARISON_PATH = OUTPUTS_DIR / "model_comparison.csv"

TARGET_CANDIDATES = ["target", "label", "class", "y", "default", "outcome"]


def configure_logging() -> None:
    """Configure project-wide logging for the training and Flask app."""
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(levelname)s - %(message)s",
        handlers=[
            logging.FileHandler(LOG_FILE, encoding="utf-8"),
            logging.StreamHandler(),
        ],
    )


configure_logging()
LOGGER = logging.getLogger("ml_task_2")


def get_dataset_path(dataset_path: Optional[str] = None) -> Path:
    """Return the dataset path from an explicit file or the dataset folder."""
    if dataset_path:
        path = Path(dataset_path)
        if path.exists():
            return path
        raise FileNotFoundError(f"Dataset path '{dataset_path}' was not found.")

    candidates = [
        DATASET_DIR / "dataset.csv",
        DATASET_DIR / "train.csv",
        DATASET_DIR / "credit_risk.csv",
        DATASET_DIR / "data.csv",
    ]
    for candidate in candidates:
        if candidate.exists():
            return candidate

    csv_files = sorted(DATASET_DIR.glob("*.csv"))
    if csv_files:
        return csv_files[0]

    raise FileNotFoundError("No dataset was found. Please place a CSV file in the dataset folder.")


def load_dataset(dataset_path: Optional[str] = None) -> pd.DataFrame:
    """Load a CSV or Excel dataset from disk."""
    path = get_dataset_path(dataset_path)
    LOGGER.info("Loading dataset from %s", path)
    if path.suffix.lower() == ".csv":
        return pd.read_csv(path)
    if path.suffix.lower() in {".xlsx", ".xls"}:
        return pd.read_excel(path)
    raise ValueError("Only CSV and Excel files are supported.")


def infer_target_column(df: pd.DataFrame, target_column: Optional[str] = None) -> str:
    """Infer the target column from a list of common names."""
    if target_column and target_column in df.columns:
        return target_column

    lowered = {col.lower(): col for col in df.columns}
    for candidate in TARGET_CANDIDATES:
        if candidate in lowered:
            return lowered[candidate]

    if "target" not in lowered and len(df.columns) > 1:
        return df.columns[-1]

    raise ValueError("Could not infer the target column. Please specify it manually.")


def clean_and_prepare_data(
    df: pd.DataFrame,
    target_column: Optional[str] = None,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, Dict[str, Any], List[str], str]:
    """Clean the dataset, handle missing values, encode labels, and split into train/test sets."""
    clean_df = df.copy()
    target_name = infer_target_column(clean_df, target_column)
    clean_df = clean_df.dropna(subset=[target_name])
    clean_df = clean_df.drop_duplicates()

    feature_columns = [col for col in clean_df.columns if col != target_name]
    numeric_columns = clean_df[feature_columns].select_dtypes(include=[np.number]).columns.tolist()
    categorical_columns = [col for col in feature_columns if col not in numeric_columns]

    for column in numeric_columns:
        clean_df[column] = clean_df[column].fillna(clean_df[column].median())
    for column in categorical_columns:
        mode_value = clean_df[column].mode(dropna=True)
        if not mode_value.empty:
            clean_df[column] = clean_df[column].fillna(mode_value.iloc[0])
        else:
            clean_df[column] = clean_df[column].fillna("unknown")

    for column in numeric_columns:
        q1 = clean_df[column].quantile(0.25)
        q3 = clean_df[column].quantile(0.75)
        iqr = q3 - q1
        lower_bound = q1 - 1.5 * iqr
        upper_bound = q3 + 1.5 * iqr
        clean_df[column] = np.clip(clean_df[column], lower_bound, upper_bound)

    target_encoder = LabelEncoder()
    clean_df[target_name] = target_encoder.fit_transform(clean_df[target_name].astype(str))
    target_mapping = {label: int(index) for index, label in enumerate(target_encoder.classes_)}

    X = clean_df[feature_columns]
    y = clean_df[target_name]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.25,
        random_state=42,
        stratify=y,
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", Pipeline([("imputer", None), ("scaler", StandardScaler())]), numeric_columns),
            ("cat", Pipeline([("imputer", None), ("onehot", OneHotEncoder(handle_unknown="ignore"))]), categorical_columns),
        ],
        remainder="drop",
    )

    return X_train, X_test, y_train, y_test, {
        "target_name": target_name,
        "feature_columns": feature_columns,
        "numeric_columns": numeric_columns,
        "categorical_columns": categorical_columns,
        "preprocessor": preprocessor,
        "target_mapping": target_mapping,
        "target_encoder": target_encoder,
    }, feature_columns, target_name


def create_eda_plots(df: pd.DataFrame, target_column: str, output_dir: Path) -> List[str]:
    """Generate exploratory data analysis charts and save them to the outputs folder."""
    output_dir.mkdir(parents=True, exist_ok=True)
    chart_paths: List[str] = []

    sns.set_theme(style="whitegrid")

    numeric_columns = df.select_dtypes(include=[np.number]).columns.tolist()
    if len(numeric_columns) > 1:
        fig, ax = plt.subplots(figsize=(10, 6))
        corr = df[numeric_columns].corr()
        sns.heatmap(corr, annot=False, cmap="coolwarm", ax=ax)
        ax.set_title("Correlation Matrix")
        fig.tight_layout()
        path = output_dir / "correlation_matrix.png"
        fig.savefig(path, dpi=300)
        plt.close(fig)
        chart_paths.append(str(path.name))

    fig, axes = plt.subplots(nrows=2, ncols=2, figsize=(14, 10))
    axes = axes.flatten()
    plots = [col for col in numeric_columns if col != target_column][:4]
    for ax, column in zip(axes, plots):
        sns.histplot(df[column], kde=True, ax=ax)
        ax.set_title(f"Distribution of {column}")
    for ax in axes[len(plots):]:
        ax.axis("off")
    fig.tight_layout()
    path = output_dir / "feature_distributions.png"
    fig.savefig(path, dpi=300)
    plt.close(fig)
    chart_paths.append(str(path.name))

    fig, ax = plt.subplots(figsize=(8, 5))
    sns.countplot(data=df, x=target_column, ax=ax)
    ax.set_title("Target Distribution")
    fig.tight_layout()
    path = output_dir / "target_distribution.png"
    fig.savefig(path, dpi=300)
    plt.close(fig)
    chart_paths.append(str(path.name))

    missing_df = df.isnull().sum().reset_index()
    missing_df.columns = ["column", "missing_count"]
    fig, ax = plt.subplots(figsize=(10, 5))
    sns.barplot(data=missing_df, x="column", y="missing_count", ax=ax)
    ax.set_title("Missing Values")
    ax.set_xticklabels(ax.get_xticklabels(), rotation=45, ha="right")
    fig.tight_layout()
    path = output_dir / "missing_values.png"
    fig.savefig(path, dpi=300)
    plt.close(fig)
    chart_paths.append(str(path.name))

    return chart_paths


def evaluate_model(model: Pipeline, X_test: pd.DataFrame, y_test: pd.Series) -> Dict[str, Any]:
    """Calculate the main classification metrics for a trained model."""
    predictions = model.predict(X_test)
    accuracy = accuracy_score(y_test, predictions)
    precision = precision_score(y_test, predictions, average="binary", zero_division=0)
    recall = recall_score(y_test, predictions, average="binary", zero_division=0)
    f1 = f1_score(y_test, predictions, average="binary", zero_division=0)
    cm = confusion_matrix(y_test, predictions).tolist()

    roc_auc = None
    roc_data = None
    try:
        if len(np.unique(y_test)) == 2:
            probabilities = model.predict_proba(X_test)[:, 1]
            roc_auc = roc_auc_score(y_test, probabilities)
            fpr, tpr, _ = roc_curve(y_test, probabilities)
            roc_data = {"fpr": fpr.tolist(), "tpr": tpr.tolist()}
    except Exception as exc:
        LOGGER.warning("ROC computation skipped: %s", exc)

    return {
        "accuracy": round(float(accuracy), 4),
        "precision": round(float(precision), 4),
        "recall": round(float(recall), 4),
        "f1_score": round(float(f1), 4),
        "confusion_matrix": cm,
        "roc_auc": round(float(roc_auc), 4) if roc_auc is not None else None,
        "roc_data": roc_data,
    }


def train_models(dataset_path: Optional[str] = None) -> Dict[str, Any]:
    """Train multiple classifiers and select the best model automatically."""
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)

    source_df = load_dataset(dataset_path)
    X_train, X_test, y_train, y_test, metadata, feature_columns, target_name = clean_and_prepare_data(source_df)

    chart_paths = create_eda_plots(source_df, target_name, OUTPUTS_DIR)

    model_definitions = {
        "logistic_regression": LogisticRegression(max_iter=2000, random_state=42),
        "decision_tree": DecisionTreeClassifier(random_state=42),
        "random_forest": RandomForestClassifier(n_estimators=200, random_state=42),
        "support_vector_machine": SVC(probability=True, random_state=42),
        "knn": KNeighborsClassifier(n_neighbors=5),
        "xgboost": XGBClassifier(n_estimators=150, learning_rate=0.1, max_depth=4, random_state=42, eval_metric="logloss"),
    }

    results: List[Dict[str, Any]] = []
    for model_name, estimator in model_definitions.items():
        pipeline = Pipeline([
            ("preprocessor", metadata["preprocessor"]),
            ("model", estimator),
        ])
        pipeline.fit(X_train, y_train)
        metrics = evaluate_model(pipeline, X_test, y_test)

        model_file = MODELS_DIR / f"{model_name}.joblib"
        joblib.dump(pipeline, model_file)
        results.append(
            {
                "model_name": model_name,
                "model_file": str(model_file.name),
                "accuracy": metrics["accuracy"],
                "precision": metrics["precision"],
                "recall": metrics["recall"],
                "f1_score": metrics["f1_score"],
                "roc_auc": metrics["roc_auc"],
            }
        )
        LOGGER.info("Completed training for %s", model_name)

    comparison_df = pd.DataFrame(results)
    comparison_df = comparison_df.sort_values(by="f1_score", ascending=False)
    comparison_df.to_csv(MODEL_COMPARISON_PATH, index=False)

    best_result = comparison_df.iloc[0].to_dict()
    best_model_path = MODELS_DIR / "best_model.joblib"
    best_model = joblib.load(MODELS_DIR / f"{best_result['model_name']}.joblib")
    joblib.dump(best_model, best_model_path)

    serializable_metadata = {
        key: value
        for key, value in metadata.items()
        if key not in {"preprocessor", "target_encoder"}
    }
    serializable_metadata.update(
        {
            "feature_columns": feature_columns,
            "chart_paths": chart_paths,
            "model_comparison_path": str(MODEL_COMPARISON_PATH.name),
            "best_model_name": best_result["model_name"],
            "best_model_path": str(best_model_path.name),
            "dataset_name": Path(dataset_path).name if dataset_path else get_dataset_path().name,
        }
    )
    with METADATA_PATH.open("w", encoding="utf-8") as handle:
        json.dump(serializable_metadata, handle, indent=2)

    summary = {
        "dataset_name": serializable_metadata["dataset_name"],
        "target_name": serializable_metadata["target_name"],
        "best_model_name": best_result["model_name"],
        "best_model_path": str(best_model_path.name),
        "model_comparison_path": str(MODEL_COMPARISON_PATH.name),
        "chart_paths": chart_paths,
        "comparison": comparison_df.to_dict(orient="records"),
    }
    with TRAINING_SUMMARY_PATH.open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2)

    return summary


def load_training_metadata() -> Dict[str, Any]:
    """Load metadata produced during the training run."""
    if not METADATA_PATH.exists():
        return {}
    with METADATA_PATH.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def save_predictions(predictions: List[Any], output_file: str = "last_predictions.csv") -> Path:
    """Save predictions to the outputs folder."""
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    output_path = OUTPUTS_DIR / output_file
    pd.DataFrame({"prediction": predictions}).to_csv(output_path, index=False)
    return output_path


def get_feature_types(metadata: Dict[str, Any]) -> Dict[str, str]:
    """Return a simple mapping of feature type for the UI."""
    feature_types: Dict[str, str] = {}
    for column in metadata.get("feature_columns", []):
        if column in metadata.get("numeric_columns", []):
            feature_types[column] = "numeric"
        else:
            feature_types[column] = "categorical"
    return feature_types
