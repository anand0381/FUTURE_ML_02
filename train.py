"""Train the machine learning models and save the best model and evaluation outputs."""

from __future__ import annotations

import sys
from pathlib import Path

from utils import LOGGER, train_models


def main() -> None:
    """Run the training pipeline and print the selected model summary."""
    try:
        summary = train_models()
        print("Training completed successfully.")
        print(f"Best model: {summary['best_model_name']}")
        print(f"Saved model: {summary['best_model_path']}")
    except Exception as exc:  # pragma: no cover - defensive logging
        LOGGER.exception("Training failed: %s", exc)
        print(f"Training failed: {exc}")
        sys.exit(1)


if __name__ == "__main__":
    main()
