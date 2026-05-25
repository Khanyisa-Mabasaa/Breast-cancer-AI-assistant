from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn import datasets


BASE_DIR = Path(__file__).resolve().parent
MODEL_DIR = BASE_DIR / "models"
MODEL_PATH = MODEL_DIR / "breast_cancer_cnn.keras"
SKLEARN_MODEL_PATH = MODEL_DIR / "breast_cancer_mlp.joblib"
SCALER_PATH = MODEL_DIR / "scaler.joblib"
METADATA_PATH = MODEL_DIR / "metadata.json"

TARGET_LABELS = {0: "malignant", 1: "benign"}
DISCLAIMER = (
    "This tool is for educational purposes only and does not replace "
    "professional medical advice."
)


def get_feature_names() -> list[str]:
    return list(datasets.load_breast_cancer().feature_names)


def get_feature_defaults() -> dict[str, float]:
    cancer = datasets.load_breast_cancer()
    means = np.mean(cancer.data, axis=0)
    return {name: round(float(value), 4) for name, value in zip(cancer.feature_names, means)}


def load_metadata() -> dict[str, Any]:
    if not METADATA_PATH.exists():
        return {
            "accuracy": None,
            "confusion_matrix": None,
            "history": None,
            "feature_names": get_feature_names(),
            "feature_defaults": get_feature_defaults(),
            "target_labels": TARGET_LABELS,
            "disclaimer": DISCLAIMER,
            "charts": {
                "confusion_matrix": "/static/confusion_matrix.png",
                "learning_curve_accuracy": "/static/learning_curve_accuracy.png",
                "learning_curve_loss": "/static/learning_curve_loss.png",
            },
        }
    return json.loads(METADATA_PATH.read_text(encoding="utf-8"))


def artifacts_exist() -> bool:
    return (
        (MODEL_PATH.exists() or SKLEARN_MODEL_PATH.exists())
        and SCALER_PATH.exists()
        and METADATA_PATH.exists()
    )


def load_artifacts() -> tuple[Any, Any, dict[str, Any]]:
    if not artifacts_exist():
        raise FileNotFoundError(
            "Model artifacts are missing. Run `python train_model.py` first."
        )

    metadata = load_metadata()
    if metadata.get("model_backend") == "sklearn" or not MODEL_PATH.exists():
        model = joblib.load(SKLEARN_MODEL_PATH)
    else:
        import tensorflow as tf

        model = tf.keras.models.load_model(MODEL_PATH)
    scaler = joblib.load(SCALER_PATH)
    return model, scaler, metadata


def normalize_input_frame(data: pd.DataFrame) -> pd.DataFrame:
    feature_names = get_feature_names()
    normalized_columns = {clean_column_name(col): col for col in data.columns}
    values: dict[str, pd.Series] = {}
    missing: list[str] = []

    for feature in feature_names:
        key = clean_column_name(feature)
        if key not in normalized_columns:
            missing.append(feature)
            continue
        values[feature] = pd.to_numeric(data[normalized_columns[key]], errors="coerce")

    if missing:
        raise ValueError("Missing required feature columns: " + ", ".join(missing))

    frame = pd.DataFrame(values)
    if frame.isna().any().any():
        bad = frame.columns[frame.isna().any()].tolist()
        raise ValueError("Non-numeric or empty values found in: " + ", ".join(bad))
    return frame


def clean_column_name(value: str) -> str:
    return (
        str(value)
        .strip()
        .lower()
        .replace("_", " ")
        .replace("-", " ")
        .replace("  ", " ")
    )


def predict_dataframe(data: pd.DataFrame) -> dict[str, Any]:
    model, scaler, metadata = load_artifacts()
    frame = normalize_input_frame(data)
    scaled = scaler.transform(frame)
    if metadata.get("model_backend") == "sklearn":
        probabilities = model.predict_proba(scaled)[:, 1]
    else:
        model_input = scaled.reshape(scaled.shape[0], scaled.shape[1], 1).astype("float32")
        probabilities = model.predict(model_input, verbose=0).reshape(-1)

    rows = []
    for idx, probability_benign in enumerate(probabilities):
        predicted_class = int(probability_benign >= 0.5)
        confidence = float(
            probability_benign if predicted_class == 1 else 1.0 - probability_benign
        )
        rows.append(
            {
                "row": int(idx + 1),
                "prediction": TARGET_LABELS[predicted_class],
                "predicted_class": predicted_class,
                "confidence": round(confidence, 4),
                "probability_benign": round(float(probability_benign), 4),
                "probability_malignant": round(float(1.0 - probability_benign), 4),
            }
        )

    return {
        "results": rows,
        "metrics": {
            "accuracy": metadata.get("accuracy"),
            "confusion_matrix": metadata.get("confusion_matrix"),
        },
        "disclaimer": DISCLAIMER,
    }


def predict_single(values: dict[str, Any]) -> dict[str, Any]:
    frame = pd.DataFrame([{feature: values.get(feature) for feature in get_feature_names()}])
    result = predict_dataframe(frame)
    result["input"] = frame.iloc[0].to_dict()
    return result


def sample_csv_path() -> Path:
    return BASE_DIR / "uploads" / "sample_breast_cancer_features.csv"


def write_sample_csv() -> None:
    path = sample_csv_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame([get_feature_defaults()]).to_csv(path, index=False)
