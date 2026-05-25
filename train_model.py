from __future__ import annotations

import json
import warnings
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from sklearn import datasets
from sklearn.exceptions import ConvergenceWarning
from sklearn.metrics import ConfusionMatrixDisplay, accuracy_score, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler

from model_utils import (
    BASE_DIR,
    DISCLAIMER,
    METADATA_PATH,
    MODEL_DIR,
    MODEL_PATH,
    SKLEARN_MODEL_PATH,
    SCALER_PATH,
    TARGET_LABELS,
    get_feature_defaults,
    write_sample_csv,
)


STATIC_DIR = BASE_DIR / "static"


def tensorflow_available() -> bool:
    try:
        import tensorflow  # noqa: F401

        return True
    except Exception:
        return False


def build_model(input_shape: tuple[int, int]):
    import tensorflow as tf

    model = tf.keras.models.Sequential(
        [
            tf.keras.layers.Input(shape=input_shape),
            tf.keras.layers.Conv1D(filters=32, kernel_size=2, activation="relu"),
            tf.keras.layers.BatchNormalization(),
            tf.keras.layers.Dropout(0.2),
            tf.keras.layers.Conv1D(filters=64, kernel_size=2, activation="relu"),
            tf.keras.layers.BatchNormalization(),
            tf.keras.layers.Dropout(0.4),
            tf.keras.layers.Flatten(),
            tf.keras.layers.Dense(units=64, activation="relu"),
            tf.keras.layers.Dense(units=1, activation="sigmoid"),
        ]
    )
    optimizer = tf.keras.optimizers.Adam(learning_rate=0.00005)
    model.compile(optimizer=optimizer, loss="binary_crossentropy", metrics=["accuracy"])
    return model


def save_confusion_matrix(cm: np.ndarray, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(5.5, 4.5))
    display = ConfusionMatrixDisplay(
        confusion_matrix=cm,
        display_labels=["malignant", "benign"],
    )
    display.plot(ax=ax, cmap="Blues", colorbar=False, values_format="d")
    ax.set_title("Confusion Matrix")
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def save_learning_curves(history) -> dict[str, str]:
    chart_paths = {
        "learning_curve_accuracy": STATIC_DIR / "learning_curve_accuracy.png",
        "learning_curve_loss": STATIC_DIR / "learning_curve_loss.png",
    }
    history_data = history.history if hasattr(history, "history") else history
    epochs = range(1, len(history_data["accuracy"]) + 1)

    fig, ax = plt.subplots(figsize=(6.5, 4))
    ax.plot(epochs, history_data["accuracy"], label="Training accuracy", linewidth=2)
    ax.plot(epochs, history_data["val_accuracy"], label="Validation accuracy", linewidth=2)
    ax.set_title("Model Accuracy")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Accuracy")
    ax.legend()
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(chart_paths["learning_curve_accuracy"], dpi=160)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6.5, 4))
    ax.plot(epochs, history_data["loss"], label="Training loss", linewidth=2)
    ax.plot(epochs, history_data["val_loss"], label="Validation loss", linewidth=2)
    ax.set_title("Model Loss")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Loss")
    ax.legend()
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(chart_paths["learning_curve_loss"], dpi=160)
    plt.close(fig)

    return {key: f"/static/{path.name}" for key, path in chart_paths.items()}


def train_tensorflow_model(x_train, y_train, x_test, y_test, epochs: int):
    import tensorflow as tf

    x_train_cnn = x_train.reshape(x_train.shape[0], x_train.shape[1], 1).astype("float32")
    x_test_cnn = x_test.reshape(x_test.shape[0], x_test.shape[1], 1).astype("float32")
    model = build_model((x_train_cnn.shape[1], 1))
    early_stopping = tf.keras.callbacks.EarlyStopping(
        monitor="val_loss",
        patience=10,
        restore_best_weights=True,
    )
    history = model.fit(
        x_train_cnn,
        y_train.astype("int32"),
        epochs=epochs,
        validation_data=(x_test_cnn, y_test.astype("int32")),
        callbacks=[early_stopping],
        verbose=1,
    )
    probabilities = model.predict(x_test_cnn, verbose=0).reshape(-1)
    model.save(MODEL_PATH)
    return model, probabilities, history.history, "tensorflow", "1D CNN TensorFlow/Keras"


def train_sklearn_model(x_train, y_train, x_test, y_test, epochs: int):
    model = MLPClassifier(
        hidden_layer_sizes=(64, 32),
        activation="relu",
        solver="adam",
        learning_rate_init=0.0005,
        max_iter=1,
        warm_start=True,
        random_state=42,
    )
    history = {"accuracy": [], "val_accuracy": [], "loss": [], "val_loss": []}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        for _ in range(epochs):
            model.fit(x_train, y_train)
            train_prob = model.predict_proba(x_train)[:, 1]
            val_prob = model.predict_proba(x_test)[:, 1]
            history["accuracy"].append(accuracy_score(y_train, (train_prob >= 0.5).astype("int32")))
            history["val_accuracy"].append(accuracy_score(y_test, (val_prob >= 0.5).astype("int32")))
            history["loss"].append(float(model.loss_))
            eps = 1e-7
            val_loss = -np.mean(
                y_test * np.log(np.clip(val_prob, eps, 1 - eps))
                + (1 - y_test) * np.log(np.clip(1 - val_prob, eps, 1 - eps))
            )
            history["val_loss"].append(float(val_loss))
    probabilities = model.predict_proba(x_test)[:, 1]
    joblib.dump(model, SKLEARN_MODEL_PATH)
    return model, probabilities, history, "sklearn", "Scikit-learn MLP fallback"


def train_and_save(epochs: int = 50) -> dict:
    MODEL_DIR.mkdir(exist_ok=True)
    STATIC_DIR.mkdir(exist_ok=True)

    cancer = datasets.load_breast_cancer()
    x = cancer.data
    y = cancer.target

    x_train, x_test, y_train, y_test = train_test_split(
        x, y, test_size=0.5, random_state=0
    )

    scaler = StandardScaler()
    x_train = scaler.fit_transform(x_train)
    x_test = scaler.transform(x_test)

    if tensorflow_available():
        _, probabilities, history_data, backend, model_type = train_tensorflow_model(
            x_train, y_train, x_test, y_test, epochs
        )
    else:
        print("TensorFlow is not installed. Training a scikit-learn MLP fallback.")
        _, probabilities, history_data, backend, model_type = train_sklearn_model(
            x_train, y_train, x_test, y_test, epochs
        )

    y_pred = (probabilities >= 0.5).astype("int32")
    cm = confusion_matrix(y_test, y_pred)
    accuracy = accuracy_score(y_test, y_pred)

    joblib.dump(scaler, SCALER_PATH)
    confusion_path = STATIC_DIR / "confusion_matrix.png"
    save_confusion_matrix(cm, confusion_path)
    learning_charts = save_learning_curves(history_data)
    write_sample_csv()

    metadata = {
        "accuracy": round(float(accuracy), 4),
        "confusion_matrix": cm.tolist(),
        "feature_names": list(cancer.feature_names),
        "feature_defaults": get_feature_defaults(),
        "target_labels": TARGET_LABELS,
        "history": {k: [round(float(v), 6) for v in vals] for k, vals in history_data.items()},
        "epochs_trained": len(history_data["loss"]),
        "test_size": 0.5,
        "random_state": 0,
        "model_type": model_type,
        "model_backend": backend,
        "disclaimer": DISCLAIMER,
        "charts": {
            "confusion_matrix": "/static/confusion_matrix.png",
            **learning_charts,
        },
    }
    METADATA_PATH.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    return metadata


if __name__ == "__main__":
    if tensorflow_available():
        import tensorflow as tf

        tf.keras.utils.set_random_seed(42)
    details = train_and_save()
    print("Training complete.")
    saved_path = MODEL_PATH if details["model_backend"] == "tensorflow" else SKLEARN_MODEL_PATH
    print(f"Saved model: {saved_path}")
    print(f"Accuracy: {details['accuracy']:.2%}")
