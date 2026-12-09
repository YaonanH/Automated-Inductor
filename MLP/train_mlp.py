"""Train the independent inductor MLP baseline with TensorFlow 2.4.1."""

import argparse
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import random
import sqlite3
import tempfile
from typing import Tuple

import h5py
import numpy as np
import tensorflow as tf

from dataset import FEATURE_NAMES, S_COLUMNS, load_dataset


def build_mlp(input_count: int = len(FEATURE_NAMES)) -> tf.keras.Model:
    return tf.keras.Sequential([
        tf.keras.Input(shape=(input_count,)),
        tf.keras.layers.Dense(128, activation="swish"),
        tf.keras.layers.Dense(128, activation="swish"),
        tf.keras.layers.Dense(128, activation="swish"),
        tf.keras.layers.Dense(len(S_COLUMNS)),
    ])


def scaling(values: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    mean = values.mean(axis=0)
    scale = np.where(np.ptp(values, axis=0) > 0, values.std(axis=0), 1.0)
    return mean, scale


def as_complex(values: np.ndarray) -> np.ndarray:
    pairs = values.reshape(-1, 2, 2, 2)
    return pairs[..., 0] + 1j * pairs[..., 1]


def complex_rmse(predicted: np.ndarray, expected: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.abs(as_complex(predicted) - as_complex(expected)) ** 2)))


def evaluate_test(inputs, predicted, expected, plot_dir=None, feature_names=FEATURE_NAMES,
                  target_frequency_hz=None) -> dict:
    reference = as_complex(expected)
    prediction = as_complex(predicted)
    squared_error = np.abs(prediction - reference) ** 2
    by_parameter = np.sqrt(squared_error.mean(axis=0)).ravel().tolist()
    geometries, indices = np.unique(inputs[:, :-1], return_inverse=True, axis=0)
    if plot_dir is not None:
        from plot_s import save_s_plot

    by_design = []
    for index, geometry in enumerate(geometries):
        mask = indices.ravel() == index
        score = {
            "geometry": dict(zip(feature_names[:-1], geometry.tolist())),
            "complex_s_rmse": float(np.sqrt(squared_error[mask].mean())),
        }
        if plot_dir is not None:
            output = plot_dir / f"test-{index + 1:03d}.png"
            title = ", ".join(f"{name[:-2]}={value * 1e6:g} µm" if name.endswith("_m") else f"{name}={value:g}"
                              for name, value in score["geometry"].items())
            save_s_plot(inputs[mask, -1], reference[mask], output, title, prediction[mask])
            score["plot"] = str(output)
        by_design.append(score)
    metrics = {
        "test_complex_s_rmse": float(np.sqrt(squared_error.mean())),
        "test_complex_s_rmse_by_parameter": dict(zip(("S11", "S12", "S21", "S22"), by_parameter)),
        "test_by_design": by_design,
    }
    if target_frequency_hz is not None:
        mask = inputs[:, -1] == target_frequency_hz
        metrics["test_at_target_frequency"] = {
            "frequency_hz": target_frequency_hz, "rows": int(mask.sum()),
            "complex_s_rmse": float(np.sqrt(squared_error[mask].mean())) if mask.any() else None,
        }
    return metrics


class BestValidationWeights(tf.keras.callbacks.Callback):
    def __init__(self, features, expected, target_mean, target_scale):
        super().__init__()
        self.features = features
        self.expected = expected
        self.target_mean = target_mean
        self.target_scale = target_scale
        self.error = float("inf")
        self.epoch = 0
        self.weights = None
        self.history = []

    def on_epoch_end(self, epoch, logs=None):
        predicted = self.model(self.features, training=False).numpy()
        error = complex_rmse(predicted * self.target_scale + self.target_mean, self.expected)
        train_error = np.sqrt(logs["complex_s_mse"])
        self.history.append({
            "epoch": epoch + 1,
            "train_complex_s_rmse": float(train_error) if np.isfinite(train_error) else None,
            "validation_complex_s_rmse": error if np.isfinite(error) else None,
        })
        if error < self.error:
            self.error = error
            self.epoch = epoch + 1
            self.weights = self.model.get_weights()


def select_device(requested: str) -> str:
    if requested == "cpu":
        return "/CPU:0"
    if tf.config.list_physical_devices("GPU"):
        return "/GPU:0"
    if requested in ("gpu", "cuda"):
        raise ValueError("No GPU is available to this TensorFlow environment.")
    return "/CPU:0"


def train(path: Path, dataset: str, epochs: int, batch_size: int, seed: int,
          device: str, plot_dir=None) -> Tuple[tf.keras.Model, dict]:
    data, metadata = load_dataset(path, dataset)
    return train_data(data, metadata, epochs, batch_size, seed, device, plot_dir)


def train_data(data, metadata, epochs: int, batch_size: int, seed: int,
               device: str, plot_dir=None) -> Tuple[tf.keras.Model, dict]:
    if epochs < 1 or batch_size < 1:
        raise ValueError("epochs and batch size must be positive.")
    feature_names = tuple(metadata.get("feature_names", FEATURE_NAMES))
    x_train, y_train = data["train"]
    x_mean, x_scale = scaling(x_train)
    y_mean, y_scale = scaling(y_train)
    features = {split: ((x - x_mean) / x_scale).astype(np.float32)
                for split, (x, _) in data.items()}
    targets = ((y_train - y_mean) / y_scale).astype(np.float32)
    random.seed(seed)
    np.random.seed(seed)
    tf.random.set_seed(seed)

    learning_rate = 0.002
    best = BestValidationWeights(features["validation"], data["validation"][1], y_mean, y_scale)
    with tf.device(device):
        model = build_mlp(len(feature_names))
        optimizer = tf.keras.optimizers.Adam(learning_rate=learning_rate)
        target_scale = tf.constant(y_scale, dtype=tf.float32)

        def complex_s_mse(y_true, y_pred):
            error = (y_pred - y_true) * target_scale
            # Each complex entry contributes the sum of its two squared components.
            return 2 * tf.reduce_mean(tf.square(error), axis=-1)

        model.compile(optimizer=optimizer, loss="mse", metrics=[complex_s_mse])
        model.fit(features["train"], targets, batch_size=batch_size, epochs=epochs,
                  shuffle=True, callbacks=[best], verbose=0)
        if best.weights is None:
            raise ValueError("Training produced no finite validation result.")
        model.set_weights(best.weights)
        test_prediction = model(features["test"], training=False).numpy() * y_scale + y_mean

    metrics = {
        "validation_complex_s_rmse": best.error,
        **evaluate_test(data["test"][0], test_prediction, data["test"][1], plot_dir,
                        feature_names, metadata.get("target_frequency_hz")),
        "best_epoch": best.epoch,
        "epochs": epochs,
        "optimizer_steps": int(optimizer.iterations.numpy()),
        "optimizer": "Adam",
        "learning_rate": learning_rate,
        "batch_size": batch_size,
        "seed": seed,
        "designs": {split: len(np.unique(x[:, :-1], axis=0)) for split, (x, _) in data.items()},
        "rows": {split: len(x) for split, (x, _) in data.items()},
    }
    if plot_dir is not None:
        from plot_s import save_learning_curve, save_test_summary

        save_learning_curve(best.history, best.epoch, plot_dir / "learning_curve.png")
        save_test_summary(metrics, plot_dir / "test_summary.png")
    return model, {
        "tensorflow_version": tf.__version__,
        "feature_names": list(feature_names), "s_columns": list(S_COLUMNS),
        "x_mean": x_mean.tolist(), "x_scale": x_scale.tolist(),
        "y_mean": y_mean.tolist(), "y_scale": y_scale.tolist(),
        "metadata": metadata, "metrics": metrics, "history": best.history,
    }


def save_checkpoint(model: tf.keras.Model, checkpoint: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    metadata_path = path.with_suffix(".h5.json")
    with tempfile.TemporaryDirectory(dir=path.parent) as folder:
        staged_model = Path(folder) / path.name
        staged_metadata = Path(folder) / metadata_path.name
        model.save(str(staged_model), save_format="h5", include_optimizer=False)
        metadata = {**checkpoint, "model_sha256": sha256(staged_model.read_bytes()).hexdigest()}
        staged_metadata.write_text(json.dumps(metadata, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        staged_model.replace(path)
        staged_metadata.replace(metadata_path)


def load_checkpoint(path: Path, device: str = "cpu") -> Tuple[tf.keras.Model, dict]:
    checkpoint = json.loads(path.with_suffix(".h5.json").read_text(encoding="utf-8"))
    if checkpoint["s_columns"] != list(S_COLUMNS):
        raise ValueError("Checkpoint outputs do not match this MLP implementation.")
    model_bytes = path.read_bytes()
    if sha256(model_bytes).hexdigest() != checkpoint["model_sha256"]:
        raise ValueError("The HDF5 model and its JSON sidecar belong to different saves.")
    with h5py.File(BytesIO(model_bytes), "r") as model_file, tf.device(select_device(device)):
        model = tf.keras.models.load_model(model_file, compile=False)
    if model.input_shape[-1] != len(checkpoint["feature_names"]):
        raise ValueError("Checkpoint feature names do not match the model inputs.")
    return model, checkpoint


def predict_s(model: tf.keras.Model, checkpoint: dict, inputs: np.ndarray) -> np.ndarray:
    """Predict complex S with shape [row, 2, 2] from the documented SI feature rows."""
    inputs = np.asarray(inputs, dtype=np.float64)
    feature_names = checkpoint["feature_names"]
    if inputs.ndim != 2 or inputs.shape[1] != len(feature_names) or not np.isfinite(inputs).all():
        raise ValueError(f"Expected finite input rows with feature order {feature_names}.")
    scaled = (inputs - checkpoint["x_mean"]) / checkpoint["x_scale"]
    with tf.device(model.weights[0].device):
        output = model(scaled.astype(np.float32), training=False).numpy()
    output = output * checkpoint["y_scale"] + checkpoint["y_mean"]
    return as_complex(output)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db", type=Path, required=True)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--output", type=Path, default=Path("mlp.h5"))
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", choices=("auto", "cpu", "gpu", "cuda"), default="auto")
    parser.add_argument("--plot-dir", type=Path, help="Save learning curves, a test summary, and comparisons.")
    args = parser.parse_args()
    try:
        if args.output.suffix != ".h5":
            raise ValueError("The model output path must end in .h5.")
        output_paths = (args.output, args.output.with_suffix(".h5.json"))
        if any(args.db.resolve() == path.resolve() for path in output_paths):
            raise ValueError("The model, metadata, and database must have different paths.")
        device = select_device(args.device)
        model, checkpoint = train(args.db, args.dataset, args.epochs, args.batch_size, args.seed,
                                  device, args.plot_dir)
        save_checkpoint(model, checkpoint, args.output)
    except (ImportError, OSError, sqlite3.Error, ValueError) as error:
        parser.exit(1, f"Training error: {error}\n")
    print(json.dumps({"device": device, "checkpoint": str(args.output), **checkpoint["metrics"]}, indent=2))


if __name__ == "__main__":
    main()
