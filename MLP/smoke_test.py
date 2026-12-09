"""Exercise the full handoff using temporary synthetic S-parameters."""

from contextlib import closing
import json
from pathlib import Path
import sqlite3
import subprocess
import sys
from tempfile import TemporaryDirectory
from typing import Optional

import numpy as np

from dataset import load_dataset
from train_mlp import as_complex, load_checkpoint, predict_s


def command(*args: str, expected_error: Optional[str] = None) -> str:
    result = subprocess.run([sys.executable, "-B", *args], cwd=Path(__file__).parent,
                            capture_output=True, text=True, timeout=60)
    if expected_error is not None:
        assert result.returncode != 0 and expected_error in result.stderr, result
    elif result.returncode:
        raise RuntimeError(f"{args[0]} failed\n{result.stdout}{result.stderr}")
    return result.stdout.strip()


def write_fixture(source: Path, index: int, encoding: str) -> np.ndarray:
    values = np.array([0.11 + 0.02j, 0.71 - 0.14j, 0.70 - 0.13j, 0.12 + 0.03j])
    rows = [f"# GHz S {encoding} R 50"]
    matrices = []
    for step, frequency in enumerate((90, 120, 150)):
        s = values + 0.01 * index + 0.02j * step
        matrices.append(s.reshape(2, 2).T)
        if encoding == "RI":
            pairs = np.column_stack((s.real, s.imag))
        else:
            magnitude = np.abs(s) if encoding == "MA" else 20 * np.log10(np.abs(s))
            pairs = np.column_stack((magnitude, np.angle(s, deg=True)))
        rows.append(f"{frequency} " + " ".join(str(value) for value in pairs.ravel()))
    source.write_text("\n".join(rows) + "\n", encoding="utf-8")
    return np.asarray(matrices)


def main() -> None:
    with TemporaryDirectory(prefix="inductor-mlp-") as temporary:
        folder = Path(temporary)
        db = folder / "inductor.sqlite"
        checkpoint_path = folder / "mlp.h5"
        source_folder = folder / "dataset"
        source_folder.mkdir()
        manifest_path = source_folder / "designs.json"
        manifest = {"dataset": "synthetic", "technology": "test stack", "port_order": ["outer", "inner"],
                    "designs": {}}
        expected = {"train": [], "validation": [], "test": []}
        cases = (("train", "RI"), ("train", "MA"), ("validation", "DB"), ("test", "RI"))
        for index, (split, encoding) in enumerate(cases):
            source = source_folder / f"case{index}.s2p"
            manifest["designs"][source.name] = {
                "turns": 0.75, "width_um": 8 + index, "spacing_um": 5,
                "inner_opening_um": 26 + index, "split": split,
            }
            expected[split].append(write_fixture(source, index, encoding))
        manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
        import_args = ("dataset.py", "import-folder", "--db", str(db), "--folder", str(source_folder))
        assert "Imported 4 new runs" in command(*import_args)
        assert "Imported 0 new runs" in command(*import_args)

        new_file = source_folder / "a-new.s2p"
        write_fixture(new_file, 4, "RI")
        manifest["designs"][new_file.name] = {"turns": 1, "width_um": 8, "spacing_um": 5,
                                             "inner_opening_um": 26, "split": "train"}
        manifest["designs"]["case3.s2p"]["split"] = "train"
        manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
        command(*import_args, expected_error="already exists")
        with closing(sqlite3.connect(db)) as connection:
            assert connection.execute("SELECT count(*) FROM em_runs").fetchone()[0] == 4

        splits, config = load_dataset(db, "synthetic")
        assert config["port_zref_ohm"] == [50.0, 50.0]
        for split, (_, targets) in splits.items():
            # The fixture has unequal S12 and S21 to catch ordering mistakes.
            np.testing.assert_allclose(as_complex(targets), np.concatenate(expected[split]), atol=1e-12)

        raw_plot = folder / "raw.png"
        command("plot_s.py", "--source", str(source), "--output", str(raw_plot))
        plots = folder / "plots"
        output = command("train_mlp.py", "--db", str(db), "--dataset", "synthetic", "--output",
                         str(checkpoint_path), "--epochs", "2", "--batch-size", "3", "--device", "cpu",
                         "--plot-dir", str(plots))
        model, checkpoint = load_checkpoint(checkpoint_path)
        x_test, y_test = splits["test"]
        prediction = predict_s(model, checkpoint, x_test)
        assert prediction.shape == (3, 2, 2) and np.isfinite(prediction).all()
        np.testing.assert_allclose(checkpoint["x_mean"], splits["train"][0].mean(axis=0))
        rmse = np.sqrt(np.mean(np.abs(prediction - as_complex(y_test)) ** 2))
        metrics = json.loads(output)
        np.testing.assert_allclose(rmse, metrics["test_complex_s_rmse"])
        np.testing.assert_allclose(rmse, metrics["test_by_design"][0]["complex_s_rmse"])
        per_parameter = np.sqrt(np.mean(np.abs(prediction - as_complex(y_test)) ** 2, axis=0))
        np.testing.assert_allclose(per_parameter.ravel(), list(metrics["test_complex_s_rmse_by_parameter"].values()))
        assert metrics["optimizer"] == "Adam" and metrics["optimizer_steps"] == 4
        history = checkpoint["history"]
        assert [row["epoch"] for row in history] == [1, 2]
        assert all(np.isfinite(row["train_complex_s_rmse"]) for row in history)
        validation = [row["validation_complex_s_rmse"] for row in history]
        assert metrics["best_epoch"] == np.argmin(validation) + 1
        np.testing.assert_allclose(metrics["validation_complex_s_rmse"], min(validation))
        for png in (raw_plot, plots / "test-001.png", plots / "learning_curve.png", plots / "test_summary.png"):
            assert png.read_bytes().startswith(b"\x89PNG\r\n\x1a\n")
        print(f"TensorFlow {checkpoint['tensorflow_version']} smoke test passed for folder import, "
              "training, checkpoint reload, and held-out comparisons.")


if __name__ == "__main__":
    main()
