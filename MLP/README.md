# Inductor MLP handoff

## Run the EMX handoff

Copy `MLP/` to the university work environment. If you need to provision the Python 3.8 training environment, install `MLP/requirements-training.txt`. From the directory containing `python_automation/`, run this with your TensorFlow 2.4.1 environment active.

```text
python MLP/run_emx.py --folder python_automation/dataset
```

The runner reads the archived `.s2p` files in place. It recognizes names like `ind_grid90g001_w6p00u_din80p00u.s2p` and retries like `ind_grid90g001_retry1_w6p00u_din80p00u.s2p`. It checks the dimensions against the 16 × 16 grid and reads the 50 Ω complex two-port response in Hz. The three model inputs are width, inner diameter, and frequency. The full grid has 192 training, 32 validation, and 32 test geometries. Assignments use seed 42 on the planned 256 IDs, so a late arrival keeps its assigned split.

`emx_run/manifest.json` lists every file, its decoded geometry and attempt, sweep size and range, and validation status. The summary includes missing IDs, duplicate geometries, conflicts, and grid mismatches. Identical retries use the original when available. Resolve differing valid copies by passing `--selections selections.json`, with a JSON mapping such as `{"169": "<reviewed filename from the manifest>"}`. The handoff reported missing IDs 169, 177, 185, 186, 194, 202, 208, 252, and 254. The new manifest reflects the files present when you run it.

Use `--prepare-only` for the audit and SQLite import without TensorFlow. If the manifest shows absent files and you want to proceed with the available cases, add `--allow-missing`. Unusable cases and mismatched frequency grids still require review. The runner leaves the archive files in place and writes `emx_run/emx.sqlite`, `mlp.h5`, `mlp.h5.json`, and held-out reference-versus-MLP plots under `emx_run/`. Use `--output-dir` to choose another output directory.

Training uses the full sweep and reports complex S-parameter RMSE overall, per S-parameter, and per test geometry. It reports a separate 90 GHz RMSE when the sweep contains an exact 90 GHz sample. A sweep that brackets 90 GHz is recorded as such. Confirm the physical port mapping against a known-good EMX run before interpreting port-specific results. Derived C, L, Q, and R require an agreed excitation and termination.

After training, open these PNG files under `emx_run/plots/`.

- `learning_curve.png` shows complex S-parameter RMSE by epoch and marks the selected validation epoch. Training error is collected during batch updates. Validation error is evaluated at the end of each epoch. Both use the original linear S-parameter scale.
- `test_summary.png` shows held-out RMSE for each S-parameter and maps error by width and inner diameter. Each map point is a test geometry.
- `test-001.png` and numbered files show predicted and reference magnitudes across frequency for individual test geometries.

Epoch history is also saved in `mlp.h5.json`. Run training again to generate history for a new comparison and use a separate `--output-dir` to keep previous results together.

To predict from the EMX checkpoint, give `predict_s()` rows in `[width_m, din_m, frequency_hz]` order. The generic workflow below covers other Touchstone datasets.

## Generic Touchstone workflow

Run the examples from `MLP/`. Put your `.s2p` files in `dataset/`, or pass the path to your folder with `--folder`.

## Inspect a Touchstone file

The importer reads standard Touchstone 1.x two-port files. A real/imaginary file with frequency in GHz and 50 Ω port references has an option line `# GHz S RI R 50`. The nine values are frequency followed by the real and imaginary pairs for S11, S21, S12, and S22.

```text
python -m pip install -r requirements.txt
python plot_s.py --source dataset/spiral_001.s2p --output spiral_001.png
```

## Import a folder for training

Create one `dataset/designs.json` with the geometry and split for every `.s2p` file. Geometry comes from your design records. The Touchstone file contains frequency, reference impedance, and S-parameters.

```json
{
  "dataset": "inductors",
  "port_order": ["outer", "inner"],
  "designs": {
    "spiral_001.s2p": {"turns": 0.75, "width_um": 7, "spacing_um": 5, "inner_opening_um": 26, "split": "train"},
    "spiral_002.s2p": {"turns": 0.75, "width_um": 9, "spacing_um": 5, "inner_opening_um": 26, "split": "train"},
    "spiral_003.s2p": {"turns": 0.75, "width_um": 7.5, "spacing_um": 5, "inner_opening_um": 26, "split": "validation"},
    "spiral_004.s2p": {"turns": 0.75, "width_um": 8.5, "spacing_um": 5, "inner_opening_um": 26, "split": "test"}
  }
}
```

```text
python dataset.py import-folder --db inductor.sqlite --folder dataset
```

Use one consistent stackup, port order, reference impedance pair, and simulation setup in each training dataset. The manifest also accepts shared `technology`, `solver`, and `provenance` fields. The SQLite import is atomic and skips identical reimports. Each filename is stored as a run ID such as `inductors/spiral_001.s2p`. The generic reader in `adapters.py` can also be reused by future simulator adapters.

## Train and reload with TensorFlow 2.4.1

Activate your Python 3.8 environment with TensorFlow 2.4.1 and NumPy 1.19.x. To set up that environment, install `requirements-training.txt`.

```text
python train_mlp.py --db inductor.sqlite --dataset inductors --plot-dir plots
```

The MLP takes geometry and frequency and predicts eight real and imaginary S-parameter components. It uses three 128-unit SiLU layers, Adam, train-only scaling, and the checkpoint with the lowest validation complex-S RMSE. It reports complex RMSE overall, per S-parameter, and per test geometry. `--plot-dir` writes reference-versus-MLP magnitude plots for the held-out designs. The complex RMSE includes phase error through the real and imaginary components.

Keep all frequencies of a geometry in one split. You need at least one distinct design in each of `train`, `validation`, and `test`. With a handful of files, the test scores describe those held-out designs. `python smoke_test.py` exercises the workflow on temporary synthetic data.

`mlp.h5` contains the Keras model and weights. `mlp.h5.json` stores scaling, feature and output order, dataset metadata, and run metrics. Keep both files together and load them once for prediction.

```python
from pathlib import Path

import numpy as np
from train_mlp import load_checkpoint, predict_s

model, checkpoint = load_checkpoint(Path("mlp.h5"))
rows = np.array([[0.75, 8e-6, 5e-6, 26e-6, 120e9]])
s = predict_s(model, checkpoint, rows)  # Shape [row, 2, 2], complex
```
