"""Plot S-parameter magnitudes from a Touchstone file or imported run."""

import argparse
from contextlib import closing
from pathlib import Path
import sqlite3

from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.ticker import MaxNLocator
import numpy as np

from adapters import read_s2p
from dataset import S_COLUMNS


def magnitude_db(s):
    with np.errstate(divide="ignore"):
        return np.ma.masked_invalid(20 * np.log10(np.abs(s)))


def save_s_plot(frequency_hz, reference, output: Path, title: str, prediction=None) -> None:
    reference_db = magnitude_db(reference)
    prediction_db = magnitude_db(prediction) if prediction is not None else None
    frequency_ghz = frequency_hz / 1e9
    marker = "o" if len(frequency_hz) == 1 else None
    figure = Figure(figsize=(8, 6), constrained_layout=True)
    FigureCanvasAgg(figure)
    axes = figure.subplots(2, 2, sharex=True)
    for row, col in np.ndindex(2, 2):
        ax = axes[row, col]
        ax.plot(frequency_ghz, reference_db[:, row, col], label="Reference", marker=marker)
        if prediction_db is not None:
            ax.plot(frequency_ghz, prediction_db[:, row, col], "--", label="MLP", marker=marker)
        ax.set_title(f"S{row + 1}{col + 1}")
        ax.grid(alpha=0.25)
        if row == 1:
            ax.set_xlabel("Frequency (GHz)")
        if col == 0:
            ax.set_ylabel("Magnitude (dB)")
    if prediction_db is not None:
        axes[0, 0].legend()
    figure.suptitle(title)
    output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output, dpi=150)


def save_learning_curve(history, best_epoch: int, output: Path) -> None:
    epochs = [point["epoch"] for point in history]
    train_errors = [point["train_complex_s_rmse"] for point in history]
    validation_errors = [point["validation_complex_s_rmse"] for point in history]
    best_error = validation_errors[best_epoch - 1]

    figure = Figure(figsize=(7.5, 4.5), constrained_layout=True)
    FigureCanvasAgg(figure)
    axes = figure.add_subplot()
    marker = "o" if len(epochs) < 8 else None
    axes.plot(epochs, train_errors, color="#5261b4", label="Train (during updates)", marker=marker)
    axes.plot(epochs, validation_errors, color="#00847e", label="Validation", marker=marker)
    axes.scatter(best_epoch, best_error, color="#da6a32", zorder=3, label=f"Selected epoch {best_epoch}")
    axes.set(title="Learning curve", xlabel="Epoch", ylabel="Complex S-parameter RMSE")
    axes.xaxis.set_major_locator(MaxNLocator(integer=True))
    axes.grid(axis="y", alpha=0.25)
    axes.legend()
    output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output, dpi=160)


def save_test_summary(metrics, output: Path) -> None:
    by_parameter = metrics["test_complex_s_rmse_by_parameter"]
    designs = metrics["test_by_design"]
    has_geometry_map = bool(designs) and all({"width_m", "din_m"} <= item["geometry"].keys() for item in designs)
    figure = Figure(figsize=(10.5 if has_geometry_map else 5.2, 4.3), constrained_layout=True)
    FigureCanvasAgg(figure)
    axes = figure.add_subplot(1, 2 if has_geometry_map else 1, 1)
    errors = list(by_parameter.values())
    positions = np.arange(len(errors))
    axes.barh(positions, errors, color="#5261b4")
    axes.set_yticks(positions)
    axes.set_yticklabels(list(by_parameter))
    axes.invert_yaxis()
    axes.set(xlim=(0, (max(errors) or 1) * 1.24), xlabel="Complex RMSE", title="By S-parameter")
    for position, error in zip(positions, errors):
        axes.annotate(f"{error:.3g}", (error, position), xytext=(5, 0), textcoords="offset points", va="center")
    axes.set_axisbelow(True)
    axes.grid(axis="x", alpha=0.25)

    if has_geometry_map:
        grid = figure.add_subplot(1, 2, 2)
        design_errors = [item["complex_s_rmse"] for item in designs]
        points = grid.scatter([item["geometry"]["width_m"] * 1e6 for item in designs],
                              [item["geometry"]["din_m"] * 1e6 for item in designs],
                              c=design_errors, cmap="viridis", vmin=0, vmax=max(design_errors) or 1,
                              edgecolors="white", linewidths=0.6, s=60)
        grid.set(title="By held-out geometry", xlabel="Width (µm)", ylabel="Inner diameter (µm)")
        grid.set_axisbelow(True)
        grid.grid(alpha=0.25)
        figure.colorbar(points, ax=grid, label="Complex RMSE")
    figure.suptitle(f"Test-set error   |   Overall complex RMSE {metrics['test_complex_s_rmse']:.3g}")
    output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output, dpi=160)


def plot_run(database: Path, run_id: str, output: Path) -> None:
    with closing(sqlite3.connect(database.resolve().as_uri() + "?mode=ro", uri=True)) as connection:
        rows = connection.execute(
            f"""SELECT frequency_hz, {', '.join(S_COLUMNS)} FROM s_parameters
                WHERE run_id = ? ORDER BY frequency_hz""",
            (run_id,),
        ).fetchall()
    if not rows:
        raise ValueError(f"No samples found for run {run_id!r}.")

    data = np.asarray(rows, dtype=np.float64)
    pairs = data[:, 1:].reshape(-1, 2, 2, 2)
    save_s_plot(data[:, 0], pairs[..., 0] + 1j * pairs[..., 1], output, run_id)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--db", type=Path)
    source.add_argument("--source", type=Path, help="Plot a .s2p file directly.")
    parser.add_argument("--run-id", help="Run ID when plotting from SQLite.")
    parser.add_argument("--output", type=Path, default=Path("s_parameters.png"))
    args = parser.parse_args()
    try:
        input_path = args.db or args.source
        if args.output.suffix.lower() != ".png" or args.output.resolve() == input_path.resolve():
            raise ValueError("Choose a .png output path separate from the input.")
        if args.db:
            if not args.run_id:
                raise ValueError("Provide --run-id with --db.")
            plot_run(args.db, args.run_id, args.output)
        else:
            frequency, s, _, _ = read_s2p(args.source)
            save_s_plot(frequency, s, args.output, args.source.stem)
    except (OSError, sqlite3.Error, ValueError) as error:
        parser.exit(1, f"Plot error: {error}\n")
    print(f"Saved {args.output}")


if __name__ == "__main__":
    main()
