"""Plot S-parameter magnitudes from a Touchstone file or imported run."""

import argparse
from contextlib import closing
from pathlib import Path
import sqlite3

from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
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
