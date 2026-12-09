"""Import validated simulator records and load a labeled SQLite dataset."""

import argparse
from contextlib import closing
from dataclasses import replace
from hashlib import sha256
import json
from pathlib import Path
import sqlite3

import numpy as np

from adapters import ADAPTERS, SimulationRun, touchstone_run


SPLITS = ("train", "validation", "test")
FEATURE_NAMES = ("turns", "width_m", "spacing_m", "inner_opening_m", "frequency_hz")
S_COLUMNS = tuple(f"s{port}_{part}" for port in (11, 12, 21, 22) for part in ("re", "im"))
SCHEMA = """
CREATE TABLE IF NOT EXISTS designs (
    id INTEGER PRIMARY KEY,
    geometry_key TEXT NOT NULL UNIQUE,
    turns REAL NOT NULL CHECK (turns > 0),
    width_m REAL NOT NULL CHECK (width_m > 0),
    spacing_m REAL NOT NULL CHECK (spacing_m > 0),
    inner_opening_m REAL NOT NULL CHECK (inner_opening_m > 0),
    split TEXT NOT NULL CHECK (split IN ('train', 'validation', 'test'))
);
CREATE TABLE IF NOT EXISTS em_runs (
    run_id TEXT PRIMARY KEY NOT NULL,
    dataset TEXT NOT NULL,
    design_id INTEGER NOT NULL REFERENCES designs(id),
    adapter TEXT NOT NULL,
    technology TEXT NOT NULL,
    solver TEXT NOT NULL,
    port1 TEXT NOT NULL,
    port2 TEXT NOT NULL,
    zref1_ohm REAL NOT NULL CHECK (zref1_ohm > 0),
    zref2_ohm REAL NOT NULL CHECK (zref2_ohm > 0),
    provenance_json TEXT NOT NULL,
    fingerprint TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS em_runs_dataset ON em_runs(dataset);
CREATE TABLE IF NOT EXISTS s_parameters (
    run_id TEXT NOT NULL REFERENCES em_runs(run_id),
    frequency_hz REAL NOT NULL CHECK (frequency_hz >= 0),
    s11_re REAL NOT NULL, s11_im REAL NOT NULL,
    s12_re REAL NOT NULL, s12_im REAL NOT NULL,
    s21_re REAL NOT NULL, s21_im REAL NOT NULL,
    s22_re REAL NOT NULL, s22_im REAL NOT NULL,
    PRIMARY KEY (run_id, frequency_hz)
) WITHOUT ROWID;
"""


def open_database(path: Path) -> sqlite3.Connection:
    path.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(path, timeout=30)
    connection.execute("PRAGMA foreign_keys = ON")
    return connection


def validate_run(run: SimulationRun) -> SimulationRun:
    for name in ("run_id", "dataset", "technology", "solver"):
        value = getattr(run, name)
        if not isinstance(value, str) or not value.strip() or value != value.strip():
            raise ValueError(f"{name} must be a nonempty string without surrounding whitespace.")
    if run.split not in SPLITS:
        raise ValueError(f"split must be one of {', '.join(SPLITS)}.")
    geometry = np.asarray(run.geometry, dtype=np.float64)
    if geometry.shape != (4,) or not np.isfinite(geometry).all() or np.any(geometry <= 0):
        raise ValueError("geometry must contain four finite positive values in turns and metres.")
    frequency = np.asarray(run.frequency_hz, dtype="<f8")
    if (frequency.ndim != 1 or not frequency.size or not np.isfinite(frequency).all()
            or frequency[0] < 0 or np.any(np.diff(frequency) <= 0)):
        raise ValueError("Frequencies must be finite, nonnegative, and strictly increasing in Hz.")
    s = np.asarray(run.s, dtype="<c16")
    if s.shape != (frequency.size, 2, 2) or not np.isfinite(s).all():
        raise ValueError("The S-matrix must have finite values and shape [frequency, 2, 2].")
    if (len(run.port_order) != 2 or any(not isinstance(port, str) or not port.strip()
                                        for port in run.port_order)
            or run.port_order[0] == run.port_order[1]):
        raise ValueError("port_order must contain two distinct nonempty port names.")
    zref = np.asarray(run.port_zref_ohm, dtype=np.float64)
    if zref.shape != (2,) or not np.isfinite(zref).all() or np.any(zref <= 0):
        raise ValueError("Provide two finite, positive real reference impedances in ohms.")
    if not isinstance(run.provenance, dict):
        raise ValueError("provenance must be a JSON object.")

    # Normalize insignificant differences from adapters converting micrometres to metres.
    return replace(run, geometry=tuple(float(f"{value:.12g}") for value in geometry),
                   frequency_hz=frequency, s=s, port_zref_ohm=tuple(zref.tolist()))


def insert_run(path: Path, adapter: str, run: SimulationRun) -> bool:
    """Store a whole run atomically. Return False for an identical reimport."""
    return insert_runs(path, adapter, [run]) == 1


def insert_runs(path: Path, adapter: str, runs) -> int:
    """Store the supplied runs in one transaction and return the new-run count."""
    with closing(open_database(path)) as connection, connection:
        connection.executescript(SCHEMA)
        connection.execute("BEGIN IMMEDIATE")
        return sum(_insert_run(connection, adapter, run) for run in runs)


def _insert_run(connection: sqlite3.Connection, adapter: str, run: SimulationRun) -> bool:
    run = validate_run(run)
    geometry_key = json.dumps(run.geometry, separators=(",", ":"))
    provenance = json.dumps(run.provenance, sort_keys=True, allow_nan=False)
    existing = connection.execute(
        "SELECT fingerprint, adapter FROM em_runs WHERE run_id = ?", (run.run_id,)
    ).fetchone()
    stored_adapter = existing[1] if existing else adapter
    identity = (run.dataset, geometry_key, run.split, stored_adapter, run.technology,
                run.solver, run.port_order, run.port_zref_ohm, provenance)
    digest = sha256(json.dumps(identity).encode("utf-8"))
    digest.update(run.frequency_hz.tobytes())
    digest.update(run.s.tobytes())
    fingerprint = digest.hexdigest()

    if existing:
        if existing[0] != fingerprint:
            raise ValueError(f"Run ID {run.run_id!r} already exists with different data or metadata.")
        return False

    connection.execute(
        """INSERT INTO designs (geometry_key, turns, width_m, spacing_m, inner_opening_m, split)
           VALUES (?, ?, ?, ?, ?, ?) ON CONFLICT(geometry_key) DO NOTHING""",
        (geometry_key, *run.geometry, run.split),
    )
    design_id, split = connection.execute(
        "SELECT id, split FROM designs WHERE geometry_key = ?", (geometry_key,)
    ).fetchone()
    if split != run.split:
        raise ValueError(f"This geometry already belongs to {split!r}, received {run.split!r}.")
    connection.execute(
        """INSERT INTO em_runs (run_id, dataset, design_id, adapter, technology, solver,
                                port1, port2, zref1_ohm, zref2_ohm, provenance_json, fingerprint)
           VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
        (run.run_id, run.dataset, design_id, adapter, run.technology, run.solver,
         *run.port_order, *run.port_zref_ohm, provenance, fingerprint),
    )
    components = np.stack((run.s.real, run.s.imag), axis=-1).reshape(-1, 8)
    connection.executemany(
        f"""INSERT INTO s_parameters (run_id, frequency_hz, {', '.join(S_COLUMNS)})
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
        ((run.run_id, frequency, *row)
         for frequency, row in zip(run.frequency_hz.tolist(), components.tolist())),
    )
    return True


def read_folder(folder: Path):
    """Read every .s2p file in a folder with geometry from designs.json."""
    files = {path.name: path for path in folder.iterdir() if path.is_file() and path.suffix.lower() == ".s2p"}
    if not files:
        raise ValueError(f"No .s2p files found in {folder}.")
    manifest_path = folder / "designs.json"
    if not manifest_path.is_file():
        raise ValueError(f"Add {manifest_path} with geometry and split for each .s2p file. See README.md.")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8-sig"))
    designs = manifest["designs"]
    if not isinstance(designs, dict):
        raise ValueError("designs must map each .s2p filename to its geometry and split.")
    unlisted = sorted(files.keys() - designs.keys())
    missing = sorted(designs.keys() - files.keys())
    if unlisted or missing:
        raise ValueError(f"designs.json must match the folder's .s2p files. Unlisted: {unlisted}. Missing: {missing}.")

    dataset = manifest.get("dataset", folder.resolve().name)
    common = {
        "dataset": dataset,
        "technology": manifest.get("technology", "unspecified"),
        "solver": manifest.get("solver", "unspecified"),
        "port_order": manifest.get("port_order", ["1", "2"]),
        "provenance": manifest.get("provenance", {}),
    }
    for name in sorted(files):
        try:
            design = designs[name]
            yield touchstone_run(files[name], {**common, "run_id": f"{dataset}/{name}",
                                              "geometry": design, "split": design["split"]})
        except (ValueError, KeyError, TypeError) as error:
            raise ValueError(f"{name}: {error}") from error


def load_dataset(path: Path, dataset: str):
    """Return feature and target arrays by split, plus the selected dataset metadata."""
    with closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)) as connection:
        connection.execute("BEGIN")
        runs = connection.execute(
            """SELECT design_id, technology, port1, port2, zref1_ohm, zref2_ohm
               FROM em_runs WHERE dataset = ?""", (dataset,),
        ).fetchall()
        if not runs:
            raise ValueError(f"No simulation runs found for dataset {dataset!r}.")
        if len({row[0] for row in runs}) != len(runs):
            raise ValueError("A training dataset needs one run per geometry. Use distinct dataset names for repeat runs.")
        configs = {row[1:] for row in runs}
        if len(configs) != 1:
            raise ValueError("A training dataset needs a single technology, port order and reference impedance pair.")
        technology, port1, port2, zref1, zref2 = configs.pop()
        splits = {}
        for split in SPLITS:
            rows = connection.execute(
                f"""SELECT d.turns, d.width_m, d.spacing_m, d.inner_opening_m, s.frequency_hz,
                           {', '.join(f's.{column}' for column in S_COLUMNS)}
                    FROM em_runs AS r JOIN designs AS d ON d.id = r.design_id
                    JOIN s_parameters AS s ON s.run_id = r.run_id
                    WHERE r.dataset = ? AND d.split = ?
                    ORDER BY d.id, s.frequency_hz""", (dataset, split),
            ).fetchall()
            if not rows:
                raise ValueError(f"Dataset {dataset!r} has no {split} samples.")
            values = np.asarray(rows, dtype=np.float64)
            splits[split] = (values[:, :len(FEATURE_NAMES)], values[:, len(FEATURE_NAMES):])
    metadata = {"dataset": dataset, "technology": technology, "port_order": [port1, port2],
                "port_zref_ohm": [zref1, zref2]}
    return splits, metadata


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    init = commands.add_parser("init", help="Create the SQLite database schema.")
    init.add_argument("--db", type=Path, required=True)
    importer = commands.add_parser("import", help="Import one simulator run.")
    importer.add_argument("--db", type=Path, required=True)
    importer.add_argument("--adapter", choices=ADAPTERS, required=True)
    importer.add_argument("--source", type=Path, required=True)
    importer.add_argument("--metadata", type=Path, required=True)
    folder_importer = commands.add_parser("import-folder", help="Import a folder with a shared designs.json.")
    folder_importer.add_argument("--db", type=Path, required=True)
    folder_importer.add_argument("--folder", type=Path, default=Path("dataset"))
    args = parser.parse_args()
    try:
        if args.command == "init":
            with closing(open_database(args.db)) as connection:
                connection.executescript(SCHEMA)
            print(f"SQLite database ready at {args.db}")
        elif args.command == "import":
            run = ADAPTERS[args.adapter](args.source, args.metadata)
            added = insert_run(args.db, args.adapter, run)
            print(f"Imported {run.run_id} into {run.dataset}" if added else f"Already imported {run.run_id}")
        else:
            added = insert_runs(args.db, "touchstone", read_folder(args.folder))
            print(f"Imported {added} new runs from {args.folder} into {args.db}")
    except (OSError, sqlite3.Error, ValueError, KeyError, TypeError, NotImplementedError) as error:
        parser.exit(1, f"Database error: {error}\n")


if __name__ == "__main__":
    main()
