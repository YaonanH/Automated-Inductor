"""Audit the 90 GHz EMX archive, prepare SQLite, and train the inductor MLP."""

import argparse
from collections import defaultdict
from contextlib import closing
from decimal import Decimal
from hashlib import sha256
import json
from pathlib import Path
import re
import sqlite3
from tempfile import TemporaryDirectory

import numpy as np

from adapters import read_s2p
from dataset import S_COLUMNS, SPLITS


TARGET_HZ = 90e9
CASE_IDS = range(1, 257)
FEATURES = ("width_m", "din_m", "frequency_hz")
FILENAME = re.compile(
    r"ind_grid90g(?P<case>\d{3})(?:_retry(?P<attempt>\d+))?"
    r"_w(?P<width>\d+(?:[p.]\d+)?)u_din(?P<din>\d+(?:[p.]\d+)?)u\.s2p", re.IGNORECASE,
)


def split_by_case():
    # Freeze assignments against the full grid so retries and late arrivals cannot move a case.
    ordered = np.random.RandomState(42).permutation(list(CASE_IDS)).tolist()
    return {case: split for split, cases in zip(SPLITS, (ordered[:192], ordered[192:224], ordered[224:]))
            for case in cases}


def grid_dimensions(case_id):
    row, col = divmod(case_id - 1, 16)
    return Decimal(f"{6 + 4 * col / 15:.2f}"), Decimal(f"{80 + 40 * row / 15:.2f}")


def scan_archive(folder, selections):
    records = []
    available = defaultdict(list)
    geometry_files = defaultdict(list)
    present = set()
    splits = split_by_case()

    for path in sorted(folder.iterdir(), key=lambda item: item.name.lower()):
        if not path.is_file() or path.suffix.lower() != ".s2p":
            continue
        record = dict(source_filename=path.name, case_id=None, width_um=None, din_um=None, attempt=None,
                      frequency_points=None, frequency_min_hz=None, frequency_max_hz=None, at_90_ghz=None)
        records.append(record)
        match = FILENAME.fullmatch(path.name)
        if match is None:
            record.update(status="unrecognized_filename")
            continue
        case = int(match["case"])
        width, din = (Decimal(match[name].lower().replace("p", ".")) for name in ("width", "din"))
        record.update(case_id=case, width_um=float(width), din_um=float(din),
                      attempt=int(match["attempt"] or 0))
        geometry_files[width, din].append(path.name)
        if case not in CASE_IDS:
            record.update(status="case_out_of_range")
            continue
        present.add(case)
        record["split"] = splits[case]
        if (width, din) != grid_dimensions(case):
            record.update(status="geometry_mismatch", expected_um=[float(v) for v in grid_dimensions(case)])
            continue
        try:
            frequency, s, zref, source_hash = read_s2p(path)
        except (OSError, ValueError) as error:
            record.update(status="malformed", reason=str(error))
            continue
        covers = frequency[0] <= TARGET_HZ <= frequency[-1]
        at_target = "exact" if np.any(frequency == TARGET_HZ) else ("bracketed" if covers else "outside")
        record.update(frequency_points=len(frequency), frequency_min_hz=float(frequency[0]),
                      frequency_max_hz=float(frequency[-1]), at_90_ghz=at_target, reference_ohm=zref,
                      sha256=source_hash)
        if zref != 50 or not covers:
            reason = "Expected a 50-ohm port reference." if zref != 50 else "Frequency sweep does not cover 90 GHz."
            record.update(status="invalid_sweep", reason=reason)
            continue
        available[case].append((record, frequency, s))

    selected = {}
    unresolved = []
    selection_errors = []
    for case in sorted(set(available) | set(selections)):
        candidates = sorted(available[case], key=lambda item: (item[0]["attempt"], item[0]["source_filename"]))
        requested = selections.get(case)
        if requested is not None:
            choice = next((sample for sample in candidates if sample[0]["source_filename"] == requested), None)
            if choice is None:
                selection_errors.append(f"Case {case}: {requested!r} is not a valid candidate.")
                for record, _, _ in candidates:
                    record.update(status="selection_invalid")
                continue
        else:
            choice = candidates[0]
            if any(not (np.array_equal(frequency, choice[1]) and np.array_equal(s, choice[2]))
                   for _, frequency, s in candidates[1:]):
                unresolved.append(case)
                for record, _, _ in candidates:
                    record.update(status="conflicting_duplicate")
                continue
        for sample in candidates:
            sample[0]["status"] = ("selected" if sample is choice else
                                   ("superseded" if requested is not None else "duplicate_identical"))
        selected[case] = choice

    grid_case = min(selected, default=None)
    mismatched = []
    if grid_case is not None:
        reference_grid = selected[grid_case][1]
        for case, (record, frequency, _) in selected.items():
            if not np.array_equal(frequency, reference_grid):
                record["status"] = "frequency_grid_mismatch"
                mismatched.append(case)

    manifest = {
        "target_frequency_hz": TARGET_HZ,
        "split_seed": 42,
        "expected_case_count": len(CASE_IDS),
        "archive_file_count": len(records),
        "usable_case_count": len(selected) - len(mismatched),
        "reference_grid_case_id": grid_case,
        "missing_case_ids": sorted(set(CASE_IDS) - present),
        "unusable_case_ids": sorted((present - set(selected)) | set(mismatched)),
        "conflicting_case_ids": unresolved,
        "grid_mismatch_case_ids": mismatched,
        "manual_selections": selections,
        "selection_errors": selection_errors,
        "duplicate_geometries": [dict(width_um=float(w), din_um=float(d), source_filenames=names)
                                 for (w, d), names in sorted(geometry_files.items()) if len(names) > 1],
        "split_counts": {split: sum(record["split"] == split and record["status"] == "selected"
                                   for record, _, _ in selected.values()) for split in SPLITS},
        "files": records,
    }
    return manifest, selected


def write_database(path, selected, manifest_hash):
    metadata = {"dataset": "emx_grid90", "technology": "cmos22fdsoi_rf/indp", "solver": "EMX",
                "port_order": ["1", "2"], "port_zref_ohm": [50.0, 50.0],
                "feature_names": list(FEATURES), "target_frequency_hz": TARGET_HZ,
                "manifest_sha256": manifest_hash}
    schema = f"""
    CREATE TABLE emx_metadata (value TEXT NOT NULL);
    CREATE TABLE emx_designs (
        run_id TEXT PRIMARY KEY NOT NULL, case_id INTEGER UNIQUE NOT NULL,
        width_um REAL NOT NULL, din_um REAL NOT NULL, split TEXT NOT NULL,
        attempt INTEGER NOT NULL, source_filename TEXT NOT NULL, sha256 TEXT NOT NULL,
        at_90_ghz TEXT NOT NULL
    );
    CREATE TABLE s_parameters (
        run_id TEXT NOT NULL REFERENCES emx_designs(run_id), frequency_hz REAL NOT NULL,
        {', '.join(f'{name} REAL NOT NULL' for name in S_COLUMNS)},
        PRIMARY KEY (run_id, frequency_hz)
    ) WITHOUT ROWID;
    """
    with TemporaryDirectory(dir=path.parent) as temp:
        staged = Path(temp) / path.name
        with closing(sqlite3.connect(staged)) as connection, connection:
            connection.execute("PRAGMA foreign_keys = ON")
            connection.executescript(schema)
            connection.execute("INSERT INTO emx_metadata VALUES (?)", (json.dumps(metadata),))
            for case, (record, frequency, s) in selected.items():
                run_id = f"emx/{case:03d}"
                connection.execute("INSERT INTO emx_designs VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                                   (run_id, case, record["width_um"], record["din_um"], record["split"],
                                    record["attempt"], record["source_filename"], record["sha256"], record["at_90_ghz"]))
                components = np.stack((s.real, s.imag), axis=-1).reshape(-1, 8)
                connection.executemany("INSERT INTO s_parameters VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                                       ((run_id, f, *row) for f, row in zip(frequency.tolist(), components.tolist())))
        staged.replace(path)


def load_training_data(path):
    data = {}
    with closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)) as connection:
        metadata = json.loads(connection.execute("SELECT value FROM emx_metadata").fetchone()[0])
        for split in SPLITS:
            rows = connection.execute(
                f"""SELECT d.width_um * 1e-6, d.din_um * 1e-6, s.frequency_hz, {', '.join(S_COLUMNS)}
                    FROM emx_designs AS d JOIN s_parameters AS s USING (run_id)
                    WHERE d.split = ? ORDER BY d.case_id, s.frequency_hz""", (split,),
            ).fetchall()
            if not rows:
                raise ValueError(f"No usable designs in the {split} split.")
            values = np.asarray(rows, dtype=np.float64)
            data[split] = values[:, :len(FEATURES)], values[:, len(FEATURES):]
    return data, metadata


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder", type=Path, default=Path("dataset"), help="Folder with the raw EMX .s2p archive.")
    parser.add_argument("--output-dir", type=Path, default=Path("emx_run"))
    parser.add_argument("--prepare-only", action="store_true", help="Audit and build SQLite without TensorFlow.")
    parser.add_argument("--allow-missing", action="store_true", help="Use a subset when some case IDs are absent.")
    parser.add_argument("--selections", type=Path, help="JSON mapping conflicting case IDs to reviewed filenames.")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--device", choices=("auto", "cpu", "gpu"), default="auto")
    args = parser.parse_args()
    try:
        selections = {}
        if args.selections:
            picks = json.loads(args.selections.read_text(encoding="utf-8-sig"))
            if not isinstance(picks, dict):
                raise ValueError("Selections must be a JSON object mapping case IDs to filenames.")
            selections = {int(case): filename for case, filename in picks.items()}
            if any(case not in CASE_IDS or not isinstance(name, str) or not name for case, name in selections.items()):
                raise ValueError("Selections must map case IDs 1–256 to filenames.")
        manifest, selected = scan_archive(args.folder, selections)
        args.output_dir.mkdir(parents=True, exist_ok=True)
        audit_path = args.output_dir / "manifest.json"
        manifest_bytes = (json.dumps(manifest, indent=2) + "\n").encode("utf-8")
        audit_path.write_bytes(manifest_bytes)
        print(f"Audit: {manifest['usable_case_count']}/256 usable cases. See {audit_path}", flush=True)
        if manifest["unusable_case_ids"] or manifest["selection_errors"]:
            raise ValueError("Resolve unusable cases or conflicting retries in the manifest before training.")
        if manifest["missing_case_ids"] and not args.allow_missing:
            raise ValueError("Some case IDs are absent. Review the manifest or use --allow-missing for a subset.")
        if not selected:
            raise ValueError("No valid EMX files were found.")

        db = args.output_dir / "emx.sqlite"
        write_database(db, selected, sha256(manifest_bytes).hexdigest())
        print(f"SQLite dataset: {db}", flush=True)
        if args.prepare_only:
            return

        from train_mlp import save_checkpoint, select_device, train_data

        data, metadata = load_training_data(db)
        model, checkpoint = train_data(data, metadata, args.epochs, args.batch_size, 42,
                                       select_device(args.device), args.output_dir / "plots")
        save_checkpoint(model, checkpoint, args.output_dir / "mlp.h5")
        metrics = checkpoint["metrics"]
        print(json.dumps({key: value for key, value in metrics.items() if key != "test_by_design"}, indent=2))
        print(f"Model: {args.output_dir / 'mlp.h5'}")
        print(f"Full test results: {args.output_dir / 'mlp.h5.json'}")
    except (ImportError, OSError, TypeError, ValueError, sqlite3.Error) as error:
        parser.exit(1, f"EMX handoff error: {error}\n")


if __name__ == "__main__":
    main()
