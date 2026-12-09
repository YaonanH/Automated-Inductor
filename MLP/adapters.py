"""Translate simulator exports into the shared inductor simulation record."""

from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path
from typing import Callable, Dict, Tuple

import numpy as np


@dataclass(frozen=True)
class SimulationRun:
    run_id: str
    dataset: str
    split: str
    geometry: Tuple[float, float, float, float]  # turns, width, spacing, opening (m)
    frequency_hz: np.ndarray
    s: np.ndarray  # [frequency, outgoing port, incident port]
    technology: str
    solver: str
    port_order: Tuple[str, str]
    port_zref_ohm: Tuple[float, float]
    provenance: dict


Adapter = Callable[[Path, Path], SimulationRun]
FREQUENCY_MULTIPLIER = {"hz": 1, "khz": 1e3, "mhz": 1e6, "ghz": 1e9}


def read_s2p(source: Path) -> Tuple[np.ndarray, np.ndarray, float, str]:
    """Read a two-port Touchstone 1.x file and return frequency, S, Z0, and hash."""
    if source.suffix.lower() != ".s2p":
        raise ValueError("Expected a .s2p file.")
    raw = source.read_bytes()
    options = None
    tokens = []
    for line in raw.decode("utf-8-sig").splitlines():
        line = line.partition("!")[0].strip()
        if line.startswith("#"):
            if options is not None or tokens:
                raise ValueError("Expected one Touchstone option line before the data.")
            options = line[1:].lower().split()
        elif line.startswith("["):
            raise ValueError("Expected a Touchstone 1.x .s2p file.")
        elif line:
            tokens.extend(line.split())

    if options is None or len(options) != 5:
        raise ValueError("Expected an option line such as '# GHz S RI R 50'.")
    unit, parameter, encoding, reference_marker, reference = options
    if unit not in FREQUENCY_MULTIPLIER or parameter != "s" or reference_marker != "r":
        raise ValueError("Expected S-parameters with Hz, kHz, MHz or GHz and one real reference impedance.")
    if not tokens or len(tokens) % 9:
        raise ValueError("Each two-port sample must contain a frequency and four value pairs.")
    rows = np.array(tokens, dtype=np.float64).reshape(-1, 9)
    first, second = rows[:, 1::2], rows[:, 2::2]
    if encoding == "ri":
        pairs = first + 1j * second
    elif encoding in {"ma", "db"}:
        magnitude = first if encoding == "ma" else np.power(10.0, first / 20)
        pairs = magnitude * np.exp(1j * np.deg2rad(second))
    else:
        raise ValueError("Expected Touchstone value pairs in RI, MA, or DB format.")

    zref = float(reference)
    frequency_hz = rows[:, 0] * FREQUENCY_MULTIPLIER[unit]
    if not np.isfinite(rows).all() or not np.isfinite(pairs).all():
        raise ValueError("Touchstone values must be finite.")
    if (not np.isfinite(frequency_hz).all() or frequency_hz[0] < 0
            or np.any(np.diff(frequency_hz) <= 0)):
        raise ValueError("Frequencies must be finite, nonnegative, and strictly increasing.")
    if not np.isfinite(zref) or zref <= 0:
        raise ValueError("The reference impedance must be finite and positive.")
    # Touchstone 1.x two-port data is ordered S11, S21, S12, S22.
    s = pairs.reshape(-1, 2, 2).transpose(0, 2, 1)
    return frequency_hz, s, zref, sha256(raw).hexdigest()


def touchstone_run(source: Path, metadata: dict) -> SimulationRun:
    frequency_hz, s, zref, source_hash = read_s2p(source)
    geometry = metadata["geometry"]
    if not isinstance(metadata["port_order"], list):
        raise ValueError("port_order must be a JSON array in Touchstone port order.")
    if "port_zref_ohm" in metadata and tuple(metadata["port_zref_ohm"]) != (zref, zref):
        raise ValueError("The metadata reference impedances differ from the Touchstone file.")
    provenance = {
        **metadata["provenance"],
        "source_name": source.name,
        "source_sha256": source_hash,
    }
    return SimulationRun(
        run_id=metadata["run_id"],
        dataset=metadata["dataset"],
        split=metadata["split"],
        geometry=(geometry["turns"], geometry["width_um"] * 1e-6,
                  geometry["spacing_um"] * 1e-6, geometry["inner_opening_um"] * 1e-6),
        frequency_hz=frequency_hz,
        s=s,
        technology=metadata["technology"],
        solver=metadata["solver"],
        port_order=tuple(metadata["port_order"]),
        port_zref_ohm=(zref, zref),
        provenance=provenance,
    )


def read_touchstone(source: Path, metadata_path: Path) -> SimulationRun:
    metadata = json.loads(metadata_path.read_text(encoding="utf-8-sig"))
    return touchstone_run(source, metadata)


def read_virtuoso(source: Path, metadata_path: Path) -> SimulationRun:
    """Add a Virtuoso/Spectre export reader here."""
    raise NotImplementedError("The Virtuoso adapter is a stub. Implement read_virtuoso in adapters.py.")


def read_custom(source: Path, metadata_path: Path) -> SimulationRun:
    """Add a reader for a different simulation tool here."""
    raise NotImplementedError("The custom adapter is a stub. Implement read_custom in adapters.py.")


ADAPTERS: Dict[str, Adapter] = {
    "touchstone": read_touchstone,
    "virtuoso": read_virtuoso,
    "custom": read_custom,
}
