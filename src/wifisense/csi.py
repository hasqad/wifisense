"""Core data model for CSI recordings.

A recording is a matrix of complex channel values with shape
(n_frames, n_subcarriers), plus timestamps and metadata. The same format is
used for simulated data now and for real ESP32 data later, so every later
stage (filters, detectors, dashboard) only has to understand this one type.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np


@dataclass
class CSIRecording:
    timestamps: np.ndarray  # shape (n_frames,), seconds
    csi: np.ndarray  # shape (n_frames, n_subcarriers), complex64
    meta: dict = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.timestamps = np.asarray(self.timestamps, dtype=np.float64)
        self.csi = np.asarray(self.csi, dtype=np.complex64)
        if self.csi.ndim != 2:
            raise ValueError(f"csi must be 2D (frames, subcarriers), got shape {self.csi.shape}")
        if self.timestamps.shape[0] != self.csi.shape[0]:
            raise ValueError("timestamps and csi must have the same number of frames")

    @property
    def n_frames(self) -> int:
        return self.csi.shape[0]

    @property
    def n_subcarriers(self) -> int:
        return self.csi.shape[1]

    @property
    def sample_rate(self) -> float:
        """Average frames per second, estimated from the timestamps."""
        if self.n_frames < 2:
            return float("nan")
        return (self.n_frames - 1) / (self.timestamps[-1] - self.timestamps[0])

    @property
    def duration(self) -> float:
        return float(self.timestamps[-1] - self.timestamps[0]) if self.n_frames else 0.0

    @property
    def amplitude(self) -> np.ndarray:
        return np.abs(self.csi)

    @property
    def phase(self) -> np.ndarray:
        return np.angle(self.csi)

    def save(self, path: str | Path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            path,
            timestamps=self.timestamps,
            csi=self.csi,
            meta=np.array(json.dumps(self.meta)),
        )
        return path

    @classmethod
    def load(cls, path: str | Path) -> "CSIRecording":
        with np.load(path, allow_pickle=False) as data:
            meta = json.loads(str(data["meta"])) if "meta" in data else {}
            return cls(timestamps=data["timestamps"], csi=data["csi"], meta=meta)
