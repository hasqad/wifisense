"""Physics based CSI simulator.

Lets us build and test the whole pipeline before any ESP32 hardware exists.

Model
-----
For each subcarrier frequency f the channel is a sum of propagation paths:

    H(f, t) = sum_k a_k * exp(-j 2 pi f tau_k)          static paths (walls, furniture)
            + a_h * exp(-j 2 pi f d_h(t) / c)          path reflected off a person
            + noise

A person changes the length d_h(t) of their reflected path. Walking changes it
by metres, breathing changes it by roughly a centimetre (chest moves about 5 mm,
and the signal travels there and back). Both show up as patterns in the CSI.

On top of that we add the impairments real WiFi chips produce, so the later
signal processing is forced to deal with them:
  * a random common phase offset per frame (carrier frequency offset)
  * a random linear phase slope per frame (sampling time offset)
  * small per frame gain jumps (automatic gain control)
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np

from .csi import CSIRecording

C = 299_792_458.0  # speed of light, m/s

# 802.11n HT20 data subcarriers: indices -26..-1 and 1..26 (52 in total)
SUBCARRIER_INDICES = np.concatenate([np.arange(-26, 0), np.arange(1, 27)])
SUBCARRIER_SPACING_HZ = 312_500.0

SCENARIOS = ("empty", "walking", "breathing", "enter_and_sit")


@dataclass
class SimConfig:
    duration: float = 60.0  # seconds
    sample_rate: float = 100.0  # frames per second
    center_freq_hz: float = 2.437e9  # WiFi channel 6
    n_static_paths: int = 6
    human_reflection: float = 0.12  # strength of the body path relative to the static paths
    breathing_bpm: float = 15.0
    chest_displacement_m: float = 0.005
    walk_speed_mps: float = 0.8
    snr_db: float = 25.0
    agc_jitter: float = 0.02
    hardware_impairments: bool = True
    seed: int | None = None


def _subcarrier_freqs(cfg: SimConfig) -> np.ndarray:
    return cfg.center_freq_hz + SUBCARRIER_INDICES * SUBCARRIER_SPACING_HZ


def _static_channel(cfg: SimConfig, freqs: np.ndarray, rng: np.random.Generator, n: int) -> np.ndarray:
    """Room multipath that does not move, plus a very slow drift (temperature, doors etc.)."""
    delays = rng.uniform(10e-9, 80e-9, cfg.n_static_paths)
    gains = rng.rayleigh(1.0, cfg.n_static_paths) / np.sqrt(cfg.n_static_paths)
    gains[0] *= 2.0  # one strong line of sight path
    h = (gains[:, None] * np.exp(-2j * np.pi * freqs[None, :] * delays[:, None])).sum(axis=0)

    t = np.arange(n) / cfg.sample_rate
    drift = 1.0 + 0.01 * np.sin(2 * np.pi * t / rng.uniform(120, 300) + rng.uniform(0, 2 * np.pi))
    return drift[:, None] * h[None, :]


def _walking_path(cfg: SimConfig, rng: np.random.Generator, n: int) -> np.ndarray:
    """Path length of a person wandering around the room (bounded random walk)."""
    dt = 1.0 / cfg.sample_rate
    pos = np.empty(n)
    pos[0] = rng.uniform(3.0, 8.0)
    v = cfg.walk_speed_mps * rng.choice([-1.0, 1.0])
    for i in range(1, n):
        if rng.random() < 0.3 * dt:  # turns around now and then
            v = -v
        v += rng.normal(0, 0.5) * dt
        v = float(np.clip(v, -1.5 * cfg.walk_speed_mps, 1.5 * cfg.walk_speed_mps))
        pos[i] = pos[i - 1] + v * dt
        if not 2.0 < pos[i] < 10.0:
            v = -v
            pos[i] = np.clip(pos[i], 2.0, 10.0)
    return pos


def _breathing_path(cfg: SimConfig, rng: np.random.Generator, n: int, base: float) -> np.ndarray:
    """Path length of a person sitting still and breathing, with natural rate variation."""
    t = np.arange(n) / cfg.sample_rate
    f_b = cfg.breathing_bpm / 60.0
    rate_wobble = 1.0 + 0.05 * np.sin(2 * np.pi * t / 40.0 + rng.uniform(0, 2 * np.pi))
    phase = 2 * np.pi * np.cumsum(f_b * rate_wobble) / cfg.sample_rate
    # chest moves out and back, signal goes there and back, so the path changes by 2x
    return base + 2 * cfg.chest_displacement_m * np.sin(phase)


def _human_term(freqs: np.ndarray, path_len: np.ndarray, strength: float) -> np.ndarray:
    # amplitude falls off with distance, normalised so a person at 5 m has `strength`
    amp = strength * (5.0 / np.maximum(path_len, 1.0))
    return amp[:, None] * np.exp(-2j * np.pi * freqs[None, :] * path_len[:, None] / C)


def _segments(scenario: str, duration: float) -> list[dict]:
    if scenario == "enter_and_sit":
        a, b = duration * 0.3, duration * 0.5
        return [
            {"start": 0.0, "end": a, "state": "empty"},
            {"start": a, "end": b, "state": "walking"},
            {"start": b, "end": duration, "state": "breathing"},
        ]
    return [{"start": 0.0, "end": duration, "state": scenario}]


def simulate(scenario: str = "breathing", config: SimConfig | None = None) -> CSIRecording:
    """Generate a synthetic CSI recording for one of SCENARIOS."""
    if scenario not in SCENARIOS:
        raise ValueError(f"unknown scenario {scenario!r}, choose from {SCENARIOS}")
    cfg = config or SimConfig()
    rng = np.random.default_rng(cfg.seed)

    n = int(round(cfg.duration * cfg.sample_rate))
    t = np.arange(n) / cfg.sample_rate
    freqs = _subcarrier_freqs(cfg)

    h = _static_channel(cfg, freqs, rng, n)

    segments = _segments(scenario, cfg.duration)
    walk = _walking_path(cfg, rng, n)
    for seg in segments:
        mask = (t >= seg["start"]) & (t < seg["end"])
        if not mask.any() or seg["state"] == "empty":
            continue
        if seg["state"] == "walking":
            path = walk[mask]
        else:  # breathing: sit down where the walk ended (or at a random spot)
            idx = np.flatnonzero(mask)[0]
            base = walk[idx - 1] if idx > 0 else rng.uniform(3.0, 8.0)
            path = _breathing_path(cfg, rng, mask.sum(), base)
        h[mask] += _human_term(freqs, path, cfg.human_reflection)

    # thermal noise
    sig_power = np.mean(np.abs(h) ** 2)
    noise_std = np.sqrt(sig_power / 10 ** (cfg.snr_db / 10) / 2)
    h = h + noise_std * (rng.standard_normal(h.shape) + 1j * rng.standard_normal(h.shape))

    if cfg.hardware_impairments:
        cpo = rng.uniform(-np.pi, np.pi, n)  # common phase offset per frame
        sto = rng.normal(0, 0.05, n)  # linear phase slope per frame (rad per subcarrier index)
        h = h * np.exp(1j * (cpo[:, None] + sto[:, None] * SUBCARRIER_INDICES[None, :]))
        h = h * (1.0 + cfg.agc_jitter * rng.standard_normal(n))[:, None]

    meta = {
        "source": "simulator",
        "scenario": scenario,
        "segments": segments,
        "subcarrier_indices": SUBCARRIER_INDICES.tolist(),
        "config": asdict(cfg),
    }
    return CSIRecording(timestamps=t, csi=h, meta=meta)
