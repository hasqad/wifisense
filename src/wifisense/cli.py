"""Command line interface.

    wifisense simulate --scenario breathing --duration 60 --out data/breathing.npz
    wifisense info data/breathing.npz
    wifisense plot data/breathing.npz --out plots/breathing.png
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

from .csi import CSIRecording
from .simulator import SCENARIOS, SimConfig, simulate


def _cmd_simulate(args: argparse.Namespace) -> int:
    cfg = SimConfig(
        duration=args.duration,
        sample_rate=args.rate,
        breathing_bpm=args.bpm,
        snr_db=args.snr,
        seed=args.seed,
    )
    rec = simulate(args.scenario, cfg)
    path = rec.save(args.out)
    print(f"saved {rec.n_frames} frames x {rec.n_subcarriers} subcarriers ({rec.duration:.1f} s) to {path}")
    return 0


def _cmd_info(args: argparse.Namespace) -> int:
    rec = CSIRecording.load(args.file)
    print(f"file:         {args.file}")
    print(f"frames:       {rec.n_frames}")
    print(f"subcarriers:  {rec.n_subcarriers}")
    print(f"duration:     {rec.duration:.2f} s")
    print(f"sample rate:  {rec.sample_rate:.1f} Hz")
    print(f"source:       {rec.meta.get('source', 'unknown')}")
    for seg in rec.meta.get("segments", []):
        print(f"  {seg['start']:6.1f}s to {seg['end']:6.1f}s  {seg['state']}")
    return 0


def _cmd_plot(args: argparse.Namespace) -> int:
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib is needed for plotting: pip install -e '.[plot]'", file=sys.stderr)
        return 1

    rec = CSIRecording.load(args.file)
    amp = rec.amplitude
    t = rec.timestamps

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(11, 7), sharex=True, layout="constrained")
    im = ax1.imshow(
        amp.T, aspect="auto", origin="lower", extent=[t[0], t[-1], 0, rec.n_subcarriers], cmap="viridis"
    )
    ax1.set_ylabel("subcarrier")
    ax1.set_title(f"CSI amplitude: {rec.meta.get('scenario', Path(args.file).stem)}")
    fig.colorbar(im, ax=[ax1, ax2], label="amplitude", shrink=0.5, anchor=(0.0, 1.0))

    for sc in (5, rec.n_subcarriers // 2, rec.n_subcarriers - 6):
        ax2.plot(t, amp[:, sc], lw=0.8, label=f"subcarrier {sc}")
    for seg in rec.meta.get("segments", []):
        ax2.axvline(seg["start"], color="grey", ls=":", lw=1)
        ax2.text(seg["start"] + 0.3, ax2.get_ylim()[1], seg["state"], va="top", fontsize=9, color="grey")
    ax2.set_xlabel("time (s)")
    ax2.set_ylabel("amplitude")
    ax2.legend(loc="lower right", fontsize=8)

    out = Path(args.out or Path(args.file).with_suffix(".png"))
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=120)
    print(f"saved plot to {out}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="wifisense", description="WiFi CSI sensing toolkit")
    sub = p.add_subparsers(dest="command", required=True)

    s = sub.add_parser("simulate", help="generate a synthetic CSI recording")
    s.add_argument("--scenario", choices=SCENARIOS, default="breathing")
    s.add_argument("--duration", type=float, default=60.0, help="seconds")
    s.add_argument("--rate", type=float, default=100.0, help="frames per second")
    s.add_argument("--bpm", type=float, default=15.0, help="breathing rate")
    s.add_argument("--snr", type=float, default=25.0, help="signal to noise ratio in dB")
    s.add_argument("--seed", type=int, default=None)
    s.add_argument("--out", required=True)
    s.set_defaults(func=_cmd_simulate)

    i = sub.add_parser("info", help="print a summary of a recording")
    i.add_argument("file")
    i.set_defaults(func=_cmd_info)

    pl = sub.add_parser("plot", help="plot amplitude heatmap and a few subcarriers")
    pl.add_argument("file")
    pl.add_argument("--out")
    pl.set_defaults(func=_cmd_plot)
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    np.set_printoptions(precision=3, suppress=True)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
