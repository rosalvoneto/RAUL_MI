#!/usr/bin/env python3
"""Figure 2 replacement: train_reward mean ± std across 5 CV folds (ZINC + Dopamine).

Standalone script — does not modify experiment artifacts or existing plotting code.
"""

from __future__ import annotations

import csv
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

_REPO = Path(__file__).resolve().parents[2]
RESULTS = _REPO / "RAUL" / "results"
OUT_DEFAULT = RESULTS / "fig2_convergence_meanstd.png"

FONT = "Liberation Sans"
FONT_SIZE = 8
DPI = 300

COLOR_ZINC = "#1565C0"
COLOR_DOPAMINE = "#EF6C00"


def _load_fold_rewards(prefix: str, n_folds: int = 5) -> tuple[np.ndarray, np.ndarray]:
    steps_ref: list[int] | None = None
    rewards: list[list[float]] = []
    for k in range(1, n_folds + 1):
        csv_path = RESULTS / f"{prefix}_fold{k}" / "epoch_metrics.csv"
        if not csv_path.is_file():
            raise FileNotFoundError(csv_path)
        rows = [r for r in csv.DictReader(csv_path.open(encoding="utf-8")) if r.get("phase") == "epoch"]
        steps = [int(float(r["env_step"])) for r in rows]
        rew = [float(r["train_reward"]) for r in rows]
        if steps_ref is None:
            steps_ref = steps
        elif steps != steps_ref:
            raise ValueError(
                f"{prefix} fold{k}: env_step sequence differs from fold1 — "
                "pointwise mean/std is invalid without resampling."
            )
        rewards.append(rew)
    assert steps_ref is not None
    return np.asarray(steps_ref, dtype=np.int64), np.asarray(rewards, dtype=np.float64)


def _verify_step_deltas(prefix: str, steps: np.ndarray, n_folds: int = 5) -> None:
    deltas = np.diff(steps)
    if len(set(deltas.tolist())) != 1:
        raise ValueError(f"{prefix}: non-uniform env_step increments across epochs: {deltas}")
    for k in range(1, n_folds + 1):
        rows = [
            r
            for r in csv.DictReader(
                (RESULTS / f"{prefix}_fold{k}" / "epoch_metrics.csv").open(encoding="utf-8")
            )
            if r.get("phase") == "epoch"
        ]
        collect = {int(float(r["train_collect_steps"])) for r in rows}
        if len(collect) != 1:
            raise ValueError(f"{prefix} fold{k}: inconsistent train_collect_steps per epoch: {collect}")


def _style_axis(ax: plt.Axes) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(False)
    ax.tick_params(labelsize=FONT_SIZE)
    ax.set_xlim(left=0)


def _plot_panel(
    ax: plt.Axes,
    steps: np.ndarray,
    mean: np.ndarray,
    std: np.ndarray,
    color: str,
    title: str,
) -> None:
    ax.plot(steps, mean, color=color, linewidth=1.4, zorder=3)
    ax.fill_between(steps, mean - std, mean + std, color=color, alpha=0.25, linewidth=0, zorder=2)
    ax.axhline(0.0, color="#9E9E9E", linewidth=0.6, linestyle="--", alpha=0.8, zorder=1)
    ax.set_title(title, fontsize=FONT_SIZE, pad=4)
    ax.set_xlabel("Step", fontsize=FONT_SIZE)
    ax.set_ylabel("Reward", fontsize=FONT_SIZE)
    _style_axis(ax)


def main(argv: list[str] | None = None) -> int:
    out = Path(argv[1]) if argv and len(argv) > 1 else OUT_DEFAULT
    out.parent.mkdir(parents=True, exist_ok=True)

    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": [FONT, "DejaVu Sans", "Arial"],
            "font.size": FONT_SIZE,
            "axes.labelsize": FONT_SIZE,
            "axes.titlesize": FONT_SIZE,
            "xtick.labelsize": FONT_SIZE,
            "ytick.labelsize": FONT_SIZE,
        }
    )

    datasets = [
        ("ZINC", "zinc_small", COLOR_ZINC),
        ("Dopamine", "dopamine", COLOR_DOPAMINE),
    ]
    series: list[tuple[str, np.ndarray, np.ndarray, np.ndarray]] = []

    for label, prefix, _ in datasets:
        steps, rewards = _load_fold_rewards(prefix)
        _verify_step_deltas(prefix, steps)
        mean = rewards.mean(axis=0)
        std = rewards.std(axis=0, ddof=1)
        series.append((label, steps, mean, std))
        print(f"[OK] {label}: identical env_step grid across 5 folds (n_epochs={len(steps)}, Δstep={int(np.diff(steps)[0])})")

    # A4 two-column width ≈ 17 cm
    width_in = 17.0 / 2.54
    height_in = 5.0 / 2.54
    fig, axes = plt.subplots(1, 2, figsize=(width_in, height_in), sharey=False)
    fig.patch.set_facecolor("white")

    for ax, (label, prefix, color), (_, steps, mean, std) in zip(axes, datasets, series):
        _plot_panel(ax, steps, mean, std, color, label)

    fig.tight_layout()
    fig.subplots_adjust(wspace=0.28)
    fig.savefig(str(out), dpi=DPI, bbox_inches="tight", facecolor="white", transparent=False)
    plt.close(fig)
    print(f"Saved: {out}")

    for label, _, mean, std in series:
        std_early = float(std[:2].mean())
        std_late = float(std[-2:].mean())
        pct = 100.0 * (1.0 - std_late / std_early) if std_early > 0 else float("nan")
        print(
            f"{label}: mean std (epochs 1–2)={std_early:.4f}; "
            f"mean std (epochs 11–12)={std_late:.4f}; narrowing={pct:.1f}%"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
