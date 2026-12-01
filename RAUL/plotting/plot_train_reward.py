#!/usr/bin/env python3
"""Plot train (and optional test) reward from epoch_metrics.csv or TensorBoard."""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def parse_args(argv=None):
    p = argparse.ArgumentParser(description="Plot RAUL train/test reward curves.")
    p.add_argument(
        "--csv",
        default="",
        help="epoch_metrics.csv (preferred: raw train+test).",
    )
    p.add_argument(
        "--tb_dir",
        default="",
        help="Optional TensorBoard dir (fallback if --csv missing).",
    )
    p.add_argument("--output", required=True)
    p.add_argument(
        "--window",
        type=int,
        default=1,
        help="Moving average only in TB mode; CSV uses raw values.",
    )
    p.add_argument("--title", default=None)
    p.add_argument(
        "--train_only",
        action="store_true",
        help="CSV mode: plot train_reward only (no TST curves).",
    )
    return p.parse_args(argv)


def load_from_csv(path: Path):
    rows = list(csv.DictReader(path.open(encoding="utf-8")))
    pre = next((r for r in rows if r.get("phase") == "pre_train"), None)
    epochs = [r for r in rows if r.get("phase") == "epoch"]

    steps_train, train_rew = [], []
    steps_test, test_rew, test_std = [], [], []

    if pre and pre.get("test_reward"):
        steps_test.append(int(float(pre["env_step"] or 0)))
        test_rew.append(float(pre["test_reward"]))
        test_std.append(float(pre["test_reward_std"] or 0))

    for r in epochs:
        st = int(float(r["env_step"]))
        if r.get("train_reward"):
            steps_train.append(st)
            train_rew.append(float(r["train_reward"]))
        if r.get("test_reward"):
            steps_test.append(st)
            test_rew.append(float(r["test_reward"]))
            test_std.append(float(r.get("test_reward_std") or 0))

    return (
        np.asarray(steps_train),
        np.asarray(train_rew),
        np.asarray(steps_test),
        np.asarray(test_rew),
        np.asarray(test_std),
    )


def _moving_average(values: np.ndarray, window: int) -> np.ndarray:
    if window <= 1 or len(values) == 0:
        return values
    kernel = np.ones(window, dtype=np.float64) / window
    return np.convolve(values, kernel, mode="valid")


def _load_tb_train_reward(tb_dir: Path):
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

    ea = EventAccumulator(str(tb_dir))
    ea.Reload()
    tags = ea.Tags().get("scalars", [])
    tag = "train/reward" if "train/reward" in tags else None
    if tag is None:
        raise SystemExit(f"No train/reward scalar in {tb_dir}; available={tags}")
    events = ea.Scalars(tag)
    steps = np.asarray([e.step for e in events], dtype=np.int64)
    values = np.asarray([e.value for e in events], dtype=np.float64)
    return steps, values


def main(argv=None) -> int:
    args = parse_args(argv)
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)

    csv_path = Path(args.csv) if args.csv else None
    if csv_path and csv_path.is_file():
        st_tr, tr, st_te, te, te_std = load_from_csv(csv_path)
        train_only = bool(args.train_only)
        title = args.title or (
            "RL Training: Train Reward (epoch metrics, raw)"
            if train_only
            else "RL Training: Train & Test Reward (epoch metrics, raw)"
        )

        fig, ax = plt.subplots(figsize=(10, 5.5))
        ax.plot(
            st_tr, tr,
            color="#1565C0", linewidth=2.2, marker="o", markersize=5,
            label="Train reward (epoch)",
        )
        if not train_only:
            ax.plot(
                st_te, te,
                color="#C62828", linewidth=2.0, marker="s", markersize=4,
                label="Test reward (epoch)",
            )
            if len(te) and len(te_std) == len(te):
                ax.fill_between(
                    st_te, te - te_std, te + te_std,
                    color="#C62828", alpha=0.12, label="Test ±1 std",
                )
        ax.axhline(0.0, color="#9E9E9E", linewidth=0.8, linestyle="--", alpha=0.8)
        ax.set_xlabel("Step", fontsize=12)
        ax.set_ylabel("Reward", fontsize=12)
        ax.set_title(title, fontsize=13)
        ax.legend(loc="lower right", fontsize=9)
        ax.grid(True, alpha=0.35)
        ax.set_xlim(left=0)
        fig.patch.set_facecolor("white")
        ax.set_facecolor("white")
        plt.tight_layout()
        plt.savefig(str(out), dpi=300, bbox_inches="tight", facecolor="white")
        plt.close(fig)
        extra = f"train_n={len(tr)}" + ("" if train_only else f" test_n={len(te)}")
        print(f"OK (CSV raw): {out}  {extra}")
        return 0

    if not args.tb_dir:
        print("Error: provide --csv or --tb_dir", file=sys.stderr)
        return 1

    steps, values = _load_tb_train_reward(Path(args.tb_dir))
    w = max(1, args.window)
    if w <= 1:
        plotted_steps, plotted = steps, values
    else:
        plotted = _moving_average(values, w)
        plotted_steps = steps[w - 1 :]
    title = args.title or (
        "RL Training: Train Reward (raw)" if w <= 1
        else f"RL Training: Train Reward Moving Average (Window={w})"
    )
    fig, ax = plt.subplots(figsize=(10, 5.5))
    ax.plot(
        plotted_steps, plotted, color="#1565C0", linewidth=2.0, marker="o", markersize=4,
        label="train/reward" + ("" if w <= 1 else f" MA({w})"),
    )
    ax.set_xlabel("Step")
    ax.set_ylabel("Reward")
    ax.set_title(title)
    ax.legend(loc="upper left")
    ax.grid(True, alpha=0.35)
    ax.set_xlim(left=0)
    plt.tight_layout()
    plt.savefig(str(out), dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"OK (TB train): {out}  n={len(plotted_steps)} window={w}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
