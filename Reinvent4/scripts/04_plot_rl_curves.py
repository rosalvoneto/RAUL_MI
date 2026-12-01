#!/usr/bin/env python
"""Plot REINVENT4 staged-learning (RL) curves from a train log and/or summary CSV.

Generic CLI — no project imports. Copy this file to any REINVENT4 experiment.

The plotted Score is the REINVENT RL objective (mean batch score), not C1+SA.
Agent NLL typically *rises* under DAP as the policy leaves the prior.

Examples
--------
  python 04_plot_rl_curves.py --log logs/dopamine_fold1_train.log \\
      --out results/dopamine_fold1/rl_training_curves.png

  python 04_plot_rl_curves.py --csv results/dopamine_fold1/train_1.csv \\
      --out curves.png --title "Mol2Mol RL (Dopamine fold1)"
"""

from __future__ import annotations

import argparse
import csv
import re
import sys
from collections import defaultdict
from pathlib import Path

LOG_RE = re.compile(
    r"Score:\s*([0-9.]+)\s+Agent NLL:\s*([0-9.]+)\s+Valid:\s*([0-9.]+)\s*%\s+Step:\s*(\d+)",
    re.IGNORECASE,
)


def parse_log(path: Path) -> list[dict]:
    rows: list[dict] = []
    text = path.read_text(encoding="utf-8", errors="replace")
    for m in LOG_RE.finditer(text):
        score, nll, valid, step = m.groups()
        rows.append(
            {
                "step": int(step),
                "score": float(score),
                "agent_nll": float(nll),
                "valid_pct": float(valid),
            }
        )
    # keep last occurrence per step (in case of restarts)
    by_step: dict[int, dict] = {}
    for r in rows:
        by_step[r["step"]] = r
    return [by_step[k] for k in sorted(by_step)]


def parse_csv(path: Path) -> list[dict]:
    """Aggregate REINVENT summary CSV (one row per sampled SMILES) by step."""
    acc: dict[int, dict] = defaultdict(
        lambda: {"score": [], "nll": [], "valid": []}
    )
    with path.open(newline="", encoding="utf-8", errors="replace") as fh:
        reader = csv.DictReader(fh)
        if not reader.fieldnames or "step" not in {c.lower() for c in reader.fieldnames}:
            raise SystemExit(f"CSV sem coluna 'step': {path}")
        fields = {c.lower(): c for c in reader.fieldnames}
        step_k = fields["step"]
        score_k = fields.get("score")
        agent_k = fields.get("agent")
        state_k = fields.get("smiles_state")
        if score_k is None:
            raise SystemExit(f"CSV sem coluna 'Score': {path}")
        for row in reader:
            try:
                step = int(float(row[step_k]))
            except (TypeError, ValueError):
                continue
            try:
                acc[step]["score"].append(float(row[score_k]))
            except (TypeError, ValueError):
                continue
            if agent_k:
                try:
                    acc[step]["nll"].append(float(row[agent_k]))
                except (TypeError, ValueError):
                    pass
            if state_k:
                raw = (row.get(state_k) or "").strip()
                acc[step]["valid"].append(1.0 if raw in {"1", "VALID", "valid"} else 0.0)
    out = []
    for step in sorted(acc):
        sc = acc[step]["score"]
        if not sc:
            continue
        nlls = acc[step]["nll"]
        valids = acc[step]["valid"]
        out.append(
            {
                "step": step,
                "score": sum(sc) / len(sc),
                "agent_nll": (sum(nlls) / len(nlls)) if nlls else float("nan"),
                "valid_pct": (100.0 * sum(valids) / len(valids)) if valids else float("nan"),
            }
        )
    return out


def write_series_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=["step", "score", "agent_nll", "valid_pct"])
        w.writeheader()
        w.writerows(rows)


def plot(rows: list[dict], out: Path, title: str, show_nll: bool, dpi: int) -> None:
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError as e:
        raise SystemExit("matplotlib é necessário: pip install matplotlib") from e

    steps = [r["step"] for r in rows]
    score = [r["score"] for r in rows]
    valid_frac = [r["valid_pct"] / 100.0 for r in rows]
    nll = [r["agent_nll"] for r in rows]
    has_nll = show_nll and any(v == v for v in nll)  # not NaN
    has_valid = any(v == v for v in valid_frac)

    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    ax.plot(steps, score, color="#1f4e79", lw=1.8, label="Mean RL score")
    if has_valid:
        ax.plot(
            steps,
            valid_frac,
            color="#2e7d32",
            lw=1.4,
            ls="--",
            label="Valid (fraction)",
        )
    ax.set_xlabel("RL step")
    ax.set_ylabel("Score / validity (0–1)")
    ax.set_ylim(0.0, 1.05)
    ax.grid(True, alpha=0.3)

    handles, labels = ax.get_legend_handles_labels()
    if has_nll:
        ax_nll = ax.twinx()
        ax_nll.plot(steps, nll, color="#b71c1c", lw=1.3, ls=":", label="Agent NLL")
        ax_nll.set_ylabel("Agent NLL", color="#b71c1c")
        ax_nll.tick_params(axis="y", labelcolor="#b71c1c")
        h2, l2 = ax_nll.get_legend_handles_labels()
        handles += h2
        labels += l2

    fig.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 1.02),
        ncol=3,
        frameon=False,
        fontsize=9,
    )
    if title:
        ax.set_title(title)
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.92))
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=dpi, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser(
        description="Plot REINVENT4 RL training curves (score, validity, agent NLL)."
    )
    ap.add_argument(
        "--log",
        type=Path,
        default=None,
        help="REINVENT train log (lines: Score: … Agent NLL: … Valid: … Step:)",
    )
    ap.add_argument(
        "--csv",
        type=Path,
        default=None,
        help="REINVENT summary CSV (train_1.csv); used if --log missing or empty",
    )
    ap.add_argument("--out", type=Path, required=True, help="Output PNG (or PDF)")
    ap.add_argument(
        "--series-csv",
        type=Path,
        default=None,
        help="Optional CSV of extracted per-step series (default: same stem as --out)",
    )
    ap.add_argument(
        "--title",
        type=str,
        default="",
        help="Optional figure title (default: none; put notes in the caption)",
    )
    ap.add_argument("--dpi", type=int, default=200)
    ap.add_argument("--no-nll", action="store_true", help="Hide Agent NLL (2nd axis)")
    args = ap.parse_args()

    if args.log is None and args.csv is None:
        raise SystemExit("Passe --log e/ou --csv")

    rows: list[dict] = []
    source = ""
    if args.log is not None:
        if not args.log.is_file():
            raise SystemExit(f"Log não encontrado: {args.log}")
        rows = parse_log(args.log)
        source = str(args.log)
    if not rows and args.csv is not None:
        if not args.csv.is_file():
            raise SystemExit(f"CSV não encontrado: {args.csv}")
        rows = parse_csv(args.csv)
        source = str(args.csv)
    if not rows:
        raise SystemExit("Nenhum step extraído do log/CSV")

    series = args.series_csv
    if series is None:
        series = args.out.with_suffix(".csv")
    write_series_csv(series, rows)
    plot(rows, args.out, args.title, show_nll=not args.no_nll, dpi=args.dpi)

    n = len(rows)
    s0, s1 = rows[0]["score"], rows[-1]["score"]
    print(f"source     = {source}")
    print(f"steps      = {n} ({rows[0]['step']}–{rows[-1]['step']})")
    print(f"score      = {s0:.3f} → {s1:.3f}")
    print(f"figure     = {args.out}")
    print(f"series_csv = {series}")


if __name__ == "__main__":
    main()
    sys.exit(0)
