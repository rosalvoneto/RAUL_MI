#!/usr/bin/env python
"""Plot Graph Transformer FT/RL curves from DrugEx FileMonitor TSVs.

Espelha Reinvent4/scripts/04_plot_rl_curves.py e RAUL/plotting/plot_train_reward.py:
  - FT: loss_valid, valid_ratio (supervised)
  - RL: desired_ratio (critério early-stop), valid_ratio

Nota: desired_ratio é objetivo de treino (LogP/QED/SA), não taxa C1+SA no TST.

Examples
--------
  python scripts/04_plot_graph_curves.py --run-id zinc_fold1
  python scripts/04_plot_graph_curves.py --ft-tsv models/zinc_fold1_graph_FT_fit.tsv \\
      --rl-tsv models/zinc_fold1_graph_RL_fit.tsv --out results/zinc_fold1_graph_training.png
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

_DRUGEX = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_DRUGEX))

from src.config import add_config_arg, pick, resolve_config
from src.paths import add_run_id_arg, get_run_paths


def _read_tsv(path: Path) -> list[dict]:
    with path.open(newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh, delimiter="\t"))


def _float(row: dict, key: str) -> float | None:
    if key not in row or row[key] in ("", "nan", "None"):
        return None
    try:
        return float(row[key])
    except (TypeError, ValueError):
        return None


def plot_curves(
    ft_rows: list[dict],
    rl_rows: list[dict],
    out: Path,
    title: str,
    dpi: int,
) -> None:
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError as e:
        raise SystemExit("matplotlib é necessário: conda install matplotlib") from e

    n_panels = int(bool(ft_rows)) + int(bool(rl_rows))
    if n_panels == 0:
        raise SystemExit("Nenhuma série FT/RL para plotar")

    fig, axes = plt.subplots(
        1, n_panels, figsize=(7.2 * n_panels, 4.2), squeeze=False
    )
    ax_idx = 0

    if ft_rows:
        ax = axes[0, ax_idx]
        ax_idx += 1
        ep = [_float(r, "Epoch") for r in ft_rows]
        lv = [_float(r, "loss_valid") for r in ft_rows]
        vr = [_float(r, "valid_ratio") for r in ft_rows]
        xs = [e for e in ep if e is not None]
        ft_xy = [
            (e, v)
            for e, v in zip(ep, lv)
            if e is not None and v is not None
        ]
        if xs and ft_xy:
            ax.plot(
                [e for e, _ in ft_xy],
                [v for _, v in ft_xy],
                color="#1f4e79",
                lw=1.8,
                label="loss_valid",
            )
            best_e, best_v = min(ft_xy, key=lambda t: t[1])
            ax.scatter(
                [best_e],
                [best_v],
                color="#c62828",
                s=42,
                zorder=5,
                label=f"melhor val (ép. {int(best_e)})",
            )
            ax.axvline(best_e, color="#c62828", ls=":", lw=1.0, alpha=0.7)
            ax.legend(loc="best", fontsize=8)
        ax.set_ylabel("loss_valid", color="#1f4e79")
        ax.set_xlabel("Epoch")
        ax.grid(True, alpha=0.3)
        if any(v is not None for v in vr):
            ax2 = ax.twinx()
            ax2.plot(
                [e for e, v in zip(ep, vr) if e is not None and v is not None],
                [v for e, v in zip(ep, vr) if e is not None and v is not None],
                color="#2e7d32",
                lw=1.4,
                ls="--",
                label="valid_ratio",
            )
            ax2.set_ylabel("valid_ratio", color="#2e7d32")
        ax.set_title("Graph FT")

    if rl_rows:
        ax = axes[0, ax_idx]
        ep = [_float(r, "Epoch") for r in rl_rows]
        dr = [_float(r, "desired_ratio") for r in rl_rows]
        vr = [_float(r, "valid_ratio") for r in rl_rows]
        rl_xy = [
            (e, v)
            for e, v in zip(ep, dr)
            if e is not None and v is not None
        ]
        ax.plot(
            [e for e, _ in rl_xy],
            [v for _, v in rl_xy],
            color="#1565C0",
            lw=1.8,
            marker="o",
            markersize=4,
            label="desired_ratio",
        )
        if len(rl_xy) >= 3:
            ys = [v for _, v in rl_xy]
            ma = []
            for i in range(len(ys)):
                lo = max(0, i - 1)
                hi = min(len(ys), i + 2)
                ma.append(sum(ys[lo:hi]) / (hi - lo))
            ax.plot(
                [e for e, _ in rl_xy],
                ma,
                color="#ef6c00",
                lw=1.6,
                ls="--",
                label="média móvel (3 ép.)",
            )
        best_from_tsv = None
        if rl_rows and "best_epoch" in rl_rows[-1]:
            best_from_tsv = _float(rl_rows[-1], "best_epoch")
        if rl_xy:
            if best_from_tsv is not None:
                match = [(e, v) for e, v in rl_xy if int(e) == int(best_from_tsv)]
                best_e, best_v = match[0] if match else max(rl_xy, key=lambda t: t[1])
            else:
                best_e, best_v = max(rl_xy, key=lambda t: t[1])
            ax.scatter(
                [best_e],
                [best_v],
                color="#c62828",
                s=48,
                zorder=5,
                label=f"checkpoint salvo (ép. {int(best_e)})",
            )
            ax.axvline(best_e, color="#c62828", ls=":", lw=1.0, alpha=0.7)
            ax.axhline(best_v, color="#1565C0", alpha=0.2, lw=0.8)
        ax.set_ylabel("desired_ratio")
        ax.set_xlabel("Epoch")
        ax.grid(True, alpha=0.3)
        if any(v is not None for v in vr):
            ax.plot(
                [e for e, v in zip(ep, vr) if e is not None and v is not None],
                [v for e, v in zip(ep, vr) if e is not None and v is not None],
                color="#757575",
                lw=1.2,
                ls=":",
                label="valid_ratio",
            )
        ax.legend(loc="best", fontsize=8)
        ax.set_title("Graph RL (LogP+QED+SA)")

    if title:
        fig.suptitle(title, fontsize=11, y=1.02)
    fig.tight_layout()
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=dpi, bbox_inches="tight")
    plt.close(fig)


def write_series_csv(
    path: Path,
    ft_rows: list[dict],
    rl_rows: list[dict],
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["phase", "epoch", "metric", "value"])
        for r in ft_rows:
            ep = _float(r, "Epoch")
            if ep is None:
                continue
            for k in ("loss_train", "loss_valid", "valid_ratio", "accurate_ratio"):
                v = _float(r, k)
                if v is not None:
                    w.writerow(["ft", int(ep), k, v])
        for r in rl_rows:
            ep = _float(r, "Epoch")
            if ep is None:
                continue
            for k in (
                "desired_ratio",
                "valid_ratio",
                "accurate_ratio",
                "unique_ratio",
                "avg_amean",
                "avg_gmean",
                "loss_train",
            ):
                v = _float(r, k)
                if v is not None:
                    w.writerow(["rl", int(ep), k, v])


def main() -> None:
    ap = argparse.ArgumentParser(description="Plot DrugEx Graph FT/RL training curves.")
    add_run_id_arg(ap)
    ap.add_argument("--ft-tsv", type=Path, default=None)
    ap.add_argument("--rl-tsv", type=Path, default=None)
    add_config_arg(ap)
    ap.add_argument(
        "--frag-mode",
        type=str,
        default=None,
        help="Pasta de resultados (default: graph.eval.frag_mode no YAML)",
    )
    ap.add_argument(
        "--out",
        type=Path,
        default=None,
        help="PNG de saída (default: results/<run_id>_graph_rl_fragcond_<frag_mode>/graph_training_curves.png)",
    )
    ap.add_argument("--series-csv", type=Path, default=None)
    ap.add_argument("--title", type=str, default="")
    ap.add_argument("--dpi", type=int, default=200)
    args = ap.parse_args()

    rp = get_run_paths(args.run_id)
    cfg = resolve_config(args)
    frag_mode = pick(args.frag_mode, cfg, "graph", "eval", "frag_mode", default="murcko")
    ft_path = args.ft_tsv or Path(str(rp.graph_ft_prefix) + "_fit.tsv")
    rl_path = args.rl_tsv or Path(str(rp.graph_rl_prefix) + "_fit.tsv")
    out = args.out or (
        rp.graph_results_dir(tag="rl", frag_mode=frag_mode) / "graph_training_curves.png"
    )
    series = args.series_csv or out.with_suffix(".csv")

    ft_rows = _read_tsv(ft_path) if ft_path.is_file() else []
    rl_rows = _read_tsv(rl_path) if rl_path.is_file() else []
    if not ft_rows and not rl_rows:
        raise SystemExit(f"TSVs não encontrados: {ft_path}, {rl_path}")

    title = args.title or f"DrugEx Graph — {args.run_id}"
    plot_curves(ft_rows, rl_rows, out, title, args.dpi)
    write_series_csv(series, ft_rows, rl_rows)

    if rl_rows and "desired_ratio" in rl_rows[0]:
        dr = [_float(r, "desired_ratio") for r in rl_rows]
        dr_ok = [v for v in dr if v is not None]
        print(
            f"RL desired_ratio: {dr_ok[0]:.3f} → {dr_ok[-1]:.3f}  "
            f"(best={max(dr_ok):.3f})"
            if dr_ok
            else "RL: sem desired_ratio"
        )
    print(f"figure     = {out}")
    print(f"series_csv = {series}")


if __name__ == "__main__":
    main()
