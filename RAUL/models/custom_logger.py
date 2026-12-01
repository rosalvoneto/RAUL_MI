"""
TensorBoard logger + per-epoch CSV metrics for later plotting.

Compatible with Tianshou's BaseLogger API:
    write(step_type: str, step: int, data: dict)
    log_train_data / log_update_data / log_test_data

CSV columns mirror the CMD epoch line / tqdm collect stats
(rew, len, n/ep, n/st, loss*, test_reward ± std, best_*).
The initial evaluation (before any training) is phase=pre_train, not epoch 1.
"""

from __future__ import annotations

import csv
import os
from numbers import Number
from typing import Any, Optional

try:
    from tianshou.utils.logger.tensorboard import TensorboardLogger
except ImportError:  # pragma: no cover
    from tianshou.utils.logger import TensorboardLogger


CSV_COLUMNS = [
    "phase",
    "epoch",
    "env_step",
    "train_reward",
    "train_length",
    "train_episodes",
    "train_collect_steps",
    "loss",
    "loss_clip",
    "loss_vf",
    "loss_ent",
    "test_reward",
    "test_reward_std",
    "test_length",
    "test_length_std",
    "best_reward",
    "best_reward_std",
    "best_epoch",
]


def _is_number(x: Any) -> bool:
    return isinstance(x, Number) and not isinstance(x, bool)


def _fmt(x: Any, decimals: int = 6) -> str:
    if not _is_number(x):
        return ""
    return f"{float(x):.{decimals}f}"


class CustomLogger(TensorboardLogger):
    """TensorBoard logger that appends one CSV row per test evaluation."""

    def __init__(self, writer, file_logger, csv_path: Optional[str] = None):
        super().__init__(writer)
        self.file_logger = file_logger
        self.csv_path = csv_path
        self.epoch_count = 0  # completed training epochs (excludes pre_train)
        self.current_epoch_metrics: dict = {}
        self.summary_printed = False
        self._csv_header_written = False
        self.best_reward: Optional[float] = None
        self.best_reward_std: Optional[float] = None
        self.best_epoch: Any = None  # "pre_train" or int

        if self.csv_path:
            parent = os.path.dirname(self.csv_path)
            if parent:
                os.makedirs(parent, exist_ok=True)

    def write(self, step_type: str, step: int, data: dict) -> None:
        # TensorBoard only — epoch CSV is driven from log_*_data overrides
        super().write(step_type, step, data)

    def log_train_data(self, collect_result: dict, step: int) -> None:
        # Keep latest collect stats for the epoch row (matches tqdm at epoch end)
        try:
            if collect_result.get("n/ep", 0) > 0:
                if self.summary_printed:
                    self.current_epoch_metrics = {}
                    self.summary_printed = False
                self.current_epoch_metrics["has_train"] = True
                self.current_epoch_metrics["reward"] = collect_result["rew"]
                self.current_epoch_metrics["len"] = collect_result["len"]
                self.current_epoch_metrics["n/ep"] = collect_result["n/ep"]
                self.current_epoch_metrics["n/st"] = collect_result.get("n/st")
                self.current_epoch_metrics["env_step"] = step
        except Exception as exc:  # noqa: BLE001
            print(f"[CustomLogger] train-metric stash failed (non-fatal): {exc}")
        super().log_train_data(collect_result, step)

    def log_update_data(self, update_result: dict, step: int) -> None:
        # Always stash latest losses for CSV; TB still respects update_interval
        try:
            for k, v in update_result.items():
                self.current_epoch_metrics[k] = v
        except Exception as exc:  # noqa: BLE001
            print(f"[CustomLogger] update-metric stash failed (non-fatal): {exc}")
        super().log_update_data(update_result, step)

    def log_test_data(self, collect_result: dict, step: int) -> None:
        super().log_test_data(collect_result, step)
        try:
            self.current_epoch_metrics["test_reward"] = collect_result["rew"]
            self.current_epoch_metrics["test_reward_std"] = collect_result["rew_std"]
            self.current_epoch_metrics["test_length"] = collect_result["len"]
            self.current_epoch_metrics["test_length_std"] = collect_result["len_std"]
            self.current_epoch_metrics["env_step"] = step
            if not self.summary_printed:
                self._emit_epoch_row()
                self.summary_printed = True
        except Exception as exc:  # noqa: BLE001 — never abort training for logging
            print(f"[CustomLogger] epoch CSV path failed (non-fatal): {exc}")

    def _emit_epoch_row(self) -> None:
        m = self.current_epoch_metrics
        has_train = bool(m.get("has_train"))

        if has_train:
            self.epoch_count += 1
            phase = "epoch"
            epoch_label: Any = self.epoch_count
        else:
            phase = "pre_train"
            epoch_label = ""

        test_rew = m.get("test_reward")
        test_std = m.get("test_reward_std")
        if _is_number(test_rew):
            if self.best_reward is None or float(test_rew) >= float(self.best_reward):
                self.best_reward = float(test_rew)
                self.best_reward_std = float(test_std) if _is_number(test_std) else None
                self.best_epoch = epoch_label if has_train else "pre_train"

        row = {
            "phase": phase,
            "epoch": epoch_label,
            "env_step": m.get("env_step", ""),
            "train_reward": _fmt(m.get("reward"), 4) if has_train else "",
            "train_length": _fmt(m.get("len"), 2) if has_train else "",
            "train_episodes": m.get("n/ep", "") if has_train else "",
            "train_collect_steps": m.get("n/st", "") if has_train else "",
            "loss": _fmt(m.get("loss"), 4) if has_train else "",
            "loss_clip": _fmt(m.get("loss/clip"), 4) if has_train else "",
            "loss_vf": _fmt(m.get("loss/vf"), 4) if has_train else "",
            "loss_ent": _fmt(m.get("loss/ent"), 4) if has_train else "",
            "test_reward": _fmt(test_rew, 6),
            "test_reward_std": _fmt(test_std, 6),
            "test_length": _fmt(m.get("test_length"), 2),
            "test_length_std": _fmt(m.get("test_length_std"), 4),
            "best_reward": _fmt(self.best_reward, 6),
            "best_reward_std": _fmt(self.best_reward_std, 6),
            "best_epoch": self.best_epoch if self.best_epoch is not None else "",
        }

        if self.csv_path:
            write_header = not self._csv_header_written or not os.path.exists(self.csv_path)
            with open(self.csv_path, "a", encoding="utf-8", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=CSV_COLUMNS)
                if write_header:
                    writer.writeheader()
                    self._csv_header_written = True
                writer.writerow(row)

        # Compact CMD-like line (also goes to dados_treino.log via file_logger)
        if has_train:
            prefix = f"Epoch #{epoch_label}"
        else:
            prefix = "Pre-train"
        parts = [
            f"{prefix}: test_reward: {_fmt(test_rew, 6)} ± {_fmt(test_std, 6)}",
            f"best_reward: {_fmt(self.best_reward, 6)} ± {_fmt(self.best_reward_std, 6)} "
            f"in #{self.best_epoch}",
        ]
        if has_train and _is_number(m.get("reward")):
            parts.append(f"train_rew: {float(m['reward']):.4f}")
        if has_train and _is_number(m.get("loss")):
            parts.append(f"loss: {float(m['loss']):.4f}")
        if has_train and m.get("n/ep") is not None:
            parts.append(f"n/ep: {m['n/ep']}")
        if has_train and m.get("n/st") is not None:
            parts.append(f"n/st: {m['n/st']}")
        line = ", ".join(parts)
        self.file_logger.info(line)
        if self.csv_path:
            self.file_logger.info(f"  (metrics CSV: {self.csv_path})")
