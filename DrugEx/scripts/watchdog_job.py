#!/usr/bin/env python3
"""Mata estágios DrugEx presos: tempo de parede ou log parado (stall).

Uso:
  python scripts/watchdog_job.py --parent-pid PID --log /path/to/log
"""

from __future__ import annotations

import argparse
import os
import signal
import sys
import time
from pathlib import Path

STAGE_KEYS = (
    ("13_eval_frag_conditioned.py", "eval_s", 960),
    ("12_reinforce_graph.py", "rl_s", 720),
    ("11_finetune_graph.py", "ft_s", 900),
    ("10_preprocess_graph.py", "preprocess_s", 180),
    ("04_plot_graph_curves.py", "plot_s", 60),
)


def _cmdline(pid: int) -> str:
    try:
        raw = Path(f"/proc/{pid}/cmdline").read_bytes()
    except (FileNotFoundError, PermissionError):
        return ""
    return raw.replace(b"\x00", b" ").decode("utf-8", "replace")


def _etime_s(pid: int) -> float | None:
    try:
        start = Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[-1].split()[19]
        ticks = os.sysconf("SC_CLK_TCK")
        btime = int(next(l.split()[1] for l in open("/proc/stat") if l.startswith("btime")))
        return time.time() - (btime + int(start) / ticks)
    except (FileNotFoundError, PermissionError, IndexError, ValueError, StopIteration):
        return None


def _children(root: int) -> list[int]:
    found: set[int] = set()
    stack = [root]
    while stack:
        ppid = stack.pop()
        try:
            for p in Path("/proc").iterdir():
                if not p.name.isdigit():
                    continue
                pid = int(p.name)
                if pid in found or pid == root:
                    continue
                try:
                    status = (p / "status").read_text()
                except (FileNotFoundError, PermissionError):
                    continue
                for line in status.splitlines():
                    if line.startswith("PPid:"):
                        if int(line.split()[1]) == ppid:
                            found.add(pid)
                            stack.append(pid)
                        break
        except FileNotFoundError:
            break
    return sorted(found)


def _stage_of(cmd: str) -> tuple[str, str, int] | None:
    for script, key, default in STAGE_KEYS:
        if script in cmd:
            return script, key, default
    return None


def _kill_tree(pid: int, reason: str, script: str) -> None:
    print(f'WATCHDOG_KILL {{"pid":{pid},"script":"{script}","reason":"{reason}"}}', flush=True)
    try:
        os.killpg(pid, signal.SIGTERM)
    except Exception:
        try:
            os.kill(pid, signal.SIGTERM)
        except ProcessLookupError:
            return
    time.sleep(5)
    try:
        os.killpg(pid, signal.SIGKILL)
    except Exception:
        try:
            os.kill(pid, signal.SIGKILL)
        except ProcessLookupError:
            pass


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--parent-pid", type=int, required=True)
    ap.add_argument("--log", type=Path, default=None)
    ap.add_argument("--interval", type=float, default=5.0)
    ap.add_argument("--stall-s", type=int, default=90)
    ap.add_argument("--ft-s", type=int, default=900)
    ap.add_argument("--rl-s", type=int, default=720)
    ap.add_argument("--eval-s", type=int, default=960)
    ap.add_argument("--preprocess-s", type=int, default=180)
    ap.add_argument("--plot-s", type=int, default=60)
    args = ap.parse_args()
    walls = {
        "ft_s": args.ft_s,
        "rl_s": args.rl_s,
        "eval_s": args.eval_s,
        "preprocess_s": args.preprocess_s,
        "plot_s": args.plot_s,
    }

    last_size = -1
    last_change = time.time()
    last_tick = 0.0
    print(
        f"WATCHDOG_START parent={args.parent_pid} stall={args.stall_s}s "
        f"ft={args.ft_s}s rl={args.rl_s}s eval={args.eval_s}s",
        flush=True,
    )
    while True:
        if not Path(f"/proc/{args.parent_pid}").exists():
            print("WATCHDOG_EXIT parent gone", flush=True)
            return 0
        if args.log is not None and args.log.is_file():
            size = args.log.stat().st_size
            if size != last_size:
                last_size = size
                last_change = time.time()
        stalled = time.time() - last_change
        for pid in _children(args.parent_pid):
            cmd = _cmdline(pid)
            info = _stage_of(cmd)
            if info is None:
                continue
            script, key, default = info
            etime = _etime_s(pid) or 0.0
            wall = walls.get(key, default)
            if etime > wall:
                _kill_tree(pid, f"wall>{wall}s etime={etime:.0f}s", script)
                last_change = time.time()
                break
            stall_lim = args.stall_s
            if "13_eval" in script:
                stall_lim = max(stall_lim, 120)
            if args.log is not None and stalled > stall_lim and etime > stall_lim:
                _kill_tree(pid, f"stall>{stall_lim}s etime={etime:.0f}s", script)
                last_change = time.time()
                break
        if time.time() - last_tick >= 30:
            last_tick = time.time()
            print(
                f"WATCHDOG_TICK parent={args.parent_pid} stall_s={stalled:.0f} alive=1",
                flush=True,
            )
        time.sleep(args.interval)


if __name__ == "__main__":
    sys.exit(main())
