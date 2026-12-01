"""
train.py — Masked-PPO training for evolutionary mutation refinement.

Success: LogP ∈ [2, 3] ∧ QED ≥ 0.75 ∧ Tanimoto ≥ 0.70 ∧ SA ≤ 4.0

Serial DummyVectorEnv (1 process). Defaults: ZINC Small scaffold-split fold1.
"""

from __future__ import annotations

import os

os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

from rdkit import RDLogger

RDLogger.DisableLog("rdApp.*")

import argparse
import csv
import inspect
import json
import logging
import random
import subprocess
import sys
import time
from pathlib import Path

import gymnasium as gym
import numpy as np
import torch
from rdkit import RDLogger
from tianshou.data import Collector, VectorReplayBuffer
from tianshou.env import DummyVectorEnv
from tianshou.trainer import OnpolicyTrainer
from tianshou.utils.net.common import ActorCritic, Net
from tianshou.utils.net.discrete import Actor, Critic
from torch.utils.tensorboard import SummaryWriter

# Match MolecularRefinementEnv: mute rdApp valence/kekulize/deprecation spam on stderr
RDLogger.DisableLog("rdApp.*")
RDLogger.DisableLog("rdkit.*")

torch.set_num_threads(1)

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from RAUL.env.evolutionary_mutation_refinement_env import (
    MAX_ACTIONS,
    OBS_DIM,
    EvolutionaryMutationRefinementEnv,
)
from RAUL.models.custom_logger import CustomLogger
from RAUL.models.masked_ppo_policy import (
    MaskedPPOPolicy,
    categorical_dist,
    init_weights,
    make_save_best_fn,
)
from RAUL.smiles_utils import getSmilesFromFile

_DEFAULT_TRN = (
    _REPO_ROOT / "datasets/zinc_small/Zinc_Small_TRN_fold1.csv"
)
_DEFAULT_TST = (
    _REPO_ROOT / "datasets/zinc_small/Zinc_Small_TST_fold1.csv"
)
_DEFAULT_OUT = _REPO_ROOT / "RAUL" / "results" / "zinc_small_fold1"


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def _git(*args: str) -> str:
    try:
        return subprocess.check_output(
            ["git", *args], cwd=str(_REPO_ROOT), stderr=subprocess.DEVNULL
        ).decode().strip()
    except Exception as exc:
        return f"<git error: {exc}>"


def write_reproducibility(out_dir: Path, args: argparse.Namespace, meta: dict) -> None:
    run_info = {
        "git_head": _git("rev-parse", "HEAD"),
        "git_status_porcelain": _git("status", "--porcelain"),
        "git_branch": _git("rev-parse", "--abbrev-ref", "HEAD"),
        "python": sys.version,
        "argv": sys.argv,
        "args": vars(args),
        "meta": meta,
    }
    (out_dir / "run_info.json").write_text(
        json.dumps(run_info, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    snippets = [
        "# Reproducibility snapshot — EvolutionaryMutationRefinementEnv\n",
        inspect.getsource(EvolutionaryMutationRefinementEnv.step),
        inspect.getsource(EvolutionaryMutationRefinementEnv._successors),
        inspect.getsource(EvolutionaryMutationRefinementEnv._utility),
    ]
    (out_dir / "critical_source_snapshot.py").write_text(
        "\n\n".join(snippets), encoding="utf-8"
    )


def build_policy(
    hidden_sizes,
    lr,
    ent_coef,
    device,
    gamma: float = 0.99,
    use_action_mask: bool = True,
):
    net = Net(state_shape=(OBS_DIM,), hidden_sizes=hidden_sizes, device=device)
    actor = Actor(
        preprocess_net=net, action_shape=MAX_ACTIONS, device=device,
        softmax_output=False,
    ).to(device)
    critic = Critic(preprocess_net=net, device=device).to(device)
    actor_critic = ActorCritic(actor, critic)
    actor_critic.apply(init_weights)
    optim = torch.optim.Adam(actor_critic.parameters(), lr=lr)
    policy = MaskedPPOPolicy(
        actor=actor,
        critic=critic,
        optim=optim,
        dist_fn=categorical_dist,
        action_space=gym.spaces.Discrete(MAX_ACTIONS),
        action_scaling=False,
        ent_coef=ent_coef,
        discount_factor=gamma,
    )
    policy.use_action_mask = bool(use_action_mask)
    return policy


def parse_args(argv=None):
    p = argparse.ArgumentParser(
        description="RAUL Masked-PPO × evolutionary mutations × multi-property objective."
    )
    p.add_argument("--train_csv", default=str(_DEFAULT_TRN))
    p.add_argument("--test_csv", default=str(_DEFAULT_TST))
    p.add_argument("--n_train", type=int, default=0, help="0 = all TRN.")
    p.add_argument("--n_test", type=int, default=20, help="Test envs during training.")
    p.add_argument("--max_steps", type=int, default=10)
    p.add_argument("--hidden_sizes", type=int, nargs="+", default=[512, 256])
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--ent_coef", type=float, default=0.0005)
    p.add_argument("--gamma", type=float, default=0.9)
    p.add_argument("--step_cost", type=float, default=0.1)
    p.add_argument("--success_bonus", type=float, default=2.0)
    p.add_argument("--max_epoch", type=int, default=12)
    p.add_argument("--step_per_epoch_mult", type=int, default=10)
    p.add_argument("--step_per_collect_mult", type=int, default=5)
    p.add_argument("--repeat_per_collect", type=int, default=4)
    p.add_argument("--buffer_size_mult", type=int, default=50)
    p.add_argument("--batch_size", type=int, default=256)
    p.add_argument("--episode_per_test_mult", type=int, default=1)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument(
        "--use_action_mask",
        action=argparse.BooleanOptionalAction,
        default=True,
        help=(
            "If True (default), apply action_mask to logits (Masked). "
            "Use --no-use_action_mask for NoMask ablation."
        ),
    )
    p.add_argument("--output_dir", default=str(_DEFAULT_OUT))
    return p.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    set_seed(args.seed)
    device = "cpu"

    out_dir = Path(args.output_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    logger = logging.getLogger("raul")
    logger.setLevel(logging.INFO)
    logger.handlers = []
    fh = logging.FileHandler(out_dir / "train.log", mode="w", encoding="utf-8")
    fh.setFormatter(logging.Formatter("%(message)s"))
    logger.addHandler(fh)
    ch = logging.StreamHandler()
    ch.setFormatter(logging.Formatter("%(message)s"))
    logger.addHandler(ch)

    all_train = getSmilesFromFile(args.train_csv)
    all_test = getSmilesFromFile(args.test_csv)
    list_train = all_train if args.n_train <= 0 else all_train[: args.n_train]
    list_test = all_test[: args.n_test]
    if not list_train or not list_test:
        raise SystemExit("Empty train/test lists.")

    logger.info("=" * 72)
    logger.info("RAUL — Masked-PPO × evolutionary mutations × multi-property (LogP∧QED∧Tan∧SA≤4)")
    logger.info("=" * 72)
    logger.info(
        f"device={device} | train_envs={len(list_train)} test_envs={len(list_test)} "
        f"| vector=DummyVectorEnv (serial)"
    )
    logger.info(f"train_csv={args.train_csv}")
    logger.info(f"test_csv={args.test_csv}")
    logger.info(f"MAX_ACTIONS={MAX_ACTIONS} OBS_DIM={OBS_DIM} max_steps={args.max_steps}")
    mask_tag = "Masked" if args.use_action_mask else "NoMask"
    logger.info(f"use_action_mask={args.use_action_mask} ({mask_tag})")

    def make_env(smi, eval_mode):
        return lambda: EvolutionaryMutationRefinementEnv(
            smi, logger=None, eval_mode=eval_mode, max_steps=args.max_steps,
            step_cost=args.step_cost, success_bonus=args.success_bonus,
        )

    train_envs = DummyVectorEnv([make_env(s, False) for s in list_train])
    test_envs = DummyVectorEnv([make_env(s, True) for s in list_test])

    policy = build_policy(
        args.hidden_sizes,
        args.lr,
        args.ent_coef,
        device,
        gamma=args.gamma,
        use_action_mask=args.use_action_mask,
    )

    n_envs = len(train_envs)
    buffer_size = args.buffer_size_mult * n_envs
    step_per_collect = args.step_per_collect_mult * n_envs
    step_per_epoch = args.step_per_epoch_mult * n_envs
    episode_per_test = args.episode_per_test_mult * len(list_test)

    train_collector = Collector(policy, train_envs, VectorReplayBuffer(buffer_size, n_envs))
    test_collector = Collector(policy, test_envs)

    best_path = str(out_dir / "best_policy.pth")
    save_best_fn = make_save_best_fn(best_path, logger)

    logger.info(
        f"buffer={buffer_size} step_per_collect={step_per_collect} "
        f"step_per_epoch={step_per_epoch} max_epoch={args.max_epoch} "
        f"batch={args.batch_size} repeat={args.repeat_per_collect} "
        f"episode_per_test={episode_per_test}"
    )

    tb_dir = out_dir / "tb"
    tb_dir.mkdir(parents=True, exist_ok=True)
    epoch_csv = out_dir / "epoch_metrics.csv"
    writer = SummaryWriter(str(tb_dir))
    tb_logger = CustomLogger(writer, logger, csv_path=str(epoch_csv))

    meta = {
        "objective": "LogP[2,3] QED>=0.75 Tan>=0.70 SA<=4",
        "obs_dim": OBS_DIM,
        "max_actions": MAX_ACTIONS,
        "hidden_sizes": args.hidden_sizes,
        "max_steps": args.max_steps,
        "gamma": args.gamma,
        "step_cost": args.step_cost,
        "success_bonus": args.success_bonus,
        "use_action_mask": bool(args.use_action_mask),
        "mask_tag": mask_tag,
        "n_train": len(list_train),
        "n_test": len(list_test),
        "vector_env": "DummyVectorEnv",
        "train_csv": args.train_csv,
        "test_csv": args.test_csv,
        "best_policy_path": best_path,
        "tensorboard_dir": str(tb_dir),
        "epoch_metrics_csv": str(epoch_csv),
    }
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    write_reproducibility(out_dir, args, meta)

    def train_fn(epoch: int, env_step: int) -> None:
        logger.info(f"EPOCH_START {epoch} env_step={env_step}")

    def test_fn(epoch: int, env_step: int) -> None:
        logger.info(f"EPOCH_END {epoch} env_step={env_step}")

    logger.info(f"TensorBoard: {tb_dir} | epoch CSV: {epoch_csv}")

    t0 = time.time()
    try:
        result = OnpolicyTrainer(
            policy=policy,
            batch_size=args.batch_size,
            train_collector=train_collector,
            test_collector=test_collector,
            max_epoch=args.max_epoch,
            step_per_epoch=step_per_epoch,
            repeat_per_collect=args.repeat_per_collect,
            episode_per_test=episode_per_test,
            step_per_collect=step_per_collect,
            stop_fn=None,
            train_fn=train_fn,
            test_fn=test_fn,
            save_best_fn=save_best_fn,
            logger=tb_logger,
        ).run()
    finally:
        writer.flush()
        writer.close()
    dur = time.time() - t0

    torch.save(policy.state_dict(), str(out_dir / "last_policy.pth"))

    logger.info("-" * 72)
    logger.info(f"Training finished in {dur:.1f}s")
    try:
        logger.info(f"best_reward={result['best_reward']:.4f}")
    except Exception:
        logger.info(f"result keys: {list(result.keys())}")
    logger.info(f"best policy: {best_path}")
    logger.info(f"TensorBoard logdir: {tb_dir}")

    with open(out_dir / "list_train.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["smiles"])
        for s in list_train:
            w.writerow([s])
    with open(out_dir / "list_test.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["smiles"])
        for s in list_test:
            w.writerow([s])


if __name__ == "__main__":
    main()
