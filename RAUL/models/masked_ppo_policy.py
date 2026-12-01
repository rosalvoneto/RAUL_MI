"""
Masked PPO policy + small training helpers used by train_molecular_refinement.

Lives under Models/ (policy / actor-critic layer). Call sites must pass
logger/paths explicitly (no reliance on train-script globals).
"""

from __future__ import annotations

import os
from datetime import datetime

import torch
from tianshou.data import Batch
from tianshou.policy import PPOPolicy

from RAUL.models.action_masking import apply_logits_action_mask


def categorical_dist(logits: torch.Tensor):
    """Build a categorical distribution over discrete actions."""
    return torch.distributions.Categorical(logits=logits)


def init_weights(m):
    """Xavier-uniform init for Linear layers."""
    if isinstance(m, torch.nn.Linear):
        torch.nn.init.xavier_uniform_(m.weight)
        torch.nn.init.constant_(m.bias, 0)


class MaskedPPOPolicy(PPOPolicy):
    """
    PPOPolicy that applies env action_mask (info["action_mask"]) to logits
    BEFORE building the categorical distribution.

    Controlled by attribute use_action_mask (default True = legacy behavior):
      - True: if mask is not None, apply -1e9 penalty to invalid actions
      - False: ignore the mask (unrestricted PPO)

    Expects:
      - action_mask shape (batch, n_actions) or (n_actions,)
      - values 0/1 for invalid/valid actions
    """

    def forward(self, batch: Batch, state=None, **kwargs) -> Batch:
        # Actor logits
        logits, actor_state = self.actor(batch.obs, state=state)

        # Apply mask if present AND use_action_mask is enabled
        mask = batch.info.get("action_mask", None)
        logits = apply_logits_action_mask(
            logits,
            mask,
            use_action_mask=bool(getattr(self, "use_action_mask", True)),
        )

        # Distribution from already-masked logits
        dist = self.dist_fn(logits)

        if self._deterministic_eval and not self.training:
            act = logits.argmax(dim=-1)
        else:
            act = dist.sample()

        # Critic on the original observation
        value = self.critic(batch.obs)

        return Batch(
            logits=logits,
            act=act,
            state=actor_state,
            value=value,
            dist=dist,
        )


def make_save_best_fn(best_path: str, logger):
    """Return Tianshou save_best_fn that writes ``best_path`` and logs the event."""

    def save_best_fn(policy):
        logger.info(
            f"Salvando melhor policy em: {best_path} às "
            f"{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}"
        )
        torch.save(policy.state_dict(), best_path)

    return save_best_fn


def make_save_checkpoint_fn(policy_ref, log_path_ref, train_envs_ref, logger):
    """Return a callback that checkpoints the policy every epoch.

    Also appends per-environment action counts to a CSV file.
    """

    def save_checkpoint_fn(epoch, env_step, gradient_step):
        path = f"{log_path_ref}/policy_epoch_{epoch}.pth"
        torch.save(policy_ref.state_dict(), path)
        # Access envs via DummyVectorEnv.get_env_attr (Tianshou uses .workers, not .envs)
        csv_path = f"{log_path_ref}/action_counts_TRAIN.csv"
        try:
            file_exists = os.path.exists(csv_path)
            with open(csv_path, "a", encoding="utf-8", newline="") as f:
                if not file_exists:
                    header = (
                        ["smiles", "logp", "heavy_atoms", "equal_count"]
                        + [f"E{i}" for i in range(0, 6)]
                        + [f"A{i}" for i in range(1, 13)]
                    )
                    f.write(",".join(header) + "\n")

                if hasattr(train_envs_ref, "get_env_attr"):
                    methods = train_envs_ref.get_env_attr("get_action_count_str")
                    for i, method in enumerate(methods):
                        if not callable(method):
                            continue
                        try:
                            line = method()
                            if isinstance(line, str) and line.strip():
                                f.write(line.strip() + "\n")
                        except Exception as e:
                            logger.warning(f"Env {i} get_action_count_str: {e}")
        except Exception as e:
            logger.warning(f"Falha ao salvar action_counts.csv: {e}")
        return path

    return save_checkpoint_fn
