"""DrugExEnvironment multiobjetivo para C1+SA (sem Tanimoto por lead no treino).

No RL, Tanimoto vs lead específico não é natural (DrugEx gera de novo, sem lead
de episódio). Treinamos com LogP∈[2,3], QED≥0.75 e SA≤4; o Tanimoto vs lead
é aplicado na avaliação por molécula do TST (scripts/05_eval_tst_fold1.py).
"""

from __future__ import annotations

from typing import Any

from drugex.training.environment import DrugExEnvironment
from drugex.training.rewards import WeightedSum
from drugex.training.scorers.modifiers import ClippedScore, SmoothHump
from drugex.training.scorers.properties import Property


def build_c1_sa_environment(
    *,
    logp_min: float = 2.0,
    logp_max: float = 3.0,
    qed_threshold: float = 0.75,
    sa_max: float = 4.0,
    logp_sigma: float = 0.5,
    qed_lower_x: float | None = None,
    desired_thresholds: list[float] | tuple[float, ...] | None = None,
) -> DrugExEnvironment:
    # LogP: hump suave centrada na banda [2,3]
    logp = Property(
        "logP",
        modifier=SmoothHump(lower_x=logp_min, upper_x=logp_max, sigma=logp_sigma),
    )
    # QED: sobe até o limiar e satura
    qed_lo = qed_lower_x if qed_lower_x is not None else max(0.0, qed_threshold - 0.35)
    qed = Property(
        "QED",
        modifier=ClippedScore(lower_x=qed_lo, upper_x=qed_threshold),
    )
    # SA: menor é melhor; ClippedScore inverte (upper baixo = score alto)
    sa = Property(
        "SA",
        modifier=ClippedScore(lower_x=sa_max + 3.0, upper_x=sa_max),
    )

    scorers = [logp, qed, sa]
    # thresholds sobre scores já modificados ∈ ~[0,1]
    if desired_thresholds is None:
        thresholds = [0.5, 0.5, 0.5]
    else:
        thresholds = [float(x) for x in desired_thresholds]
        if len(thresholds) != 3:
            raise ValueError("desired_thresholds deve ter 3 valores (LogP, QED, SA)")
    return DrugExEnvironment(
        scorers, thresholds, reward_scheme=WeightedSum()
    )


def env_kwargs_from_cfg(cfg: dict[str, Any], section: str = "graph") -> dict[str, Any]:
    """Lê critérios + knobs de RL (sigma/thresholds) do YAML."""
    from src.config import cfg_get

    raw = cfg_get(cfg, section, "reinforce", "desired_thresholds", default=None)
    return {
        "logp_min": cfg_get(cfg, "criteria", "logp_min", default=2.0),
        "logp_max": cfg_get(cfg, "criteria", "logp_max", default=3.0),
        "qed_threshold": cfg_get(cfg, "criteria", "qed", default=0.75),
        "sa_max": cfg_get(cfg, "criteria", "sa_max", default=4.0),
        "logp_sigma": cfg_get(cfg, section, "reinforce", "logp_sigma", default=0.5),
        "qed_lower_x": cfg_get(cfg, section, "reinforce", "qed_lower_x", default=None),
        "desired_thresholds": raw,
    }
