"""Seleção de device (GPU se disponível) sem alterar o pacote DrugEx."""

from __future__ import annotations

import torch


def resolve_gpus(prefer_gpu: bool = True) -> tuple[int, ...]:
    if prefer_gpu and torch.cuda.is_available():
        return (0,)
    return (0,)  # DrugEx ainda espera tupla; CPU fallback via DEFAULT_DEVICE


def device_label() -> str:
    if torch.cuda.is_available():
        return f"cuda:{torch.cuda.get_device_name(0)}"
    return "cpu"
