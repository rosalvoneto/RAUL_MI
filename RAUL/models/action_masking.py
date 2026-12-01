"""
Aplicação de action_mask nos logits da policy (PPO mascarado).

Comportamento legado (antes de use_action_mask): se mask is not None, aplica.
Com use_action_mask=True (default): idêntico ao legado.
Com use_action_mask=False: ignora a máscara e devolve logits inalterados.
"""

from __future__ import annotations

import torch


def apply_logits_action_mask(
    logits: torch.Tensor,
    mask,
    use_action_mask: bool = True,
) -> torch.Tensor:
    """
    Penaliza logits de ações inválidas (mask==0) com -1e9.

    Args:
        logits: tensor (B, A) ou (A,)
        mask: array/tensor 0/1 compatível, ou None
        use_action_mask: se False, retorna logits sem alteração

    Returns:
        logits (possivelmente mascarados). Não modifica o tensor de entrada
        quando a máscara não é aplicada; quando aplica, retorna novo tensor.
    """
    if mask is None or not use_action_mask:
        return logits

    mask_t = torch.as_tensor(mask, device=logits.device, dtype=torch.float32)

    if mask_t.ndim == 1:
        mask_t = mask_t.unsqueeze(0).expand_as(logits)
    elif mask_t.shape != logits.shape:
        mask_t = mask_t.expand_as(logits)

    # Máscara toda zero: libera todas (mesmo fallback do código legado)
    invalid_rows = mask_t.sum(dim=-1) == 0
    if invalid_rows.any():
        mask_t = mask_t.clone()
        mask_t[invalid_rows] = 1.0

    return logits + (1.0 - mask_t) * (-1e9)
