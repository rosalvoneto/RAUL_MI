"""Força SequenceRNN / SequenceExplorer a usar CPU.

DrugEx 3.4.x (SequenceRNN.attachToGPUs) assume CUDA mesmo sem GPU.
Este patch é aplicado em runtime nos nossos scripts; não altera o pacote instalado.
"""

from __future__ import annotations

import torch
from drugex.training.explorers.sequence_explorer import SequenceExplorer
from drugex.training.generators.sequence_rnn import SequenceRNN


def patch_drugex_cpu() -> None:
    def _attach_rnn(self, gpus):
        self.device = torch.device("cpu")
        self.to(self.device)
        self.gpus = (gpus[0],) if gpus else (0,)

    def _attach_explorer(self, gpus):
        if hasattr(self, "agent") and self.agent is not None:
            self.agent.attachToGPUs(gpus)
        if hasattr(self, "mutate") and self.mutate is not None:
            self.mutate.attachToGPUs(gpus)
        if hasattr(self, "crover") and self.crover is not None:
            self.crover.attachToGPUs(gpus)
        self.device = torch.device("cpu")
        self.gpus = (gpus[0],) if gpus else (0,)

    SequenceRNN.attachToGPUs = _attach_rnn  # type: ignore[method-assign]
    SequenceExplorer.attachToGPUs = _attach_explorer  # type: ignore[method-assign]
