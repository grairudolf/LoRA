from dataclasses import dataclass
from typing import Iterable, List

import torch
import torch.nn as nn


@dataclass
class LoRAConfig:
    r: int
    alpha: float
    dropout: float
    target_modules: List[str]


class LoRALinear(nn.Module):
    """From-scratch LoRA for a nn.Linear layer."""

    def __init__(self, base: nn.Linear, r: int, alpha: float, dropout: float) -> None:
        super().__init__()
        if r <= 0:
            raise ValueError("LoRA rank r must be > 0")
        self.base = base
        self.r = r
        self.scaling = alpha / r
        self.dropout = nn.Dropout(p=dropout)

        self.lora_a = nn.Parameter(torch.zeros(r, base.in_features))
        self.lora_b = nn.Parameter(torch.zeros(base.out_features, r))

        nn.init.kaiming_uniform_(self.lora_a, a=5**0.5)
        nn.init.zeros_(self.lora_b)

        self.base.weight.requires_grad = False
        if self.base.bias is not None:
            self.base.bias.requires_grad = False

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        base_out = self.base(x)
        lora_out = (self.dropout(x) @ self.lora_a.t()) @ self.lora_b.t()
        return base_out + self.scaling * lora_out


def _set_module(root: nn.Module, path: str, new_module: nn.Module) -> None:
    parts = path.split(".")
    parent = root
    for p in parts[:-1]:
        parent = getattr(parent, p)
    setattr(parent, parts[-1], new_module)


def inject_lora(model: nn.Module, cfg: LoRAConfig) -> List[str]:
    replaced = []
    for name, module in list(model.named_modules()):
        if not isinstance(module, nn.Linear):
            continue
        if not any(tag in name for tag in cfg.target_modules):
            continue
        _set_module(
            model,
            name,
            LoRALinear(module, r=cfg.r, alpha=cfg.alpha, dropout=cfg.dropout),
        )
        replaced.append(name)
    if not replaced:
        raise RuntimeError(
            f"No modules were LoRA-injected. Check target module patterns: {cfg.target_modules}"
        )
    return replaced


def mark_only_lora_as_trainable(model: nn.Module) -> None:
    for p in model.parameters():
        p.requires_grad = False
    for module in model.modules():
        if isinstance(module, LoRALinear):
            module.lora_a.requires_grad = True
            module.lora_b.requires_grad = True


def count_parameters(params: Iterable[torch.nn.Parameter]) -> int:
    return int(sum(p.numel() for p in params))
