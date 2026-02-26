from typing import Dict, List, Tuple

import torch.nn as nn
from transformers import AutoModelForSequenceClassification

from models.lora import LoRAConfig, count_parameters, inject_lora, mark_only_lora_as_trainable


def _unfreeze_classification_head(model: nn.Module) -> List[str]:
    trainable = []
    head_markers = ("classifier", "pre_classifier", "score", "qa_outputs")
    for name, param in model.named_parameters():
        if any(marker in name for marker in head_markers):
            param.requires_grad = True
            trainable.append(name)
    return trainable


def build_model(
    model_name: str,
    num_labels: int,
    mode: str,
    lora_cfg: Dict,
) -> Tuple[nn.Module, Dict]:
    model = AutoModelForSequenceClassification.from_pretrained(
        model_name,
        num_labels=num_labels,
    )

    replaced = []
    if mode == "full_finetune":
        for p in model.parameters():
            p.requires_grad = True
    elif mode == "frozen_backbone":
        for p in model.parameters():
            p.requires_grad = False
        _unfreeze_classification_head(model)
    elif mode == "lora":
        replaced = inject_lora(
            model,
            LoRAConfig(
                r=int(lora_cfg["r"]),
                alpha=float(lora_cfg["alpha"]),
                dropout=float(lora_cfg["dropout"]),
                target_modules=list(lora_cfg["target_modules"]),
            ),
        )
        mark_only_lora_as_trainable(model)
        _unfreeze_classification_head(model)
    else:
        raise ValueError(f"Unsupported mode: {mode}")

    trainable = count_parameters(p for p in model.parameters() if p.requires_grad)
    total = count_parameters(model.parameters())
    summary = {
        "mode": mode,
        "trainable_params": trainable,
        "total_params": total,
        "trainable_pct": 100.0 * trainable / total,
        "lora_replaced_modules": replaced,
    }
    return model, summary
