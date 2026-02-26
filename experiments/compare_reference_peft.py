import argparse
import json

from peft import LoraConfig as PeftLoraConfig
from peft import get_peft_model
from transformers import AutoModelForSequenceClassification

from trainer.train import load_config


def count_trainable(model) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True, type=str)
    args = parser.parse_args()

    cfg = load_config(args.config)
    model = AutoModelForSequenceClassification.from_pretrained(
        cfg["model"]["name"],
        num_labels=2 if cfg["data"]["name"] == "sst2" else 4,
    )

    peft_cfg = PeftLoraConfig(
        r=int(cfg["lora"]["r"]),
        lora_alpha=int(cfg["lora"]["alpha"]),
        lora_dropout=float(cfg["lora"]["dropout"]),
        target_modules=list(cfg["lora"]["target_modules"]),
        bias="none",
        task_type="SEQ_CLS",
    )
    peft_model = get_peft_model(model, peft_cfg)

    print(
        json.dumps(
            {
                "reference_trainable_params": count_trainable(peft_model),
                "note": "Use this to compare trainable parameter scale with from-scratch LoRA.",
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
