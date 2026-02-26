import argparse
import json
import os
import random
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Optional

import mlflow
import numpy as np
import torch
import yaml
from torch.optim import AdamW
from tqdm import tqdm
from transformers import get_linear_schedule_with_warmup

from data.datasets import create_dataloaders
from evaluation.metrics import classification_metrics
from models.modeling import build_model


def set_seed(seed: int, deterministic: bool = True) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    if deterministic:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        torch.use_deterministic_algorithms(True, warn_only=True)


class ExperimentLogger:
    def __init__(self, cfg: Dict[str, Any]) -> None:
        self.enabled = cfg["logging"]["backend"] == "mlflow"
        if not self.enabled:
            self.active_run = None
            return
        mlflow.set_tracking_uri(cfg["logging"].get("tracking_uri", "file:./mlruns"))
        mlflow.set_experiment(cfg["logging"]["experiment_name"])
        run_name = cfg["run_name"]
        self.active_run = mlflow.start_run(run_name=run_name)

    def log_params(self, params: Dict[str, Any]) -> None:
        if self.enabled:
            flat = {}
            for k, v in params.items():
                if isinstance(v, (dict, list)):
                    flat[k] = json.dumps(v)
                else:
                    flat[k] = v
            mlflow.log_params(flat)

    def log_metrics(self, metrics: Dict[str, float], step: Optional[int] = None) -> None:
        if self.enabled:
            mlflow.log_metrics(metrics, step=step)

    def log_artifact(self, path: str) -> None:
        if self.enabled:
            mlflow.log_artifact(path)

    def close(self) -> None:
        if self.enabled and self.active_run is not None:
            mlflow.end_run()


def evaluate(model: torch.nn.Module, loader, device: torch.device) -> Dict[str, float]:
    model.eval()
    preds, labels = [], []
    with torch.no_grad():
        for batch in loader:
            batch = {k: v.to(device) for k, v in batch.items()}
            out = model(**batch)
            logits = out.logits
            pred = torch.argmax(logits, dim=-1)
            preds.append(pred.cpu().numpy())
            labels.append(batch["labels"].cpu().numpy())
    preds = np.concatenate(preds)
    labels = np.concatenate(labels)
    return classification_metrics(preds=preds, labels=labels)


def train(cfg: Dict[str, Any]) -> Dict[str, Any]:
    set_seed(cfg["seed"], deterministic=cfg["determinism"]["deterministic"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    data_bundle = create_dataloaders(
        dataset_name=cfg["data"]["name"],
        model_name=cfg["model"]["name"],
        max_length=cfg["data"]["max_length"],
        batch_size=cfg["training"]["batch_size"],
        num_workers=cfg["data"].get("num_workers", 0),
    )
    model, param_summary = build_model(
        model_name=cfg["model"]["name"],
        num_labels=data_bundle.num_labels,
        mode=cfg["training"]["mode"],
        lora_cfg=cfg["lora"],
    )
    model.to(device)

    optimizer = AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=float(cfg["training"]["lr"]),
        weight_decay=float(cfg["training"]["weight_decay"]),
    )

    total_steps = len(data_bundle.train_loader) * int(cfg["training"]["epochs"])
    warmup_steps = int(total_steps * float(cfg["training"]["warmup_ratio"]))
    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=warmup_steps,
        num_training_steps=total_steps,
    )

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_name = cfg["run_name"]
    outdir = Path(cfg["output_dir"]) / f"{run_name}_{timestamp}"
    outdir.mkdir(parents=True, exist_ok=True)

    logger = ExperimentLogger(cfg)
    logger.log_params(
        {
            "seed": cfg["seed"],
            "dataset": cfg["data"]["name"],
            "model": cfg["model"]["name"],
            "mode": cfg["training"]["mode"],
            "epochs": cfg["training"]["epochs"],
            "lr": cfg["training"]["lr"],
            "batch_size": cfg["training"]["batch_size"],
            "lora": cfg["lora"],
            **param_summary,
        }
    )

    best_metric = -1.0
    best_state = None
    global_step = 0
    for epoch in range(int(cfg["training"]["epochs"])):
        model.train()
        running_loss = 0.0
        pbar = tqdm(data_bundle.train_loader, desc=f"epoch {epoch+1}")
        for batch in pbar:
            batch = {k: v.to(device) for k, v in batch.items()}
            out = model(**batch)
            loss = out.loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                [p for p in model.parameters() if p.requires_grad],
                float(cfg["training"]["max_grad_norm"]),
            )
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad()

            global_step += 1
            running_loss += float(loss.item())
            if global_step % int(cfg["training"]["log_every_steps"]) == 0:
                avg_loss = running_loss / int(cfg["training"]["log_every_steps"])
                logger.log_metrics({"train_loss": avg_loss}, step=global_step)
                pbar.set_postfix(loss=f"{avg_loss:.4f}")
                running_loss = 0.0

        eval_metrics = evaluate(model, data_bundle.eval_loader, device)
        logger.log_metrics({f"eval_{k}": v for k, v in eval_metrics.items()}, step=global_step)

        key_metric = eval_metrics[cfg["evaluation"]["main_metric"]]
        if key_metric > best_metric:
            best_metric = key_metric
            best_state = {k: v.detach().cpu() for k, v in model.state_dict().items()}

    if best_state is not None:
        torch.save(best_state, outdir / "best_model.pt")

    summary = {
        "best_metric": best_metric,
        "main_metric": cfg["evaluation"]["main_metric"],
        "param_summary": param_summary,
        "config": cfg,
    }
    summary_path = outdir / "summary.json"
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    logger.log_artifact(str(summary_path))
    logger.close()
    return summary


def load_config(path: str) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    if "run_name" not in cfg:
        cfg["run_name"] = Path(path).stem
    os.makedirs(cfg["output_dir"], exist_ok=True)
    return cfg


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, required=True)
    args = parser.parse_args()
    cfg = load_config(args.config)
    summary = train(cfg)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
