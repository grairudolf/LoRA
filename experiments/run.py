import argparse
import json
from typing import List

from trainer.train import load_config, train


def run_configs(configs: List[str]) -> None:
    results = []
    for path in configs:
        cfg = load_config(path)
        summary = train(cfg)
        results.append(
            {
                "config": path,
                "mode": cfg["training"]["mode"],
                "dataset": cfg["data"]["name"],
                "metric": summary["main_metric"],
                "best_metric": summary["best_metric"],
                "trainable_pct": summary["param_summary"]["trainable_pct"],
            }
        )
    print(json.dumps(results, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--configs", type=str, nargs="+", required=True)
    args = parser.parse_args()
    run_configs(args.configs)


if __name__ == "__main__":
    main()
