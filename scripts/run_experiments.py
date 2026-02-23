from __future__ import annotations

import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.train import run_baseline_experiment, run_finbert_fusion_experiment


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--samples", default="data/processed/samples.csv")
    parser.add_argument("--results-dir", default="results")

    parser.add_argument("--run-finbert", action="store_true", help="run finbert text + fusion experiment")
    parser.add_argument("--model-name", default="bert-base-chinese")
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--lr", type=float, default=2e-5)

    args = parser.parse_args()

    baseline_metrics = run_baseline_experiment(samples_path=args.samples, results_dir=args.results_dir)
    print("baseline metrics:")
    for k, v in baseline_metrics.items():
        print(f"  {k}: {v}")

    if args.run_finbert:
        out = run_finbert_fusion_experiment(
            samples_path=args.samples,
            results_dir=args.results_dir,
            model_name=args.model_name,
            epochs=args.epochs,
            batch_size=args.batch_size,
            lr=args.lr,
        )
        print("finbert text metrics:")
        for k, v in out["text"].items():
            print(f"  {k}: {v}")
        print("fusion metrics:")
        for k, v in out["fusion"].items():
            print(f"  {k}: {v}")


if __name__ == "__main__":
    main()
