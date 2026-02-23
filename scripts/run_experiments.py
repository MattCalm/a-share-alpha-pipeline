from __future__ import annotations

import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.train import run_baseline_experiment


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--samples", default="data/processed/samples.csv")
    parser.add_argument("--results-dir", default="results")
    args = parser.parse_args()

    metrics = run_baseline_experiment(samples_path=args.samples, results_dir=args.results_dir)
    print("baseline metrics:")
    for k, v in metrics.items():
        print(f"  {k}: {v}")


if __name__ == "__main__":
    main()
