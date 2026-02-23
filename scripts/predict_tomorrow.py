from __future__ import annotations

import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.train import generate_tomorrow_plan


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--samples", default="data/processed/samples.csv")
    parser.add_argument("--inference", default="data/processed/inference_features.csv")
    parser.add_argument("--output", default="results/tomorrow_plan.csv")
    args = parser.parse_args()

    plan = generate_tomorrow_plan(samples_path=args.samples, inference_path=args.inference, output_path=args.output)
    print("tomorrow plan:")
    for r in plan.sort_values("pred_prob_up_t1", ascending=False).itertuples(index=False):
        print(f"  {r.symbol} prob_up={r.pred_prob_up_t1:.4f} action={r.action} weight={r.weight:.4f}")


if __name__ == "__main__":
    main()
