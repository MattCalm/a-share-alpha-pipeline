from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--metrics", default="results/metrics.json")
    parser.add_argument("--predictions", default="results/predictions.csv")
    parser.add_argument("--output", default="reports/mvp_report.md")
    args = parser.parse_args()

    metrics = json.loads(Path(args.metrics).read_text(encoding="utf-8"))
    preds = pd.read_csv(args.predictions).head(10)

    table_header = "| date | symbol | label_up | pred_label | pred_prob_up |"
    table_sep = "|---|---:|---:|---:|---:|"
    table_rows = [
        f"| {r.date} | {r.symbol} | {int(r.label_up)} | {int(r.pred_label)} | {r.pred_prob_up:.4f} |"
        for r in preds.itertuples(index=False)
    ]
    table = "\n".join([table_header, table_sep] + table_rows)

    report = f"""# 双股票MVP实验报告

## Universe
- 科华数据 (002335.SZ)
- 东方电气 (600875.SH)

## Baseline 指标
- 训练样本数: {int(metrics['n_train'])}
- 测试样本数: {int(metrics['n_test'])}
- 训练集准确率: {metrics['train_accuracy']:.4f}
- 测试集准确率: {metrics['test_accuracy']:.4f}
- 测试集AUC: {metrics['test_auc']:.4f}

## 测试集预测样例（前10行）

{table}
"""

    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(report, encoding="utf-8")
    print(f"report generated -> {out}")


if __name__ == "__main__":
    main()
