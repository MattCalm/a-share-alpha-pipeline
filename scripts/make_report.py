from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd


def _load_json(path: Path) -> dict | None:
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--results-dir", default="results")
    parser.add_argument("--output", default="reports/mvp_report.md")
    args = parser.parse_args()

    res_dir = Path(args.results_dir)
    baseline = _load_json(res_dir / "metrics_baseline.json")
    finbert = _load_json(res_dir / "metrics_finbert_text.json")
    fusion = _load_json(res_dir / "metrics_fusion.json")

    pred_file = res_dir / ("predictions_fusion.csv" if (res_dir / "predictions_fusion.csv").exists() else "predictions_baseline.csv")
    preds = pd.read_csv(pred_file).head(10)

    table_header = "| date | symbol | label_up | pred_label | pred_prob_up |"
    table_sep = "|---|---:|---:|---:|---:|"
    table_rows = [
        f"| {r.date} | {r.symbol} | {int(r.label_up)} | {int(r.pred_label)} | {r.pred_prob_up:.4f} |"
        for r in preds.itertuples(index=False)
    ]
    table = "\n".join([table_header, table_sep] + table_rows)

    lines = [
        "# 双股票T+1预测实验报告",
        "",
        "## Universe",
        "- 科华数据 (002335.SZ)",
        "- 东方电气 (600875.SH)",
        "",
        "## Baseline（量化）",
    ]

    if baseline:
        lines.extend(
            [
                f"- 训练样本数: {int(baseline['n_train'])}",
                f"- 测试样本数: {int(baseline['n_test'])}",
                f"- 测试准确率: {baseline['test_accuracy']:.4f}",
                f"- 测试AUC: {baseline['test_auc']:.4f}",
            ]
        )
    else:
        lines.append("- 未运行 baseline")

    lines.extend(["", "## FinBERT中文文本模型"])
    if finbert:
        lines.extend(
            [
                f"- 模型: {finbert['model_name']}",
                f"- epoch: {int(finbert['epochs'])}",
                f"- 测试准确率: {finbert['test_accuracy']:.4f}",
                f"- 测试AUC: {finbert['test_auc']:.4f}",
            ]
        )
    else:
        lines.append("- 未运行 FinBERT（运行 run_experiments.py 时加 --run-finbert）")

    lines.extend(["", "## 融合模型（量化 + 文本概率）"])
    if fusion:
        lines.extend(
            [
                f"- 测试准确率: {fusion['test_accuracy']:.4f}",
                f"- 测试AUC: {fusion['test_auc']:.4f}",
            ]
        )
    else:
        lines.append("- 未运行 fusion")

    lines.extend(["", "## 预测样例（前10行）", "", table, ""])

    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines), encoding="utf-8")
    print(f"report generated -> {out}")


if __name__ == "__main__":
    main()
