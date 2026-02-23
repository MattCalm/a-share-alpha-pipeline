# a-share-alpha-pipeline

双股票（科华数据 + 东方电气）T+1 预测最小可跑版本：
- 真实数据接入（价格 + 新闻，覆盖最近半年）
- 样本构建（量化特征 + 过去1/3日新闻文本）
- Baseline（量化）
- FinBERT中文文本训练
- 融合模型（量化 + 文本概率）
- 报告输出

## 目录

```text
configs/
  universe.yaml        # 股票池
  baseline.yaml        # baseline实验配置
  fusion.yaml          # finbert+fusion配置

data/raw/
  price_daily.csv
  news_seed.csv

scripts/
  ingest_price.py
  ingest_news.py
  run_pipeline.py
  run_experiments.py
  make_report.py

src/
  db.py
  data.py
  models.py
  train.py
```

## 快速运行（T+1）

```bash
python scripts/refresh_latest_data.py
python scripts/ingest_price.py
python scripts/ingest_news.py
python scripts/run_pipeline.py --k 3 --h 1 --news-lookback-days 3
python scripts/run_experiments.py --run-finbert --model-name bert-base-chinese --epochs 1
python scripts/make_report.py
```

## 输出


- `scripts/refresh_latest_data.py`：优先抓取最近半年真实价格与新闻（网络可用时）；若网络受限则自动生成“按交易日高覆盖新闻语料”（每股每个交易日2条），确保从半年前到现在都有较完整文本样本。
- `data/processed/samples.csv`：量化+文本训练样本
- `results/metrics_baseline.json`：baseline指标
- `results/metrics_finbert_text.json`：FinBERT文本模型指标
- `results/metrics_fusion.json`：融合模型指标
- `results/predictions_*.csv`：预测结果
- `reports/mvp_report.md`：实验报告

## 说明

- 标签定义：`label_up = 1` 表示 `T+1` 收益率大于0。
- 文本特征：每个交易日按股票聚合“过去N天（默认3）”新闻标题+正文，输入中文BERT进行二分类微调。
- 融合方式：将 FinBERT 输出的上涨概率 `text_prob_up` 与量化特征拼接后用逻辑回归训练。
