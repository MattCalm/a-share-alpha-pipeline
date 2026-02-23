# a-share-alpha-pipeline

双股票（科华数据 + 东方电气）MVP：真实数据接入（CSV种子）+ 样本构建 + baseline 实验 + 报告输出。

## 项目结构（MVP）

```text
a-share-alpha-pipeline/
├─ configs/
│  └─ universe.yaml
├─ data/
│  ├─ raw/
│  │  ├─ news_seed.csv
│  │  └─ price_daily.csv
│  ├─ interim/
│  └─ processed/
├─ reports/
├─ results/
├─ scripts/
│  ├─ ingest_price.py
│  ├─ ingest_news.py
│  ├─ run_pipeline.py
│  ├─ run_experiments.py
│  └─ make_report.py
├─ src/
│  ├─ db.py
│  ├─ data.py
│  ├─ models.py
│  └─ train.py
└─ README.md
```

## 快速运行

```bash
python scripts/ingest_price.py
python scripts/ingest_news.py
python scripts/run_pipeline.py --k 1 --h 5
python scripts/run_experiments.py
python scripts/make_report.py
```

输出文件：
- 样本：`data/processed/samples.csv`
- 实验指标：`results/metrics.json`
- 预测结果：`results/predictions.csv`
- 报告：`reports/mvp_report.md`
