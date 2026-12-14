# Advent of TabPFN-4 — Door 8: Thinking

Dataset: Smithsonian Volcano eruptions (7,630 confirmed, VEI 0–7) + Breast Cancer + Pima Diabetes

## What we tested

We set out to find out when extra thinking time is worth it — and when it isn't. `thinking_mode=True` in TabPFN-4 spends more compute on the fitting stage. When does that pay off?

We ran a size ablation on volcanic eruption intensity (binary: VEI >= 3, 24.5% positive rate): train sizes 100 / 300 / 1000 / 3000 / 6104, with 3 random seeds each and a fixed 20% holdout. Three models: TabPFN-4 Standard, TabPFN-4 Thinking, XGBoost. Then spot-checked on Breast Cancer (n=455 train) and Pima Diabetes (n=614 train).

## Finding

No consistent benefit from `thinking_mode=True` on tabular data. All differences are within noise (|ΔAuC| < 0.003) across all training sizes tested (n = 100–6,104).

Thinking costs ~6–90x more API time (measured across n=300–6,104; smaller datasets may also incur hourly rate-limit waits). If your dataset is small and high-stakes, the extra compute may be worth trying — but our data shows no measurable gain.

## How to run

```bash
pip install "tabpfn-client>=0.11.2" xgboost scikit-learn pandas matplotlib
python 01_download.py                # downloads data/ from public sources
python 01_thinking_experiments.py    # ablation + spot checks → results/*.csv
python 02_pareto_plot.py             # generates results/thinking_benefit_plot.png
```

Needs `TABPFN_TOKEN` set (`export TABPFN_TOKEN=<your_token>`).  
Data: `data/eruptions.csv`, `data/breast_cancer.csv`, `data/pima_diabetes.csv` (not in repo, downloaded by `01_download.py`).

## Key API

```python
from tabpfn_client import TabPFNClassifier
clf = TabPFNClassifier(model_path="v4_default", thinking_mode=True)
clf.fit(X_train, y_train)
```

Requires `tabpfn-client >= 0.11.2`. Thinking limit: 1.1M training rows.
