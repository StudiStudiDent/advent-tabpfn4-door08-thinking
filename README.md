# Advent of TabPFN-4 — Door 8: Thinking

Dataset: Smithsonian Volcano eruptions (7,630 confirmed, VEI 0–7) + Breast Cancer + Pima Diabetes

## What we tested

`thinking_mode=True` in TabPFN-4 spends more compute on the fitting stage. When does that pay off?

We ran a size ablation on volcanic eruption intensity (binary: VEI >= 3, 24.5% positive rate): train sizes 100 / 300 / 1000 / 3000 / 6104, with 10 random seeds each and a fixed 20% holdout. Three models: TabPFN-4 Standard, TabPFN-4 Thinking, XGBoost. Then spot-checked on Breast Cancer (n=455 train) and Pima Diabetes (n=614 train).

## Faustformel

Thinking helps most when **n < ~1000**. Beyond that the benefit is within noise.

It costs 2–5x more API time, so the trade-off is clearest on small high-stakes datasets where latency isn't critical.

## How to run

```bash
pip install "tabpfn-client>=0.11.2" xgboost scikit-learn pandas matplotlib
python 01_thinking_experiments.py    # ablation + spot checks → results/*.csv
python 02_pareto_plot.py             # generates results/thinking_benefit_plot.png
```

Needs `TABPFN_TOKEN` set, or run `autofit login` first.  
Data: `data/eruptions.csv`, `data/breast_cancer.csv`, `data/pima_diabetes.csv` (not in repo).

## Key API

```python
from tabpfn_client import TabPFNClassifier
clf = TabPFNClassifier(model_path="v4_default", thinking_mode=True)
clf.fit(X_train, y_train)
```

Requires `tabpfn-client >= 0.11.2`. Thinking limit: 1.1M training rows.
