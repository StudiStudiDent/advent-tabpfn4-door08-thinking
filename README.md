# Advent of TabPFN-4 — Door 8: Thinking

Dataset: Smithsonian Volcano eruptions (7,630 confirmed, VEI 0–7) + Breast Cancer + Pima Diabetes

## What we tested

We set out to find out when extra thinking time is worth it — and when it isn't. `thinking_mode=True` in TabPFN-4 spends more compute on the fitting stage. When does that pay off?

We ran a size ablation on volcanic eruption intensity (binary: VEI >= 3, 24.5% positive rate): train sizes 20 / 50 / 100 / 300 / 1000 / 3000 / 6104, with 3 random seeds each and a fixed 20% holdout. Three models: TabPFN-4 Standard, TabPFN-4 Thinking, XGBoost. Then spot-checked on Breast Cancer (n=455 train) and Pima Diabetes (n=614 train).

## Finding

**TabPFN requires sufficient positive-class examples to run.** At n=20 (≈5 positives) and n=50 (≈12 positives), TabPFN (standard and thinking) fails entirely — XGBoost still runs fine at those sizes. This failure is likely class-count-driven (24.5% positive rate on this dataset) rather than a universal row-count floor.

Within the range where TabPFN operates (n=100–6,104): no consistent benefit from `thinking_mode=True`. At n≥300, all seed-level differences are within noise (|ΔAuC| < 0.003). At n=100, variance is higher (up to |ΔAuC| = 0.007 for one seed) but there is no consistent direction — thinking is sometimes better, sometimes worse.

**Where did Thinking pay off? Nowhere we could measure.** The regime where thinking might help most (very small n, high uncertainty) is exactly where TabPFN itself cannot run. We found no configuration in which thinking_mode=True produced a measurable gain; whether it helps at n<100 remains an open question because TabPFN fails there first.

Thinking costs ~6–90× more API time (measured across n=300–6,104). Our data shows no measurable gain across the full viable range.

## How to run

```bash
pip install "tabpfn-client>=0.11.2" xgboost scikit-learn pandas matplotlib
python 01_download.py                # downloads data/ from public sources
python 01_thinking_experiments.py    # main ablation (n=100–6,104) + spot checks → results/*.csv
python 01b_extend_small_n.py         # extends to n=20/50 (TabPFN fails there) → appends to results/*.csv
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
