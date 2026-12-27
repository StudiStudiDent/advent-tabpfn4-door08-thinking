# Advent of TabPFN-4 — Door 8: Thinking

Dataset: Smithsonian Volcano eruptions (7,630 confirmed, VEI 0–7) + spot checks on Breast Cancer, Pima Diabetes and Ionosphere

## Setup

`thinking_mode=True` in TabPFN-4 allocates more compute at the fitting stage. All thinking runs here set only `thinking_mode=True`, so they use the default effort, which the TabPFN docs describe as `medium`; other effort levels (e.g. `micro`) were not tested. This ablation studies at what training size, if any, the extra cost yields measurable accuracy gains.

An ablation was run on volcanic eruption intensity (binary: VEI >= 3, 24.5% positive rate): train sizes 5 / 10 / 20 / 50 / 100 / 300 / 1000 / 3000 / 6104, with 3 random seeds each and a fixed 20% holdout. Three models: TabPFN-4 Standard, TabPFN-4 Thinking, XGBoost. Spot checks were run on Breast Cancer (n=455 train), Pima Diabetes (n=614 train) and Ionosphere, one run each.

## Correction (27 Dec 2026)

The first version of this README said TabPFN "fails entirely" below about 100 training rows and that thinking
cost "6-90x" more time. Both statements were wrong or unsupported:

- At n=20 and n=50 the original run stored NaN with no error message. Re-running the small-n script
  (`01b_extend_small_n.py`, which has its own `eval_one`) now works at every size: TabPFN-4 standard runs from n=5 upwards. I could not
  reproduce the original failure and do not know its cause (possibly a transient API or client problem; the
  original error was never logged); the "class-count" explanation was a guess and is withdrawn.
- One timing (3,690 s at n=100) included a 61-minute rate-limit wait; the `elapsed_s` column of
  `ablation_volcano_vei_gte3.csv` is from the original run and is not used (two n=100 thinking values, 3,690 s
  and 234 s, include waiting or queueing). `eval_one` now times only the successful
  attempt, and the timings were re-measured (`03_retime.py`, `results/timing_remeasure.csv`).

## Finding

**Small n (n = 5 to 50, 3 seeds, 24.5 % positives):** TabPFN-4 standard runs at every size. At n=5 and n=10 (one and two
positive rows) it is not useful: per-seed AUC 0.39 to 0.58, mean 0.45 and 0.44, five of six runs below 0.5
(XGBoost returns a constant, AUC 0.50).
From n=20 it is clearly useful and beats XGBoost: AUC 0.693 vs 0.584 at n=20, 0.704 vs 0.668 at n=50 (XGBoost at n<=50 uses 100 trees, depth 4, from
`01b_extend_small_n.py`; at n>=100 it uses 200 trees, depth 6; TabPFN is ahead per seed in both cases).
In one run on 27 Dec 2026 all six `thinking_mode=True` fits at n<=10 failed on the server ("Thinking mode failed
to fit a model. Retry the fit later.", logged in `results/run_01b_rerun_*.log`, not retried). At n=20 and n=50
thinking is within noise of standard (mean AUC 0.693 vs 0.693 and 0.708 vs 0.704; per-seed differences between
-0.009 and +0.012; at n=50 all three seeds are >= 0, but three seeds cannot resolve a +0.005 effect).

**Larger n (n = 100 to 6,104):** no consistent benefit from `thinking_mode=True`. At n>=300 all seed-level
differences are within noise (|dAUC| < 0.003). At n=100, variance is higher (up to |dAUC| = 0.007 for one seed) but
there is no consistent direction.

**Where did Thinking pay off? Nowhere measurable**, including the small-n regime where it was expected to help most.

**Cost (re-measured, successful attempt only, no rate-limit waiting; wall-clock through the API on one day, so
network and queueing are included):** median fit+predict seconds, standard vs
thinking: n=100 1.7 vs 13.5 (8x), n=300 2.1 vs 13.1 (6x), n=1000 2.1 vs 31.2 (15x), n=3000 1.3 vs 71.9 (55x),
n=6104 2.3 vs 103.3 (45x); 3 seeds at n=100/300, 1 seed above. Thinking is about 6 to 55 times slower for no
measurable gain here.

## How to run

```bash
pip install "tabpfn-client>=0.11.2" xgboost scikit-learn pandas matplotlib
python 01_download.py                # downloads data/ from public sources
python 01_thinking_experiments.py    # main ablation (n=100–6,104) + spot checks → results/*.csv
python 01b_extend_small_n.py         # extends to n=5/10/20/50 → appends to results/*.csv
python 03_retime.py                  # re-measures timings without rate-limit waits → results/timing_remeasure.csv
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
