"""Re-measure fit+predict seconds without any rate-limit waiting.

The first run's elapsed_s included a 61-minute 429 wait at n=100 (seed 0). eval_one now times only the
successful attempt. Same samples, same test split as 01_thinking_experiments.py.
  TABPFN_TOKEN=<token> python 03_retime.py   -> results/timing_remeasure.csv
"""
import importlib.util
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedShuffleSplit

spec = importlib.util.spec_from_file_location('d8', '01_thinking_experiments.py')
d8 = importlib.util.module_from_spec(spec); spec.loader.exec_module(d8)
X, y, name = d8.load_volcano()
pool_idx, test_idx = next(StratifiedShuffleSplit(n_splits=1, test_size=0.2, random_state=d8.SEED).split(X, y))
Xp, Xt, yp, yt = X[pool_idx], X[test_idx], y[pool_idx], y[test_idx]
plan = {100: [0, 1, 2], 300: [0, 1, 2], 1000: [0], 3000: [0], len(Xp): [0]}
rows = []
for n, seeds in plan.items():
    for seed in seeds:
        rng = np.random.default_rng(seed * 100 + 7)
        pos, neg = np.where(yp == 1)[0], np.where(yp == 0)[0]
        k = max(1, round(n * yp.mean()))
        ch = np.concatenate([rng.choice(pos, min(k, len(pos)), replace=False), rng.choice(neg, min(n - k, len(neg)), replace=False)])
        for mode in ('standard', 'thinking'):
            auc, t = d8.eval_one(Xp[ch], yp[ch], Xt, yt, mode, seed)
            rows.append(dict(n=n, seed=seed, model=mode, roc_auc=auc, seconds=t))
            print(n, seed, mode, round(auc, 4), round(t, 1), flush=True)
pd.DataFrame(rows).to_csv('results/timing_remeasure.csv', index=False)
