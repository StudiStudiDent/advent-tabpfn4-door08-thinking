"""
Door 8: TabPFN-4 Thinking — when does it pay off?

DESIGN (critical review applied):
  - Fixed 20% holdout test set → prevents leakage across seeds
  - 3 seeds per training size → fits within hourly Thinking rate limit (30/h)
  - Training sizes: 100 / 300 / 1000 / 3000 / full (ablation on Volcano)
  - Models: TabPFN-4 Standard, TabPFN-4 Thinking, XGBoost (reference)
  - Spot checks: Breast Cancer + Pima (Ionosphere in 01b) at their natural sizes
  - Metric: ROC AUC (higher = better)
  - 429 rate-limit errors → automatic retry (first wait a fixed 61 min, then server-specified);
    elapsed_s times only the successful attempt (since the 27 Dec 2026 correction)

Usage:
    pip install "tabpfn-client>=0.11.2" xgboost scikit-learn pandas
    TABPFN_TOKEN=<token> python 01_thinking_experiments.py

Output:
    results/ablation_volcano_vei_gte3.csv — size ablation on volcano data
    results/spotcheck_results.csv   — breast cancer + pima at full n
"""

import os
import re
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import LabelEncoder
import xgboost as xgb
import tabpfn_client
from tabpfn_client import TabPFNClassifier

# Authenticate with token from env before any API call
_token = os.environ.get("TABPFN_TOKEN", "")
if _token:
    tabpfn_client.set_access_token(_token)

DATA_DIR = Path(__file__).parent / "data"
RESULTS_DIR = Path(__file__).parent / "results"
RESULTS_DIR.mkdir(exist_ok=True)

SEED = 42
N_SEEDS = 3   # 5 sizes × 3 seeds = 15 Thinking-Requests, fits in hourly limit of 30
SIZES = [100, 300, 1000, 3000]  # "full" added dynamically


# ── Dataset loaders ───────────────────────────────────────────────────────────

def load_volcano():
    df = pd.read_csv(DATA_DIR / "eruptions.csv")
    df = df[df["eruption_category"] == "Confirmed Eruption"].copy()
    df = df[df["vei"].notna() & (df["vei"].astype(str) != "NA")]
    df["vei"] = df["vei"].astype(int)
    y = (df["vei"] >= 3).astype(int).values
    le = LabelEncoder()
    df["evidence_enc"] = le.fit_transform(df["evidence_method_dating"].fillna("unknown"))
    feature_cols = ["latitude", "longitude", "start_year", "start_month",
                    "start_day", "evidence_enc"]
    X = df[feature_cols].fillna(0).values.astype(float)
    return X, y, "volcano_vei_gte3"


def load_breast_cancer():
    df = pd.read_csv(DATA_DIR / "breast_cancer.csv")
    target_col = next(
        (c for c in ["diagnosis", "target"] if c in df.columns),
        df.columns[-1]
    )
    y = LabelEncoder().fit_transform(df[target_col].values)
    X = df.drop(columns=[target_col]).select_dtypes(include="number").values.astype(float)
    return X, y, "breast_cancer"


def load_pima():
    df = pd.read_csv(DATA_DIR / "pima_diabetes.csv")
    target_col = next(
        (c for c in ["Outcome", "outcome"] if c in df.columns),
        df.columns[-1]
    )
    y = df[target_col].values
    X = df.drop(columns=[target_col]).select_dtypes(include="number").values.astype(float)
    return X, y, "pima_diabetes"


# ── Core experiment ───────────────────────────────────────────────────────────

def _retry_wait(msg: str) -> int:
    """Parse 'Retry in Xs' from a 429 error message, default 65s."""
    m = re.search(r"Retry in (\d+)s", msg)
    return int(m.group(1)) if m else 65


def eval_one(X_tr, y_tr, X_test, y_test, mode: str, seed: int) -> tuple[float, float]:
    """Fit one model, return (roc_auc, elapsed_s). Auto-retries on 429."""
    t0 = time.time()
    if mode == "xgboost":
        clf = xgb.XGBClassifier(n_estimators=200, max_depth=6,
                                 random_state=seed, verbosity=0, eval_metric="logloss")
        clf.fit(X_tr, y_tr)
        proba = clf.predict_proba(X_test)[:, 1]
        return roc_auc_score(y_test, proba), time.time() - t0

    for attempt in range(5):
        try:
            t0 = time.time()   # time only the successful attempt, never a 429 wait
            clf = TabPFNClassifier(
                model_path="v4_default",
                thinking_mode=(mode == "thinking"),
                random_state=seed,
            )
            clf.fit(X_tr, y_tr)
            proba = clf.predict_proba(X_test)[:, 1]
            return roc_auc_score(y_test, proba), time.time() - t0
        except Exception as e:
            msg = str(e)
            if "429" in msg or "Rate limit" in msg or "usage limit" in msg.lower():
                # On first 429: wait a full hour for the hourly window to reset
                if attempt == 0:
                    wait = 3660
                    print(f"    [429] {mode} seed={seed}: hourly limit hit, "
                          f"waiting {wait//60} min for window reset …", flush=True)
                else:
                    wait = _retry_wait(msg)
                    print(f"    [429] {mode} seed={seed} attempt {attempt+1}: "
                          f"waiting {wait}s ({wait/60:.1f} min) …", flush=True)
                time.sleep(wait + 2)
            else:
                raise

    raise RuntimeError(f"Gave up after 5 retries on {mode} seed={seed}")


# ── Ablation (Volcano: variable n) ───────────────────────────────────────────

def run_ablation(X, y, name):
    print(f"\n{'='*60}")
    print(f"SIZE ABLATION  |  Dataset: {name}  |  total n={len(X)}  |  pos={y.mean():.1%}")

    sss = StratifiedShuffleSplit(n_splits=1, test_size=0.2, random_state=SEED)
    pool_idx, test_idx = next(sss.split(X, y))
    X_pool, X_test = X[pool_idx], X[test_idx]
    y_pool, y_test = y[pool_idx], y[test_idx]

    sizes = SIZES + [len(X_pool)]
    results = []

    for n in sizes:
        if n > len(X_pool):
            continue
        print(f"\n  n={n}", flush=True)
        for seed in range(N_SEEDS):
            rng = np.random.default_rng(seed * 100 + 7)
            pos_idx = np.where(y_pool == 1)[0]
            neg_idx = np.where(y_pool == 0)[0]
            n_pos = max(1, round(n * y_pool.mean()))
            n_neg = n - n_pos
            chosen = np.concatenate([
                rng.choice(pos_idx, min(n_pos, len(pos_idx)), replace=False),
                rng.choice(neg_idx, min(n_neg, len(neg_idx)), replace=False),
            ])
            X_tr, y_tr = X_pool[chosen], y_pool[chosen]

            for mode in ["standard", "thinking", "xgboost"]:
                try:
                    auc, t = eval_one(X_tr, y_tr, X_test, y_test, mode, seed)
                except Exception as e:
                    print(f"    {mode} seed={seed} FAILED: {e}", flush=True)
                    auc, t = float("nan"), float("nan")
                results.append({"dataset": name, "n": n, "seed": seed,
                                 "model": mode, "roc_auc": auc, "elapsed_s": t})

        df_n = pd.DataFrame(results)
        df_n = df_n[df_n["n"] == n].groupby("model")["roc_auc"].agg(["mean", "std"])
        for m, row in df_n.iterrows():
            print(f"    {m:20s}  AUC={row['mean']:.4f} ± {row['std']:.4f}", flush=True)

    out = pd.DataFrame(results)
    out.to_csv(RESULTS_DIR / f"ablation_{name}.csv", index=False)
    print(f"\n  Saved: results/ablation_{name}.csv")
    return out


# ── Spot check (Breast Cancer + Pima: full size) ─────────────────────────────

def run_spotcheck(X, y, name):
    print(f"\n{'='*60}")
    print(f"SPOT CHECK  |  Dataset: {name}  |  n={len(X)}  |  pos={y.mean():.1%}")

    sss = StratifiedShuffleSplit(n_splits=1, test_size=0.2, random_state=SEED)
    tr_idx, test_idx = next(sss.split(X, y))
    X_tr, X_test = X[tr_idx], X[test_idx]
    y_tr, y_test = y[tr_idx], y[test_idx]

    results = []
    for mode in ["standard", "thinking", "xgboost"]:
        try:
            auc, t = eval_one(X_tr, y_tr, X_test, y_test, mode, SEED)
            print(f"  {mode:20s}  AUC={auc:.4f}  t={t:.1f}s", flush=True)
        except Exception as e:
            print(f"  {mode} FAILED: {e}", flush=True)
            auc, t = float("nan"), float("nan")
        results.append({"dataset": name, "n": len(X_tr), "model": mode,
                         "roc_auc": auc, "elapsed_s": t})
    return pd.DataFrame(results)


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    # 1. Size ablation on Volcano (primary story)
    X_v, y_v, name_v = load_volcano()
    run_ablation(X_v, y_v, name_v)

    # 2. Spot checks at natural dataset size (validation)
    spotcheck_rows = []
    for loader in [load_breast_cancer, load_pima]:
        X, y, name = loader()
        spotcheck_rows.append(run_spotcheck(X, y, name))
    spotcheck_df = pd.concat(spotcheck_rows, ignore_index=True)
    spotcheck_df.to_csv(RESULTS_DIR / "spotcheck_results.csv", index=False)
    print("\nAll done. Saved:")
    print("  results/ablation_volcano_vei_gte3.csv")
    print("  results/spotcheck_results.csv")
    print("\nNext: python 02_pareto_plot.py")


if __name__ == "__main__":
    main()
