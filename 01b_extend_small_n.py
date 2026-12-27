"""
01b_extend_small_n.py — extend Door 8 ablation to extreme small-n regime.

Adds training sizes [5, 10, 20, 50] to the existing volcano ablation,
and adds Ionosphere as a third spot-check dataset.
Appends to existing CSVs; does NOT re-run already-scored sizes.

Usage:
    TABPFN_TOKEN=<token> python 01b_extend_small_n.py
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

_token = os.environ.get("TABPFN_TOKEN", "")
if _token:
    tabpfn_client.set_access_token(_token)

DATA_DIR = Path(__file__).parent / "data"
RESULTS_DIR = Path(__file__).parent / "results"
RESULTS_DIR.mkdir(exist_ok=True)

SEED = 42
N_SEEDS = 3
NEW_SIZES = [5, 10, 20, 50]


def _retry_wait(msg: str) -> int:
    m = re.search(r"Retry in (\d+)s", msg)
    return int(m.group(1)) if m else 65


def eval_one(X_tr, y_tr, X_test, y_test, mode: str, seed: int) -> tuple[float, float]:
    t0 = time.time()
    if mode == "xgboost":
        clf = xgb.XGBClassifier(n_estimators=100, max_depth=4,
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
                wait = 3660 if attempt == 0 else _retry_wait(msg)
                print(f"    [429] {mode} seed={seed}: waiting {wait//60}m {wait%60}s ...", flush=True)
                time.sleep(wait + 2)
            else:
                raise
    raise RuntimeError(f"Gave up after 5 retries on {mode} seed={seed}")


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


def load_ionosphere():
    try:
        from sklearn.datasets import fetch_openml
        ds = fetch_openml(name="ionosphere", version=1, as_frame=True, parser="auto")
        X = ds.data.select_dtypes(include="number").values.astype(float)
        y = LabelEncoder().fit_transform(ds.target.values)
        return X, y, "ionosphere"
    except Exception as e:
        print(f"OpenML failed ({e}), falling back to UCI URL ...")
        import urllib.request
        url = "https://archive.ics.uci.edu/ml/machine-learning-databases/ionosphere/ionosphere.data"
        with urllib.request.urlopen(url, timeout=30) as r:
            lines = r.read().decode().strip().split("\n")
        rows = [line.split(",") for line in lines]
        df = pd.DataFrame(rows)
        y = LabelEncoder().fit_transform(df.iloc[:, -1].values)
        X = df.iloc[:, :-1].astype(float).values
        return X, y, "ionosphere"


def run_small_n_ablation(X, y, name):
    print(f"\n{'='*60}")
    print(f"SMALL-N ABLATION  |  {name}  |  total n={len(X)}  |  pos={y.mean():.1%}")

    existing_path = RESULTS_DIR / f"ablation_{name}.csv"
    existing_ns: set = set()
    if existing_path.exists():
        ex = pd.read_csv(existing_path)
        # Only consider a size "done" if TabPFN standard has at least N_SEEDS non-NaN rows
        complete_ns = set()
        for n_val, grp in ex.groupby("n"):
            std_valid = grp[(grp["model"] == "standard") & grp["roc_auc"].notna()]
            if len(std_valid) >= N_SEEDS:
                complete_ns.add(int(n_val))
        existing_ns = complete_ns
        print(f"  Complete sizes (TabPFN scored): {sorted(existing_ns)}")

    sss = StratifiedShuffleSplit(n_splits=1, test_size=0.2, random_state=SEED)
    pool_idx, test_idx = next(sss.split(X, y))
    X_pool, X_test = X[pool_idx], X[test_idx]
    y_pool, y_test = y[pool_idx], y[test_idx]

    new_results = []
    for n in NEW_SIZES:
        if n in existing_ns:
            print(f"  n={n}: already complete, skipping")
            continue
        if n > len(X_pool):
            print(f"  n={n}: exceeds pool ({len(X_pool)}), skipping")
            continue

        # Remove any partial rows for this n before adding fresh ones
        if existing_path.exists():
            ex = pd.read_csv(existing_path)
            ex = ex[ex["n"] != n]
            ex.to_csv(existing_path, index=False)

        print(f"\n  n={n}", flush=True)
        for seed in range(N_SEEDS):
            rng = np.random.default_rng(seed * 100 + 7)
            pos_idx = np.where(y_pool == 1)[0]
            neg_idx = np.where(y_pool == 0)[0]
            pos_rate = y_pool.mean()
            n_pos = max(1, round(n * pos_rate))
            n_neg = max(1, n - n_pos)
            if n_pos + n_neg > n:
                n_pos = n - n_neg
            chosen = np.concatenate([
                rng.choice(pos_idx, min(n_pos, len(pos_idx)), replace=False),
                rng.choice(neg_idx, min(n_neg, len(neg_idx)), replace=False),
            ])
            X_tr, y_tr = X_pool[chosen], y_pool[chosen]

            if len(np.unique(y_tr)) < 2:
                print(f"    seed={seed}: only 1 class in sample, skipping", flush=True)
                continue

            for mode in ["standard", "thinking", "xgboost"]:
                try:
                    auc, t = eval_one(X_tr, y_tr, X_test, y_test, mode, seed)
                    print(f"    {mode:12s} seed={seed}  AUC={auc:.4f}  t={t:.1f}s", flush=True)
                except Exception as e:
                    print(f"    {mode} seed={seed} FAILED: {e}", flush=True)
                    auc, t = float("nan"), float("nan")
                new_results.append({"dataset": name, "n": n, "seed": seed,
                                     "model": mode, "roc_auc": auc, "elapsed_s": t})

    if new_results:
        new_df = pd.DataFrame(new_results)
        if existing_path.exists():
            combined = pd.concat([pd.read_csv(existing_path), new_df], ignore_index=True)
        else:
            combined = new_df
        combined = combined.sort_values(["n", "seed", "model"]).reset_index(drop=True)
        combined.to_csv(existing_path, index=False)
        print(f"\n  Appended {len(new_results)} rows → {existing_path.name}")
    else:
        print("  Nothing new to add.")


def run_ionosphere_spotcheck():
    X, y, name = load_ionosphere()
    print(f"\n{'='*60}")
    print(f"SPOT CHECK  |  {name}  |  n={len(X)}  |  pos={y.mean():.1%}")

    spotcheck_path = RESULTS_DIR / "spotcheck_results.csv"
    if spotcheck_path.exists():
        ex = pd.read_csv(spotcheck_path)
        if name in ex["dataset"].values:
            print("  Already in spotcheck_results.csv, skipping.")
            return

    sss = StratifiedShuffleSplit(n_splits=1, test_size=0.2, random_state=SEED)
    tr_idx, test_idx = next(sss.split(X, y))
    X_tr, X_test = X[tr_idx], X[test_idx]
    y_tr, y_test = y[tr_idx], y[test_idx]

    rows = []
    for mode in ["standard", "thinking", "xgboost"]:
        try:
            auc, t = eval_one(X_tr, y_tr, X_test, y_test, mode, SEED)
            print(f"  {mode:12s}  AUC={auc:.4f}  t={t:.1f}s", flush=True)
        except Exception as e:
            print(f"  {mode} FAILED: {e}", flush=True)
            auc, t = float("nan"), float("nan")
        rows.append({"dataset": name, "n": len(X_tr), "model": mode,
                     "roc_auc": auc, "elapsed_s": t})

    new_df = pd.DataFrame(rows)
    if spotcheck_path.exists():
        combined = pd.concat([pd.read_csv(spotcheck_path), new_df], ignore_index=True)
    else:
        combined = new_df
    combined.to_csv(spotcheck_path, index=False)
    print(f"  Saved → {spotcheck_path.name}")


if __name__ == "__main__":
    X_v, y_v, name_v = load_volcano()
    run_small_n_ablation(X_v, y_v, name_v)
    run_ionosphere_spotcheck()
    print("\nDone. Next: python 02_pareto_plot.py")
