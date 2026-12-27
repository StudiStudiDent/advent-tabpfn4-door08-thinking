"""
Door 8: Visualize Thinking benefit vs. training size (ablation plot).

Reads:
  results/ablation_volcano_vei_gte3.csv
  results/spotcheck_results.csv

Produces:
  results/thinking_benefit_plot.png   — main submission figure
  results/thinking_summary.md         — Faustformel + markdown table

Usage:
    python 02_pareto_plot.py
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker

RESULTS_DIR = Path(__file__).parent / "results"


def compute_benefit(df: pd.DataFrame) -> pd.DataFrame:
    """Per-n: mean Thinking − Standard across seeds."""
    rows = []
    for n, grp in df.groupby("n"):
        std_auc   = grp[grp["model"] == "standard"]["roc_auc"].dropna().values
        think_auc = grp[grp["model"] == "thinking"]["roc_auc"].dropna().values
        k = min(len(std_auc), len(think_auc))
        if k == 0:
            continue
        delta = think_auc[:k] - std_auc[:k]
        rows.append({"n": n, "mean": np.mean(delta), "std": np.std(delta)})
    return pd.DataFrame(rows).sort_values("n")


def main():
    ablation_path = RESULTS_DIR / "ablation_volcano_vei_gte3.csv"
    spotcheck_path = RESULTS_DIR / "spotcheck_results.csv"

    if not ablation_path.exists():
        sys.exit("Run 01_thinking_experiments.py first.")

    abl = pd.read_csv(ablation_path)
    benefit = compute_benefit(abl)

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    # ── Left: Thinking benefit (ΔAuC) vs n ───────────────────────────────────
    ax = axes[0]
    ax.plot(benefit["n"], benefit["mean"] * 100, "o-", color="#c0392b",
            linewidth=2, markersize=7, label="Volcano (VEI ≥3)")
    ax.fill_between(benefit["n"],
                    (benefit["mean"] - benefit["std"]) * 100,
                    (benefit["mean"] + benefit["std"]) * 100,
                    alpha=0.15, color="#c0392b")
    ax.axhline(0, color="gray", linestyle="--", linewidth=0.9)

    # Faustformel annotation
    breakeven = None   # no break-even marker: no size shows a reliable thinking benefit
    if breakeven:
        ax.axvline(breakeven, color="orange", linestyle=":", linewidth=1.5)
        ax.text(breakeven * 1.05, ax.get_ylim()[1] * 0.85,
                f"Faustformel:\nUse Thinking\nwhen n < {breakeven:,}",
                color="darkorange", fontsize=9)

    ax.set_xscale("log")
    ax.xaxis.set_major_formatter(mticker.ScalarFormatter())
    ax.set_xlabel("Training size (n)", fontsize=12)
    ax.set_ylabel("ΔAuC  (Thinking − Standard, %)", fontsize=12)
    ax.set_title("When does Thinking pay off?\n(Volcano eruption intensity, 3 seeds/n)",
                 fontsize=11, fontweight="bold")
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.2)

    # ── Right: Absolute AUC all models at all n (volcano) ────────────────────
    ax2 = axes[1]
    model_style = {
        "standard": ("#e67e22", "o-", "TabPFN-4 Standard"),
        "thinking": ("#c0392b", "s-", "TabPFN-4 Thinking"),
        "xgboost":  ("#7f8c8d", "^-", "XGBoost"),
    }
    for model, (color, marker, label) in model_style.items():
        sub = abl[abl["model"] == model].groupby("n")["roc_auc"]
        means, stds = sub.mean(), sub.std()
        ax2.plot(means.index, means.values, marker, color=color,
                 label=label, linewidth=2, markersize=6)
        ax2.fill_between(means.index, means - stds, means + stds,
                          alpha=0.12, color=color)

    ax2.set_xscale("log")
    ax2.xaxis.set_major_formatter(mticker.ScalarFormatter())
    ax2.set_xlabel("Training size (n)", fontsize=12)
    ax2.set_ylabel("ROC AUC", fontsize=12)
    ax2.set_title("Absolute performance vs. n\n(Volcano eruption intensity)",
                  fontsize=11, fontweight="bold")
    ax2.legend(fontsize=10)
    ax2.grid(True, alpha=0.2)

    plt.tight_layout()
    out_png = RESULTS_DIR / "thinking_benefit_plot.png"
    plt.savefig(out_png, dpi=150, bbox_inches="tight")
    print(f"Plot saved → {out_png}")

    # Spot-check table
    spotcheck_lines = []
    if spotcheck_path.exists():
        sc = pd.read_csv(spotcheck_path)
        spotcheck_lines = ["\n## Spot Checks (full natural dataset size)\n\n",
                           "| Dataset | N | Standard AUC | Thinking AUC | Delta |\n",
                           "|---------|---|--------------|--------------|-------|\n"]
        for ds in sc["dataset"].unique():
            sub = sc[sc["dataset"] == ds]
            std_auc   = sub[sub["model"] == "standard"]["roc_auc"].iloc[0]
            think_auc = sub[sub["model"] == "thinking"]["roc_auc"].iloc[0]
            n = sub[sub["model"] == "standard"]["n"].iloc[0]
            spotcheck_lines.append(
                f"| {ds} | {n} | {std_auc:.4f} | {think_auc:.4f} | {think_auc-std_auc:+.4f} |\n"
            )

    # Faustformel
    summary_lines = [
        "# TabPFN-4 Thinking — Summary\n\n",
        "## Finding\n\n",
        "No consistent benefit from `thinking_mode=True` on this volcano dataset (3 seeds) and three single-run spot-check datasets.  \n",
        "Differences are within noise (|ΔAuC| < 0.003) for n >= 300; n = 20/50 equal to standard; thinking fails server-side at n <= 10.  \n\n",
        "Thinking costs about 6–55× more API time (re-measured without rate-limit waits, n=100–6,104; see results/timing_remeasure.csv).  \n",
        "At small high-stakes datasets the extra compute may be worth trying — but our data shows no measurable gain.\n\n",
        "## Ablation Table (Volcano, mean over 3 seeds)\n\n",
        "| n | Standard AuC | Thinking AuC | ΔAuC |\n",
        "|---|---|---|---|\n",
    ]
    for _, r in benefit.iterrows():
        std_mean = abl[abl["model"] == "standard"].groupby("n")["roc_auc"].mean()[r["n"]]
        thi_mean = abl[abl["model"] == "thinking"].groupby("n")["roc_auc"].mean()[r["n"]]
        summary_lines.append(f"| {int(r['n'])} | {std_mean:.4f} | {thi_mean:.4f} | {r['mean']:+.4f} |\n")

    summary_lines += spotcheck_lines
    (RESULTS_DIR / "thinking_summary.md").write_text("".join(summary_lines))
    print("Summary → results/thinking_summary.md")


if __name__ == "__main__":
    main()
