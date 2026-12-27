# TabPFN-4 Thinking — Summary

## Finding

No consistent benefit from `thinking_mode=True` on this volcano dataset (3 seeds) and three single-run spot-check datasets.  
Differences are within noise (|ΔAuC| < 0.003) for n >= 300; n = 20/50 equal to standard; thinking fails server-side at n <= 10.  

Thinking costs about 6–55× more API time (re-measured without rate-limit waits, n=100–6,104; see results/timing_remeasure.csv).  
At small high-stakes datasets the extra compute may be worth trying — but our data shows no measurable gain.

## Ablation Table (Volcano, mean over 3 seeds)

| n | Standard AuC | Thinking AuC | ΔAuC |
|---|---|---|---|
| 20 | 0.6932 | 0.6925 | -0.0007 |
| 50 | 0.7036 | 0.7082 | +0.0046 |
| 100 | 0.7382 | 0.7360 | -0.0022 |
| 300 | 0.7873 | 0.7868 | -0.0006 |
| 1000 | 0.8388 | 0.8400 | +0.0012 |
| 3000 | 0.8749 | 0.8746 | -0.0003 |
| 6104 | 0.8883 | 0.8891 | +0.0008 |

## Spot Checks (full natural dataset size)

| Dataset | N | Standard AUC | Thinking AUC | Delta |
|---------|---|--------------|--------------|-------|
| breast_cancer | 455 | 0.9983 | 0.9974 | -0.0010 |
| pima_diabetes | 614 | 0.8241 | 0.8256 | +0.0015 |
| ionosphere | 280 | 0.9722 | 0.9765 | +0.0043 |
