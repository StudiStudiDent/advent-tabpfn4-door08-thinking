# TabPFN-4 Thinking — Summary

## Finding

No consistent benefit from `thinking_mode=True` on tabular data.  
Differences are within noise (|ΔAuC| < 0.003) across all training sizes (n = 100–6,104).  

Thinking always costs more API time (factor ~6–90× measured at n=300–6,104).  
At small high-stakes datasets the extra compute may be worth trying — but our data shows no measurable gain.

## Ablation Table (Volcano, mean ± std over 3 seeds)

| n | Standard AuC | Thinking AuC | ΔAuC |
|---|---|---|---|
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
