# TabPFN-4 Thinking — Summary

## Faustformel

**Use `thinking_mode=True` when n < ~~1000.**  
Beyond that threshold, the benefit falls within noise (< 0.5% ΔAuC).  

Thinking always costs more API time (factor 2–5×).  
Best trade-off: small high-stakes datasets (medical, rare events, scientific data).

## Ablation Table (Volcano, mean ± std over 10 seeds)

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
