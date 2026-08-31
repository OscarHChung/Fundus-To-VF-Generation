# Table 3 — Composition-adjusted comparison vs Park et al. 2026

| Severity stage (per eye) | Our MAE (dB) | Our share | Park et al. MAE (dB) | Their share | Δ (ours − theirs) |
|---|---|---|---|---|---|
| Normal/mild | 2.66 | 55.0% | 3.09 | 77.0% | −0.43 |
| Moderate | 5.14 | 29.0% | 5.66 | 12.4% | −0.52 |
| Severe | 7.19 | 16.0% | 9.15 | 10.6% | −1.96 |
| Pooled, own composition | 4.10 | — | 3.91 | — | +0.19 (case-mix inversion) |
| Pooled at their composition | 3.45 (95% CI 3.30–3.62) | — | 3.91 | — | −0.46 |
| Pooled at our composition | 4.10 | — | 4.81 (95% CI 4.50–5.14) | — | −0.71 |

**Legend.** Severity stages are Park et al.'s: graded per eye on the average total deviation with
boundaries at −6 and −12 dB. Our per-eye bands (mean measured sensitivity ≥22, 15–22, <15 dB)
correspond to about −6 and −13 dB of mean deviation, so any residual mismatch places more damaged
eyes in our severe band. Their composition is taken from their Table 1: 4,956 normal/mild, 795
moderate and 685 severe of 6,436 test photographs. Each model is recomputed under the other's
composition from its own published stage errors; neither was retrained and no new data were used.
Confidence intervals are 5,000-sample patient-clustered bootstraps of our out-of-fold
predictions. Park et al.'s pooled 3.91 dB is reported over a smaller image set than their
stage-specific errors, so it is not the composition-weighted average of them.
