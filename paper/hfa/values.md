# Manuscript values — Humphrey-unit model (`p1disc_denoise_hfa`)

GRAPE converted Octopus → Humphrey (+3.98 dB) for training and evaluation. Per-eye severity is the average total deviation at −6 / −12 dB, the staging the TDV-Net group publishes (Park et al., Sci Rep 2026, doi:10.1038/s41598-026-51152-3). Regenerate: `python decoder/hfa_paper_values.py`.

## Headline (5-fold OOF, 631 records / 263 eyes / 144 patients, 32,812 points)

| metric | value |
|---|---|
| pooled MAE | **4.06 dB** (95% CI 3.75–4.40) |
| RMSE | 5.75 dB |
| bias (pred − true) | +0.43 dB |
| Pearson r | 0.69 |
| raw slope | 0.54 (does not clear 0.60) |
| calibrated slope | 0.65 |
| disattenuated slope | 0.64 |
| per-fold MAE | 4.02 / 4.00 / 4.46 / 3.85 / 4.00 |
| vs Octopus-unit reported model (4.10) | ΔMAE -0.044 dB (95% CI -0.138 to +0.043; not significant) |

Native <4.0 dB is **not** claimable (CI upper above 4.0).

## GRAPE severity (per eye, average TD)

Mean MD -8.29 ± 5.73 dB (range -29.36 to +0.86).

| stage | n eyes | share of points | our MAE | our raw slope | Park MAE |
|---|---|---|---|---|---|
| Normal/mild (MD ≥ −6) | 279 | 44.2% | 2.53 | 0.46 | 3.09 |
| Moderate (−12 to −6) | 230 | 36.5% | 4.23 | 0.35 | 5.66 |
| Severe (< −12) | 122 | 19.3% | 7.24 | 0.35 | 9.15 |

## Table 1 — sectoral MAE (Garway-Heath, per-eye map)

| sector | MAE (dB) | n points |
|---|---|---|
| Temporal | 3.75 | 3,786 |
| Nasal | 3.81 | 2,524 |
| Superonasal | 3.85 | 6,941 |
| Superotemporal | 3.91 | 6,310 |
| Inferotemporal | 4.37 | 8,834 |
| Inferonasal | 4.38 | 4,417 |

## Table 2 — our row

Pooled MAE **4.06 (3.24 at Park et al.'s reported composition)**; normal/mild / moderate / severe **2.53 / 4.23 / 7.24**; external validation PAPILA r 0.766. Park row: 3.91 (5.20 at our composition), 3.09 / 5.66 / 9.15.

## Table 3 — composition-adjusted comparison vs Park et al. 2026

| stage (per eye) | our MAE | our share | Park MAE | their share | Δ |
|---|---|---|---|---|---|
| Normal/mild (MD ≥ −6) | 2.53 | 44.2% | 3.09 | 77.0% | -0.56 |
| Moderate (−12 to −6) | 4.23 | 36.5% | 5.66 | 12.4% | -1.43 |
| Severe (< −12) | 7.24 | 19.3% | 9.15 | 10.6% | -1.91 |
| pooled, own composition | 4.06 | — | 3.91 | — | +0.15 (case-mix inversion) |
| pooled at THEIR composition | **3.24** (95% CI 3.09–3.42) | — | 3.91 | — | **-0.67** |
| pooled at OUR composition | 4.06 | — | 5.20 (95% CI 4.88–5.52) | — | -1.14 |

Robustness (ours at their composition, vs 3.91): cuts -5/-11 3.18; cuts -7/-13 3.38; constant +4.07 3.25; constant +5.06 3.39; all 180 cut pairs (mild −3…−9, severe −9…−16 dB): 3.06–3.76 (all below 3.91).

## External validation — PAPILA (164 eyes / 82 patients)

| metric | value |
|---|---|
| Pearson r (overall) | **0.766** (95% CI 0.63–0.85) |
| Pearson r (glaucoma, n=87) | 0.768 (95% CI 0.60–0.87) |
| Spearman ρ | 0.668 |
| AUC glaucoma vs rest | 0.799 (95% CI 0.71–0.87) |
| zero-shot MD MAE (no post-hoc shift needed now) | 5.29 dB |
| predicted MD for PAPILA eyes with measured MD > −2 | -6.65 dB |
| calibrated with 40 target eyes (held-out) | 3.03 dB |
| Figure 6 calibrated, leave-one-patient-out: MD MAE | 2.94 dB (r of plotted points 0.752; quote the zero-shot r above) |

## Figures (all in `paper/hfa/`)

- Scatter (doc Figure 3): `p1disc_denoise_hfa_scatter_clean.png` — calibrated slope 0.649; true values start at ~3 dB because Octopus 0 dB = +3.98 dB Humphrey.
- Heatmap (doc Figure 4): `p1disc_denoise_hfa_mae_heatmap.png`.
- Examples by severity (Figure 5): `p1disc_denoise_hfa_examples.png` — same three eyes (MD −3.1 / −11.4 / −20.9 dB), each still in its labelled stage.
- Figure 6: `Figure6_papila_external_validation_calibrated_hfa.png`.
- Supplement: `SuppFigure_papila_examples_by_severity_hfa.png`.
