# Healthy-eye gate: pre-registered test (2026-12-08)

Written and frozen BEFORE any gated PAPILA number is computed.

## Problem
Predicted MD never exceeds about -4.5 dB (Figure 6 axis), in-sample, OOF and on PAPILA. GRAPE has no
healthy eyes, and the image carries only weak within-mild signal (linear probe r about 0.3). See
`decoder/fig6_wall_side_by_side.py`.

## Fix under test
A hurdle gate that leaves the reported regressor (`p1disc_denoise_hfa`) untouched:

    MD_gated    = p * MD_reg + (1 - p) * 0                  (PAPILA; MD_reg = published grape-md axis)
    field_gated = p * field_reg + (1 - p) * normal52(age)   (GRAPE pointwise; normative_242, td_report convention)

p = P(glaucoma | image) from a classifier trained ONLY on public colour-fundus data that has both classes
from the same source:
- RIM-ONE DL (Spain, 3 hospitals, disc crops; 313 normal / 172 glaucoma), both official random splits.
- HYGD (Israel, Topcon, PhysioNet open access; 199 GON- / 548 GON+).
- Excluded: SMDG and any pool containing PAPILA. No PAPILA or GRAPE datum is used to fit or tune the gate.

Features: frozen RETFound ViT-L, [CLS || mean patch], 2048-d, plain `val_transform` (resize 224), no TTA.
Images are used as distributed. PAPILA and GRAPE both use the full image (`frozen_*_full.npy`).
Classifier: StandardScaler + L2 logistic regression, class_weight="balanced"; C picked by inner
patient/source-grouped 5-fold CV on the public pool (AUC). The final gate is refit on all public data.
Mixing weight: the raw predicted probability, with no threshold and no temperature.

## Pass criteria (all must hold)
| # | Test | Pass |
|---|---|---|
| P1 | PAPILA healthy+suspect mean signed MD error (pred - measured) | magnitude reduced by >= 50% vs ungated |
| P2 | PAPILA Pearson r, all eyes / glaucoma eyes | >= 0.745 / >= 0.746 |
| P3 | PAPILA AUC, glaucoma vs healthy+suspect, gated MD | >= 0.78 |
| P4 | GRAPE OOF pointwise MAE (gated fields) | <= ungated + 0.05 dB |
| P5 | Gate shortcut control: leave-one-source-out AUC (RIM-ONE <-> HYGD), mean | >= 0.80 |

Also reported, not gating: PAPILA MD MAE before/after, per-label mean prediction, field-mode variant,
GRAPE p distribution.

PAPILA is scored once. If the gate fails, it is reported as failed, and the pass bars are not changed.

## Result (scored once, 2026-12-08): FAIL (1 of 5 criteria passed)
| # | Ungated | Gated | Pass? |
|---|---|---|---|
| P1 healthy+suspect bias | -5.53 dB | +1.16 dB (79% smaller) | yes |
| P2 r all / glaucoma | 0.766 / 0.768 | 0.416 / 0.402 | no |
| P3 AUC | 0.799 | 0.744 | no |
| P4 GRAPE pointwise MAE | 4.058 | 6.296 | no |
| P5 LOSO gate AUC | - | 0.63 (RIM-ONE 0.54, HYGD 0.73) | no |

Why it failed: the gate learned to recognise each SOURCE, not glaucoma. Inner-CV AUC is 0.98, but it
falls to 0.63 across sources. It calls almost every PAPILA eye normal (mean p 0.013 even for glaucoma)
and 64% of GRAPE's all-glaucoma eyes normal. P1 passed only because everything collapsed to 0 dB.
Two small public sets with frozen features cannot give a camera-invariant glaucoma classifier. Any
retry needs a large multi-camera pool (e.g. AIROGS, about 100k images) and its own new pre-registration.
Code and numbers: `docs/specs/healthy_gate/`.
