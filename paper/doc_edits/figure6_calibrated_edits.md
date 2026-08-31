# Figure 6 -> calibrated version: drop-in Google Doc edits

Written 2026-08-30. Figure files:
`paper/figures/Figure6_papila_external_validation_calibrated.{png,tif}`
(generator `decoder/make_figure6_calibrated.py`; numbers in
`decoder/results/auto/papila_figure6_calibrated.json` and
`decoder/results/auto/papila_calibration_transfer_grapemd.json`).

**Mechanics** (see the paper-doc-editing rules): edit the doc IN PLACE. Every FIND below was
verified to occur **exactly once** in the current export, uses straight apostrophes and plain
hyphens, and contains **no superscript citation numbers** — so `replaceAllText` is safe. Abort any
edit whose `occurrencesChanged != 1`.

**Numbers used below** — all reproducible torch-free:

| quantity | value |
|---|---|
| zero-shot Pearson r (unchanged, still the headline) | 0.765 |
| zero-shot offset from identity | ~9 dB |
| calibrated per-eye MD error, leave-one-patient-out | 2.96 dB (95% CI 2.48-3.50) |
| Pearson r of the plotted calibrated points | 0.748 |
| calibration saturates at | 20 patients / 40 eyes |
| held-out error at that size | 3.05 dB (95% of draws 2.66-3.50) |

---

## E1 — Methods, one word, so a calibrated decibel number is not self-contradictory

The paper currently promises no decibel differences on PAPILA. It can now report one, because the
scale is fitted on PAPILA itself rather than assumed.

**FIND**
```
we report correlation rather than a difference in decibels
```
**REPLACE**
```
we report correlation rather than a raw difference in decibels
```

---

## E2 — Methods, replace the last sentence of the external-validation paragraph

**FIND**
```
Predictions were rescaled to GRAPE's sensitivity scale by a linear fit on GRAPE eyes alone, which sets the horizontal-axis units in Figure 6 and leaves the correlation unchanged.
```
**REPLACE**
```
Predictions were rescaled to GRAPE's sensitivity scale by a linear fit on GRAPE eyes alone, which leaves the correlation unchanged. That scale does not carry over to PAPILA, so we separately estimated the cost of moving the model onto a new cohort's own scale: we fitted a two-parameter linear map from predicted to measured mean deviation on a subset of PAPILA and scored only the eyes left out of it. Subsets were drawn at the patient level, keeping both eyes of a patient together, so no eye informed its own calibration. Figure 6 shows this map fitted leave-one-patient-out; we also swept the number of calibration patients from 2 to 41, repeating each size 400 times, to find how many are needed.
```

---

## E3 — Results, extend the PAPILA paragraph

**FIND**
```
correlation was weak in the small suspect subgroup (r 0.27) and uninterpretable in the healthy subgroup (n=9).
```
**REPLACE**
```
correlation was weak in the small suspect subgroup (r 0.27) and uninterpretable in the healthy subgroup (n=9). Zero-shot the predictions ranked PAPILA eyes correctly but lay about 9 dB below their measured mean deviations, so decibel differences were not interpretable. Fitting a two-parameter linear map on PAPILA patients and scoring only eyes excluded from that fit removed the offset (Figure 6): per-eye mean deviation error was 2.96 dB (95% CI 2.48-3.50). The benefit saturated at about 20 patients, or 40 eyes, where held-out error was 3.05 dB (95% of random draws 2.66-3.50).
```

---

## E4 — Figure 6 legend, full replacement

Also fixes a pre-existing mismatch: the current legend describes a **mean-sensitivity** x-axis,
but the figure file in the repo is the **mean-deviation** version.

**FIND**
```
Predicted severity, the mean of an eye's 52 predicted sensitivities on GRAPE's scale, versus measured 30-2 mean deviation in the independent PAPILA cohort (164 eyes, 82 patients). Each point is one eye, colored by its clinical label; the dashed line is the least-squares fit. Overall Pearson r = 0.765, glaucoma subgroup r = 0.766.
```
**REPLACE**
```
Predicted versus measured mean deviation for 164 eyes of 82 patients in PAPILA, an independent cohort, no eye of which was used in training. Each point is one eye, colored by its clinical label; the gray line is identity and the dashed line the least-squares fit. Predictions are shown after a two-parameter linear map onto PAPILA's mean deviation scale, fitted leave-one-patient-out so that no eye contributed to its own calibration; per-eye error is 2.96 dB (95% CI 2.48-3.50). Without that map the same predictions rank eyes equally well (overall Pearson r = 0.765, glaucoma subgroup r = 0.766) but lie about 9 dB below the identity line. The plotted points give r = 0.748 rather than 0.765 because each eye is calibrated by a separate fit, so the composite is not one linear map.
```

### E4b — the legend's abbreviation line (GRAPE no longer appears in it)

**FIND**
```
dB = decibel; GRAPE = Glaucoma Real-world Appraisal Progression Ensemble; PAPILA = dataset with fundus images and clinical data of both eyes of the same patient.
```
**REPLACE**
```
dB = decibel; PAPILA = dataset with fundus images and clinical data of both eyes of the same patient.
```

---

## E5 — Discussion, add-on (also fixes the stray double period)

**FIND**
```
so the model orders unseen eyes by severity in a cohort it never saw..
```
**REPLACE**
```
so the model orders unseen eyes by severity in a cohort it never saw. Ranking transferred, but the decibel scale did not: the development cohort contains no healthy eyes and records sensitivity against a different instrument's reference, so zero-shot the model never predicts a normal field. Measuring roughly 40 eyes in the target cohort corrected both, after which out-of-sample per-eye error was about 3 dB. That is a deployment requirement rather than a limit on the structure-function signal, though it was estimated in one external cohort and would need confirming in another.
```

---

## E6 — Abstract, OPTIONAL (+15 words; abstract is 331/350, so this lands at ~346)

**FIND**
```
On PAPILA, predicted severity correlated with the measured 30-2 mean deviation (r 0.765 overall; r 0.766 in the glaucoma subgroup).
```
**REPLACE**
```
On PAPILA, predicted severity correlated with the measured 30-2 mean deviation (r 0.765 overall; r 0.766 in the glaucoma subgroup); recalibrated on PAPILA patients, per-eye mean deviation error in held-out eyes was 2.96 dB.
```

---

## Things to check by hand after applying

1. **The r 0.748 vs 0.765 gap is real and is explained in the legend (E4).** Do not "fix" it by
   quoting 0.765 on the figure: a single linear map cannot change a correlation, but
   leave-one-patient-out fits 82 slightly different maps, so the composite is not one map.
2. **This is the paper's first PAPILA decibel number.** It is legitimate only because the scale is
   fitted on PAPILA, not assumed from GRAPE. E1 exists so the Methods promise still holds.
3. **The old figure file is still on disk** (`Figure6_papila_external_validation_MD.png`). Delete
   it only after the new figure is in the doc.
4. **Not covered here:** the Octopus decibel-reference correction (`+3.98` dB) and the Table 2
   consequences in `docs/specs/2026-08-30-octopus-scale-and-md-calibration-plan.md` sections 2
   and 5. Every number above is exactly invariant to that constant, so these edits can land first.
