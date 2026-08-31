# Octopus decibel reference + external MD calibration — design & execution plan

**Status:** proposed, not executed. Written 2026-08-30.
**Trigger:** a Google-Doc comment on Figure 6 — "it only ever guesses ~−10 dB, never healthy."
**Scope:** one correctness fix (blocking), one new reportable result, one out-of-scope data lever.

---

## 1. Diagnosis (all verified this session, torch-free from the frozen caches)

The model never predicts a normal field. For the 74 PAPILA eyes whose true MD is better than
−2 dB, it predicts **−9.08 dB**. That 9 dB decomposes into two independent causes:

| cause | size | nature |
|---|---|---|
| GRAPE decibels are Octopus-referenced, scored against a Humphrey normative | **3.98 dB** | a unit bug — fixable |
| model never saw a healthy eye in training | **5.10 dB** | a data limitation — not fixable in code |

### 1a. The unit bug is documented, not inferred

- GRAPE (Sci Data 2023, doi:10.1038/s41597-023-02424-4) used an **OCTOPUS 900, G1 program,
  stimulus size III**, and released the raw `Values` table with no conversion.
- 0 dB is **10,000 asb on the HFA** and **4,000 asb on the Octopus** → 10·log₁₀(2.5) = **3.98 dB**.
  Octopus reads ~4 dB lower for the same eye.
- The GRAPE paper asserts *"The 'Values' in Octopus VF reports is equal to the light sensitivity
  values in VF reports measured by Humphrey Field Analyzer (HFA)"* — with no calibration,
  conversion factor, or validation. This assertion is the origin of the error.
- `scripts/vf_test_converter.py::g1_to_hvf` converts the **sampling pattern** (KD-tree assignment,
  averaging, nearest-fill) and never touches the values. The manuscript's own wording is precise
  ("the Octopus G1 **pattern**"); the units were never converted.
- Independent confirmations: GRAPE's own published MD is **−7.21** (Octopus normative) vs
  **−12.27** computed against a Humphrey normative (5.06 dB gap); GRAPE-vs-UWHVF mean-sensitivity
  gap **4.07 dB**; the 30 healthiest GRAPE eyes show a *flat* −5.6 dB TD map (SD **0.83 dB** across
  52 locations — a uniform depression, not glaucoma); at matched MD, GRAPE fields are 2.5–3.3 dB
  less spatially patterned than real Humphrey fields.

### 1b. What the unit bug touches

- **NOT the headline MAE.** 4.102 dB is invariant to a constant applied to predictions and targets
  alike. Same for RMSE, r, slope, and the test-retest floor. Assert this in a test.
- **Severity band membership.** Bands are thresholds on measured sensitivity, so a shift moves
  which locations land where. The 22/15 dB cuts come from Hodapp-Parrish-Anderson (a **Humphrey**
  system, MD −6/−12) and were applied to Octopus values.
- **Table 2 / the composition-adjusted claim.** See §2.2 — this is the load-bearing consequence.
- **Figure 6's absolute dB.** Correlation is unaffected (affine invariance).

---

## 2. Fix 1 — unit conversion (BLOCKING, do first)

### 2.1 Implementation

Apply `+3.98` to GRAPE sensitivities **once, at build time**, so nothing downstream has to know:

- `scripts/vf_test_converter.py::g1_to_hvf` — add the constant after the KD-tree map, before the
  masked grid is assembled. Keep the masked sentinel (100.0) and the `−1` unseen marker OUT of the
  shift; shift only real sensitivities.
- Define it as a named constant (`OCTOPUS_TO_HFA_DB = 3.98`) with the derivation in a comment.
- Rebuild: `python scripts/build_longitudinal_grape.py`, then re-run `diagnostics.py split-long`
  ONLY if the folds are regenerated — they must **not** be (`decoder/results/cv_long` is frozen).
- The OOF caches hold predictions from models trained on unshifted targets. Do **not** retrain.
  Instead shift both `vp` and `vt` at read time, or regenerate caches with a shifted target loader.
  Retraining is unnecessary: the network learns an offset trivially and the shift is exactly
  invertible.

### 2.2 Recompute and re-argue Table 2 — expect the claim to weaken

Measured this session (`+3.98`, same 22/15 cuts):

| band | ours published | ours corrected | Park | win published | win corrected |
|---|---|---|---|---|---|
| mild | 2.90 | 3.02 | 3.09 | +0.19 | **+0.07** |
| moderate | 4.06 | 5.61 | 5.66 | +1.60 | **+0.05** |
| severe | 8.43 | 9.01 | 9.15 | +0.72 | **+0.14** |
| % severe locations | 17.2% | **13.1%** | ≤13.5% ceiling | holds | **fails** |

Composition-adjusted headline: **3.27–3.65 → 3.81–3.87** against Park's 3.91. Park re-weighted to
our composition: 4.69 → 4.18.

**And it is not robust to the exact constant.** At +4.07 (measured) the range is 3.87–4.02 and at
+5.06 (GRAPE's own MD gap) it is 3.93–4.15 — both a tie or a loss. Any honest write-up must report
this sensitivity rather than pick the most favourable constant.

**Recommended reframing:** drop "lower than Park in every severity band under every composition"
and claim **comparable accuracy achieved with open data and a reproducible pipeline**. The
reproducibility + external-validation story was always the stronger contribution, and it does not
depend on a 0.1 dB margin.

Sophia's Doc comment on that exact passage — *"we are assuming that their severity staging is the
same as ours?"* — is this same issue, reached independently. Note also that Park predicts **total
deviation** and states no thresholds, so the staging assumption is doubly unverified.

---

## 3. Fix 2 — target-domain calibration (NEW, reportable)

### 3.1 Why the obvious fixes fail — record these so nobody re-attempts them

- **A constant shift cannot work.** Shifting so normal eyes land at 0 (+9.08) makes the advanced
  eyes read **13.76 dB healthier than they are** — the worst eye, truly −30.5, reads −10.4.
  Clinically the least acceptable failure mode.
- **The paper's own variance-matched de-shrink does not transfer.** Fitted on GRAPE eye-level MD
  the factor is only **k = 1.097** (pred SD 5.22 vs true SD 5.73): *within* GRAPE the model looks
  well calibrated. Applying it to PAPILA moves MAE 4.15 → 3.97. The compression is real but it is
  **not a GRAPE-estimable quantity**, because GRAPE's true MD spans only −33 to −3 and the
  miscalibration lives at the normal end GRAPE does not contain.
- **Co-training on PAPILA MD** already failed a pre-registered gate (+0.019 < 0.02) and would
  destroy PAPILA's status as an external cohort. Dead.

### 3.2 The design that does work

Keep the zero-shot result as the headline (ranking transfers: **r 0.765**, and glaucoma-vs-rest
**AUC 0.807 [0.736–0.868]**), then report calibration as a *separate, honestly-labelled* analysis:
fit the 2-parameter affine map on a small **patient-disjoint** calibration subset of the target
cohort and score the held-out remainder.

Measured this session (unit-corrected predictions, patient-clustered, 400 repeats):

| calibration patients | eyes | held-out MAE | 95% range |
|---|---|---|---|
| none (zero-shot) | 0 | 4.15 | — |
| 5 | 10 | 3.64 | [2.95, 6.17] |
| 10 | 20 | 3.28 | [2.88, 4.42] |
| **20** | **40** | **3.14** | **[2.75, 3.66]** |
| 41 | 82 | 3.08 | [2.60, 3.67] |

It saturates by ~20 patients. The clinically useful statement is: *"transferring this model to a
new cohort requires roughly 40 eyes with measured fields to calibrate; after that, per-eye MD
error is 3.1 dB out of sample."* That is a deployment recipe, not an excuse.

**Hard rule:** the in-sample affine fit (MAE 2.89–2.95, fitted on all 164 eyes) must NEVER be
reported as an external result. Any script producing it must label it `DIAGNOSTIC ONLY` — see
`decoder/papila_shared_axis_figs.py`.

### 3.3 Implementation

New script `decoder/papila_calibration_transfer.py`:
- reads the frozen `papila_pred_p1disc_denoise_f{0..4}.npz` + the grape-md report (torch-free);
- patient-clustered repeated split; sweeps calibration-set size; emits MAE + bootstrap CI;
- writes `decoder/results/auto/papila_calibration_transfer.json` and a curve figure;
- a test asserting the held-out MAE never uses a calibration eye (leakage guard).

---

## 4. Fix 3 — the actual cure (out of session scope)

Neither fix above makes the model able to *recognise* a normal field; both only rescale what it
already ranks. That needs training data containing healthy eyes. GRAPE's healthiest record is
−3.1 dB raw (+0.9 corrected) and there is exactly one of it.

Per `docs/history/` and prior sessions, the only realistic source is **OHTS (dbGaP phs000240)** —
disc photographs plus 24-2 fields including ocular hypertensives with normal fields, i.e. exactly
the missing stratum. That is a data-access project (weeks), not a coding task. PAPILA and HYGD are
MD/label-only and cannot supply per-point targets.

---

## 5. Execution order for a session

1. **Confirm nothing else assumes the old scale.** Grep for hard-coded 22/15 and for any comment
   claiming HFA equivalence.
2. **Fix 1**, with an invariance test: pooled MAE / RMSE / r / slope must be bit-identical
   pre- and post-shift. If any moves, the shift leaked into a masked cell.
3. **Recompute** Table 1, Table 2, the composition analysis and the severity mix. Produce the
   sensitivity table across +3.98 / +4.07 / +5.06 rather than a single constant.
4. **Fix 2**: build `papila_calibration_transfer.py`, emit the curve and JSON.
5. **Add the AUC** (0.807) to the external-validation reporting — it is computed but unreported.
6. **Rewrite the Discussion**: comparable-not-superior vs Park; the scale correction as a methods
   contribution warning other GRAPE users; the no-healthy-eyes limitation stated plainly; the
   suspect subgroup explained as range restriction (expected r 0.28 from Thorndike case II,
   observed 0.27) rather than left hanging as a failure.

**Do not** touch `decoder/results/cv_long` (frozen folds), retrain any model, or change Figure 6's
per-axis scaling to a shared axis — the shared-axis panels in `decoder/results/auto/` are
diagnostics for understanding the offset, not paper figures.
