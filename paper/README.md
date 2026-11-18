# Paper figures & tables — Fundus2VF (assembled 2026-07-12)

All figures and tables the manuscript needs, in one place. Content matches the author-decided
revision in `../Fundus2VF_paper_revision.md` and the verified numbers in
`../paper/headline_results.md`.

**Reported model:** `p1disc_denoise` — disc-crop-only recipe with Theil-Sen per-point trajectory
target-denoising (train-only; validation always scored against the raw HVF → leak-free).
**Headline:** pooled pointwise MAE **4.10 dB** (95% CI 3.79–4.45), Pearson r **0.69**, calibrated
slope **0.65**, over leak-free per-patient 5-fold CV (631 records / 263 eyes / 144 patients).

## Honest-framing guardrails (do not violate in the manuscript)
1. **Do not claim native sub-4.0 dB** — the 95% CI upper bound is 4.45.
2. **Raw slope (0.55) does not clear 0.60.** Only the calibrated (0.65) and disattenuated (0.65)
   slopes do. Do not imply the raw slope clears 0.60.
3. **PAPILA dB MAE (~26 dB) is not meaningful** and must not be reported — 24-2 vs 30-2 scale
   mismatch. Report correlation only (overall r 0.765; glaucoma subgroup r 0.766).
4. **Composition-adjusted superiority (3.27–3.65 vs 3.91)** is the reliable head-to-head claim, not
   a native pooled-MAE win (native 4.10 vs 3.91 is a case-mix inversion).

---

## Figures

**All final figures live in `submission/1_upload/` (`fig1.tif`–`fig6.tif`, numbered as in the
Google Doc, with 1600-px copies in `submission/1_upload/preview_png/`).** They are built from the
Humphrey-unit model (`p1disc_denoise_hfa`). The old `paper/figures/` folder (Octopus-unit, with
Figures 3 and 4 swapped) was removed on 2026-11-18.

| # | File | Shows |
|---|---|---|
| **1** | `submission/1_upload/fig1.tif` | G1→24-2 mapping, GRAPE patient 110 OD |
| **2** | `submission/1_upload/fig2.tif` | Model pipeline |
| **3** | `submission/1_upload/fig3.tif` | Predicted vs measured pointwise sensitivity (32,812 points), y = x only |
| **4** | `submission/1_upload/fig4.tif` | Per-location MAE, OS/OD, 6 Garway-Heath sectors |
| **5** | `submission/1_upload/fig5.tif` | Example predicted fields by severity |
| **6** | `submission/1_upload/fig6.tif` | PAPILA external validation, zero-shot predicted MD vs measured 30-2 MD, y = x only (r 0.766) |

**Regenerate all six (torch-free, from the frozen OOF caches):**
```bash
python paper/submission/3_build/make_submission_figures.py   # defaults rebuild exactly this set
```

### Full figure legends (paste-ready)
- **Figure 2:** "Model pipeline. A disc-centered crop of the fundus photograph is encoded by a
  frozen RETFound vision transformer with trainable low-rank (LoRA) adapters; 52 point-queries
  attend over the patch tokens under a fixed retinotopic prior (each query biased toward its
  corresponding peripapillary image region), with global-spatial and severity-correction heads, to
  predict the 24-2 visual field. The model is fundus-only: at inference the sole input is the fundus
  image. During training only (dashed box), the predicted field is compared to GRAPE's measured VF
  (the training label) through a Garway-Heath sector-weighted loss; the canonical six-sector
  Garway-Heath map and the measured VF are used only in training, never as model inputs. Blue =
  frozen (pretrained); green = trained on GRAPE."
- **Figure 3:** "Per-location mean absolute error (top) and mean ground-truth sensitivity (bottom)
  for right (OD) and left (OS) eyes, pooled over leak-free 5-fold out-of-fold predictions
  (631 eyes), with Garway-Heath sector boundaries overlaid. Error is lowest centrally and inferiorly."
- **Figure 4:** "Predicted versus true pointwise 24-2 sensitivity (32,812 locations, 5-fold
  out-of-fold), with the identity line, the raw best-fit line (slope 0.55), and the variance-matched
  calibrated best-fit line (slope 0.65)."
- **Figure 5:** "Representative fundus-to-VF predictions at three severity levels (best case per
  band). Columns: fundus photograph, measured 24-2 VF, predicted VF (shared dB scale). Predictions
  track the measured field, including deep loss in the severe example."
- **Figure 6:** "External validation on PAPILA (164 eyes / 82 patients). Predicted 24-2 mean
  deviation versus measured 30-2 mean deviation; overall Pearson r 0.765 (95% CI 0.625–0.855),
  glaucoma subgroup r 0.766. Absolute dB is not comparable across the two axes — GRAPE's fields
  are recorded on the Octopus G1 decibel reference, which sits ≈4 dB below the Humphrey reference
  PAPILA's mean deviation is expressed on, and the 24-2 and 30-2 patterns use different normative
  databases. Correlation is the valid cross-cohort metric; no identity line is drawn."

---

## Tables

| # | Files | Content |
|---|---|---|
| **1** | `tables/Table1_sectoral_mae.{md,csv}` | Sectoral MAE across the canonical 6 Garway-Heath sectors (3.79–4.43 dB; lowest temporal/nasal, highest inferotemporal/inferonasal). |
| **2** | `tables/Table2_comparison_prior_studies.{md,csv}` | Comparison with prior fundus-to-VF studies (Park 2026, Huang 2025, Kang 2024). |
| **3** | `tables/Table3_composition_adjusted.{md,csv}` | Composition-adjusted head-to-head vs Park et al. 2026 (the reliable comparison). |

---

## Provenance / notes
- All figures reflect the **frozen leak-free per-patient 5-fold OOF** (`decoder/results/cv_long`)
  for the `p1disc_denoise` reported model — PAPILA external validation (Figure 6) now included.
- **Figure 6 was re-run on `p1disc_denoise` on 2026-08-02** (overall r 0.753 → **0.765**, glaucoma
  0.755 → **0.766**, Spearman 0.616 → **0.643**). It had been measured on the older `p1disc`
  champion, whose checkpoints were deleted in the 2026-07-27 cleanup (commit `1cf1960`) — so that
  number was no longer reproducible, and it validated a variant the paper does not report. Both
  caveats are now gone. `headline_results.md`, `Fundus2VF_paper_revision.md`, Table 2 and the repo
  READMEs were all updated to match; **the Google Doc draft still cites the old 0.75 / 0.76.**
- **Figure 6 now uses the mean-deviation x-axis** (`papila_md_scatter.py --mode grape-md`),
  replacing the retired mean-sensitivity version (`Figure6_papila_external_validation.png`,
  deleted 2026-08-30). The swap is a pure affine re-expression of the same 164 predictions, so
  Pearson r (0.765) and Spearman rho (0.643) are bit-identical; it exists because the manuscript
  prose says "predicted mean deviation", which the old axis did not carry. `--mode field` (no
  GRAPE calibration) costs r 0.746 and `--mode sens-cal` 0.740, so `grape-md` is the best of the
  three. Note the predicted-MD axis spans only −8.6 to −23.3 dB while measured MD spans +1.6 to
  −30.5: the model cannot predict a healthy field because GRAPE contains none (its healthiest eye
  is −3.1 dB on the raw scale) and because of the ≈4 dB Octopus-vs-Humphrey reference offset. The
  correlation is unaffected by either.
- Figure 6 was also **restyled** in an earlier pass: the axes previously auto-scaled to a single
  combined range across both variables, which left the whole cloud in one corner, and the
  green/orange/red label palette failed colourblind separation (green↔orange ΔE 5.7 under
  protanopia). Now per-axis limits and a CVD-safe blue→amber→red ramp.
- Figures were copied here (not moved); originals remain under `decoder/results/auto/`.
- Figure 4 uses the **de-cluttered** rebuild (`..._scatter_clean.png`). The busier version
  (`..._scatter.png`) and a 13%-severe variant (`..._scatter_sev13.png`) also exist under
  `decoder/results/auto/` if needed.
