# External-validation strategy + minimal edits (2026-11-30) — PROPOSED, NOT APPLIED

Basis: 3 research agents (literature, Ophthalmology Science requirements, repo audit) + llm-council
(5 advisors, 5 anonymous peer reviews; all 5 reviewers picked the same plan). Old text quoted from
the live Doc export of 2026-11-30.

## Verified facts behind the edits
- Park 2026 Methods (PMC13342117): "The datasets from PNUH and YPNUH were used as the training and test
  sets, respectively. There was no overlap of patients between the training and test datasets."
  -> Park WAS tested at a second hospital. Huang 2025 (MLEDL) too. Our "only study with external
  validation + severity-stage error" claim is false.
- PAPILA (p1disc_denoise_hfa, grape-md axis, recomputed): r 0.766; max predicted MD -4.72 dB;
  142/164 over-predicted; at -6 dB cutoff sensitivity 37/37, specificity 32/127 (25%).
- Leak: scripts/train_folds.sh:46 `--select mae_slope` with `--val-json fold{f}_val.json` -> epoch
  picked on held-out patients (warm-start stage early-stopped the same way). From logs
  (agent-computed, not recomputed by me): last epoch 4.184, nested 4.24-4.28, vs reported 4.058.
  PAPILA untouched.

## Must-do text edits (no computation)

1. Title
   OLD: Open-Source Prediction of Visual Fields from Fundus Images: An Externally Validated Deep Learning Model
   NEW: Open-Source Prediction of Visual Fields from Fundus Images, with Cross-Country External Validation of Severity
   Why: only MD was tested externally, not the 52-point field.

2. Abstract, Conclusions (last two sentences)
   OLD: To our knowledge, no other fundus-to-VF study reports both external validation and error by severity stage. Such models could help triage patients for perimetry where access is limited.
   NEW: To our knowledge, it is the first fundus-to-VF model validated in a public cohort from another country, camera and perimeter. It ranked eyes by severity there, but its decibel scale needs local calibration and it did not separate normal fields from mild loss.
   Why: old novelty claim is false; triage contradicts 25% specificity.

3. Introduction
   OLD: Only the last was tested at another hospital, in the same country and on the same perimeter, and it did not report error by severity stage.
   NEW: Both were tested at a second hospital in the same country and on the same perimeter, and only the 2026 model reports error by severity stage.
   OLD: The 2026 model reports error at each severity stage, so its published errors can be re-weighted to a matched mix, but it was not tested on an external cohort.
   NEW: Because the 2026 model reports error at each severity stage, its published errors can be re-weighted to a matched mix.

4. Results, PAPILA paragraph — append after "...by 3.5 dB on average."
   ADD: No predicted MD was above -4.7 dB.

5. Discussion, PAPILA paragraph
   OLD: PAPILA9, from another country and perimeter, makes this, to our knowledge, the only fundus-to-VF study that reports both external validation and error by severity stage.
   NEW: PAPILA9, from another country, camera and perimeter, makes this, to our knowledge, the first fundus-to-VF model validated outside its development country and perimeter.
   OLD: predictions showed more loss than measured, because the development cohort contains almost no healthy eyes
   NEW: predictions showed more loss than measured, consistent with a development cohort that contains almost no healthy eyes
   ADD (after that sentence): The model therefore ranked eyes that already had loss but could not separate a normal field from mild loss.

6. Discussion, final sentence
   OLD: Such models could extend glaucoma assessment to settings without perimetry, complementing rather than replacing formal VF testing
   NEW: Such models could help estimate severity in patients already under glaucoma care where perimetry is scarce, complementing rather than replacing formal VF testing

7. Limitations
   OLD: because we know of no other public dataset that pairs fundus photographs with per-location fields.
   NEW: because we know of no other public dataset that pairs colour fundus photographs with per-location fields.
   Why: Harvard FairVLMed pairs SLO images with 52-point fields.

8. Figure 6 legend
   OLD: because GRAPE has almost no healthy eyes, but rank eyes by severity
   NEW: consistent with GRAPE having almost no healthy eyes, and no prediction is above -4.7 dB, but they rank eyes by severity

## Decide at the meeting

A. Checkpoint leak (biggest acceptance risk)
   - Option 1 (clean, recommended): retrain BOTH stages with a rule fixed in advance (train the configured
     number of epochs, keep the last), save per-epoch OOF predictions, then re-run stage errors, the Park
     comparison AND the PAPILA eval/AUC on the new checkpoints. Report whatever comes out.
   - Option 2 (minimal): keep the current model, disclose in Methods, add the last-epoch sensitivity
     analysis (4.18 dB), and demote the Park comparison to "provisional". Draft Methods sentence:
     "Because this choice used the held-out patients, internal metrics may be optimistic; keeping each
     fold's final epoch instead gave a pooled MAE of 4.18 dB." Also disclose that the reported
     configuration was chosen among variants scored on the same folds.

B. Restore AUC 0.89 (MD <= -6, n=37) — all 5 advisors favoured it; you cut it on 2026-11-18.
   One Results sentence. Do NOT pair it with a triage claim (specificity 25% at -6 dB).

C. 40-eye recalibration (held-out MD error ~3.0 dB) — advisors split. If used, one sentence labelled
   post hoc with its CI; it fixes the average offset only, not the normal-end blindness.

## Cheap journal items (optional)
TRIPOD+AI checklist as supplement; participant-flow numbers; representativeness table; fill
Financial Support / word count / repo DOI placeholders; disclose co-author's editorial-board role in
the cover letter.
