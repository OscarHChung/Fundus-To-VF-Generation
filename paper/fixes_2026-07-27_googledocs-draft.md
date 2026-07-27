# Fundus2VF — main fixes for the current Google Docs draft (2026-07-27)

Against `~/Downloads/Fundus2VF Paper Draft - Google Docs.pdf` (16 pp). Newer than the copy in
`paper/`. Verified against the frozen OOF cache and the verified comparator-paper notes.

**Do these 8 first (A1–A8 = wrong; B1–B6 = redundant, ~1 page of cuts).**
Everything below is find → replace, in document order.

---

## A. Incorrect — fix before anyone reads it

### A1. Abstract claims exclusivity the paper itself disproves ⚠ highest risk
The abstract says we "uniquely" externally validated. **Huang et al. (ref 7) DID externally
validate** (446 records, Peking University Third Hospital) — your own Table 2 and Discussion say so.
A reviewer who reads the abstract then Table 2 sees a contradiction in the same manuscript.

**Find** (Abstract, final paragraph):
> performs better than a recent private-data model at matched disease severity, and was uniquely tested against an independent external cohort.

**Replace:**
> performs better than a recent private-data model at matched disease severity, and is externally validated on a public cohort from a different country and perimetric protocol — the only such result a reader can re-run.

The Discussion's qualified version ("first ... validated on a fully independent, **publicly
available** cohort drawn from a different country and a different perimetric protocol") is fine as
written. Do **not** loosen it to "first externally validated" anywhere.

### A2. Literal `TO DO` left in the manuscript
**§2.2 Feature Engineering**, line directly under the heading, reads `TO DO`. **Delete it.**

### A3. RETFound is cited to the wrong reference
§2.4 cites the RETFound ViT-L encoder as **(11)**. Ref 11 is **Kanamori et al.** (RNFL thickness vs
VF sensitivity). RETFound is **ref 10** (Zhou et al., *Nature* 2023) — already cited correctly in §2.2.

- **§2.4:** "the RETFound Vision Transformer (ViT-Large) encoder **(11)**" → "**(10)**"
- Ref 11 (Kanamori) is then uncited. Cheapest fix that avoids renumbering: **§1.0 Introduction**,
  change "correlate with functional vision loss in glaucoma **(3,4)**" → "**(3,4,11)**".
  (Alternative: delete ref 11 and renumber 12→11, 13→12.)

### A4. Reference 6 is a ResearchGate stub, not a citation
**Find:**
> 6. (PDF) Deep learning-based prediction of 24-2 visual field from fundus photographs in glaucoma. ResearchGate. 2026 Mar 29. doi:10.1007/s00417-026-07141-3

**Replace:**
> 6. Park K, Kim H, Moon S, et al. Deep learning-based prediction of 24-2 visual field from fundus photographs in glaucoma. Graefes Arch Clin Exp Ophthalmol. 2026. doi:10.1007/s00417-026-07141-3

*Confirm the author list on PubMed before submitting* — it came from a prior verification pass, not
from the PDF in front of me. This is your primary comparator; a ResearchGate URL will be desk-rejected.

### A5. Calibrated slope disagrees between Abstract and body
Abstract says **0.64**; §3.2 and the Figure 3 legend both say **0.65**. True value is 0.645.

**Abstract, find:** "(0.64 slope after variance-matched calibration)" → **"(0.65 ...)"**

### A6. The test–retest sentence cites the wrong paper and the wrong threshold
"Below 20 dB" is not what the literature says (it is ~15–19 dB), and the SD-vs-sensitivity numbers
are **not** in Artes et al. 2002 (they report percentile retest limits, not SDs).

**Discussion, find:**
> the retest standard deviation is below 2 dB near 30 dB but exceeds 7 dB near 7 dB, and sensitivities below 20 dB are widely regarded as unreliable (13).

**Replace:**
> the retest standard deviation is below 2 dB near 30 dB but exceeds 7 dB near 7 dB (13), and sensitivities below roughly 15–19 dB are widely regarded as unreliable (14).

**Reference list — replace ref 13, add ref 14:**
> 13. Henson DB, Chaudry S, Artes PH, Faragher EB, Ansons A. Response variability in the visual field: comparison of optic neuritis, glaucoma, ocular hypertension, and normal eyes. Invest Ophthalmol Vis Sci. 2000 Feb;41(2):417–21. PubMed PMID: 10670471.
> 14. Gardiner SK, Swanson WH, Goren D, Mansberger SL, Demirel S. Assessment of the reliability of standard automated perimetry in regions of glaucomatous damage. Ophthalmology. 2014 Jul;121(7):1359–69. doi:10.1016/j.ophtha.2014.01.020

### A7. Table 2, Huang row: quotes the external number as if it were the pooled internal one
Every other row reports internal pooled MAE; Huang's row reports 4.42, which is their *external*
figure. Their internal fundus-only (disc ROI) is **3.903**. The External-validation cell is also
truncated ("Private cohort,").

- Pooled MAE cell: `4.42 (fundus-only)` → **`3.90 internal / 4.42 external (fundus-only, disc ROI)`**
- External validation cell: `Private cohort,` → **`Yes — private cohort (Peking Univ Third Hospital, 446 records)`**

### A8. The sensitivity-vs-total-deviation scale is mixed and never reconciled
§2.2/§2.3 say the target is **total deviation**, but §3.2 and Figure 3 are on the **sensitivity**
scale, and the severity bands (mild ≥22 dB, moderate 15–22, severe <15) are *only* definable as
sensitivity. Both are correct — one sentence closes it. **Add at the end of the prediction-target
paragraph:**

> Because total deviation is a fixed per-location offset from the age-matched normative field, the error metrics reported here (MAE, RMSE, and bias) are numerically identical on the sensitivity and total-deviation scales; correlation and regression slope are reported on the sensitivity scale, on which the severity bands used throughout (mild ≥22 dB, moderate 15–22 dB, severe <15 dB) are defined.

Do **not** convert the paper to all-TD — it makes the ≥22 dB bands impossible.

---

## B. Redundant — this is where the length is

### B1. Delete §2.3 "Prediction Target" as a section (biggest single cut)
Its second sentence repeats §2.1 nearly verbatim ("samples retinal sensitivity at 54 fixed
coordinates over the central 24° using a 6° lattice"), and §2.2 already states the target is
per-location total deviation on the 24-2 grid.

**Keep only this, appended to the end of §2.2**, then delete the §2.3 heading and the rest:
> The model output a 52-element vector of predicted total deviation, one per analyzed 24-2 location (the two physiological blind-spot points were excluded), and performance was evaluated by MAE against the measured field.

(Then put the A8 sentence after it. Renumber §2.4→§2.3, §2.5→§2.4.)

### B2. §2.2, delete the G1 remapping repeat
§2.1 already describes the KD-tree remapping in full, with Figure 1. **Delete from §2.2:**
> For GRAPE samples, Octopus G1 measurements were spatially remapped to the 24-2 format with a custom algorithm that preserves regional VF structure. That mapping algorithm is released open source as part of this research.

### B3. §3.1, delete the forward-referencing composition sentence
Repeated almost word-for-word in §3.2. **Delete:**
> Our 17.2% severe locations exceeds the 13% implied by the published pooled and stratified values of the model we compare with, which is why the pooled errors in Table 2 must be composition-adjusted before they are compared.

### B4. §3.2, delete the sector-naming explanation (it is verbatim in the Table 1 legend)
**Delete:**
> Garway-Heath sectors are named for regions of the optic disc rather than of the field, and the map crosses: superior-field points project to inferior-disc sectors, and the temporal field wedge projects to the nasal disc.

The following sentence ("The two worst sectors are the inferior-disc sectors that serve the superior
visual field...") already carries the point.

### B5. Discussion ¶1 duplicates the Abstract and ¶2
4.10 / 3.27–3.65 / 3.91 appear in the Abstract, §3.2, Discussion ¶1 **and** ¶2. **Cut ¶1 down to:**
> We developed and externally validated an open-source model that predicts the full Humphrey 24-2 VF from a single fundus photograph, trained only on open data. The result shows that fundus photographs carry enough information to approximate functional loss when paired with an anatomically informed decoder, and that this can be demonstrated reproducibly on open data.

(¶2 already states the numbers against Park et al.)

### B6. The "indirect comparison" caveat is stated three times
Full versions in §2.5, §3.2, and Discussion ¶2. **Keep §3.2's** (the longest and best placed).
In **§2.5**, cut to: "Neither model was retrained and no new data were used; both re-weighted figures
are therefore estimates and the comparison is post hoc." In **Discussion ¶2**, cut "because the two
models were never run on the same data, no confidence interval can be placed on the difference"
(already in §3.2).

---

## Also worth a look, not blocking
- **§3.1 "mean age 42.5 years"** — verify against GRAPE; it drives the "predominantly younger cohort"
  limitation and reviewers will check it.
- **Page 10, "Error increased with depth of field loss (Figure 5)"** — Figure 5 is the example fields,
  not the error-vs-severity result. Either drop the pointer or change it to "(Figure 5 shows
  representative examples)".
- **Abstract**, the G1-to-24-2 sentence sits inside the conclusions paragraph. Move it up to the
  methods sentences or cut — it is a method, not a finding.
- **Table 2, Kang row** is all em-dashes. Fine (they report MSE/PSNR only, no MAE, no external
  validation) — do not fill it with SSIM 0.48; that number is unverifiable in the source.
