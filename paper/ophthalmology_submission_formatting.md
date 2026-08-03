# Ophthalmology submission — step-by-step runbook

Target: *Ophthalmology* (AAO/Elsevier) Guide for Authors.
Numbers source of truth: the Google Doc draft (`195LR4m2hvNTfbwAgPA4PQmBTYVgWpNDqGqoMQJtHMwk`).
State as of 2026-08-02: **the structured abstract is done.** Everything below is outstanding.

`[SUPPLY]` = information I don't have.

## Files you will end up with

| File | Contents |
|---|---|
| `manuscript.docx` | Title page → abstract → text → acknowledgements → data availability → (AI declaration) → references → figure legends |
| `precis.docx` | Step 19 |
| `Table1.docx`, `Table2.docx` | Step 16 — tables leave the manuscript |
| `fig1.tif` … `fig6.tif` | Step 17 — figures leave the manuscript |
| `cover_letter.docx` | Step 20 |

---

# STEP 1 — Title page

**Delete** everything between the title and the `Abstract` heading — the current `Authors:` block,
the "Usually there are some other journal specific requirements here…" line, the bare
`https://www.sciencedirect.com/journal/ophthalmology/publish/guide-for-authors` heading, and the
empty `Precis` heading (the précis is a separate file — Step 19).

**Paste** in its place. Title stays as is: 103 characters, under the 135 limit.

```
Oscar Chung, [degree]^1; Sophia Y. Wang, MD, MS^2

^1 Department of Mathematics, University of Waterloo, Waterloo, Ontario, Canada
^2 Byers Eye Institute, Department of Ophthalmology, Stanford University, Palo Alto,
  California, USA

Corresponding author:
Sophia Y. Wang, MD, MS
Byers Eye Institute, Stanford University
2370 Watson Court, Palo Alto, CA 94303
sywang@stanford.edu

Address for reprints: [SUPPLY — same as corresponding author, or "Reprints will not be
available from the authors."]

Running head: Open-Source Fundus-to-Visual-Field Model      (40 characters)

Meeting presentation: [SUPPLY — e.g. "Presented in part at the Association for Research in
Vision and Ophthalmology Annual Meeting, [city], [month] 2026." Delete the line if not
presented.]

Financial Support: [SUPPLY — either "None." or agency/company name + city + grant number.]
[If funded, add exactly one of:]
  The sponsor or funding organization had no role in the design or conduct of this research.
  The sponsor or funding organization participated in [...] of the manuscript.

Conflict of Interest: No conflicting relationship exists for any author.
[If any author has disclosures, replace with a per-author summary.]

Key Words: glaucoma; visual field; deep learning; fundus photography;
structure-function relationship

Abbreviations and Acronyms:
CI = confidence interval; cGAN = conditional generative adversarial network;
dB = decibel; GRAPE = Glaucoma Real-world Appraisal Progression Ensemble;
IRB = institutional review board; KD-tree = k-dimensional tree;
LoRA = low-rank adaptation; MAE = mean absolute error; MD = mean deviation;
PAPILA = dataset with fundus images and clinical data of both eyes of the same patient;
RMSE = root-mean-square error; TD = total deviation; VF = visual field;
ViT = vision transformer

Word count: [SUPPLY after final edit]
```

---

# STEP 2 — Abstract

**Done.** All 7 required headings present, 331 words (limit 350), "open-access" wording fixed,
"Fifty-two" fixed, "fundus photograph" fixed. No action.

---

# STEP 3 — Headings

The journal's format is an **unlabeled** Introduction and **unnumbered** section headings.

| Current | Replace with |
|---|---|
| `## 1.0 Introduction` | *(delete the heading entirely — the intro runs without one)* |
| `## 2.0 Methods` | `Methods` |
| `### 2.1 Data Sources and Preprocessing` | `Data Sources and Preprocessing` |
| `### 2.2 Feature Engineering` | `Model Inputs` |
| `### 2.3 Prediction Target` | `Prediction Target` |
| `### 2.4 Model Architecture and Training` | `Model Architecture and Training` |
| `### 2.5 Evaluation` | `Statistical Analysis` |
| `## 3.0 Results` | `Results` |
| `### 3.1 Population Characteristics` | `Population Characteristics` |
| `### 3.2 Model Performance` | `Model Performance` |
| `## 4.0 Discussion` | `Discussion` |

---

# STEP 4 — Delete all six figure/table banners

Figures and tables may not be embedded. Delete these standalone bold lines from the body; the
prose already carries proper inline callouts (`as shown in Figure 1`, `in Table 1`, …).

```
**FIGURE 1: G1-to-24-2 Visual Field Mapping**
**FIGURE 2: Model Pipeline**
**FIGURE 3: Predicted vs. True 24-2 Visual Field Sensitivity**
**FIGURE 4: Prediction Error Across the Visual Field**
**FIGURE 5: Example Predicted Visual Fields by Severity**
**FIGURE 6: External Validation on PAPILA**
**TABLE 1: Sectoral MAE (Garway-Heath)**
**TABLE 2: Comparison with Prior Fundus to Visual Field Studies**
```

---

# STEP 5 — Data Sources and Preprocessing (was §2.1)

## 5a. Replace the mapping paragraph

Replace the paragraph beginning *"The prediction target throughout was the Humphrey 24-2 field…"*
through *"…we took their distance-weighted average."*

This leads with **why** rather than **what**, states the standardization and PAPILA-comparability
payoff, and discloses the fan-in honestly. See "Verified facts" at the bottom of this file.

```
The prediction target throughout was the Humphrey 24-2 field, which samples retinal
sensitivity (dB) at 54 fixed locations on a 6-degree grid within the central 24 degrees. We
predicted this pattern rather than the one GRAPE supplies because the 24-2 is the clinical
standard for glaucoma management and the format in which prior fundus-to-visual-field
regression models report their error; it is therefore the only target on which our errors can
be placed beside published values. A model that emitted Octopus G1 fields would be readable
only against the single prior study that also used that device. The 24-2 grid is also a
subset of the Humphrey 30-2 grid used in our external cohort: all 52 analyzed 24-2 locations
fall on the 30-2 lattice, whereas no G1 location does, so the severity index we carry to
PAPILA is averaged over locations that the external exam also tested.

GRAPE fields, however, were acquired with the Octopus G1 pattern, which places 59 locations
on a denser, non-uniform grid, so a remap was required (Figure 1). Each G1 and 24-2 location
was labeled with its (x, y) position in degrees from fixation, and each G1 point was assigned
to its nearest 24-2 location with a KD-tree (k-dimensional tree). Of the 52 analyzed 24-2
locations, 36 received exactly one G1 point and 11 received the unweighted mean of two or
more; the mean displacement between a G1 point and the location it was assigned to was 2.6
degrees. The remaining 5 locations are not sampled by the G1 pattern at all and were filled
with the value of the nearest mapped location. The conversion is geometric only: it
re-expresses the sampling grid and does not rescale sensitivity between devices. Both
coordinate tables and the conversion routine are released open source as part of this work,
so that any Octopus G1 field can be re-expressed in the 24-2 layout.
```

## 5b. Replace the ethics sentence

Replace *"This study used only de-identified, publicly available data and adhered to the tenets
of the Declaration of Helsinki. It was approved by the Stanford University Institutional Review
Board."* with the journal's required wording:

```
Institutional Review Board (IRB)/Ethics Committee approval was obtained (Stanford University
Institutional Review Board). The research adhered to the tenets of the Declaration of
Helsinki. This study analyzed only de-identified, publicly available imaging and perimetric
data, and the requirement for informed consent was therefore waived; informed consent was
obtained by the investigators of the original datasets.
```

No clinical-trial registration statement is needed — this is not a clinical trial.

---

# STEP 6 — Model Inputs (was §2.2)

1. Delete the literal `TO DO`.
2. Delete the trailing sentence *"That mapping algorithm is released open source as part of this
   research."* — it now lives in Step 5a, next to its antecedent. As it stands the reader
   attaches "that mapping" to laterality, two subsections from what it means.

---

# STEP 7 — Statistical Analysis (was §2.5)

Replace the final sentence of the PAPILA paragraph — *"PAPILA provides 30-2 mean deviation rather
than per-point 24-2 data, so we report correlation … and is not reported."*

```
PAPILA provides 30-2 mean deviation rather than per-point 24-2 data. Because the 24-2 grid is
a subset of the 30-2 grid, the per-eye severity index we compare is averaged over locations
the external exam also tested; the 30-2 additionally samples the 24- to 30-degree annulus and
uses a different normative database, so absolute dB error is not comparable across the two
test patterns and is not reported. We therefore report the correlation between predicted and
measured severity, which is scale-free and valid across cohorts.
```

---

# STEP 8 — Discussion

## 8a. Park comparison

Replace *"Because both models predict total deviation, their pooled errors are on the same scale,
with the caveat that ours are measured on G1 fields converted to the 24-2 layout (see
Limitations)."* This turns the conversion from an apology into the thing that makes Table 2
possible, and answers the "why not just predict the native G1 field?" objection the draft
currently never addresses.

```
Because both models predict total deviation on the 24-2 grid, their pooled errors are on the
same scale. This is what the G1-to-24-2 conversion buys: predicting GRAPE's native G1 field
would avoid the conversion entirely, as Huang et al. did, but the resulting field would be
interpretable only on Octopus perimetry and its error could not be placed beside the 24-2
literature. The conversion trades a disclosed and quantified loss of spatial fidelity (see
Limitations) for comparability with the standard of care and with published work.
```

## 8b. Limitations

Replace *"GRAPE fields are acquired with the Octopus G1 pattern and converted to 24-2; because
several G1 points can fall on one 24-2 location, this averaging smooths the target … native
Humphrey fields."*

```
GRAPE fields are acquired with the Octopus G1 pattern and converted to the 24-2 layout, and
this conversion is imperfect in two ways. Eleven of the 52 analyzed locations average two or
more G1 points, which smooths the target and would be expected to lower our measured error
somewhat, and five locations are not sampled by G1 at all and carry the value of their nearest
mapped neighbour rather than an independent measurement. Our absolute error is therefore not
strictly interchangeable with error measured on native Humphrey fields.
```

**Optional, only after you confirm what dB scale GRAPE ships** — I have not verified this, so do
not paste it on faith:

```
The conversion is geometric and does not rescale sensitivity between devices; because our
primary error metric is total deviation, a constant between-device offset largely cancels,
but the severity bands are defined on measured sensitivity and would shift with any residual
offset.
```

## 8c. Leave alone

The final *"In conclusion, …"* paragraph is fine as a paragraph. Do **not** promote it to a
labeled Conclusion section — the journal forbids one; only the abstract has conclusions.

---

# STEP 9 — Acknowledgements

The journal will not print thanks for mentorship or collegial support, and funding belongs on the
title page. Replace the whole section with:

```
Acknowledgements

We thank the investigators of the GRAPE and PAPILA datasets and the developers of the
RETFound retinal foundation model for making their data and weights openly available.
```

If you name an individual, you must upload that person's written permission.

---

# STEP 10 — Data availability (new section, after Acknowledgements)

```
Data Availability

This study used only publicly available datasets. GRAPE and PAPILA are available from their
original publications. All model code, the G1-to-24-2 mapping algorithm, trained-model
outputs, and the analysis scripts required to reproduce every reported number and figure are
openly released at [SUPPLY repository URL / DOI].
```

---

# STEP 11 — Generative AI declaration (new section, immediately before References)

Required only if generative AI was used **in the writing**. It does not apply to the model itself,
nor to grammar/spell checkers. If nothing to disclose, skip this step entirely.

```
Declaration of Generative AI and AI-assisted technologies in the writing process

During the preparation of this work the author(s) used [NAME TOOL / SERVICE] in order to
[REASON]. After using this tool/service, the author(s) reviewed and edited the content as
needed and take(s) full responsibility for the content of the publication.
```

---

# STEP 12 — References

The draft's references carry month/day, `doi:`, `PubMed PMID`, and Zotero hyperlinks; in-text
citations are parenthetical `(1)`. The journal wants **superscript Arabic numerals** in text and
`Authors. Title. Journal. Year;Volume:Pages.` in the list.

**Fastest route:** in the Zotero Google Docs plugin, open *Document Preferences* and switch the
citation style to **American Medical Association 11th edition**. That re-renders every in-text
citation as a superscript numeral and rebuilds the bibliography. Then fix the stray footnote
marker in the Zotero item for reference 11 (its title is stored as `…normal tension glaucoma
eyes1`) and hit Refresh. Finally *Unlink Citations* so no `zotero.org/google-docs/?…` links
survive into the submitted file.

Check the output against this target — strip anything the style leaves behind (DOIs, PMIDs,
month/day, the doubled journal name in ref 6):

```
1. Quigley HA, Broman AT. The number of people with glaucoma worldwide in 2010 and 2020.
   Br J Ophthalmol. 2006;90:262-267.
2. Artes PH, Chauhan BC. Longitudinal changes in the visual field and optic disc in
   glaucoma. Prog Retin Eye Res. 2005;24:333-354.
3. Hood DC, Raza AS. On improving the use of OCT imaging for detecting glaucomatous damage.
   Br J Ophthalmol. 2014;98(suppl 2):ii1-ii9.
4. Medeiros FA, Zangwill LM, Bowd C, Mansouri K, Weinreb RN. The structure and function
   relationship in glaucoma: implications for detection of progression and measurement of
   rates of change. Invest Ophthalmol Vis Sci. 2012;53:6939-6946.
5. Kang H, Ko S, Kim J, Le DT, Bum J, Han J, et al. Visual field prediction for fundus image
   with generative AI. In: 2024 18th International Conference on Ubiquitous Information
   Management and Communication (IMCOM). Piscataway, NJ: IEEE; 2024:1-3.
6. Park K, Kim H, Moon S, Lee J. Deep learning-based prediction of 24-2 visual field from
   fundus photographs in glaucoma. Graefes Arch Clin Exp Ophthalmol. 2026;264:2077-2086.
7. Huang X, Kong X, Yan Y, Gao Z, Li Z, Zhang C, et al. Interpretable longitudinal glaucoma
   visual field estimation deep learning system from fundus images and clinical narratives.
   NPJ Digit Med. 2025;8:389.
8. Huang X, Kong X, Shen Z, Ouyang J, Li Y, Jin K, et al. GRAPE: a multi-modal dataset of
   longitudinal follow-up visual field and fundus images for glaucoma management. Sci Data.
   2023;10:520.
9. Kovalyk O, Morales-Sánchez J, Verdú-Monedero R, Sellés-Navarro I, Palazón-Cabanes A,
   Sancho-Gómez JL. PAPILA: dataset with fundus images and clinical data of both eyes of the
   same patient for glaucoma assessment. Sci Data. 2022;9:291.
10. Zhou Y, Chia MA, Wagner SK, Ayhan MS, Williamson DJ, Struyven RR, et al. A foundation
    model for generalizable disease detection from retinal images. Nature. 2023;622:156-163.
11. Garway-Heath DF, Poinoosawmy D, Fitzke FW, Hitchings RA. Mapping the visual field to the
    optic disc in normal tension glaucoma eyes. Ophthalmology. 2000;107:1809-1815.
12. Henson DB, Chaudry S, Artes PH, Faragher EB, Ansons A. Response variability in the visual
    field: comparison of optic neuritis, glaucoma, ocular hypertension, and normal eyes.
    Invest Ophthalmol Vis Sci. 2000;41:417-421.
13. Gardiner SK, Swanson WH, Goren D, Mansberger SL, Demirel S. Assessment of the reliability
    of standard automated perimetry in regions of glaucomatous damage. Ophthalmology.
    2014;121:1359-1369.
```

13 references is comfortably inside the journal's 20-40 guidance.

---

# STEP 13 — Figure legends

Legends stay at the end of the manuscript file. Two changes.

## 13a. Replace the Figure 1 legend

The current one describes the picture but never says why the conversion matters — and Figure 1 is
the first thing a reviewer sees.

```
Figure 1. G1-to-24-2 Visual Field Mapping.
An example right eye (OD) shows the original Octopus G1 test locations (left) and their
conversion to the Humphrey 24-2 grid (right). The 24-2 pattern is the clinical standard and
the format in which prior fundus-to-visual-field models report error, so the model predicts
it directly; GRAPE, however, supplies Octopus G1 fields, whose points sit at staggered
eccentricities and lack the regular rows and columns of the 24-2 layout. Each G1 point is
assigned to its nearest 24-2 location: 36 of the 52 analyzed locations receive one G1 point,
11 receive the unweighted mean of two or more, and 5 are not sampled by G1 and are filled
from the nearest mapped location. OD = right eye.
```

## 13b. Add an abbreviation line to every legend

Every abbreviation must be defined in each legend, even repeating across figures. Append as
needed:

- Fig 2: `LoRA = low-rank adaptation; VF = visual field.`
- Fig 3: `dB = decibel.`
- Fig 4: `MAE = mean absolute error; OD = right eye; OS = left eye.`
- Fig 5: `dB = decibel; VF = visual field.`
- Fig 6: `MD = mean deviation; VF = visual field.`

---

# STEP 14 — Tables become separate Word files

Delete the `Table Legends` section from the manuscript and delete both table grids from the body.
Create two Word files, legend **inside** each file.

**`Table1.docx`**
```
Table 1. Mean Absolute Error by Garway-Heath Sector.

[the 6-row sector table]

Pooled out-of-fold MAE within each of the six canonical Garway-Heath optic-disc sectors, over
all 32812 analyzed locations from leak-free per-patient 5-fold cross-validation. The
location-weighted mean is the pooled 4.10 dB. Sectors are named for the optic-disc region
they occupy, and the map crosses, so superior-field points map to inferior-disc sectors.
Error is lowest in the temporal (papillomacular) and nasal sectors and highest in the
inferotemporal and inferonasal sectors.
dB = decibel; MAE = mean absolute error.
```

**`Table2.docx`**
```
Table 2. Comparison with Prior Fundus-to-Visual-Field Studies.

[the 4-row comparison table]

All models take only a fundus photograph as image input. Pooled MAE is quoted as published
and is not comparable across rows, because it depends on each cohort's severity mix; see the
composition-adjusted comparison in the Results. Severity bands: mild >=22 dB, moderate 15-22
dB, severe <15 dB.
cGAN = conditional generative adversarial network; CI = confidence interval; dB = decibel;
MAE = mean absolute error.
```

---

# STEP 15 — Figures become separate TIFF/EPS files

- One figure per file, `.tif` or `.eps`, named `fig1.tif` … `fig6.tif`. The repo currently emits
  PNG — re-export from `decoder/make_paper_figures.py`, `decoder/scatter_from_oof.py`,
  `decoder/make_architecture_figure.py`, `decoder/eval_external_papila.py`.
- Width ≤ 7 inches at 100% of print size; 8-point Helvetica throughout.
- Journal style points to apply in the generators: no commas in thousands on axes; decimals not
  commas; panel part labels (A, B, C); letters not symbols for footnotes; spacing around
  equations; **title case** on X/Y axis labels.
- At upload, enter the figure number in the Description field. Do not upload legends here.

---

# STEP 16 — Whole-manuscript mechanics

- Double-space everything after the title page.
- Add **continuous line numbering**.
- Spell out every acronym at first use **in the abstract** and again at **first use in the body**.
  Currently undefined on first body use: VF, MAE, RMSE, CI, MD, LoRA, ViT, cGAN, GRAPE, PAPILA,
  IRB.
- Convert passive constructions to active voice where it doesn't cost precision — the journal
  asks for active voice, and Methods and Results are heavily passive.
- Never begin a sentence with a numeral.
- Body text is ≈3,600 words → ~16-18 double-spaced pages, inside the 16-20 page / 6 printed page
  target.

---

# STEP 17 — Précis (separate file)

34 words, complete sentences, no acronyms, does not duplicate the abstract conclusion. Upload as
file type "Précis" — never inside the manuscript.

```
An open-source deep learning model predicted Humphrey 24-2 visual fields from single fundus
photographs and, tested without retraining on an independent public Spanish cohort, ranked
disease severity as well as within its development cohort.
```

---

# STEP 18 — Submission portal

- Article Type = **"Manuscript"** (ARVO is not AAO, so not "AAO Meeting Paper").
- Cover letter — required for all new submissions. Note any prior rejection elsewhere and attach
  those reviews plus your responses.
- 4-12 taxonomy topics on the submission form.
- Author Contributorship Form.
- One ICMJE COI form per author. US-based authors with an NPI must check their Open Payments
  record against the form.
- Approve the built PDF before the submission completes.

---

# Appendix — verified facts behind Steps 5, 8b and 13a

Run against `scripts/vf_test_converter.py`, the only implementation in the repo (identical for
OD and OS):

| Fan-in to the 52 analyzed 24-2 locations | Count |
|---|---|
| fed by exactly 1 G1 point | 36 |
| fed by the mean of 2 G1 points | 10 |
| fed by the mean of 3 G1 points | 1 |
| fed by **no** G1 point → nearest-neighbour fill | 5 |

Mean G1→24-2 match displacement 2.64°, max 7.07°; 4 G1 points land >6° from the location they are
assigned to. Empty locations (OD): (-9,15), (15,9), (-15,-9), (15,-9), (-9,-15).

**Grid overlap with the external cohort:** all **52/52** analyzed 24-2 locations lie exactly on
the 30-2 lattice (x, y ∈ {±3, ±9, ±15, ±21, ±27}); **0/59** G1 locations do (G1 uses
{0, ±2, ±3, ±4, ±8, ±12, ±14, ±20, ±22, ±26}). This is what licenses the PAPILA sentence in
Steps 5a and 7. It does **not** license any claim that dB error is comparable — the 30-2 also
samples the 24°-30° annulus and uses a different normative database.

**Two claims in the pre-edit draft were wrong**, and Steps 5a / 8b / 13a correct them:

1. §2.1 said "we took their **distance-weighted average**." `vf_test_converter.py:135` is
   `np.mean(b)` — an **unweighted** mean. No weighted implementation exists anywhere in the repo.
   Fix the prose, not the code: the frozen OOF caches are the source of truth for every published
   number, and re-weighting would invalidate all of them for a change touching 11 of 52 locations.
2. The **nearest-neighbour fill was undisclosed**. `vf_test_converter.py:136-139` runs
   `griddata(..., method="nearest")` for the 5 locations G1 never samples — roughly 10% of every
   "measured" field is imputed. A reviewer reading the released code will find it.
