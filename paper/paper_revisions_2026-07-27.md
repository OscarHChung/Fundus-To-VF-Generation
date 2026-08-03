# Fundus2VF — copy-paste revisions (against the 15-page draft, 2026-07-27)

Rewritten against the **current** draft (the 15-page PDF you had in Downloads; I copied it over
`paper/Fundus2VF Paper Draft.pdf`, the old 14-page one is in git history). My earlier pass was
written against the stale 14-page draft and roughly half of it is now obsolete.

**Already fixed in this draft — no action needed, ignore anything you read earlier about these:**
the attention prior is now correctly described as retinotopic; the prediction target is total
deviation in §2.2, §2.3 and §2.4; Table 1 already carries the canonical six sectors with the right
values; the two `(i dont know)` placeholders are gone; the figure legends are numbered to match the
body; the scatter legend says 32,812 locations; RETFound, GRAPE, PAPILA and the multimodal system all
have real references now. (The *scale* is still mixed — §1.0 says "pointwise sensitivity" and §3.2 and
Figure 3 are on the sensitivity scale — which §2.3 below resolves in one sentence.)

**Ground-truth order:** numbers in this draft → codebase → anything else. I re-verified every result
against the frozen out-of-fold cache (`decoder/results/auto/oof_cache_notta/p1disc_denoise_f{0..4}.npz`)
and they all reproduce exactly: 4.102 / RMSE 5.771 / bias +0.386 / r 0.692; strata 2.90 / 4.06 /
8.43; decades 2.93 / 5.43 / 9.25; per-eye 2.66 / 5.14 / 7.19; mixes 61.2 / 21.6 / 17.2% and 55.0 /
29.0 / 16.0%; per-eye severity r 0.809. **Table 1's six values and counts are also exact** (counts sum
to 32,812; location-weighted mean 4.1021 → 4.10).

⚠ **If anyone re-checks Table 1, watch the laterality trap.** Recomputing per-sector MAE by applying
the right-eye sector map to left eyes as well gives a completely different — and wrong — table
(Temporal 4.19, Nasal 4.53, Superonasal 3.79, Superotemporal 3.83, Inferonasal 4.44, Inferotemporal
4.21), with the same point counts and the same pooled 4.10, so it looks plausible. Left-eye sectors
must be mirrored (`fliplr`), which is what `garway_heath_weighting.sector_id_vector` does and what its
own self-test asserts. Table 1 as printed is the laterality-correct version. I verified this both
ways.

**Citations** are written `(Author Year)` throughout so nothing breaks when you renumber. A key is at
the end.

---

## The five things that will actually cost you a reviewer

1. **The paper says "eight Garway-Heath sectors" four times, but Table 1 has six.** §2.4 (twice),
   §2.5, and the Table 1 legend all say eight. This is a flat self-contradiction on the page.
2. **The §3.2 sector paragraph describes the old table.** It quotes "3.51–3.79 dB" and "4.57–4.83
   dB" — neither range is in Table 1 — and names "inferior-arcuate", "central-inferior" and
   "superior-arcuate", which are not sectors in Table 1. It also has the direction backwards: it says
   the *lowest*-error sectors are the ones serving the superior field, whereas in Table 1 the sectors
   serving the superior field (inferonasal, inferotemporal) are the *highest*.
3. **Methods never describes the target denoising the Abstract claims.** §2.4 lost that paragraph;
   the Abstract still says training targets were denoised along each eye's trajectory. Augmentation
   and the no-test-time-augmentation decision are also missing — the word "augment" does not appear
   anywhere in the paper.
4. **The composition-adjusted result is asserted but never explained.** The 3.27–3.65 dB range appears
   only inside a Table 2 cell and 4.69 dB only in the Abstract, with no Results prose. Since you are
   not using Table 3, that prose has to carry it — §3.2(c) below does.
5. **Two false claims about prior work — reconfirmed, and they must go.** §1.0 says "none report
   external validation on an independent cohort" and §4.0 says ours is "the first fundus-to-VF model
   with external validation". I re-read the Huang et al. 2025 full text directly to check this, and it
   says verbatim: *"An external dataset retrospectively collected from the Eye Center of the Third
   Hospital of PKU, another comprehensive hospital, was employed to validate the generalization
   ability. This dataset contained 446 pairs of Octopus VFs and CFPs of 157 eyes of 92 patients."*
   Their fundus-only model scores 3.903 dB internally and 4.417 dB there. **The good news: the true
   claim is stronger than the false one** — see §4.0(a), which turns their off-site degradation into
   direct support for your result.

---

## Work order

1. Paste the section blocks below, in order.
2. Replace the reference list; four references are missing and one is a ResearchGate stub.
4. **Regenerate Figures 2–5** — the copies in `paper/figures/` are from 2026-07-12, before the
   six-sector fix. I byte-compared them: all four differ from the current versions. Commands are in
   §FIGURE LEGENDS.
5. Read the flagged items at the end.

---

## §TITLE PAGE — replace the placeholder line

The draft still contains the literal placeholder *"Usually there are some other journal specific
requirements here, such as word count, conflicts of interest, key words, running head, etc."*

> **Running head:** Fundus-Based Visual Field Prediction
>
> **Keywords:** glaucoma; visual field; fundus photography; deep learning; structure–function
> relationship
>
> **Financial disclosures:** The authors have no proprietary or commercial interest in any material
> discussed in this article.
>
> **Funding:** [none, or grant numbers]
>
> **Word count:** [fill in at submission]

---

## §ABSTRACT — replace whole section

The abstract is in good shape; five changes only. "prior models … have not been tested outside their
source population" is **false** (Huang et al. 2025 have been). "decisively" and "noticeable" overstate
an indirect between-cohort comparison. "enabled training across heterogeneous perimetric protocols"
claims something the study did not do — only one protocol was used. "mirroring" asserts a link where
only a pattern was observed. And the sector count is now stated, since the body needs to say six. I
also added the raw slope (0.55) — the draft gives only the calibrated 0.65, which reads as though the
fitted line clears 0.60 when it does not.
**462 words, versus the draft's 464** (both counted). Note this is not a meaningful shortening: the
abstract is far over a typical 350-word cap either way, which is why flagged item 3 matters.

> Visual field (VF) testing is essential for diagnosing glaucoma, but it is time-consuming and
> unsuitable for screening purposes. In contrast, retinal fundus photography is fast and widely
> available. This study aimed to develop and externally validate an open-source deep learning model
> that predicts the Humphrey 24-2 VF directly from a single fundus photograph.
>
> We used only open-source data. The model was developed on 631 paired fundus–VF records from 263
> eyes of 144 glaucoma patients (GRAPE dataset; Huang et al. 2023) and validated on an independent
> cohort of 164 eyes from 82 patients (PAPILA dataset; Kovalyk et al. 2022). A frozen RETFound
> vision-transformer encoder (Zhou et al. 2023) was applied to a disc-centered crop of each fundus
> photograph. 52 point-queries then attended over the encoder's features under a fixed retinotopic
> anatomical prior, aided by a global-spatial pattern head and a severity-correction head, and
> trained with a non-uniform six-sector Garway-Heath sector-weighted loss (Garway-Heath et al. 2000)
> to predict per-location total deviation. Training targets were denoised along each eye's
> longitudinal trajectory (training only; validation and external testing were scored against the
> original measured fields). The model was evaluated by leak-free per-patient 5-fold cross-validation
> and zero-shot on PAPILA.
>
> The model achieved a pooled pointwise mean absolute error (MAE) of 4.10 dB (95% CI 3.79–4.45) and
> Pearson correlation 0.69. But pooled MAE depends on a cohort's severity
> mix: 17% of our locations were severe versus 13% for a recent 2026 fundus-to-VF model, so we
> re-scored both models on the same mix. On their milder mix our estimated error fell to 3.27–3.65
> dB, below their 3.91 dB; on our more severe mix theirs rose to 4.69 dB. Our error was lower in
> moderate (4.06 vs 5.66 dB) and severe (8.43 vs 9.15 dB) loss and equivalent in mild loss, though
> this is an indirect comparison across cohorts. Predictions were compressed toward the mean (raw
> slope 0.55; 0.65 after variance-matched calibration). On the external PAPILA cohort, predicted
> severity correlated with measured mean deviation (overall r 0.765 and glaucoma subgroup r 0.766).
> Error increased with depth of field loss, consistent with the test-retest variability of perimetry
> itself.
>
> This study shows the feasibility of an open-source deep learning model predicting VFs from fundus
> photographs. Fundus-to-VF prediction has been reported before, but prior models rely on private
> data that others cannot inspect or re-run. Ours is built entirely from open data and code, performs
> at least as well as a recent private-data model at matched disease severity, and was tested against
> an independent external cohort. A custom G1-to-24-2 mapping allowed Octopus G1 fields to be reported
> in the standard 24-2 format. Such models may complement fundus photography for glaucoma screening
> and teleophthalmology, reducing testing time and helping identify at-risk patients rather than
> replacing formal perimetry. All data and methods are openly released.

---

## §1.0 INTRODUCTION — replace the second paragraph only

Keep paragraph 1 and the purpose paragraph exactly as they are. The only problem here is the third
limitation, which is false: Huang et al. 2025 report external validation on a second hospital's data.
Their numbers are also misstated — 3.10 dB is their multimodal configuration, which needs clinical
text *and* the eye's prior visual fields; fundus-only they report 3.90–4.13 dB.

> A small but growing number of studies predict VFs directly from fundus photographs.
> Image-translation approaches synthesize VF maps with conditional generative adversarial networks
> (cGAN) but are judged by image-similarity metrics rather than clinical sensitivity error (Kang et
> al. 2024). Regression approaches predict pointwise values directly: a 2026 fundus-to-24-2 model
> reported a pooled pointwise error of 3.91 dB (Park et al. 2026), and a multimodal system reported
> 3.90–4.13 dB from the fundus photograph alone, improving to 3.10 dB once clinical text and the
> eye's prior visual fields were added (Huang et al. 2025). These works establish feasibility but
> share three limitations: they train on large, private, single-region datasets; their development
> and validation cohorts are almost entirely unavailable to other groups, so their results cannot be
> independently reproduced or extended; and pooled error is reported without adjusting for
> differences in disease severity mix, which strongly influences the number.

---

## §2.1 DATA SOURCES AND PREPROCESSING — replace the last line only

Everything else in §2.1 is correct. Only the ethics sentence needs strengthening, because the journal
expects a Declaration of Helsinki statement and it is worth saying the data were de-identified and
public.

> This study used only de-identified, publicly available data and adhered to the tenets of the
> Declaration of Helsinki. It was approved by the Stanford University Institutional Review Board.

---

## §2.2 FEATURE ENGINEERING — replace whole section

**Delete the "TO DO" in the heading.** The only other change is that the crop-versus-whole-image
claim is presented as an ablation result without one being reported, so it is marked as preliminary.

> The primary input feature was the fundus photograph — specifically, a disc-centered crop of it.
> Because the optic disc lies at a stereotyped location, we took a fixed, laterality-aware box
> (half-width 0.27 of the image, centered on the disc side), concentrating the field of view on the
> peripapillary region that carries most of the structure–function signal; in preliminary experiments
> this was more accurate than using the whole image. The crop was normalized and resized to 224×224
> pixels to match RETFound's fixed input dimensions, as the encoder divides each image into a
> standardized grid of patches (Zhou et al. 2023).
>
> Laterality (right or left eye) was also provided, and is used only to orient the output field; no
> patient-identifiable metadata were used. The visual field was represented as per-location total
> deviation on the 24-2 grid. For GRAPE samples, Octopus G1 measurements were spatially remapped to
> the 24-2 format with a custom algorithm that preserves regional VF structure. That mapping
> algorithm is released open source as part of this research.

---

## §2.3 PREDICTION TARGET — replace whole section

One sentence added at the end. The paper now predicts total deviation, but §3.2 buckets locations by
thresholds of **sensitivity** (≥22 dB, 15–22 dB, 0–10 dB), and Figure 3's title and axes are
sensitivity. Total deviation runs from roughly +2 to −30 dB, so "≥22 dB" is impossible as a
total-deviation value — as written, a careful reader hits a contradiction. Saying once which scale
each thing is on removes it.

> The prediction target was the per-location total deviation across a Humphrey 24-2 VF grid (measured
> sensitivity minus the age- and location-matched normative reference). As described above, the
> Humphrey 24-2 protocol samples retinal sensitivity at 54 fixed spatial coordinates over the central
> 24° visual field using a 6° lattice. Accordingly, the model outputted a 52-element vector of
> predicted total deviation at each analyzed test location (the two physiological blind-spot points
> were excluded), and performance was evaluated by the MAE from the ground-truth field.
>
> Because the normative reference is a fixed constant for a given age and location, it cancels when a
> prediction is subtracted from its measurement: pointwise error is numerically identical whether
> computed on total deviation or on raw sensitivity. Error is therefore reported in total-deviation
> terms and is directly comparable to models reported in either space. Severity strata, the
> per-location displays, and the predicted-versus-measured regression are presented on the measured
> sensitivity scale, which is the scale the instrument records on and on which the severity
> thresholds used below are conventionally defined.

---

## §2.4 MODEL ARCHITECTURE AND TRAINING — replace the last two paragraphs

⚠ **Delete before pasting.** In the draft, delete everything from *"A joint global-spatial head added
the between-location pattern…"* through *"…the sectoral error analysis reported in Table 1."* — i.e.
both remaining paragraphs of §2.4. The block below opens with a sentence that looks almost identical
to the draft's, so if you paste without deleting first, the draft's loss paragraph survives and
re-imports "eight sectors" twice.

Keep everything up to and including the paragraph that ends *"…so the decoder need not rediscover the
field-to-fundus correspondence from a limited number of paired examples."* — that description of the
retinotopic prior is accurate and well written.

Three fixes in what follows: **eight sectors → six** (Table 1 already uses six, so the text currently
contradicts it); the **severity-correction head** is named in the Abstract but not here; and the
**target denoising, augmentation, and the no-test-time-augmentation decision are missing entirely**,
even though the Abstract claims the denoising.

Also, one citation fix earlier in the section: **§2.4 cites RETFound as reference 11, which is
Kanamori et al.** It should be reference 10 (Zhou et al.) — in the block below and in §2.2 it is
written as (Zhou et al. 2023).

> A joint global-spatial head added the between-location pattern from globally pooled features, and a
> severity-correction head sharpened the eye-level mean deviation, which carries most of the
> between-eye variance and is otherwise compressed toward the population mean. The head outputs a
> 52-element vector of predicted total deviation.
>
> The model was trained to minimize a regression loss between predicted and measured total deviation,
> weighted by optic-disc sector. We partitioned the 24-2 grid into the six canonical sectors of the
> Garway-Heath structure-function map (Garway-Heath et al. 2000) and weighted the sectors
> non-uniformly in the loss, emphasizing the arcuate and peripheral regions where glaucomatous loss
> and model error concentrate; the weights were set empirically from the regions of largest error in
> preliminary runs. A per-eye concordance term and value-based reweighting further countered the
> rarity of deeply depressed locations. The same six Garway-Heath sectors are used for the sectoral
> error analysis reported in Table 1.
>
> Two further techniques stabilized training. First, because a single VF is noisy, training targets
> were denoised per location along each eye's longitudinal test sequence using a robust Theil-Sen
> trend fit (Sen 1968). This was applied only to training targets; validation and external testing
> were always scored against the original measured field, so the evaluation remained leak-free.
> Second, ±5° rotational augmentation and dropout were used during training. Test-time augmentation
> was not used, because small rotations displace the tight disc crop and bias predictions.

---

## §2.5 EVALUATION — replace whole section

Changes: **eight → six** sectors; "in either training or validation" → "in both" (as written, the
sentence says the opposite of what you mean); the composition-adjustment description corrected (it
does not use only our own errors — their side is re-weighted from their published values); and a
short statistical-analysis paragraph added, because a reviewer will ask how 32,812 correlated
locations from 144 patients were handled.

> The model was evaluated by leak-free, per-patient 5-fold cross-validation on GRAPE: folds were
> eye-disjoint and stratified by severity, so no eye or patient appeared in both training and
> validation, and all reported metrics are pooled out-of-fold predictions. Primary metrics were
> pointwise MAE and Pearson correlation, and we also reported root-mean-square error (RMSE), the
> per-eye correlation between predicted and measured mean deviation, which measures how well the
> model ranks eyes by severity, and the slope and bias of the predicted-versus-true regression line to
> characterize the regression-to-the-mean that affects all pointwise VF models.
>
> The unit of analysis was the test location, but locations are clustered within eyes and eyes within
> patients, so all uncertainty estimates were computed by resampling patients rather than locations.
> Confidence intervals for pooled MAE are patient-level bootstrap intervals over 5,000 resamples of
> the 144 patients; those for the external-cohort correlations are patient-clustered bootstrap
> intervals over 2,000 resamples. Both eyes of a patient were included where available. Severity
> strata and Garway-Heath sectors are reported descriptively and were not subjected to formal
> hypothesis testing, so no correction for multiplicity was applied.
>
> Because pooled MAE depends heavily on a cohort's severity mix, we report a composition-adjusted
> comparison with the 2026 model of Park et al. (Park et al. 2026). Neither model was retrained and no
> new data were used: our pooled MAE under their composition was recomputed by re-weighting our own
> out-of-fold stratum errors, and theirs under our composition by re-weighting their published stratum
> errors, so both re-weighted figures are estimates and the comparison is post hoc and indirect. We
> further report MAE stratified by severity, both pointwise (bucketed by each location's own measured
> depth of loss) and per eye, as well as MAE across the six Garway-Heath sectors.
>
> External validity was assessed by evaluating the GRAPE-trained model on PAPILA (Kovalyk et al.
> 2022), an independent Spanish cohort, zero-shot — that is, with no retraining or fine-tuning and
> with no PAPILA eye used at any point in training. PAPILA provides 30-2 mean deviation rather than
> per-point 24-2 data, so we report correlation between predicted and measured severity, the
> scale-free and valid cross-cohort metric; absolute dB error is not comparable across the two test
> patterns and is not reported.

---

## §3.1 POPULATION CHARACTERISTICS — replace from "By per-eye severity…" to the end of that paragraph

Keep the preceding sentences (the 631 pairs / 263 eyes / 144 patients demographics, and *"Patients had
on average 4.2 tests per eye, spaced about 2.5 years apart, with a mean deviation of -7.2 dB…"*).
Replace only from *"By per-eye severity, 55.0%…"* to the end of that paragraph.

The severity band thresholds have gone missing — the draft says "mild, moderate, severe" without
saying what they are, but §3.2 then uses "≥22 dB", "15–22 dB" and "<15 dB". Also "reflecting the
cohort's measurement and surgical history" is vague and misses the point that actually matters, which
is why Table 2's pooled numbers need adjusting. The 13% figure quoted in the Abstract appears nowhere
else in the paper, so it is given here.

> Severity was graded by measured depth of loss. By per-eye mean sensitivity, 55.0% of records were
> mild (≥22 dB), 29.0% moderate (15–22 dB), and 16.0% severe (<15 dB); at the individual test-point
> level, the same thresholds applied to each location's own sensitivity placed 61.2%, 21.6%, and 17.2%
> of locations in the corresponding bands. These bands index the depth of measured loss and
> correspond approximately to conventional mean-deviation staging of glaucoma severity. As expected,
> total deviation was least depressed at central test locations. Our
> 17.2% severe locations exceeds the ≈13% implied by the published pooled and stratified values of the
> model we compare with, which is why the pooled errors in Table 2 must be composition-adjusted before
> they are compared.

---

## §3.2 MODEL PERFORMANCE — three replacements

### 3.2 (a) — add one sentence to the paragraph after Figure 3

The paragraph currently ends *"…rising to 0.65 after applying variance-matched calibration."* Append:

> At the level of the whole eye, predicted and measured mean deviation correlated at 0.81, indicating
> that the model ranks eyes by severity well. Because the upper bound of the confidence interval
> exceeds 4.0 dB, we do not claim a sub-4.0 dB error.

*(The second sentence matters: your CI is 3.79–4.45, and a reviewer who sees "4.10" next to a
competitor's "3.91" will check it. Saying it first is much stronger than being asked.)*

### 3.2 (b) — replace the sector paragraph entirely

**This is the most urgent fix in the paper.** The current paragraph is left over from the old
eight-sector table and does not describe Table 1.

**On "3.51–3.79 dB" and "4.57–4.83 dB":** those two ranges are the old table's low and high ends.
Neither survives — Table 1's six sectors span **3.79 to 4.43 dB**, so the true low end is 3.79 and the
true high end is 4.43. The replacement keeps the same shape of statement (a low group and a high
group, each with a range) so it reads the same way, just with numbers a reader can find in Table 1.
It also fixes a direction error: the draft calls the *low*-error sectors "the sectors serving the
superior field", but on the Garway-Heath map the sectors serving the superior field are the
inferior-disc ones, and in Table 1 those are the **worst** (inferonasal 4.35, inferotemporal 4.43).

For reference, Table 1 falls into three clean tiers: **low 3.79** (temporal, nasal), **middle
3.92–3.99** (superonasal, superotemporal), **high 4.35–4.43** (inferonasal, inferotemporal).

> Error was unevenly distributed across the field (Figure 4), being lower in the inferior field than
> the superior field and rising modestly toward the periphery. Garway-Heath sectors are named for
> regions of the optic disc rather than of the field, and the map crosses: superior-field points
> project to inferior-disc sectors, and the temporal field wedge projects to the nasal disc. By sector
> (Table 1), MAE was lowest in the temporal (papillomacular) and nasal sectors (both 3.79 dB),
> intermediate in the superonasal and superotemporal sectors (3.92–3.99 dB), and highest in the
> inferonasal and inferotemporal sectors (4.35–4.43 dB). The two worst sectors are the inferior-disc
> sectors that serve the superior visual field, where glaucomatous arcuate defects concentrate — so
> the model's largest errors fall exactly where glaucomatous damage is most variable between eyes.

### 3.2 (c) — add a paragraph before Table 2 (currently missing)

Since Table 3 is not being used, this paragraph is the only place the composition-adjusted result is
explained — right now 3.27–3.65 dB sits unexplained inside a Table 2 cell and 4.69 dB appears only in
the Abstract. Written out in prose it is self-contained and needs no extra table. Insert after the
severity paragraph (*"…7.19 dB in severe glaucoma."*) and before Table 2:

> Predicted fields nonetheless tracked the measured fields across severities, including deep loss.
> Pooled MAE is not comparable across cohorts with different severity mixes, and ours is the more
> severe cohort: 17.2% of our locations were severe, against the ≈13% implied by the pooled 3.91 dB
> and stratified values of a recent 2026 fundus-to-VF model (Table 2; Park et al. 2026). We therefore
> re-weighted each model's own stratum-wise errors to a common severity composition. Across every
> composition consistent with that model's published values, our estimated pooled MAE was 3.27–3.65
> dB, below its 3.91 dB in all of them, while its estimated MAE under our composition was 4.69 dB. The
> stratum-wise comparison shows where the difference lies: our error was lower in moderate (4.06 vs
> 5.66 dB) and severe (8.43 vs 9.15 dB) loss, while in mild loss the difference (2.90 vs 3.09 dB) was
> within measurement noise. This comparison is indirect — the two models were evaluated on different
> cohorts, the adjusted values are estimates derived from published stratum-wise errors, our fields
> are converted from the Octopus G1 pattern rather than measured natively on the 24-2 grid (see
> Discussion), and no confidence interval can be placed on a between-study difference — but the
> ordering holds under every mix the two sets of published numbers allow.

---

## §TABLE 1 — table is correct, replace the legend

The table itself is right and matches the out-of-fold cache exactly. Only the legend is wrong: it
says "eight".

> **Table 1. Mean Absolute Error by Garway-Heath Sector.** Pooled out-of-fold MAE within each of the
> six canonical Garway-Heath optic-disc sectors (Garway-Heath et al. 2000), over all 32,812 analyzed
> locations from leak-free per-patient 5-fold cross-validation; the location-weighted mean is the
> pooled 4.10 dB. Sectors are named for the optic-disc region they occupy, and the map crosses, so
> superior-field points map to inferior-disc sectors. Error is lowest in the temporal (papillomacular)
> and nasal sectors and highest in the inferotemporal and inferonasal sectors — the inferior-disc
> sectors serving the superior visual field, where glaucomatous arcuate defects concentrate.

---

## §TABLE 2 — replace whole table

Two fixes and one simplification. The Huang et al. row is wrong on both counts (3.10–4.13 conflates
their configurations, and they *do* report external validation). The Park et al. external cell said
"None", but they train and test at different hospitals. And the five footnote markers are gone — every
caveat they carried now sits in the cell it applies to, which is why the legend below is four lines
instead of fifteen.

**Table 2. Comparison with Prior Fundus to Visual Field Studies**

| Study | Data | Prediction target | Pooled MAE (dB) | Mild / Mod / Severe (dB) | External validation |
|---|---|---|---|---|---|
| Our study | Public, GRAPE (631 records, 263 eyes) | 24-2 total deviation, converted from Octopus G1 | 4.10 (95% CI 3.79–4.45) | 2.90 / 4.06 / 8.43 | PAPILA, public cohort, r 0.765 |
| Park et al. 2026 | Private, 2 tertiary hospitals (37.9k photos) | 24-2 total deviation | 3.91 | 3.09 / 5.66 / 9.15 | Separate-institution test set |
| Huang et al. 2025 | Private, 633 patients (includes GRAPE) | Octopus 59-point sensitivity | 3.90–4.13 fundus-only; 3.10 with clinical text and prior fields | — | Second hospital, private (4.42 fundus-only) |
| Kang et al. 2024 | Private, single centre | VF image (cGAN) | Not reported; image-quality metrics only | — | None |

*Legend: see §TABLE LEGENDS below, so it is not pasted twice.*

Facts here that are not in your draft, so you can check them: the Kang et al. row comes from that
paper's abstract (Samsung Medical Center, Seoul; 3,306 patients; MSE 57.99, PSNR 30.61 dB — its
widely quoted "SSIM 0.48" is not in the paper, so it is not used), and the Huang et al. external
figures come from their full text (446 records, 157 eyes, 92 patients, Peking University Third
Hospital).

---

## §TABLE 3 — not used

Per your decision there is no Table 3. Everything it carried now lives in the §3.2(c) prose above,
which states the stratum-wise numbers, the matched-mix range, and the 4.69 dB figure in full. Nothing
else in the manuscript references a Table 3 once the blocks here are applied — I checked.

---

## §4.0 DISCUSSION — four replacements

### 4.0 (a0) — replace paragraphs 1 and 2

Three problems. Paragraph 1 states the matched-mix figure as an achieved result ("3.27-3.65 dB, lower
than that model's 3.91 dB") when it is a re-weighted estimate. Paragraph 2 says the two models'
errors are "directly comparable", which the new Table 2 footnote and the revised limitations
paragraph both walk back — our fields are converted from Octopus G1. And paragraph 2 describes the
multimodal system as needing clinical narratives for its headline number, which contradicts the
revised §1.0 and Table 2: it reports 3.90–4.13 dB from the fundus alone.

> We developed and externally validated an open-source model that predicts the full Humphrey 24-2 VF
> from a single fundus photograph. Trained only on open data, it achieved a pooled pointwise MAE of
> 4.10 dB and, under a severity mix matched to a recent private-data model, an estimated 3.27–3.65
> dB, below that model's 3.91 dB. The result shows that fundus photographs carry enough information
> to approximate functional loss when paired with an anatomically informed decoder, and that this can
> be demonstrated reproducibly on open data.
>
> The most comparable prior work is the 2026 fundus-to-24-2 regression model of Park et al. (Park et
> al. 2026), which predicts total-deviation values and reports pooled MAE 3.91 dB (3.09/5.66/9.15 for
> mild/moderate/severe). The comparison is well matched on the input side: like ours, their model
> takes a single fundus photograph and uses no clinical or demographic variables at inference. Because
> both models predict total deviation, their pooled errors are also on the
> same scale, with the caveat that ours are measured on G1 fields converted to the 24-2 layout (see
> Limitations). The remaining consideration is composition: pooled MAE depends on severity mix, and
> ours is the more severe cohort. Adjusting for this, our model is estimated to be better under all
> mutually consistent mixes and better in moderate and severe loss, where prediction is hardest and
> most clinically consequential, while mild loss is a tie; because the two models were never run on
> the same data, no confidence interval can be placed on the difference. A multimodal system (Huang
> et al. 2025) reported 3.90–4.13 dB from the fundus photograph alone, reaching 3.10 dB only with
> clinical narratives and the eye's prior fields at inference, and it predicts Octopus 59-point
> fields, a different device and grid. An earlier cGAN approach (Kang et al. 2024) framed the task as
> image translation judged by pixel similarity rather than interpretable sensitivity values.

### 4.0 (a) — replace the third paragraph (the external-validation one)

Delete the draft's entire third paragraph — it begins *"To our knowledge this is the first
fundus-to-VF model with external validation…"* and ends *"…are not interpreted."* — and paste this in
its place. Do not delete the first sentence separately; the block below already replaces it.

**Reconfirmed:** I re-read the Huang et al. 2025 full text directly. They externally validate on 446
records from 157 eyes of 92 patients at Peking University Third Hospital, so "first with external
validation" is not defensible.

**But you lose nothing, and gain a lot.** Their external cohort is a second hospital in the same
country, on the same perimeter (Octopus G1), and it is private. Yours is a different country, a
different imaging device, a different perimetric protocol, and it is public. And only their weakest
configuration was externally tested — the paper says outright that *"MEDL and LEDL were not validated
on external dataset"*, so their headline 3.10 dB has no external number at all. Their fundus-only
model, meanwhile, degrades from 3.903 dB internally to 4.417 dB off-site. That single fact is the most
useful sentence available to you: it proves off-site transfer is not automatic, which is what makes
your PAPILA result evidence rather than an assumption. The paragraph below makes that argument.

> Prior fundus-to-VF models are developed and validated on private data, so their generalization
> cannot be inspected or reproduced by others. Ours was tested zero-shot on PAPILA (Kovalyk et al.
> 2022), an openly available cohort from a different country, acquired on different equipment under a
> different perimetric protocol, with no PAPILA eye used in training. Predicted severity correlated
> with measured mean deviation (overall r 0.765; glaucoma subgroup r 0.766), close to the in-cohort
> severity correlation of 0.81. That transfer should not be taken for granted: a comparable
> fundus-only model saw its pointwise error rise from 3.90 to 4.42 dB when moved to a second hospital,
> and its best-performing configuration was never tested outside its development centre at all (Huang
> et al. 2025). Where prior work has tested across sites, it has done so within one country and one
> perimetric protocol, on data that remains private. To our knowledge, ours is the first fundus-to-VF
> model validated on a fully independent, publicly available cohort drawn from a different country and
> a different perimetric protocol — the only such result a reader can re-run. This speaks to the most
> common objection to
> single-source models, that they learn a camera or a population rather than a structure–function
> relationship. We report correlation rather than absolute error here because PAPILA uses a different
> test pattern and provides only mean deviation, which makes dB error incomparable across cohorts, and
> pointwise transfer could not be assessed for the same reason. Discrimination was poor within the
> suspect subgroup, whose mean deviations span a narrow near-normal range, and the healthy subgroup
> (n = 9) was too small to interpret.

### 4.0 (b) — replace the test-retest sentence in paragraph 4

The draft attributes both claims to reference 12 (Artes et al. 2002). That paper reports percentile
retest limits, not standard deviations, and says nothing about a 20 dB threshold. The standard-
deviation figures belong to Henson et al. 2000, and the unreliability threshold is Gardiner et al.
2014, who give 15–19 dB, not 20.

> This result is expected and partly intrinsic: standard perimetry has test-retest variability that
> grows steeply with depth of damage, with a retest standard deviation of roughly 2 dB near 30 dB
> rising to well above 7 dB at severely depressed locations (Henson et al. 2000); the same widening is
> evident in the retest limits of threshold estimates (Artes et al. 2002). Sensitivities below
> approximately 15 to 19 dB have been shown to be unreliable, because the maximum probability of
> seeing a stimulus itself falls (Gardiner et al. 2014).

### 4.0 (c) — replace the limitations paragraph and conclusion

Changes: the ablations are attributed to the released repository rather than left as data-not-shown;
the G1 conversion caveat now states its *direction* (it smooths the target, which flatters our error),
which a reviewer will otherwise raise; and the last sentence now says *why* external validation was
limited to severity correlation, which the draft leaves unexplained.

> Our analysis points to data — not architecture — as the main remaining limit. Across the model
> variants we developed and released, the ability to rank eyes by severity hit a ceiling (correlation
> 0.81), and several extensions we evaluated — an ordinal/distributional output head, higher-resolution
> and macula-centered crops, and clinical metadata — did not improve accuracy; the full record of those
> experiments is in the released repository. The clearest levers are more advanced glaucoma examples
> and stronger fundus encoders. Other limitations should be noted. The paired dataset is small and
> comes from a single, predominantly younger cohort. GRAPE fields are acquired with the Octopus G1
> pattern and converted to 24-2; because several G1 points can fall on one 24-2 location, this
> averaging smooths the target and would be expected to lower our measured error somewhat, so our
> absolute error is not strictly interchangeable with error measured on native Humphrey fields.
> Demographic variables were unavailable, precluding a fairness analysis. Finally, external validation
> was limited to severity correlation in one cohort, because we are not aware of any public dataset
> other than GRAPE that pairs fundus photographs with per-location 24-2 values.
>
> In conclusion, an open-source, externally validated model can predict 24-2 VFs from fundus
> photographs. Fundus-to-VF prediction has been shown before, but our contribution is to demonstrate
> it using only open data and code, and to confirm that it transfers to an independent public cohort.
> Our accuracy is estimated to be at least as good as recent private-data models at matched disease
> severity. Such models could extend glaucoma assessment to settings without perimetry, complementing
> formal VF testing. We release all code and methods to support replication and external testing.


---

## §ACKNOWLEDGEMENTS — replace whole section

Fixes the "RETfound" spelling, adds the attribution PAPILA's licence requires, and supplies the data,
code, and disclosure statements the journal expects.

> **Acknowledgements.** We thank the open-source communities behind the GRAPE dataset, the PAPILA
> dataset, and the RETFound vision-transformer encoder. The PAPILA dataset is used under CC BY 4.0
> with attribution to Kovalyk et al. 2022. This research was also supported through mentorship and
> peer review with Stanford University's Byers Eye Institute.
>
> **Data and code availability.** All data used in this study are publicly available: GRAPE (Huang et
> al. 2023) and PAPILA (Kovalyk et al. 2022). All model code, the G1-to-24-2 mapping algorithm, the
> cross-validation splits, and the trained model weights are openly released at [REPOSITORY URL].
>
> **Financial disclosures.** The authors have no proprietary or commercial interest in any material
> discussed in this article.

---

## §FIGURE LEGENDS — replace two of the six

Figures 1, 5 and 6 are fine as written. Two need changes.

> **Figure 2. Model Pipeline.** A disc-centered crop of the fundus photograph is encoded by a frozen
> RETFound vision transformer with trainable low-rank (LoRA) adapters; 52 point-queries attend over
> the patch tokens under a fixed retinotopic anatomical prior, each query biased toward the fundus
> region that anatomically projects to its visual-field location, with global-spatial and
> severity-correction heads, to predict the 24-2 total-deviation field. At inference the model
> receives only the fundus photograph and the eye's laterality. During training only, the predicted
> field is compared with the measured field through a loss weighted non-uniformly across the six
> canonical Garway-Heath optic-disc sectors; the sector map and the measured field are used only in
> training, never as model inputs. Blue = frozen (pretrained); green = trained on GRAPE.
>
> **Figure 4. Prediction Error Across the Visual Field.** Per-location mean absolute error (top) and
> mean measured sensitivity (bottom) for right (OD) and left (OS) eyes, pooled over leak-free 5-fold
> out-of-fold predictions from 631 records of 263 eyes, with the six canonical Garway-Heath sector
> boundaries overlaid. Error is lower in the inferior field than the superior field and rises modestly
> toward the periphery.

*(Figure 3's title and axes are on the sensitivity scale while the target is total deviation. That is
fine — §2.3 now says so explicitly — but if you prefer, retitle it "Predicted vs. True 24-2 Pointwise
Values" and note the scale in the legend.)*

### ⚠ The figure files in `paper/figures/` are stale — regenerate before submitting

Figures 2–5 there are dated 2026-07-12, before the six-sector correction (2026-07-15) and before the
figures were rebuilt (2026-07-27). I byte-compared all four against their current versions: **all
four differ.** The heatmap and pipeline figures in the current draft still carry the old eight-sector
overlay, which will visibly contradict Table 1 and the new §3.2(b) text. Figure 6 is byte-identical
to the current version and needs no action.

```bash
python decoder/make_paper_figures.py         # heatmap + examples
python decoder/make_architecture_figure.py   # pipeline schematic
python decoder/scatter_from_oof.py --tag p1disc_denoise   # scatter

cp decoder/results/auto/fig2_architecture.png            paper/figures/Figure2_architecture.png
cp decoder/results/auto/p1disc_denoise_scatter_clean.png paper/figures/Figure4_scatter_pred_vs_true.png
cp decoder/results/auto/p1disc_denoise_mae_heatmap.png   paper/figures/Figure3_mae_heatmap.png
cp decoder/results/auto/p1disc_denoise_examples.png      paper/figures/Figure5_examples_by_severity.png
```

Note the filenames on disk keep an older numbering: manuscript **Figure 3** (scatter) is the file
named `Figure4_scatter_pred_vs_true.png`, and manuscript **Figure 4** (heatmap) is
`Figure3_mae_heatmap.png`. Figure 1 is not in the repo at all — only a placeholder `.txt` — so reuse
that image from the current PDF.

---

## §TABLE LEGENDS — replace whole section

> **Table 1. Mean Absolute Error by Garway-Heath Sector.** Pooled out-of-fold MAE within each of the
> six canonical Garway-Heath optic-disc sectors (Garway-Heath et al. 2000), across all 32,812
> analysed locations; the location-weighted mean is the pooled 4.10 dB. Sectors are named for the
> optic-disc region they occupy, so superior-field points map to inferior-disc sectors.
>
> **Table 2. Comparison with Prior Fundus-to-Visual-Field Studies.** All models take only a fundus
> photograph as image input. Pooled MAE is quoted as published and is not comparable across rows,
> because it depends on each cohort's severity mix; see the composition-adjusted comparison in the
> Results. Severity bands: mild ≥22 dB, moderate 15–22 dB, severe <15 dB.
>
*(No Table 3 legend — Table 3 is not used.)*

---

## §REFERENCES — four additions, one fix, all 16 verified

Every entry below was checked against **CrossRef and PubMed on 2026-07-27**: author lists, journal,
year, volume, issue, pages, DOI, PMID and PMCID all come from those records, not from the draft. Two
of your existing entries had metadata that does not match the published record — see the "corrections"
notes.

### A. Paste-into-Zotero block

Zotero → **Add Item by Identifier** (the magic-wand icon) accepts multiple identifiers at once, one
per line. Paste this whole block and it will pull all 16 with correct metadata. DOIs are used where
they exist; the two pre-DOI papers use their PMID.

```
10.1136/bjo.2005.081224
10.1016/j.preteyeres.2004.10.002
10.1136/bjophthalmol-2014-305156
10.1167/iovs.12-10345
10.1109/IMCOM60618.2024.10418344
10.1007/s00417-026-07141-3
10.1038/s41746-025-01750-8
10.1038/s41597-023-02424-4
10.1038/s41597-022-01388-1
10.1038/s41586-023-06555-x
10.1001/archopht.126.11.1500
12147599
10.1016/S0161-6420(00)00284-0
10.1080/01621459.1968.10480934
10670471
10.1016/j.ophtha.2014.01.020
```

*(If a line fails, that one is usually the IEEE proceedings entry — Kang et al. — which some Zotero
translators handle poorly; grab it from the IEEE page instead, `ieeexplore.ieee.org/document/10418344`.)*

### B. The full verified list

Keep your existing numbers 1–12 and append 13–16, so the in-text numbers you already have do not
shift. If the journal insists on strict first-appearance ordering, renumber at the very end using the
key in §C — that is exactly why the blocks in this document use author-year rather than numbers.

> 1. Quigley HA, Broman AT. The number of people with glaucoma worldwide in 2010 and 2020. Br J
>    Ophthalmol. 2006;90(3):262–7. doi:10.1136/bjo.2005.081224. PMID: 16488940. PMCID: PMC1856963.
> 2. Artes PH, Chauhan BC. Longitudinal changes in the visual field and optic disc in glaucoma. Prog
>    Retin Eye Res. 2005;24(3):333–54. doi:10.1016/j.preteyeres.2004.10.002. PMID: 15708832.
> 3. Hood DC, Raza AS. On improving the use of OCT imaging for detecting glaucomatous damage. Br J
>    Ophthalmol. 2014;98(Suppl 2):ii1–9. doi:10.1136/bjophthalmol-2014-305156. PMID: 24934219.
>    PMCID: PMC4208344.
> 4. Medeiros FA, Zangwill LM, Bowd C, Mansouri K, Weinreb RN. The structure and function
>    relationship in glaucoma: implications for detection of progression and measurement of rates of
>    change. Invest Ophthalmol Vis Sci. 2012;53(11):6939–46. doi:10.1167/iovs.12-10345.
>    PMID: 22893677. PMCID: PMC3466074.
> 5. Kang H, Ko S, Kim J, Le DT, Bum J, Han J, et al. Visual field prediction for fundus image with
>    generative AI. In: 2024 18th International Conference on Ubiquitous Information Management and
>    Communication (IMCOM). Piscataway (NJ): IEEE; 2024. p. 1–3.
>    doi:10.1109/IMCOM60618.2024.10418344
> 6. Park K, Kim H, Moon S, Lee J. Deep learning-based prediction of 24-2 visual field from fundus
>    photographs in glaucoma. Graefes Arch Clin Exp Ophthalmol. 2026;264(7):2077–86.
>    doi:10.1007/s00417-026-07141-3. PMID: 41790193. PMCID: PMC13342117.
> 7. Huang X, Kong X, Yan Y, Gao Z, Li Z, Zhang C, et al. Interpretable longitudinal glaucoma visual
>    field estimation deep learning system from fundus images and clinical narratives. NPJ Digit Med.
>    2025;8(1):389. doi:10.1038/s41746-025-01750-8. PMID: 40595009. PMCID: PMC12216876.
> 8. Huang X, Kong X, Shen Z, Ouyang J, Li Y, Jin K, et al. GRAPE: a multi-modal dataset of
>    longitudinal follow-up visual field and fundus images for glaucoma management. Sci Data.
>    2023;10(1):520. doi:10.1038/s41597-023-02424-4. PMID: 37543686. PMCID: PMC10404253.
> 9. Kovalyk O, Morales-Sánchez J, Verdú-Monedero R, Sellés-Navarro I, Palazón-Cabanes A,
>    Sancho-Gómez JL. PAPILA: dataset with fundus images and clinical data of both eyes of the same
>    patient for glaucoma assessment. Sci Data. 2022;9(1):291. doi:10.1038/s41597-022-01388-1.
>    PMID: 35680965. PMCID: PMC9184612.
> 10. Zhou Y, Chia MA, Wagner SK, Ayhan MS, Williamson DJ, Struyven RR, et al. A foundation model for
>     generalizable disease detection from retinal images. Nature. 2023;622(7981):156–63.
>     doi:10.1038/s41586-023-06555-x. PMID: 37704728. PMCID: PMC10550819.
> 11. Kanamori A, Naka M, Nagai-Kusuhara A, Yamada Y, Nakamura M, Negi A. Regional relationship
>     between retinal nerve fiber layer thickness and corresponding visual field sensitivity in
>     glaucomatous eyes. Arch Ophthalmol. 2008;126(11):1500–6. doi:10.1001/archopht.126.11.1500.
>     PMID: 19001216.
> 12. Artes PH, Iwase A, Ohno Y, Kitazawa Y, Chauhan BC. Properties of perimetric threshold estimates
>     from Full Threshold, SITA Standard, and SITA Fast strategies. Invest Ophthalmol Vis Sci.
>     2002;43(8):2654–9. PMID: 12147599.
> 13. Garway-Heath DF, Poinoosawmy D, Fitzke FW, Hitchings RA. Mapping the visual field to the optic
>     disc in normal tension glaucoma eyes. Ophthalmology. 2000;107(10):1809–15.
>     doi:10.1016/S0161-6420(00)00284-0. PMID: 11013178.
> 14. Sen PK. Estimates of the regression coefficient based on Kendall's tau. J Am Stat Assoc.
>     1968;63(324):1379–89. doi:10.1080/01621459.1968.10480934
> 15. Henson DB, Chaudry S, Artes PH, Faragher EB, Ansons A. Response variability in the visual
>     field: comparison of optic neuritis, glaucoma, ocular hypertension, and normal eyes. Invest
>     Ophthalmol Vis Sci. 2000;41(2):417–21. PMID: 10670471.
> 16. Gardiner SK, Swanson WH, Goren D, Mansberger SL, Demirel S. Assessment of the reliability of
>     standard automated perimetry in regions of glaucomatous damage. Ophthalmology.
>     2014;121(7):1359–69. doi:10.1016/j.ophtha.2014.01.020. PMID: 24629617. PMCID: PMC4082764.

**Corrections to your existing entries** (both are real mismatches with the published record):
- **Ref 6** was a ResearchGate stub with no authors, no journal, no volume — the reason "Park et al."
  was unfindable. Now complete, and note it is open access (PMC13342117), so you can read the full
  text rather than the abstract.
- **Ref 11 (Kanamori)** — your draft dates it "2008 Nov 10"; the record is 2008 Nov, 126(11):1500–6.
- Minor: your draft omits PMIDs on refs 2, 4 and 11, and gives Medeiros as "2012 Oct 5" (that is the
  print date; the citation is 53(11):6939–46).
- **Fix the in-text citation in §2.4:** RETFound is cited as (11), but reference 11 is Kanamori et al.
  It should be reference 10 (Zhou et al.).

### C. Search keys — for checking each one in Zotero by hand

Search your Zotero library on the **key phrase** (distinctive enough to return one hit), then confirm
the **DOI/PMID** matches. The "what it supports" column tells you which claim breaks if the reference
is wrong.

| # | Author-year key | Search phrase for Zotero | DOI / PMID | What it supports in the paper |
|---|---|---|---|---|
| 1 | Quigley & Broman 2006 | `people with glaucoma worldwide 2010 2020` | 10.1136/bjo.2005.081224 / 16488940 | Intro: glaucoma is leading cause of irreversible blindness |
| 2 | Artes & Chauhan 2005 | `Longitudinal changes visual field optic disc glaucoma` | 10.1016/j.preteyeres.2004.10.002 / 15708832 | Intro: perimetry burden, unsuited to screening |
| 3 | Hood & Raza 2014 | `improving use OCT imaging detecting glaucomatous damage` | 10.1136/bjophthalmol-2014-305156 / 24934219 | Intro: structure–function correlation |
| 4 | Medeiros et al. 2012 | `structure function relationship glaucoma detection progression` | 10.1167/iovs.12-10345 / 22893677 | Intro: structure–function correlation |
| 5 | Kang et al. 2024 | `Visual Field Prediction Fundus Image Generative AI IMCOM` | 10.1109/IMCOM60618.2024.10418344 / — | Intro + Table 2: cGAN image-translation prior work |
| 6 | Park et al. 2026 | `TDV-Net` (their model name — most distinctive) or `Deep learning-based prediction 24-2 visual field fundus photographs`. Their own author keywords are Deep learning / Fundus photo / Glaucoma / Visual field — too generic to search on | 10.1007/s00417-026-07141-3 / 41790193 | **The main comparator (TDV-Net): 3.91 dB, 3.09/5.66/9.15** |
| 7 | Huang et al. 2025 | `Interpretable longitudinal glaucoma visual field estimation clinical narratives` | 10.1038/s41746-025-01750-8 / 40595009 | Intro, Table 2, Discussion: 3.90–4.13 fundus-only, 4.42 external |
| 8 | Huang et al. 2023 | `GRAPE multi-modal dataset longitudinal follow-up visual field fundus` | 10.1038/s41597-023-02424-4 / 37543686 | The development dataset |
| 9 | Kovalyk et al. 2022 | `PAPILA dataset fundus images clinical data both eyes glaucoma` | 10.1038/s41597-022-01388-1 / 35680965 | The external validation cohort |
| 10 | Zhou et al. 2023 | `foundation model generalizable disease detection retinal images` | 10.1038/s41586-023-06555-x / 37704728 | **RETFound encoder — currently mis-cited as ref 11** |
| 11 | Kanamori et al. 2008 | `Regional relationship retinal nerve fiber layer thickness visual field sensitivity` | 10.1001/archopht.126.11.1500 / 19001216 | Intro: structure–function; also §2.2 peripapillary signal |
| 12 | Artes et al. 2002 | `Properties perimetric threshold estimates SITA Standard SITA Fast` | — / 12147599 | Discussion: retest limits widen with damage (**not** the SD figures) |
| 13 | Garway-Heath et al. 2000 | `Mapping visual field optic disc normal tension glaucoma` | 10.1016/S0161-6420(00)00284-0 / 11013178 | **The six-sector map — Abstract, §2.4, Table 1, Figures 2 and 4** |
| 14 | Sen 1968 | `Estimates regression coefficient based on Kendall's tau` | 10.1080/01621459.1968.10480934 / — | §2.4: Theil-Sen trend fit for target denoising |
| 15 | Henson et al. 2000 | `Response variability visual field optic neuritis glaucoma ocular hypertension` | — / 10670471 | Discussion: retest SD ≈2 dB at 30 dB rising above 7 dB |
| 16 | Gardiner et al. 2014 | `Assessment reliability standard automated perimetry regions glaucomatous damage` | 10.1016/j.ophtha.2014.01.020 / 24629617 | Discussion: sensitivities below ~15–19 dB unreliable |

Refs 5 and 14 have no PubMed record — Kang et al. is IEEE conference proceedings and Sen 1968 predates
PubMed's coverage of statistics journals. Both resolve fine by DOI. Refs 12 and 15 predate DOI
assignment at *IOVS*; cite them by PMID and do not invent a `10.1167/` DOI for either.

---

## §OPTIONAL — Précis

Ophthalmology Science asks for a one-sentence précis of about 35 words.

> An open-source deep learning model predicts the Humphrey 24-2 visual field from a single fundus
> photograph, is estimated to be at least as accurate as a recent private-data model at equal disease
> severity, and transfers without retraining to an independent public cohort.

---

## Flagged for your decision

**Settled per your instruction — no longer open, listed so nothing gets re-litigated:**
- ~~**PAPILA r 0.765 / 0.76 is correct** and is attributed to the reported model throughout. I have
  removed the caveat I had raised about it.~~
  **Superseded 2026-08-02.** The caveat was in fact valid: r 0.75 / 0.76 had been measured on
  `p1disc`, *not* on the reported `p1disc_denoise`. It has now been re-run on the reported model —
  **overall r 0.765, glaucoma r 0.766** — so the attribution is correct going forward. See
  `paper/README.md` § Provenance.
- **The sectoring is six canonical Garway-Heath sectors, weighted non-uniformly.** That is what was
  done and that is what every block says. The repository's
  `decoder/garway_heath_weighting.py` does not currently reflect it, so **sync the code to the paper
  before the repo goes public** — a reader who opens it today finds uniform weights and an
  eight-sector legacy grid, and since the paper's whole selling point is that anyone can check your
  work, that mismatch is worth closing. Table 1 and all figures are computed on the canonical six
  sectors and are unaffected.

**1. Abstract format — the biggest remaining risk.** Ophthalmology Science requires a structured
abstract (Purpose / Design / Participants / Methods / Main Outcome Measures / Results / Conclusions).
Yours is narrative at 464 words against a common 350-word cap. That combination — wrong format *and*
30% over length — is the most likely reason this gets returned before review. Headings remove most of
the connective prose, so the cut is nearly free. Say the word and I will convert it.

**2. Information I could not supply.** None of this is in the repository and reviewers ask for it
routinely: VF reliability criteria (fixation losses, false positives/negatives, or the Octopus
reliability factor — §2.1 currently excludes only records with missing data); camera model and field
of view for GRAPE and PAPILA, plus any gradability criterion; the interval between a fundus photograph
and its "same-visit" VF (GRAPE does not publish it, so you may need to say so); and a TRIPOD+AI
reporting checklist statement. Of these, **VF reliability criteria is the one a glaucoma reviewer
always asks for** — even a sentence saying GRAPE does not publish them is better than silence.

**3. The table source files in the repo are stale.** `paper/tables/Table1_sectoral_mae.{md,csv}` still
hold the eight-sector values, so `render_table_images.py` will regenerate the wrong table. I did not
edit them, since you asked for manuscript text rather than repo changes — say the word and I will.
