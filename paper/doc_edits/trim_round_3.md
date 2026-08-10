# Trim round 3 — Fundus2VF Paper Draft · clarity, style, and reorganization

Applies to the doc **as it is right now** (round 2 fully applied, plus your Zotero cleanup —
verified: PyVisualFields deleted, references renumbered to 12 = Hodapp-Parrish-Anderson,
13 = Henson, 14 = Gardiner, and Vancouver order is now valid).

This round is from three independent line reviews of the current text — organization/flow,
clarity/precision, and AI-style/naturalness — cross-checked and merged. It fixes a typo
(“tthe”, introduced during a round-2 hand deletion), five places where “true” was used for
“measured”, the unnamed comparator in the Results comparison paragraph, several machine-flavored
constructions (colon-launched sentences, participial pile-ups, elided verbs), and it removes
namedropped implementation detail (KD-tree, rank-8, loss-term labels, “leak-free”). It also
reorganizes three things (Part B): the prediction-target material is consolidated into one
section placed before Model Inputs, the raw test-retest measurements move from Discussion into
Results, and the software-versions sentence moves to the end of Architecture.

| | words |
|---|---|
| Body now | **3,588** |
| After Part A (38 find-and-replace edits) + Part B (reorg) + M1 | **3,580** |

Verified by full simulation: every OLD matches exactly once; no edit touches, spans, or sits
within five characters of a Zotero field; all ~55 reported numbers and every figure/table
callout survive; the two deleted paragraphs and the moved section contain no citation fields.

**Order of work: do Part A first (any order), then Part B steps in order, then M1.**

## Progress


*Introduction*

- [ ] 1 — Introduction ¶1 (7 → 7)
- [ ] 2 — Introduction ¶1 (7 → 8)
- [ ] 3 — Introduction ¶2 (10 → 15)
- [ ] 4 — Introduction ¶2 (8 → 12)
- [ ] 5 — Introduction ¶2 (44 → 39)

*Methods*

- [ ] 6 — Methods · Prediction Target ¶1 (46 → 48)
- [ ] 7 — Methods · Prediction Target ¶3 (invariance) (82 → 82)
- [ ] 8 — Methods · Architecture ¶2 (30 → 32)
- [ ] 9 — Methods · Architecture ¶4 (31 → 32)
- [ ] 10 — Methods · Architecture ¶5 (44 → 48)
- [ ] 11 — Methods · Architecture ¶6 (14 → 19)
- [ ] 12 — Methods · Architecture ¶7 (4 → 4)
- [ ] 13 — Methods · Evaluation ¶1 (53 → 60)
- [ ] 14 — Methods · Evaluation ¶2 (18 → 17)
- [ ] 15 — Methods · Evaluation ¶2 (15 → 18)
- [ ] 16 — Methods · Evaluation ¶3 (12 → 14)
- [ ] 17 — Methods · Evaluation ¶4 (34 → 32)

*Results*

- [ ] 18 — Results · Model Performance ¶1 (5 → 5)
- [ ] 19 — Results · Model Performance ¶2 (10 → 13)
- [ ] 20 — Results · Model Performance ¶3 (6 → 6)
- [ ] 21 — Results · Model Performance ¶4 (55 → 60)

*Discussion*

- [ ] 22 — Discussion ¶2 (18 → 16)
- [ ] 23 — Discussion ¶2 (37 → 37)
- [ ] 24 — Discussion ¶3 (10 → 11)
- [ ] 25 — Discussion ¶3 (9 → 11)
- [ ] 26 — Discussion ¶3 (7 → 7)
- [ ] 27 — Discussion ¶4 (29 → 29)
- [ ] 28 — Discussion ¶4 (154 → 100)
- [ ] 29 — Discussion · Limitations (9 → 9)
- [ ] 30 — Discussion · Conclusion (10 → 10)

*Front matter*

- [ ] 31 — Front matter · Abbreviations (13 → 9)

*Methods*

- [ ] 32 — Methods · heading (4 → 2)

*Results*

- [ ] 33 — Results · Population ¶1 (13 → 6)

*Methods*

- [ ] 34 — Methods · Evaluation ¶1 (13 → 11)

*Results*

- [ ] 35 — Results · Model Performance ¶1 (7 → 6)

*Discussion*

- [ ] 36 — Discussion ¶2 (32 → 23)

*Results*

- [ ] 37 — Results · Population ¶3 (12 → 11)

*Discussion*

- [ ] 38 — Discussion ¶3 (25 → 22)

*Part B — reorganization*

- [ ] R1 — delete the target-rationale paragraph from Data Sources
- [ ] R2 — delete the remap paragraph from Data Sources
- [ ] R3 — move the Prediction Target section above Model Inputs
- [ ] R4 — paste the rewritten why-24-2 paragraph
- [ ] R5 — paste the rewritten remap paragraph
- [ ] R6 — paste the test-retest paragraph into Results
- [ ] R7 — split the long Evaluation paragraph
- [ ] R8 — move the software-versions sentence
- [ ] M1 — replace the word “facilitate” by hand

---

## Part A — find-and-replace edits

### 1 · Introduction ¶1 · REPLACE
**Why:** Perimetry diagnoses glaucoma, not the visual field itself.  
**Citations:** none affected  
**Formatting:** plain text  
**Words:** 7 → 7

OLD
```
remains central to VF diagnosis and monitoring
```
NEW
```
remains central to glaucoma diagnosis and monitoring
```

### 2 · Introduction ¶1 · REPLACE
**Why:** Sentence-final '-ing' tail; a coordinated verb reads as human prose.  
**Citations:** none affected  
**Formatting:** plain text  
**Words:** 7 → 8

OLD
```
beyond specialized clinics, identifying at-risk patients earlier.
```
NEW
```
beyond specialized clinics and identify at-risk patients earlier.
```

### 3 · Introduction ¶2 · REPLACE
**Why:** 3.91 dB of what? The metric was never named at its first appearance. Costs 5 words; precision requires it.  
**Citations:** none affected  
**Formatting:** plain text  
**Words:** 10 → 15

OLD
```
model reported 3.91 dB, averaged over all points in the
```
NEW
```
model reported a mean absolute error of 3.91 dB, averaged over all points in the
```

### 4 · Introduction ¶2 · REPLACE
**Why:** Same missing metric at the second prior-work number. OLD starts two words after the Zotero field 6 ('A different' is left in place) and ends one word before field 7.  
**Citations:** none affected  
**Formatting:** plain text  
**Words:** 8 → 12

OLD
```
study reported 3.90-4.13 dB from the fundus photograph
```
NEW
```
study reported mean absolute errors of 3.90-4.13 dB from the fundus photograph
```

### 5 · Introduction ¶2 · REPLACE
**Why:** Announced three-item list on semicolons is a machine-prose tell, and items one and two say the same thing. OLD starts one word after the Zotero field 7 ('These' is left in place).  
**Citations:** none affected  
**Formatting:** plain text  
**Words:** 44 → 39

OLD
```
works establish feasibility but share three limitations: they train on large, private, single-region datasets; those cohorts are unavailable to others, so the results cannot be independently reproduced or extended; and pooled error is reported without stratifying by disease severity mix, which strongly influences it.
```
NEW
```
works establish feasibility, but all train on large, private, single-region datasets that others cannot access, so the results cannot be independently reproduced or extended. Pooled error is also reported without stratifying by disease severity mix, which strongly influences it.
```

### 6 · Methods · Prediction Target ¶1 · REPLACE
**Why:** One sentence was carrying a definition, an apposition and a semicolon clause; three short sentences read plainly (+2 words).  
**Citations:** none affected  
**Formatting:** plain text  
**Words:** 46 → 48

OLD
```
The prediction target was measured sensitivity, the perimeter's measure of how dim a stimulus the eye can detect, in decibels at each of the 52 analyzed locations of the Humphrey 24-2 grid, the two physiological blind-spot points excluded; the model output one predicted sensitivity per location.
```
NEW
```
The prediction target was measured sensitivity in decibels at each of the 52 analyzed locations of the Humphrey 24-2 grid, excluding the two physiological blind-spot points. Sensitivity is the perimeter's measure of how dim a stimulus the eye can detect. The model output one predicted sensitivity per location.
```

### 7 · Methods · Prediction Target ¶3 (invariance) · REPLACE
**Why:** Colon-launched three-clause chain split into sentences, and 'true values' corrected to 'measured values' - 'true' wrongly suggests the noise-free underlying field.  
**Citations:** none affected  
**Formatting:** plain text  
**Words:** 82 → 82

OLD
```
Pointwise error is nevertheless directly comparable with models that predict total deviation: the normative value separating the two quantities depends only on location and age and is subtracted from predicted and measured field alike, so it cancels, and mean absolute error, root-mean-square error and mean signed bias are identical on the two scales. Correlation and slope are not invariant, because the normative value varies across the field and changes the spread of the true values; we report both on the sensitivity scale.
```
NEW
```
Pointwise error is nevertheless directly comparable with models that predict total deviation. The normative value separating the two quantities depends only on location and age and is subtracted from predicted and measured field alike, so it cancels. Mean absolute error, root-mean-square error and mean signed bias are therefore identical on the two scales. Correlation and slope are not invariant, because the normative value varies across the field and changes the spread of the measured values; we report both on the sensitivity scale.
```

### 8 · Methods · Architecture ¶2 · REPLACE
**Why:** 'rank-8 low-rank' is doubly opaque and the number lives in the released code; the participial tail '..., adapting' gets its own sentence (+1 word).  
**Citations:** none affected  
**Formatting:** plain text  
**Words:** 30 → 32

OLD
```
Only rank-8 low-rank (LoRA) adapters in the last eight transformer blocks were trained, adapting the 300-million-parameter foundation model to glaucoma fundus images with few trainable parameters and little overfitting risk.
```
NEW
```
Only small low-rank adapter (LoRA) layers in the last eight transformer blocks were trained. This adapted the 300-million-parameter foundation model to glaucoma fundus images with few trainable parameters and little overfitting risk.
```

### 9 · Methods · Architecture ¶4 · REPLACE
**Why:** Elided-verb pile-up ('..., and its query's attention biased...') - the classic over-compressed machine construction. Split, verbs restored.  
**Citations:** none affected  
**Formatting:** plain text  
**Words:** 31 → 32

OLD
```
Each field location was paired with the image patch at the corresponding position, mirrored for left versus right eyes, and its query's attention biased toward that patch with a Gaussian falloff.
```
NEW
```
Each field location was paired with the image patch at the corresponding position, mirrored for left versus right eyes. Its query's attention was then biased toward that patch with a Gaussian falloff.
```

### 10 · Methods · Architecture ¶5 · REPLACE
**Why:** 'Joint global-spatial head', 'between-location pattern' and 'globally pooled features' are three unglossed ML phrases in one clause; described by function instead, and the dense which-clause split off.  
**Citations:** none affected  
**Formatting:** plain text  
**Words:** 44 → 48

> 'Global-spatial head' now appears only in the Figure 2 legend, which is self-contained - see FLAGS 3.

OLD
```
A joint global-spatial head added the between-location pattern from globally pooled features, and a severity-correction head set the eye's overall predicted level (the mean of its 52 predicted sensitivities), which carries most of the between-eye variance and is otherwise compressed toward the population average.
```
NEW
```
A second head added a field-wide pattern computed from the image as a whole. A severity-correction head then set the eye's overall predicted level, the mean of its 52 predicted sensitivities. That level carries most of the between-eye variance and would otherwise be compressed toward the population average.
```

### 11 · Methods · Architecture ¶6 · REPLACE
**Why:** 'Per-eye concordance term' and 'value-based reweighting' are loss-engineering labels a clinician cannot unpack; both mechanisms are now described by what they do (labels remain in the released code).  
**Citations:** none affected  
**Formatting:** plain text  
**Words:** 14 → 19

OLD
```
A per-eye concordance term and value-based reweighting countered the rarity of deeply depressed locations.
```
NEW
```
A term rewarding per-eye agreement and extra loss weight on depressed values countered the rarity of deeply depressed locations.
```

### 12 · Methods · Architecture ¶7 · REPLACE
**Why:** Three techniques follow (target denoising, rotational augmentation, dropout), not two - the reader recounts.  
**Citations:** none affected  
**Formatting:** plain text  
**Words:** 4 → 4

OLD
```
Two techniques stabilized training.
```
NEW
```
Three techniques stabilized training.
```

### 13 · Methods · Evaluation ¶1 · REPLACE
**Why:** 'Predicted-versus-true' says 'true' for 'measured' - the fit is against the noisy measured field, a distinction the noise-floor argument depends on; and 'The slope follows... fitted...' garden-paths, so the calibration statement is split (+3 words).  
**Citations:** none affected  
**Formatting:** plain text  
**Words:** 53 → 60

OLD
```
the slope and bias of the predicted-versus-true line, which characterize the regression to the mean affecting all pointwise VF models. The slope follows variance-matched calibration, a linear rescaling that stretches predictions until their standard deviation matches the measured fields', fitted on each fold's training split alone and applied unchanged to its held-out predictions.
```
NEW
```
the slope and bias of the predicted-versus-measured line, which characterize the regression to the mean affecting all pointwise VF models. The slope is reported after variance-matched calibration, a linear rescaling that stretches predictions until their standard deviation matches that of the measured fields. The rescaling was fitted on each fold's training split alone and applied unchanged to its held-out predictions.
```

### 14 · Methods · Evaluation ¶2 · REPLACE
**Why:** An eye is not graded once - each visit's field is graded (Results counts '55.0% of records'); the grading unit must not blur.  
**Citations:** none affected  
**Formatting:** plain text  
**Words:** 18 → 17

OLD
```
an eye is graded once on its mean measured sensitivity and all its locations count toward that band
```
NEW
```
each field is graded on its mean measured sensitivity and all its locations count toward that band
```

### 15 · Methods · Evaluation ¶2 · REPLACE
**Why:** 'Ours to theirs' invites the wrong pairing (errors to errors); the referents are spelled out (+2 words).  
**Citations:** none affected  
**Formatting:** plain text  
**Words:** 15 → 18

OLD
```
We applied Park et al.'s published stratum errors to our mix, and ours to theirs.
```
NEW
```
We applied Park et al.'s published stratum errors to our mix, and our stratum errors to their mix.
```

### 16 · Methods · Evaluation ¶3 · REPLACE
**Why:** Colon-launched elliptical list yoking two actions and an object; plain sentence instead (+2 words). OLD starts well clear of the Zotero field 9 earlier in the sentence.  
**Citations:** none affected  
**Formatting:** plain text  
**Words:** 12 → 14

OLD
```
zero-shot: no retraining, fine-tuning, or PAPILA eye at any point in training.
```
NEW
```
zero-shot. No retraining, no fine-tuning, and no PAPILA eye entered training at any point.
```

### 17 · Methods · Evaluation ¶4 · REPLACE
**Why:** Colon launch plus the off-register tail 'leaving the measurement variability on its own'.  
**Citations:** none affected  
**Formatting:** plain text  
**Words:** 34 → 32

OLD
```
so part of that difference is real progression: we regressed each pair's difference on the interval between exams and read the fitted value at a zero interval, leaving the measurement variability on its own.
```
NEW
```
so part of that difference is real progression. We regressed each pair's difference on the interval between exams and read the fitted value at a zero interval, which isolates the measurement variability.
```

### 18 · Results · Model Performance ¶1 · REPLACE
**Why:** 'True' for 'measured' in the headline calibrated-slope sentence.  
**Citations:** none affected  
**Formatting:** plain text  
**Words:** 5 → 5

OLD
```
the predicted-versus-true slope was 0.65
```
NEW
```
the predicted-versus-measured slope was 0.65
```

### 19 · Results · Model Performance ¶2 · REPLACE
**Why:** 'The map crosses' is elliptical to the point of obscurity - what crosses what? (+2 words)  
**Citations:** none affected  
**Formatting:** plain text  
**Words:** 10 → 13

OLD
```
and the map crosses: superior-field points fall in inferior-disc sectors.
```
NEW
```
and the disc-to-field mapping is vertically inverted: superior-field points fall in inferior-disc sectors.
```

### 20 · Results · Model Performance ¶3 · REPLACE
**Why:** 'Bucketed' is informal and 'true sensitivity' means the measured value.  
**Citations:** none affected  
**Formatting:** plain text  
**Words:** 6 → 6

OLD
```
(bucketed by each location's true sensitivity)
```
NEW
```
(grouped by each location's measured sensitivity)
```

### 21 · Results · Model Performance ¶4 · REPLACE
**Why:** The paragraph opened on 'vs' numbers without naming the comparator, forcing the reader back to Methods; and one sentence carried a colon list, a consequence clause and a semicolon clause (+2 words). The Zotero field 6 later in the paragraph is untouched.  
**Citations:** none affected  
**Formatting:** plain text  
**Words:** 55 → 60

OLD
```
Our error was lower in all three severity strata: 2.90 vs 3.09 dB in mild, 4.06 vs 5.66 dB in moderate, and 8.43 vs 9.15 dB in severe loss, so it is lower under any severity composition; the same holds with our strata computed per eye rather than per location (2.66, 5.14 and 7.19 dB).
```
NEW
```
Our error was lower than Park et al.'s in all three severity strata: 2.90 vs 3.09 dB in mild, 4.06 vs 5.66 dB in moderate, and 8.43 vs 9.15 dB in severe loss. It is therefore lower under any severity composition, and the same holds with our strata computed per eye rather than per location (2.66, 5.14 and 7.19 dB).
```

### 22 · Discussion ¶2 · REPLACE
**Why:** 'X is the remaining consideration:' is a formulaic colon launch; two plain sentences vary the rhythm.  
**Citations:** none affected  
**Formatting:** plain text  
**Words:** 18 → 16

OLD
```
Composition is the remaining consideration: pooled MAE depends on severity mix, and ours is the more severe cohort.
```
NEW
```
That leaves composition. Pooled MAE depends on severity mix, and ours is the more severe cohort.
```

### 23 · Discussion ¶2 · REPLACE
**Why:** Trailing 'with the advantage concentrated...' rider split into its own sentence.  
**Citations:** none affected  
**Formatting:** plain text  
**Words:** 37 → 37

OLD
```
Adjusted for it, our error is lower in every severity band and under every composition consistent with their published values, with the advantage concentrated in moderate and severe loss, where prediction is hardest and most clinically consequential.
```
NEW
```
Adjusted for it, our error is lower in every severity band and under every composition consistent with their published values. The advantage is concentrated in moderate and severe loss, where prediction is hardest and most clinically consequential.
```

### 24 · Discussion ¶3 · REPLACE
**Why:** 'That transfer' has no antecedent noun - the previous sentence described a correlation, not a transfer.  
**Citations:** none affected  
**Formatting:** plain text  
**Words:** 10 → 11

OLD
```
That transfer should not be assumed: a comparable fundus-only model
```
NEW
```
Such cross-cohort transfer should not be assumed: a comparable fundus-only model
```

### 25 · Discussion ¶3 · REPLACE
**Why:** 'In-cohort 0.81' names neither the validation type nor its source; the internal-vs-external distinction should be explicit.  
**Citations:** none affected  
**Formatting:** plain text  
**Words:** 9 → 11

OLD
```
close to the in-cohort 0.81, so the model orders
```
NEW
```
close to the 0.81 from internal cross-validation, so the model orders
```

### 26 · Discussion ¶3 · REPLACE
**Why:** British 'centre' clashes with the American spellings everywhere else. OLD ends one word before the Zotero field 7.  
**Citations:** none affected  
**Formatting:** plain text  
**Words:** 7 → 7

OLD
```
never tested outside its development centre at
```
NEW
```
never tested outside its development center at
```

### 27 · Discussion ¶4 · REPLACE
**Why:** Colon launch plus the stilted absolute 'the retest standard deviation being...'. OLD ends two words before the Zotero field 13.  
**Citations:** none affected  
**Formatting:** plain text  
**Words:** 29 → 29

OLD
```
This is partly intrinsic: perimetric test-retest variability grows steeply with depth of damage, the retest standard deviation being under 2 dB near 30 dB but over 7 dB near
```
NEW
```
This is partly intrinsic. Perimetric test-retest variability grows steeply with depth of damage. The retest standard deviation is under 2 dB near 30 dB but over 7 dB near
```

### 28 · Discussion ¶4 · REPLACE
**Why:** Fixes the 'tthe' typo (introduced during the round-2 hand deletion); replaces math-register 'bounded below'; and moves the raw test-retest measurements to Results (reorg step R5) so no new measurement debuts in the Discussion - the interpretation and the 2.0-2.25 dB floor stay here. OLD starts two words after the Zotero field 14 ('Because' is left in place).  
**Citations:** none affected  
**Formatting:** plain text  
**Words:** 154 → 100

> Apply together with reorg step R5, which pastes the moved measurements (368 records, 19,136 locations, 3.19, 2.82, 1.6-6.9 dB) into Results. Do not do one without the other.

OLD
```
tthe model is trained and scored against these noisy measurements, achievable error at deep locations is bounded below by the test itself, and our largest errors fall where measurements are least reliable. We measured that bound in GRAPE: across the 368 records with an earlier field for the same eye (19,136 paired locations), two exams differed by 3.19 dB on average, or 2.82 dB extrapolated to a zero test interval to remove true progression, so a predictor of the underlying field scored against a single noisy exam cannot do better than roughly 2.0 to 2.25 dB. Retest error is itself uneven, from 1.6 dB near 30 dB to 6.9 dB between 5 and 15 dB. Our error at mild and moderate locations is therefore comparable to repeating the test, our pooled 4.10 dB sits about 2 dB above the floor, and only at the deepest locations does it clearly exceed the test's own variability.
```
NEW
```
the model is trained and scored against these noisy measurements, the test itself sets a floor on achievable error at deep locations, and our largest errors fall where measurements are least reliable. From the retest variability measured in GRAPE (Results), a predictor of the underlying field scored against a single noisy exam cannot do better than roughly 2.0 to 2.25 dB. Our error at mild and moderate locations is therefore comparable to repeating the test, our pooled 4.10 dB sits about 2 dB above that floor, and only at the deepest locations does it clearly exceed the test's own variability.
```

### 29 · Discussion · Limitations · REPLACE
**Why:** 'Measured error' momentarily reads as 'error of the measurement' in a paper that reserves 'measured' for perimetry output.  
**Citations:** none affected  
**Formatting:** plain text  
**Words:** 9 → 9

OLD
```
would be expected to lower our measured error somewhat
```
NEW
```
would be expected to lower our reported error somewhat
```

### 30 · Discussion · Conclusion · REPLACE
**Why:** 'Beat' is too informal for a journal conclusion.  
**Citations:** none affected  
**Formatting:** plain text  
**Words:** 10 → 10

OLD
```
and to beat recent private-data models at matched disease severity
```
NEW
```
and to outperform recent private-data models at matched disease severity
```

### 31 · Front matter · Abbreviations · REPLACE
**Why:** KD-tree leaves the body in reorg step R3 (the data-structure name was implementation detail), so its abbreviation entry goes too.  
**Citations:** none affected  
**Formatting:** plain text  
**Words:** 13 → 9

OLD
```
IRB = institutional review board; KD-tree = k-dimensional tree; LoRA = low-rank adaptation
```
NEW
```
IRB = institutional review board; LoRA = low-rank adaptation
```

### 32 · Methods · heading · REPLACE
**Why:** After reorg step R3 moves the G1-to-24-2 remap into Prediction Target, this section holds only the cohorts and ethics - the heading should stop promising preprocessing. Replaced text keeps the heading's formatting.  
**Citations:** none affected  
**Formatting:** heading - Docs keeps the heading style on replace; verify it still renders as a heading  
**Words:** 4 → 2

OLD
```
Data Sources and Preprocessing
```
NEW
```
Data Sources
```

### 33 · Results · Population ¶1 · REPLACE
**Why:** The dataset descriptors duplicate the Methods opener ('two open-access datasets'); Results keeps the clinical characterization and every count. OLD starts one word after the Zotero field 8 ('an' is left in place).  
**Citations:** none affected  
**Formatting:** plain text  
**Words:** 13 → 6

OLD
```
open-access, predominantly open-angle glaucoma cohort with longitudinal fundus photography and perimetry. The 631
```
NEW
```
predominantly open-angle glaucoma cohort. The 631
```

### 34 · Methods · Evaluation ¶1 · REPLACE
**Why:** 'Leak-free' is ML slang and the colon clause states the fact plainly anyway.  
**Citations:** none affected  
**Formatting:** plain text  
**Words:** 13 → 11

OLD
```
Internal validation was leak-free per-patient and per-eye 5-fold cross-validation on GRAPE: no eye
```
NEW
```
Internal validation was per-patient, per-eye 5-fold cross-validation on GRAPE: no eye
```

### 35 · Results · Model Performance ¶1 · REPLACE
**Why:** Same 'leak-free' slang at its second use; Methods carries the definition.  
**Citations:** none affected  
**Formatting:** plain text  
**Words:** 7 → 6

OLD
```
On leak-free per-patient 5-fold cross-validation (631 records
```
NEW
```
On per-patient 5-fold cross-validation (631 records
```

### 36 · Discussion ¶2 · REPLACE
**Why:** Semicolon-hinged double sentence split, and the tail 'with the standard of care and with published work' repeats what comparability already means here.  
**Citations:** none affected  
**Formatting:** plain text  
**Words:** 32 → 23

OLD
```
cancels in the error (see Methods); the G1-to-24-2 conversion trades a disclosed and quantified loss of spatial fidelity (see Limitations) for that comparability with the standard of care and with published work.
```
NEW
```
cancels in the error (see Methods). The G1-to-24-2 conversion trades a disclosed and quantified loss of spatial fidelity (see Limitations) for this comparability.
```

### 37 · Results · Population ¶3 · REPLACE
**Why:** 'Open-access' is already established for both cohorts in the Methods opener; Results keeps independence, country and every count.  
**Citations:** none affected  
**Formatting:** plain text  
**Words:** 12 → 11

OLD
```
External validation used PAPILA, an independent open-access Spanish cohort of 164 eyes
```
NEW
```
External validation used PAPILA, an independent Spanish cohort of 164 eyes
```

### 38 · Discussion ¶3 · REPLACE
**Why:** 'Inspected or reproduced by others' compresses to one plain verb; the point was already made in the Introduction and needs only a reminder here.  
**Citations:** none affected  
**Formatting:** plain text  
**Words:** 25 → 22

OLD
```
Prior fundus-to-VF models are developed and validated on private data, so their generalization cannot be inspected or reproduced by others. Ours was tested zero-shot on
```
NEW
```
Prior fundus-to-VF models are developed and validated on private data, so their generalization cannot be independently checked. Ours was tested zero-shot on
```

---

## Part B — reorganization (do these in order, after Part A)

Why: the prediction target was defined in two non-adjacent places — the 24-2 rationale and the
G1 remap sat under Data Sources, two subsections before the target itself was defined — and the
reader met the disc crop and “orient the output field” before knowing what the output field was.
After these steps, Methods reads: Data Sources → Prediction Target (what · why 24-2 · how G1
was converted · related dB quantities · scale comparability) → Model Inputs → Architecture →
Evaluation. The raw test-retest numbers also move to Results so no measurement debuts in the
Discussion (edit 33 in Part A removes them there; step R6 adds them to Results — do both).

**R1 · DELETE PARAGRAPH** — in Data Sources. Triple-click anywhere in the paragraph below to
select it, press Backspace twice (second one removes the empty line). It contains no citation
fields. Its content returns in rewritten form in steps R4-R5.
```
The prediction target throughout was the Humphrey 24-2 field. We predicted it rather than the Octopus G1 pattern GRAPE supplies because the 24-2 is the clinical standard for glaucoma management and the format in which prior fundus-to-visual-field regression models report error, so it is the only target on which our errors can be placed beside published values. All 52 analyzed 24-2 locations also fall on the Humphrey 30-2 lattice used in our external cohort, whereas no G1 location does, so the per-eye severity we carry to PAPILA is averaged over locations the external exam also tested.
```

**R2 · DELETE PARAGRAPH** — same procedure, same section, no citation fields:
```
GRAPE fields, however, were acquired with the Octopus G1 pattern, which places 59 locations on a denser, non-uniform grid, so a remap was required (Figure 1). Each G1 and 24-2 location was labeled with its (x, y) position in degrees from fixation, and each G1 point assigned to its nearest 24-2 location with a KD-tree (k-dimensional tree). Of the 52 analyzed 24-2 locations, 36 received exactly one G1 point and 11 the unweighted mean of two or more, so 47 carry measured G1 data; averaged over all 59 G1 points, each sat 2.6 degrees from its assigned location. The remaining 5, which G1 does not sample, all lie on one ring 17.5 degrees from fixation where the 24-2 places eight locations and G1 only four; each was filled with the value of the nearest measured location. Both coordinate tables and the conversion routine are released open source.
```

**R3 · MOVE SECTION** — select from the “Prediction Target” heading down through the end of the
paragraph ending “…we report both on the sensitivity scale.” (heading + 3 paragraphs). Cut with
⌘X, click at the very start of the “Model Inputs” heading, paste with **⌘V (NOT ⌘⇧V — a plain
paste would strip the heading style)**, and press Enter if the pasted block runs into “Model
Inputs”. The selection contains no citation fields.

**R4 · INSERT** — click at the end of the paragraph ending “…on this measured sensitivity
scale.” (first paragraph of the just-moved Prediction Target section), press Enter, paste with
⌘⇧V:
```
We predicted the 24-2 rather than the Octopus G1 pattern GRAPE supplies. The 24-2 is the clinical standard and the format in which prior fundus-to-VF regression models report error, so it is the only target on which our errors can be placed beside published values. All 52 analyzed 24-2 locations also fall on the Humphrey 30-2 lattice used in our external cohort, whereas no G1 location does, so the per-eye severity score we evaluate on PAPILA is averaged over locations the external exam also tested.
```

**R5 · INSERT** — click at the end of the paragraph you just pasted, press Enter, paste with
⌘⇧V:
```
GRAPE fields, however, were acquired with the Octopus G1 pattern, which places 59 locations on a denser, non-uniform grid, so a remap was required (Figure 1). Each G1 and 24-2 location was labeled with its (x, y) position in degrees from fixation, and each G1 point was assigned to its nearest 24-2 location. Of the 52 analyzed 24-2 locations, 36 received exactly one G1 point and 11 the unweighted mean of two or more, so 47 carry measured G1 data; the mean distance from a G1 point to its assigned location was 2.6 degrees. The remaining 5, which G1 does not sample, all lie on one ring 17.5 degrees from fixation where the 24-2 places eight locations and G1 only four. Each was filled with the value of the nearest measured location.
```

**R6 · INSERT** — in Results · Model Performance, click at the end of the paragraph ending
“…their error under our composition rises to 4.69 dB.”, press Enter, paste with ⌘⇧V. (This is
the counterpart of Part A edit 33 — the numbers move here from the Discussion.)
```
Test-retest variability in GRAPE was substantial. Across the 368 records with an earlier field for the same eye (19,136 paired locations), two exams differed by 3.19 dB on average, or 2.82 dB extrapolated to a zero test interval to remove real progression. Retest differences were uneven, from 1.6 dB near 30 dB to 6.9 dB between 5 and 15 dB.
```

**R7 · SPLIT** — in Evaluation and Statistical Analysis, the long paragraph fuses the severity
thresholds with the composition-comparison method. Click immediately before “Because pooled MAE
depends heavily” and press Enter. No text changes.

**R8 · MOVE** — triple-click the one-sentence paragraph below, cut with ⌘X, click at the end of
the “Three techniques stabilized training…” paragraph (end of Architecture), press Enter, paste
with ⌘V. Version numbers are the least clinically relevant sentence and should not open the
Architecture section. No citation fields.
```
Our model was implemented in Python 3.10 with PyTorch 2.7, Torchvision 0.22, NumPy 1.26, and SciPy 1.15.
```

**M1 · ONE WORD BY HAND** — “facilitate” (its only occurrence, in Evaluation) sits four
characters after Zotero field 6, so Find and replace cannot touch it safely. Double-click the
word “facilitate” and type “allow”. The sentence becomes “…of Park et al.⁶ to allow comparison.”

---

## MANUAL STEPS — citation summary

No numbered edit and no Part B step moves, deletes, or retypes a citation field. After
finishing, click one superscript in each of these paragraphs and confirm it still highlights as
a live Zotero field (these are the four places an edit sits within a word or two of one):

- Introduction ¶2 (edits 3-5, around fields 6 and 7)
- Results · Population ¶1 (edit 31, one word after field 8)
- Discussion ¶3 (edit 26, one word before field 7)
- Discussion ¶4 (edits 27-28, around fields 13 and 14)

Symbol note: no Part A edit in this round contains ±, °, ≥ or < — everything pastes as plain
ASCII.

## FLAGS

**1 — Figure 6’s rescaling sentence needs your verification (not edited).** Methods says:
*“Predictions were rescaled to GRAPE's sensitivity scale by a linear fit on GRAPE eyes alone,
which sets the horizontal-axis units in Figure 6 and leaves the correlation unchanged.”* If the
Figure 6 actually placed in the doc is the mean-deviation-axis version
(Figure6_papila_external_validation_MD.png), “sensitivity scale” misdescribes the axis and this
sentence plus the legend must change together. If it is the sensitivity-axis version, the
sentence stands. I could not determine which image is embedded from the text export.

**2 — “Error increased with depth of field loss (Figure 5).”** Still points at the
example-fields panel, which illustrates severity but does not plot error against it. Consider
“(examples in Figure 5)”. A content decision, so left as written.

**3 — “Global-spatial head” now lives only in the Figure 2 legend.** Edit 10 renames it in the
body to “a second head [adding] a field-wide pattern” for plainness. Legends are self-contained,
so this is fine — but if you want name parity, simplify the legend’s “global-spatial and
severity-correction heads” at your next legend pass.

**4 — Removed as unnecessary naming; all live on in the released code:** KD-tree (and its
Abbreviations entry — edit 30), “rank-8” (edit 8), “per-eye concordance term” and “value-based
reweighting” (edit 11, now described by function), “leak-free” (edits 35-36, the fact is stated
plainly in words), and the Methods copy of the open-source-release sentence (Data Availability
and the Conclusion still say it). **Kept deliberately:** Theil-Sen (exact estimator, needed for
replication from the paper alone), RETFound, ViT-Large, LoRA (once), Garway-Heath,
Hodapp-Parrish-Anderson.

**5 — Abstract not touched** (word target is body-only). Two small divergences it now has from
the body, harmless but yours to harmonize if you wish: it still says “leak-free” in the Design
line, and it says “severity-correction heads” where the body now describes heads by function.

**6 — Style verdict from the independent review:** the text is past the obvious AI tells; the
one pattern that remained was the colon-launched explanatory sentence and over-packed
participial tails, which Part A breaks up in eleven places. After this round the prose varies
sentence length naturally and should not read as machine-generated.
