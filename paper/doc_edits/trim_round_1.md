# Trim round 1 — Fundus2VF Paper Draft

Line-editing only. No result, number, CI, method step, claim, limitation, ethics statement,
data-availability statement, or figure/table callout is removed by any edit below.

| | words |
|---|---|
| Body now (Introduction + Methods + Results + Discussion) | **4498** |
| Body after all 35 edits | **3878** |
| Removed | 620 (−14%) |

Whole document, as exported, is 6,074 words; the 4,498 above excludes the title page, abstract,
references, figure legends and precis, which is the scope your `[c]` comment refers to.

**Read the note under FLAGS before you start:** 3,000 is not reachable by line-editing alone.
This round is everything that can go without losing content. Getting to 3,000 needs decisions
about what to drop, and those are listed at the end for you to pick from.

All 35 are REPLACE. No paragraph in the body could be deleted whole — every one carries a fact,
a number or a claim that has to survive. No edit touches, spans, starts within five characters of,
or ends within five characters of a Zotero field. Every OLD was checked against the export and
appears exactly once. None crosses a paragraph break.

## Progress


*Introduction*

- [ ] 1 — Introduction (36 → 22)
- [ ] 2 — Introduction (27 → 21)
- [ ] 3 — Introduction (53 → 43)
- [ ] 4 — Introduction (61 → 46)

*Methods*

- [ ] 5 — Methods - Data Sources and Preprocessing (58 → 48)
- [ ] 6 — Methods - Data Sources and Preprocessing (146 → 114)
- [ ] 7 — Methods - Data Sources and Preprocessing (201 → 162)
- [ ] 8 — Methods - Prediction Target (93 → 74)
- [ ] 9 — Methods - Prediction Target (103 → 81)
- [ ] 10 — Methods - Prediction Target (126 → 107)
- [ ] 11 — Methods - Model Architecture and Training (53 → 40)
- [ ] 12 — Methods - Model Architecture and Training (101 → 77)
- [ ] 13 — Methods - Model Architecture and Training (124 → 103)
- [ ] 14 — Methods - Model Architecture and Training (89 → 72)
- [ ] 15 — Methods - Model Architecture and Training (64 → 55)
- [ ] 16 — Methods - Model Architecture and Training (60 → 51)
- [ ] 17 — Methods - Evaluation and Statistical Analysis (148 → 125)
- [ ] 18 — Methods - Evaluation and Statistical Analysis (87 → 77)
- [ ] 19 — Methods - Evaluation and Statistical Analysis (204 → 180)
- [ ] 20 — Methods - Evaluation and Statistical Analysis (120 → 112)
- [ ] 21 — Methods - Evaluation and Statistical Analysis (148 → 128)

*Results*

- [ ] 22 — Results - Population Characteristics (77 → 60)
- [ ] 23 — Results - Population Characteristics (119 → 91)
- [ ] 24 — Results - Population Characteristics (36 → 29)
- [ ] 25 — Results - Model Performance (93 → 80)
- [ ] 26 — Results - Model Performance (98 → 81)
- [ ] 27 — Results - Model Performance (110 → 78)

*Discussion*

- [ ] 28 — Discussion (84 → 69)
- [ ] 29 — Discussion (214 → 164)
- [ ] 30 — Discussion (98 → 90)
- [ ] 31 — Discussion (101 → 80)
- [ ] 32 — Discussion (53 → 47)
- [ ] 33 — Discussion (161 → 154)
- [ ] 34 — Discussion - Limitations (148 → 117)
- [ ] 35 — Discussion (82 → 78)

---

### 1 · Introduction · REPLACE
**Why:** Three-adjective pile-up and a screening example the reader does not need; 'The structural features of the optic nerve and retina are also known to correlate' says 'structure correlates' in twice the words.  
**Citations:** none affected  
**Formatting:** plain text  
**Words:** 36 → 22

OLD
```
retinal fundus photography is rapid, inexpensive, widely available, and commonly used for screening, for example for diabetic retinopathy. The structural features of the optic nerve and retina are also known to correlate with functional vision loss
```
NEW
```
fundus photography is fast, inexpensive, and already used for screening. Optic nerve and retinal structure are known to correlate with functional loss
```

### 2 · Introduction · REPLACE
**Why:** 'limiting the clinical utility and interpretability' is two words for one idea; 'reported an error of 3.91 dB' is wordier than 'reported 3.91 dB'.  
**Citations:** none affected  
**Formatting:** plain text  
**Words:** 27 → 21

OLD
```
the clinical utility and interpretability. Regression approaches predict pointwise values directly: a 2026 fundus-to-24-2 model reported an error of 3.91 dB, averaged across all points in the
```
NEW
```
clinical utility. Regression approaches predict pointwise values directly: a 2026 fundus-to-24-2 model reported 3.91 dB, averaged over all points in the
```

### 3 · Introduction · REPLACE
**Why:** Limitations 1 and 2 restate each other at length ('private' then 'unavailable to other groups'); compressed into one clause without losing either.  
**Citations:** none affected  
**Formatting:** plain text  
**Words:** 53 → 43

OLD
```
establish feasibility but share three limitations: they train on large, private, single-region datasets; their development and validation cohorts are almost entirely unavailable to other groups so their results cannot be independently reproduced or extended; and pooled error is reported without stratifying by differences in disease severity mix, which strongly influences the overall error.
```
NEW
```
establish feasibility but share three limitations: they train on large, private, single-region datasets; those cohorts are unavailable to others, so the results cannot be independently reproduced or extended; and pooled error is reported without stratifying by disease severity mix, which strongly influences it.
```

### 4 · Introduction · REPLACE
**Why:** The second sentence previews three Methods items (composition adjustment, zero-shot testing) that Methods and Results both state in full.  
**Citations:** none affected  
**Formatting:** plain text  
**Words:** 61 → 46

OLD
```
The purpose of this study was to develop and externally validate an open-source deep learning model that predicts the full Humphrey 24-2 VF from a single fundus photograph. Using only open-access data, a severity-composition-adjusted comparison with recent work, and zero-shot testing on an independent cohort, we assess whether fundus-only VF prediction is accurate and reproducible enough to support screening and teleophthalmology.
```
NEW
```
We set out to develop and externally validate an open-source deep learning model that predicts the full Humphrey 24-2 VF from a single fundus photograph, using only open-access data, and to test whether fundus-only VF prediction is accurate and reproducible enough to support screening and teleophthalmology.
```

### 5 · Methods - Data Sources and Preprocessing · REPLACE
**Why:** 'was used to develop and evaluate the model' becomes 'for model development and evaluation'; 'The independent PAPILA ... an independent Spanish cohort' says independent twice in one sentence.  
**Citations:** none affected  
**Formatting:** plain text  
**Words:** 58 → 48

OLD
```
paired fundus photographs and visual fields and was used to develop and evaluate the model. From it we derived 631 fundus-VF pairs (one per visit at which both a fundus photograph and a VF were available) from 263 eyes of 144 patients. The independent PAPILA (dataset with fundus images and clinical data of both eyes of the same
```
NEW
```
paired fundus photographs and visual fields for model development and evaluation: 631 fundus-VF pairs (one per visit at which both a fundus photograph and a VF were available) from 263 eyes of 144 patients. PAPILA (dataset with fundus images and clinical data of both eyes of the same
```

### 6 · Methods - Data Sources and Preprocessing · REPLACE
**Why:** Deletes the sentence about what a G1-emitting model would have been readable against - a description of a model we did not build. The comparability rationale it supported is kept in the preceding clause.  
**Citations:** none affected  
**Formatting:** plain text  
**Words:** 146 → 114

OLD
```
The prediction target throughout was the Humphrey 24-2 field, which samples retinal sensitivity (dB) at 54 fixed locations on a 6-degree grid within the central 24 degrees. We predicted this pattern rather than the one GRAPE supplies because the 24-2 is the clinical standard for glaucoma management and the format in which prior fundus-to-visual-field regression models report their error; it is therefore the only target on which our errors can be placed beside published values. A model that emitted Octopus G1 fields would be readable only against the single prior study that also used that device. The 24-2 grid is also a subset of the Humphrey 30-2 grid used in our external cohort: all 52 analyzed 24-2 locations fall on the 30-2 lattice, whereas no G1 location does, so the per-eye severity we carry to PAPILA is averaged over locations that the external exam also tested.
```
NEW
```
The prediction target throughout was the Humphrey 24-2 field, which samples retinal sensitivity (dB) at 54 fixed locations on a 6-degree grid within the central 24 degrees. We predicted it rather than the Octopus G1 pattern GRAPE supplies because the 24-2 is the clinical standard for glaucoma management and the format in which prior fundus-to-visual-field regression models report error, so it is the only target on which our errors can be placed beside published values. All 52 analyzed 24-2 locations also fall on the Humphrey 30-2 lattice used in our external cohort, whereas no G1 location does, so the per-eye severity we carry to PAPILA is averaged over locations the external exam also tested.
```

### 7 · Methods - Data Sources and Preprocessing · REPLACE
**Why:** Merges the two sentences about the 5 unsampled locations into one; drops the closing restatement of what the released routine does, which Data Availability already states. Every count (59, 36, 11, 47, 2.6 degrees, 5, 17.5 degrees, eight, four) is kept.  
**Citations:** none affected  
**Formatting:** plain text  
**Words:** 201 → 162

OLD
```
GRAPE fields, however, were acquired with the Octopus G1 pattern, which places 59 locations on a denser, non-uniform grid, so a remap was required (Figure 1). Each G1 and 24-2 location was labeled with its (x, y) position in degrees from fixation, and each G1 point was assigned to its nearest 24-2 location with a KD-tree (k-dimensional tree). Of the 52 analyzed 24-2 locations, 36 received exactly one G1 point and 11 received the unweighted mean of two or more, so 47 locations carry measured G1 data. Averaged over all 59 G1 points, each point sat 2.6 degrees from the 24-2 location it was assigned to. The remaining 5 locations received no G1 point and were filled with the value of the nearest location that did. All five lie on the same ring, 17.5 degrees from fixation, where the 24-2 places eight locations but the G1 pattern samples only four; the gap is a geometric difference between the two test patterns and is not specific to any region of the field. Both coordinate tables and the conversion routine are released open source as part of this work, so that any Octopus G1 field can be re-expressed in the closest 24-2 layout.
```
NEW
```
GRAPE fields, however, were acquired with the Octopus G1 pattern, which places 59 locations on a denser, non-uniform grid, so a remap was required (Figure 1). Each G1 and 24-2 location was labeled with its (x, y) position in degrees from fixation, and each G1 point assigned to its nearest 24-2 location with a KD-tree (k-dimensional tree). Of the 52 analyzed 24-2 locations, 36 received exactly one G1 point and 11 the unweighted mean of two or more, so 47 carry measured G1 data; averaged over all 59 G1 points, each sat 2.6 degrees from the 24-2 location it was assigned to. The remaining 5 lie on one ring 17.5 degrees from fixation, where the 24-2 places eight locations and G1 only four; receiving no G1 point, they were filled with the value of the nearest location that did. That gap is geometric, not specific to any region of the field. Both coordinate tables and the conversion routine are released open source.
```

### 8 · Methods - Prediction Target · REPLACE
**Why:** Folds the blind-spot exclusion into the opening sentence and trims the definition of sensitivity to what a clinician needs. The 30 dB / 0 dB anchors and the 52-element output are kept.  
**Citations:** none affected  
**Formatting:** plain text  
**Words:** 93 → 74

OLD
```
The prediction target was measured sensitivity, in decibels, at each location of the Humphrey 24-2 grid. Sensitivity is the perimeter's measure of how dim a stimulus the eye can detect at that location, with higher values indicating better function; a healthy location typically reads about 30 dB and a location with no detectable function reads 0 dB. The model output a 52-element vector of predicted sensitivity, one value per analyzed location, the two physiological blind-spot points being excluded. Every prediction, error and severity band in this paper is on this measured sensitivity scale.
```
NEW
```
The prediction target was measured sensitivity, in decibels, at each of the 52 analyzed locations of the Humphrey 24-2 grid, the two physiological blind-spot points excluded. Sensitivity is how dim a stimulus the eye can detect there: about 30 dB at a healthy location, 0 dB where no function remains. The model output a 52-element vector of predicted sensitivity. Every prediction, error and severity band in this paper is on this measured sensitivity scale.
```

### 9 · Methods - Prediction Target · REPLACE
**Why:** Drops 'summarizes an eye by the mean of its 52 predicted values', which the external-validation paragraph states again where it is actually used. The three definitions - sensitivity, total deviation, mean deviation - are kept intact.  
**Citations:** none affected  
**Formatting:** plain text  
**Words:** 103 → 81

OLD
```
Sensitivity should not be confused with two related quantities that are also reported in decibels. Total deviation at a location is its sensitivity minus the sensitivity expected in a healthy eye of the same age at that same location, so it is near 0 dB in a normal field and negative wherever the field is depressed. Mean deviation is the average of an eye's total deviations, a single number summarizing overall field loss. Our model predicts sensitivity, and summarizes an eye by the mean of its 52 predicted values. Mean deviations quoted in this paper are measured values reported by the datasets themselves.
```
NEW
```
Sensitivity should not be confused with two related quantities also reported in decibels. Total deviation at a location is its sensitivity minus the sensitivity expected in a healthy eye of the same age at that location: near 0 dB in a normal field, negative where the field is depressed. Mean deviation is the average of an eye's total deviations, one number for overall field loss. Our model predicts sensitivity; mean deviations quoted here are measured values reported by the datasets themselves.
```

### 10 · Methods - Prediction Target · REPLACE
**Why:** The cancellation argument is stated twice, once in words and once in symbols. Kept once. 'take identical values on the two scales' becomes 'are identical on the two scales'.  
**Citations:** none affected  
**Formatting:** plain text  
**Words:** 126 → 107

OLD
```
Pointwise error is nevertheless directly comparable with models that predict total deviation. Total deviation is sensitivity minus a normative value fixed by location and age, and the same value is subtracted from the predicted and the measured field alike, so it cancels exactly when one is subtracted from the other: predicted total deviation minus measured total deviation equals predicted sensitivity minus measured sensitivity. Mean absolute error, root-mean-square error and mean signed bias therefore take identical values on the two scales, and our errors can be placed beside published total-deviation errors without conversion. Correlation and regression slope are not invariant in this way, because the normative value varies across the field and so changes the spread of the true values; we report both on the sensitivity scale.
```
NEW
```
Pointwise error is nevertheless directly comparable with models that predict total deviation. The normative value separating the two quantities depends only on location and age, and is subtracted from the predicted and the measured field alike, so it cancels: predicted minus measured total deviation equals predicted minus measured sensitivity. Mean absolute error, root-mean-square error and mean signed bias are therefore identical on the two scales, and our errors can be placed beside published total-deviation errors without conversion. Correlation and slope are not invariant, because the normative value varies across the field and so changes the spread of the true values; we report both on the sensitivity scale.
```

### 11 · Methods - Model Architecture and Training · REPLACE
**Why:** 'only a small number of trainable parameters and negligible overfitting risk' and 'a set of patch-level feature tokens' are padded; same facts, fewer words.  
**Citations:** none affected  
**Formatting:** plain text  
**Words:** 53 → 40

OLD
```
pretrained weights were kept frozen. Only low-rank (LoRA) adapters of rank 8 (placed in the last eight transformer blocks) were trained, so the 300-million-parameter foundation model was adapted to glaucoma fundus images with only a small number of trainable parameters and negligible overfitting risk. The encoder produced a set of patch-level feature tokens.
```
NEW
```
pretrained weights were frozen. Only rank-8 low-rank (LoRA) adapters in the last eight transformer blocks were trained, adapting the 300-million-parameter foundation model to glaucoma fundus images with few trainable parameters and little overfitting risk. The encoder produced patch-level feature tokens.
```

### 12 · Methods - Model Architecture and Training · REPLACE
**Why:** 'These query vectors were trained on GRAPE' and 'Each query reads across the image patches and decides how much weight to give each one' are folded into the first sentence.  
**Citations:** none affected  
**Formatting:** plain text  
**Words:** 101 → 77

OLD
```
The visual field was then produced by a per-point attention head holding one query vector for each of the 52 analyzed 24-2 locations. These query vectors were trained on GRAPE. Each query reads across the image patches and decides how much weight to give each one. With 631 paired examples a query cannot reliably discover on its own which part of the photograph corresponds to its own field location, so each query was also given a fixed bias toward the region it should look at. That bias was set before training from the anatomy of the eye and was never updated.
```
NEW
```
The visual field was then produced by a per-point attention head holding one GRAPE-trained query vector for each of the 52 analyzed 24-2 locations, each query weighting the image patches. With only 631 paired examples a query cannot reliably learn which part of the photograph corresponds to its field location, so each was also given a fixed bias toward the region it should look at, set before training from the anatomy of the eye and never updated.
```

### 13 · Methods - Model Architecture and Training · REPLACE
**Why:** Joins the patch-pairing, the laterality mirroring and the Gaussian falloff into one sentence; trims the closing clause, which said the same thing twice.  
**Citations:** none affected  
**Formatting:** plain text  
**Words:** 124 → 103

OLD
```
The bias follows the optics of the eye: because the retinal image is inverted, the superior field is served by the inferior retina and the nasal field by the temporal retina. The 8x9 field grid and the 14x14 grid of image patches were rescaled to a common size and both axes flipped, which pairs each field location with one patch. Each query's attention was then biased toward that patch and its neighbours, the bias falling off as a Gaussian with distance. The pairing is mirrored for left versus right eyes. The bias changes where a query starts looking but does not restrict it: the attention weights are still computed from the image, so a query can attend elsewhere when the photograph indicates it should.
```
NEW
```
The bias follows the optics of the eye: because the retinal image is inverted, the superior field is served by the inferior retina and the nasal field by the temporal retina. Rescaling the 8x9 field grid and the 14x14 patch grid to a common size and flipping both axes pairs each field location with one patch, mirrored for left versus right eyes; each query's attention was biased toward that patch and its neighbours, falling off as a Gaussian with distance. The bias sets where a query starts looking but does not restrict it, since the attention weights are still computed from the image.
```

### 14 · Methods - Model Architecture and Training · REPLACE
**Why:** Deletes 'Together these heads produce the final 52-element vector of predicted sensitivity', already stated under Prediction Target.  
**Citations:** none affected  
**Formatting:** plain text  
**Words:** 89 → 72

OLD
```
A joint global-spatial head added the between-location pattern from globally pooled features, and a severity-correction head adjusted the eye's overall predicted level, that is, the mean of its 52 predicted sensitivities. This eye-level mean carries most of the variance between eyes and is otherwise compressed toward the population average. Together these heads produce the final 52-element vector of predicted sensitivity. The trained components were therefore the low-rank adapters, the 52 query vectors, and the attention and output heads; the encoder's pretrained weights and the anatomical bias were held fixed.
```
NEW
```
A joint global-spatial head added the between-location pattern from globally pooled features, and a severity-correction head set the eye's overall predicted level, the mean of its 52 predicted sensitivities, which carries most of the variance between eyes and is otherwise compressed toward the population average. Trained components were therefore the low-rank adapters, the 52 query vectors, and the attention and output heads; the encoder's pretrained weights and the anatomical bias stayed fixed.
```

### 15 · Methods - Model Architecture and Training · REPLACE
**Why:** 'the sectors' and 'the same six Garway-Heath sectors' repeat the noun just named; 'reported in Table 1' shortens to 'in Table 1'.  
**Citations:** none affected  
**Formatting:** plain text  
**Words:** 64 → 55

OLD
```
the sectors non-uniformly in the loss, emphasizing the arcuate and peripheral regions where glaucomatous loss and model error concentrate; the weights were set empirically from the regions of largest error in preliminary runs. A per-eye concordance term and value-based reweighting further countered the rarity of deeply depressed locations. The same six Garway-Heath sectors are used for the sectoral error analysis reported in Table 1.
```
NEW
```
them non-uniformly, emphasizing the arcuate and peripheral regions where glaucomatous loss and model error concentrate; the weights were set empirically from the largest errors in preliminary runs. A per-eye concordance term and value-based reweighting countered the rarity of deeply depressed locations. The same six sectors are used for the sectoral error analysis in Table 1.
```

### 16 · Methods - Model Architecture and Training · REPLACE
**Why:** 'This technique was applied only to training targets' repeats 'training targets were denoised'; the First/Second scaffolding is not needed for two items.  
**Citations:** none affected  
**Formatting:** plain text, but contains the symbols ± and ° - paste with Cmd+Shift+V and confirm both survived  
**Words:** 60 → 51

OLD
```
Two further techniques stabilized training. First, because a single VF is noisy, training targets were denoised per location along each eye's longitudinal test sequence using a robust Theil-Sen trend fit. This technique was applied only to training targets; validation and external testing were always scored against the original measured field. Second, ±5° rotational augmentation and dropout were used during training.
```
NEW
```
Two techniques stabilized training. Because a single VF is noisy, training targets were denoised per location along each eye's longitudinal test sequence using a robust Theil-Sen trend fit; validation and external testing were always scored against the original measured field. Rotational augmentation of ±5° and dropout were also used during training.
```

### 17 · Methods - Evaluation and Statistical Analysis · REPLACE
**Why:** 'Internal validation of the model was performed by' becomes 'Internal validation was'; the stranded 'Folds were also stratified by severity' joins the list; the calibration sentence loses its colon-and-restart.  
**Citations:** none affected  
**Formatting:** plain text  
**Words:** 148 → 125

OLD
```
Internal validation of the model was performed by leak-free, per-patient and per-eye 5-fold cross-validation on GRAPE, so no eye or patient appeared in both training and validation, and all reported metrics are pooled out-of-fold predictions. Folds were also stratified by severity. Primary metrics were pointwise mean absolute error (MAE) and Pearson correlation. We also report root-mean-square error (RMSE); the correlation between each eye's predicted and measured mean sensitivity, which measures how well the model ranks eyes by severity; and the slope and bias of the predicted-versus-true regression line, which characterize the regression to the mean that affects all pointwise VF models. The slope is reported after variance-matched calibration: a linear rescaling that stretches predictions so their standard deviation matches that of the measured fields. The rescaling was fitted on each fold's training split only and applied unchanged to that fold's held-out predictions, so no validation data informed it.
```
NEW
```
Internal validation was leak-free per-patient and per-eye 5-fold cross-validation on GRAPE: no eye or patient appeared in both training and validation, folds were stratified by severity, and all reported metrics are pooled out-of-fold predictions. Primary metrics were pointwise mean absolute error (MAE) and Pearson correlation. We also report root-mean-square error (RMSE); the correlation between each eye's predicted and measured mean sensitivity, which shows how well the model ranks eyes by severity; and the slope and bias of the predicted-versus-true line, which characterize the regression to the mean affecting all pointwise VF models. The slope follows variance-matched calibration, a linear rescaling that stretches predictions until their standard deviation matches the measured fields', fitted on each fold's training split alone and applied unchanged to its held-out predictions.
```

### 18 · Methods - Evaluation and Statistical Analysis · REPLACE
**Why:** Joins the two stratification definitions into one sentence and turns 'We use the following thresholds ... These follow' into a single clause.  
**Citations:** none affected  
**Formatting:** plain text, but contains the symbols ≥ and < - paste with Cmd+Shift+V and confirm both survived  
**Words:** 87 → 77

> Reviewer thread 'what is per eye vs per point?' is answered by the two clauses kept here.

OLD
```
We further report MAE stratified by severity, and MAE across the six Garway-Heath sectors. In the pointwise stratification, each test location is graded on its own measured sensitivity, so one eye can contribute locations to more than one severity band. In the per-eye stratification, an eye is graded once on its mean measured sensitivity and all of its locations count toward that band. We use the following thresholds: mild ≥22 dB, moderate 15 to <22 dB, and severe <15 dB. These follow the Hodapp-Parrish-Anderson staging of glaucomatous
```
NEW
```
We further report MAE by severity and across the six Garway-Heath sectors. In the pointwise stratification each location is graded on its own measured sensitivity, so one eye can contribute to more than one band; in the per-eye stratification an eye is graded once on its mean measured sensitivity and all its locations count toward that band. Thresholds were mild ≥22 dB, moderate 15 to <22 dB, and severe <15 dB, following the Hodapp-Parrish-Anderson staging of glaucomatous
```

### 19 · Methods - Evaluation and Statistical Analysis · REPLACE
**Why:** 'rather than pick a value', 'Forty-three combinations qualify' and 'Park et al. report their errors' are compressed; the grid steps, the 0.02 dB tolerance, the 43 combinations and all three stratum errors are kept.  
**Citations:** none affected  
**Formatting:** plain text  
**Words:** 204 → 180

OLD
```
A model's pooled error is the average of its three stratum errors, weighted by the share of test locations falling in each stratum, so a pooled error can be recomputed for any severity mix by changing those weights. We applied Park et al.'s published mild, moderate and severe errors to our severity mix, and ours to theirs. They do not report their mix, but their published numbers constrain it: the three shares must sum to one, and applying them to their stratum errors of 3.09, 5.66 and 9.15 dB must return their pooled 3.91 dB. That leaves one free parameter, so rather than pick a value we enumerated the shares on a grid, in steps of half a percentage point for the severe share and one percentage point for the moderate share, and kept every combination that returns 3.91 dB to within 0.02 dB. Forty-three combinations qualify, and we report our pooled error across all of them. Neither model was retrained and no new data were used. Park et al. report their errors by glaucoma severity stage without stating the thresholds, so the comparison assumes their bands correspond to ours, and both re-weighted figures are estimates rather than measurements on a shared test set.
```
NEW
```
A pooled error is the average of the three stratum errors weighted by each stratum's share of test locations, so it can be recomputed for any severity mix by changing those weights. We applied Park et al.'s published stratum errors to our mix, and ours to theirs. They do not report their mix, but their published numbers constrain it: the three shares must sum to one and, applied to their stratum errors of 3.09, 5.66 and 9.15 dB, must return their pooled 3.91 dB. That leaves one free parameter, so we enumerated the shares on a grid, in steps of half a percentage point for the severe share and one percentage point for the moderate share, and kept the 43 combinations returning 3.91 dB to within 0.02 dB; we report our pooled error across all of them. Neither model was retrained and no new data were used. Because Park et al. report errors by severity stage without stating thresholds, the comparison assumes their bands correspond to ours, and both re-weighted figures are estimates, not measurements on a shared test set.
```

### 20 · Methods - Evaluation and Statistical Analysis · REPLACE
**Why:** 'we took the mean ... and correlated it with PAPILA's measured value' becomes one verb; 'rather than of individual locations' and the axis-units clause are tightened. Adds 'measured' before 30-2 mean deviation so the external target is unambiguous.  
**Citations:** none affected  
**Formatting:** plain text  
**Words:** 120 → 112

OLD
```
Spanish cohort, zero-shot: no retraining, fine-tuning or PAPILA eye used at any point in training. PAPILA reports one number per eye, its 30-2 mean deviation, rather than per-point sensitivities, so the external test is of eye-level severity rather than of individual locations. For each eye we took the mean of its 52 predicted sensitivities and correlated it with PAPILA's measured value. Both rise as the field improves, but the two exams use different test patterns and normative databases, so we report the correlation rather than the difference in decibels. Predictions were rescaled to GRAPE's sensitivity scale by a linear fit on GRAPE eyes alone, which sets the units of the horizontal axis in Figure 6 and leaves the correlation unchanged.
```
NEW
```
Spanish cohort, zero-shot: no retraining, fine-tuning, or PAPILA eye at any point in training. PAPILA reports one number per eye, its measured 30-2 mean deviation, not per-point sensitivities, so the external test is of eye-level severity, not of individual locations. For each eye we correlated the mean of its 52 predicted sensitivities with that measured mean deviation. Both rise as the field improves, but the two exams use different test patterns and normative databases, so we report correlation rather than a difference in decibels. Predictions were rescaled to GRAPE's sensitivity scale by a linear fit on GRAPE eyes alone, which sets the horizontal-axis units in Figure 6 and leaves the correlation unchanged.
```

### 21 · Methods - Evaluation and Statistical Analysis · REPLACE
**Why:** 'Confidence intervals for performance metrics are ... ; those for the external-cohort correlations are ...' collapses to one clause; the separate sentence defining the test-retest statistic is folded in.  
**Citations:** none affected  
**Formatting:** plain text  
**Words:** 148 → 128

OLD
```
Confidence intervals for performance metrics are patient-level bootstrap intervals over 5,000 resamples; those for the external-cohort correlations are patient-clustered bootstrap intervals over 2,000 resamples. Both eyes of a patient were included where available. Test-retest variability was measured from the 368 records for which the same eye had an earlier field, giving 19,136 paired locations. For each pair we took the mean absolute difference between the two exams across their locations. Every pair is separated by at least five months, so part of that difference is real progression; we regressed each pair's difference on the interval between the two exams and read the fitted value at a zero interval, leaving the measurement variability on its own. To turn this into a bound on model error we divided by the square root of two, because a model predicting the underlying field is compared with one noisy exam rather than two.
```
NEW
```
Confidence intervals are patient-level bootstrap intervals over 5,000 resamples, and 2,000 patient-clustered resamples for the external-cohort correlations; both eyes of a patient were included where available. Test-retest variability came from the 368 records whose eye had an earlier field (19,136 paired locations), as the mean absolute difference between the two exams across their locations. Pairs are at least five months apart, so part of that difference is real progression: we regressed each pair's difference on the interval between exams and read the fitted value at a zero interval, leaving the measurement variability on its own. To convert that into a bound on model error we divided by the square root of two, because a model predicting the underlying field is compared with one noisy exam rather than two.
```

### 22 · Results - Population Characteristics · REPLACE
**Why:** Deletes the parenthetical defining a fundus-VF pair, which Methods already gives verbatim; 'laterality' becomes 'eyes'.  
**Citations:** none affected  
**Formatting:** plain text  
**Words:** 77 → 60

OLD
```
predominantly open-angle glaucoma cohort with longitudinal fundus photography and perimetry. From it we formed 631 fundus-VF pairs (one per visit at which both a fundus photograph and a VF were available) from 263 eyes of 144 patients (69 female, 75 male; mean age 42.5 years; 130 right and 133 left laterality). Patients had on average 4.2 tests per eye, spaced about 2.5 years apart, with a mean deviation of -7.2 dB, reflecting a predominantly mild-to-moderate severity distribution.
```
NEW
```
predominantly open-angle glaucoma cohort with longitudinal fundus photography and perimetry. The 631 fundus-VF pairs came from 263 eyes of 144 patients (69 female, 75 male; mean age 42.5 years; 130 right and 133 left eyes). Patients had on average 4.2 tests per eye, spaced about 2.5 years apart, with a mean deviation of -7.2 dB, a mainly mild-to-moderate severity distribution.
```

### 23 · Results - Population Characteristics · REPLACE
**Why:** Deletes the cross-reference sentence pointing back to Methods and the 'As expected' hedge; every percentage is kept.  
**Citations:** none affected  
**Formatting:** plain text, but contains the symbols ≥ and < - paste with Cmd+Shift+V and confirm both survived  
**Words:** 119 → 91

OLD
```
Severity was graded by measured depth of loss. By per-eye mean sensitivity, 55.0% of records were mild (≥22 dB), 29.0% moderate (15-22 dB), and 16.0% severe (<15 dB); at the individual test-point level, the same thresholds applied to each location's own sensitivity placed 61.2%, 21.6%, and 17.2% of locations in the corresponding bands. These bands are the sensitivity-scale form of conventional glaucoma staging, as described in the Methods. As expected, measured sensitivity was highest at central test locations. Our 17.2% severe locations exceeds the at most 13.5% implied by the published pooled and stratified values of the model we compare with (derived below), which is why the pooled errors in Table 2 must be composition-adjusted before they are compared.
```
NEW
```
Severity was graded by measured depth of loss. By per-eye mean sensitivity, 55.0% of records were mild (≥22 dB), 29.0% moderate (15-22 dB), and 16.0% severe (<15 dB); the same thresholds applied to each location's own sensitivity placed 61.2%, 21.6%, and 17.2% of locations in those bands. Measured sensitivity was highest at central locations. Our 17.2% severe locations exceeds the at most 13.5% implied by the published pooled and stratified values of the model we compare with (derived below), which is why the pooled errors in Table 2 must be composition-adjusted.
```

### 24 · Results - Population Characteristics · REPLACE
**Why:** Deletes the de-identification sentence, which the IRB paragraph in Methods already states; adds 'measured' before 30-2 mean deviation.  
**Citations:** none affected  
**Formatting:** plain text  
**Words:** 36 → 29

OLD
```
External validation used PAPILA, an independent open-access Spanish cohort of 164 eyes from 82 patients (87 glaucoma, 68 suspect, 9 healthy) with fundus photographs and 30-2 mean deviation. All analyses used de-identified imaging and VF data.
```
NEW
```
External validation used PAPILA, an independent open-access Spanish cohort of 164 eyes from 82 patients (87 glaucoma, 68 suspect, 9 healthy) with fundus photographs and measured 30-2 mean deviation.
```

### 25 · Results - Model Performance · REPLACE
**Why:** 'the model achieved a pooled pointwise MAE of' becomes 'pooled pointwise MAE was'; 'At the level of the whole eye' becomes 'Per eye'; 'as shown in Figure 3' becomes the standard parenthetical callout.  
**Citations:** none affected  
**Formatting:** plain text  
**Words:** 93 → 80

OLD
```
On leak-free per-patient 5-fold cross-validation (631 records, 263 eyes, 144 patients), the model achieved a pooled pointwise MAE of 4.10 dB (95% confidence interval [CI] 3.79-4.45), RMSE 5.77 dB, and Pearson correlation 0.69. Predictions were close to the true values on average (mean signed bias +0.39 dB) but compressed toward the middle of the sensitivity range as shown in Figure 3. After variance-matched calibration, the predicted-versus-true slope was 0.65. At the level of the whole eye, predicted and measured mean sensitivity correlated at 0.81, indicating that the model ranks eyes by severity well.
```
NEW
```
On leak-free per-patient 5-fold cross-validation (631 records, 263 eyes, 144 patients), pooled pointwise MAE was 4.10 dB (95% confidence interval [CI] 3.79-4.45), RMSE 5.77 dB, and Pearson correlation 0.69. Predictions were close to the measured values on average (mean signed bias +0.39 dB) but compressed toward the middle of the sensitivity range (Figure 3). After variance-matched calibration the predicted-versus-true slope was 0.65. Per eye, predicted and measured mean sensitivity correlated at 0.81, so the model ranks eyes by severity well.
```

### 26 · Results - Model Performance · REPLACE
**Why:** 'The stratum-wise comparison shows where the difference lies' announces the sentence that follows; 'Because our error is lower in every stratum, it is lower under any severity composition' restates its own first clause.  
**Citations:** none affected  
**Formatting:** plain text  
**Words:** 98 → 81

OLD
```
The stratum-wise comparison shows where the difference lies: our error was lower in all three severity strata: 2.90 vs 3.09 dB in mild, 4.06 vs 5.66 dB in moderate, and 8.43 vs 9.15 dB in severe loss. Because our error is lower in every stratum, it is lower under any severity composition, and the same holds when our strata are computed per eye rather than per location (2.66, 5.14 and 7.19 dB). Pooled MAE is nonetheless not comparable across cohorts with different severity mixes, so we re-weighted each model's own severity-specific errors to a common composition (Table 2).
```
NEW
```
Our error was lower in all three severity strata: 2.90 vs 3.09 dB in mild, 4.06 vs 5.66 dB in moderate, and 8.43 vs 9.15 dB in severe loss, so it is lower under any severity composition; the same holds with our strata computed per eye rather than per location (2.66, 5.14 and 7.19 dB). Pooled MAE is nonetheless not comparable across cohorts with different severity mixes, so we re-weighted each model's own stratum errors to a common composition (Table 2).
```

### 27 · Results - Model Performance · REPLACE
**Why:** Deletes the arithmetic showing how 13.5% is obtained - a derivation, not a result. The bound itself, the no-moderate-locations condition, our 17.2%, the 3.27-3.65 dB range, their 3.91 dB and the 4.69 dB reversal all stay.  
**Citations:** none affected  
**Formatting:** plain text  
**Words:** 110 → 78

> This is the one edit that removes a piece of arithmetic. If you would rather keep the (3.91 - 3.09) / (9.15 - 3.09) derivation visible, skip this edit - the rest of the file does not depend on it.

OLD
```
report their composition, so rather than assume one we solved for every composition consistent with their published stratum and pooled errors. This bounds how severe their cohort can have been: a severe location costs them 9.15 dB against 3.09 dB for a mild one, so a cohort averaging 3.91 dB overall can hold at most (3.91 - 3.09) / (9.15 - 3.09), or 13.5%, severe locations, and only if it holds no moderate ones at all. Our cohort holds 17.2%. Our pooled MAE ranges from 3.27 to 3.65 dB across that set, below their 3.91 dB in all of it, while their error under our composition rises to 4.69 dB.
```
NEW
```
report their composition, so we solved for every composition consistent with their published stratum and pooled errors. That bounds how severe their cohort can have been: it can hold at most 13.5% severe locations, and only if it holds no moderate ones at all, whereas ours holds 17.2%. Across those compositions our pooled MAE ranges from 3.27 to 3.65 dB, below their 3.91 dB in all of them, while their error under our composition rises to 4.69 dB.
```

### 28 · Discussion · REPLACE
**Why:** 'And under a severity mix ... it achieves' folds into the previous sentence; the closing clause repeats 'trained only on open data' from the sentence before it.  
**Citations:** none affected  
**Formatting:** plain text  
**Words:** 84 → 69

OLD
```
We developed and externally validated an open-source model that predicts the full Humphrey 24-2 VF from a single fundus photograph. Trained only on open data, it achieved a pooled pointwise MAE of 4.10 dB. And under a severity mix matched to a recent private-data model, it achieves 3.27-3.65 dB, below that model's 3.91 dB. The result shows that fundus photographs carry enough information to approximate functional loss when paired with an anatomically informed decoder, and that this can be demonstrated reproducibly on open data.
```
NEW
```
We developed and externally validated an open-source model that predicts the full Humphrey 24-2 VF from a single fundus photograph. Trained only on open data, it reached a pooled pointwise MAE of 4.10 dB, and 3.27-3.65 dB under a severity mix matched to a recent private-data model, below that model's 3.91 dB. Fundus photographs therefore carry enough information to approximate functional loss when paired with an anatomically informed decoder.
```

### 29 · Discussion · REPLACE
**Why:** Deletes the sentence describing the alternative we did not take (predicting GRAPE's native G1 field, 'as Huang et al. did') and the clause restating what the conversion buys, which the next clause already says.  
**Citations:** none affected  
**Formatting:** plain text  
**Words:** 214 → 164

OLD
```
predicts total deviation and reports pooled MAE 3.91 dB (3.09/5.66/9.15 for mild/moderate/severe). Our model predicts sensitivity rather than total deviation, but the two errors are on the same scale, because the age-matched normative value that separates the two quantities cancels when a predicted field is subtracted from a measured one (see Methods). This is what the G1-to-24-2 conversion buys: predicting GRAPE's native G1 field would avoid the conversion entirely, as Huang et al. did, but the resulting field would be interpretable only on Octopus perimetry and its error could not be placed beside the 24-2 literature. The conversion trades a disclosed and quantified loss of spatial fidelity (see Limitations) for comparability with the standard of care and with published work. The remaining consideration is composition: pooled MAE depends on severity mix, and ours is the more severe cohort. Adjusting for this, our model is lower in every severity band and under every composition consistent with their published values, with the advantage concentrated in moderate and severe loss, where prediction is hardest and most clinically consequential. The comparison remains indirect: the two models were evaluated on different cohorts, the re-weighted values are computed from published stratum errors rather than from a shared test set, and no confidence interval can be placed on a between-study difference.
```
NEW
```
predicts total deviation and reports pooled MAE 3.91 dB (3.09/5.66/9.15 for mild/moderate/severe). Our model predicts sensitivity, but the two errors are on the same scale, because the age-matched normative value separating the two quantities cancels when a predicted field is subtracted from a measured one (see Methods). The G1-to-24-2 conversion trades a disclosed and quantified loss of spatial fidelity (see Limitations) for comparability with the standard of care and with published work. Composition is the remaining consideration: pooled MAE depends on severity mix, and ours is the more severe cohort. Adjusted for it, our error is lower in every severity band and under every composition consistent with their published values, with the advantage concentrated in moderate and severe loss, where prediction is hardest and most clinically consequential. The comparison remains indirect: the two models were evaluated on different cohorts, the re-weighted values come from published stratum errors rather than a shared test set, and no confidence interval can be placed on a between-study difference.
```

### 30 · Discussion · REPLACE
**Why:** 'acquired on different equipment under a different perimetric protocol' loses two prepositions; 'should not be taken for granted' becomes 'should not be assumed'.  
**Citations:** none affected  
**Formatting:** plain text  
**Words:** 98 → 90

OLD
```
available cohort from a different country, acquired on different equipment under a different perimetric protocol, with no PAPILA eye used in training. Predicted severity correlated with measured mean deviation (overall r 0.75; glaucoma subgroup r 0.76), close to the in-cohort correlation of 0.81, so the model orders unseen eyes by severity about as well as it does in its own cohort. That transfer should not be taken for granted: a comparable fundus-only model saw its pointwise error rise from 3.90 to 4.42 dB when moved to a second hospital, and its best-performing configuration was never tested outside its
```
NEW
```
available cohort from another country, on different equipment and a different perimetric protocol, with no PAPILA eye used in training. Predicted severity correlated with measured mean deviation (overall r 0.75; glaucoma subgroup r 0.76), close to the in-cohort 0.81, so the model orders unseen eyes by severity about as well as in its own cohort. That transfer should not be assumed: a comparable fundus-only model saw its pointwise error rise from 3.90 to 4.42 dB when moved to a second hospital, and its best configuration was never tested outside its
```

### 31 · Discussion · REPLACE
**Why:** Deletes 'We report correlation rather than absolute error because PAPILA uses a different test pattern and provides only mean deviation', which Methods states where the choice is made.  
**Citations:** none affected  
**Formatting:** plain text  
**Words:** 101 → 80

OLD
```
knowledge, ours is the first fundus-to-VF model validated on a fully independent, publicly available cohort from a different country and perimetric protocol: it is the only such result a reader can re-run. This novelty addresses the most common objection to single-source models that they learn a camera or a population rather than a structure-function relationship. We report correlation rather than absolute error because PAPILA uses a different test pattern and provides only mean deviation. Discrimination was poor within the suspect subgroup, whose mean deviations span a narrow near-normal range, and the healthy subgroup (n = 9) was too small to interpret.
```
NEW
```
knowledge, ours is the first fundus-to-VF model validated on a fully independent, publicly available cohort from a different country and perimetric protocol, and the only such result a reader can re-run. That answers the most common objection to single-source models: that they learn a camera or a population rather than a structure-function relationship. Discrimination was poor in the suspect subgroup, whose mean deviations span a narrow near-normal range, and the healthy subgroup (n = 9) was too small to interpret.
```

### 32 · Discussion · REPLACE
**Why:** 'This result is expected and partly intrinsic: standard perimetry has test-retest variability that grows' carries two colons and a relative clause; same fact in one clause.  
**Citations:** none affected  
**Formatting:** plain text  
**Words:** 53 → 47

OLD
```
As in all pointwise VF models, accuracy fell at severely depressed locations, where predictions regress toward the mid-range. This result is expected and partly intrinsic: standard perimetry has test-retest variability that grows steeply with depth of damage: the retest standard deviation is below 2 dB near 30 dB but exceeds 7 dB near
```
NEW
```
As in all pointwise VF models, accuracy fell at severely depressed locations, where predictions regress toward the mid-range. This is partly intrinsic: perimetric test-retest variability grows steeply with depth of damage, the retest standard deviation being under 2 dB near 30 dB but over 7 dB near
```

### 33 · Discussion · REPLACE
**Why:** 'bounded from below', 'We measured this bound in GRAPE itself', 'is also strongly uneven' and 'comparable to repeating the test itself' each shed a word or two; every number stays.  
**Citations:** none affected  
**Formatting:** plain text  
**Words:** 161 → 154

OLD
```
the model is trained and scored against these noisy measurements, achievable error at deep locations is bounded from below by the test itself, and our largest errors coincide with the least reliable measurements. We measured this bound in GRAPE itself. Across the 368 records with an earlier field for the same eye (19,136 paired locations), two exams differed by 3.19 dB on average, or 2.82 dB once extrapolated to a zero test interval to remove true progression; a predictor of the underlying field, scored against a single noisy exam, therefore cannot do better than roughly 2.0 to 2.25 dB. Retest error is also strongly uneven, from 1.6 dB near 30 dB to 6.9 dB between 5 and 15 dB. Our error at mild and moderate locations is accordingly comparable to repeating the test itself, while our pooled 4.10 dB remains about 2 dB above the floor, and only at the deepest locations does our error clearly exceed the test's own variability.
```
NEW
```
the model is trained and scored against these noisy measurements, achievable error at deep locations is bounded below by the test itself, and our largest errors fall where measurements are least reliable. We measured that bound in GRAPE: across the 368 records with an earlier field for the same eye (19,136 paired locations), two exams differed by 3.19 dB on average, or 2.82 dB extrapolated to a zero test interval to remove true progression, so a predictor of the underlying field scored against a single noisy exam cannot do better than roughly 2.0 to 2.25 dB. Retest error is itself uneven, from 1.6 dB near 30 dB to 6.9 dB between 5 and 15 dB. Our error at mild and moderate locations is therefore comparable to repeating the test, our pooled 4.10 dB sits about 2 dB above the floor, and only at the deepest locations does it clearly exceed the test's own variability.
```

### 34 · Discussion - Limitations · REPLACE
**Why:** 'GRAPE fields are acquired with the Octopus G1 pattern and converted to the 24-2 layout' repeats Methods; 'Eleven'/'five' become digits to match the rest of the paragraph. Both limitations, the fairness gap and the single-cohort caveat are kept in full.  
**Citations:** none affected  
**Formatting:** plain text  
**Words:** 148 → 117

OLD
```
The paired dataset is small and comes from a single, predominantly younger cohort. A larger dataset from more diverse patients may improve model training. GRAPE fields are acquired with the Octopus G1 pattern and converted to the 24-2 layout, and this conversion is imperfect in two ways. Eleven of the 52 analyzed locations average two or more G1 points, which smooths the target and would be expected to lower our measured error somewhat, and five locations are not sampled by G1 at all and carry the value of their nearest measured neighbor rather than an independent measurement. Our absolute error is therefore not strictly interchangeable with error measured on native Humphrey fields. Demographic variables were unavailable, precluding a fairness analysis. Finally, external validation was limited to one cohort, because we are not aware of any public dataset other than GRAPE that pairs fundus photographs with per-location 24-2 values.
```
NEW
```
The paired dataset is small and comes from a single, predominantly younger cohort; a larger, more diverse dataset may improve training. The G1-to-24-2 conversion is imperfect in two ways: 11 of the 52 analyzed locations average two or more G1 points, which smooths the target and would be expected to lower our measured error somewhat, and 5 carry the value of their nearest measured neighbor rather than an independent measurement. Our absolute error is therefore not strictly interchangeable with error measured on native Humphrey fields. Demographic variables were unavailable, precluding a fairness analysis. External validation was limited to one cohort, because we know of no public dataset other than GRAPE pairing fundus photographs with per-location 24-2 values.
```

### 35 · Discussion · REPLACE
**Why:** 'but our contribution is to demonstrate it ... and to confirm ... Our accuracy is better' becomes one three-part sentence; 'We release all code and methods' becomes the passive already used in Data Availability.  
**Citations:** none affected  
**Formatting:** plain text  
**Words:** 82 → 78

OLD
```
In conclusion, an open-source, externally validated model can predict 24-2 VFs from fundus photographs. Fundus-to-VF prediction has been shown before, but our contribution is to demonstrate it using only open data and code, and to confirm that it transfers to an independent public cohort. Our accuracy is better than recent private-data models at matched disease severity. Such models could extend glaucoma assessment to settings without perimetry, complementing formal VF testing. We release all code and methods to support replication and external testing.
```
NEW
```
In conclusion, an open-source, externally validated model can predict 24-2 VFs from fundus photographs. Fundus-to-VF prediction has been shown before; our contribution is to do it with open data and code alone, to show that it transfers to an independent public cohort, and to beat recent private-data models at matched disease severity. Such models could extend glaucoma assessment to settings without perimetry, complementing formal VF testing. All code and methods are released to support replication and external testing.
```

---

## MANUAL STEPS

**Zotero: nothing to do.** None of the 35 edits moves, merges, drops or retypes a citation.
Every OLD begins after a citation and ends at least one full word before the next, so no
replaced run can inherit superscript formatting. After you finish, spot-check that the
superscripts in these four paragraphs are still live Zotero fields (click one — it should
highlight grey), because they are the paragraphs where an edit sits closest to a field:

- Introduction, paragraph 1 (edit 1, between fields 2 and 3,4)
- Methods → Data Sources, paragraph 1 (edit 5, between fields 8 and 9)
- Methods → Evaluation, composition paragraph (edit 19, after field 6)
- Results → Model Performance, comparison paragraph (edits 26 and 27, either side of field 6)

**Symbol paste — three edits.** Edits 16, 18 and 23 contain `±`, `°`, `≥` or `<`.
⌘⇧V preserves the characters, but confirm each one landed rather than dropping to a box glyph.

**One optional hand-deletion (needs Zotero care, not in the numbered list).**
The Discussion's last sentence on prior work —
*“An earlier cGAN approach⁵ framed the task as image translation judged by pixel similarity
rather than interpretable sensitivity values.”* — repeats the Introduction's cGAN sentence and
adds nothing. Deleting it saves 20 words but removes a live field 5. Reference 5 stays in the
bibliography because the Introduction still cites it, so the deletion is safe — but do it by
selecting the sentence in the document, not through Find and replace.

## FLAGS

**1 — The 3,000-word target is not reachable by line-editing.**
This round removes 620 words, every one of them wording rather than content, and lands at 3,878.
The remaining 878 words are results, numbers, method steps and claims. To reach 3,000 you have to
decide to drop some. The realistic candidates, with what each costs:

| Passage | Words | What you lose |
|---|---|---|
| Methods → Prediction Target, paragraph 3 (total-deviation invariance argument) | ~106 | The reader can no longer verify why your sensitivity MAE is comparable to Park et al.'s total-deviation MAE. Could move to a supplement. |
| Methods → Architecture, the retinotopic-bias mechanism paragraph | ~100 | Replication detail for the anatomical prior. Figure 2's legend covers it at a high level. |
| Discussion, test-retest floor paragraph | ~152 | The answer to “is 4 dB a lot?”. Sophia's comment thread asked for exactly this, so I would keep it. |
| Methods → Evaluation, the composition grid mechanics (steps, 0.02 dB tolerance) | ~40 | Replication detail for the 43 combinations. |
| Methods → Data Sources, the 24-2-over-G1 rationale | ~50 | Survives in the Discussion, so this is safe redundancy to cut. |
| Discussion, cGAN sentence (see Manual Steps) | ~20 | Nothing — the Introduction says it. |

Taking all six gets you to roughly 3,410. Below that, something a reviewer asked for has to go.
Tell me which you want and I will write round 2 in the same format.

**2 — Reference 12 (Eslami, PyVisualFields) is in the bibliography but cited nowhere in the body.**
The body cites 1–11 and 13–15. Vancouver numbering requires citations in order of first
appearance, so as it stands reference 13 is cited before 12 exists. Either cite 12 where
PyVisualFields was actually used, or delete it in Zotero and let the list renumber. I have not
touched it. No edit in this file depends on the outcome.

**3 — Reference 14 (Gardiner) is cited for two different thresholds.**
Methods says *“sensitivities below roughly 15 dB carrying retest variability comparable to the
measurement”*; Discussion says *“sensitivities below roughly 15-19 dB are widely regarded as
unreliable”*. Same source, two numbers. One of them should change. Both are outside the scope
of this pass and neither is edited.

**4 — “Error increased with depth of field loss (Figure 5).”**
Figure 5 is the panel of representative predicted fields at mild, moderate and severe loss. It
illustrates severity but does not plot error against severity, so the callout is doing more work
than the figure does. The stratified MAEs in that sentence are the actual evidence. Consider
either recasting the callout as an example rather than a demonstration, or pointing it at Table 1.
Left exactly as written.

**5 — “a composition-adjusted comparison with the 2026 model of Park et al.⁶ to facilitate comparison.”**
Comparison twice in one sentence. I could not fix it: the phrase sits directly against field 6,
and any OLD reaching it would risk the superscript. Delete the words “to facilitate comparison”
by hand — click just after the superscript, select the four words, Backspace. Saves 3 words.

**6 — If you apply edit 27, one phrase upstream becomes slightly loose.**
Population Characteristics says the 13.5% bound is *“(derived below)”*. Edit 27 removes the
arithmetic and keeps only the bound, so “derived below” now points at a stated result rather than
a derivation. Change it to “(see below)” by hand, or skip edit 27.

**7 — British spellings.** The body has *neighbours* (Methods) and *centre* (Discussion).
Ophthalmology Science is US English. I preserved both rather than change spelling silently;
edit 13's NEW keeps *neighbours* so the diff stays clean. Fix at the same time as your final
spellcheck pass.

**8 — Placeholders still open:** Financial Support `[a]`, Word count `[b]/[c]`, and the
repository DOI `[d]` in Data Availability.
