# Visit-structure clarification (short version) — Fundus2VF Paper Draft

Answers comments [e] ("same visit? is that true"), [f] ("make very clear how this worked"),
[k] ("if you had 631 pairs, how can eyes have more than 1 VF?"), part of [p].

Facts made explicit (verified in `data/vf_tests/grape_longitudinal.json`): 631 records = 631
distinct visits, photo and field from the same visit (0 repeated patient/eye/visit keys, 0
repeated filenames); 2.4 pairs per eye on average (median 2, range 1-7, 67 eyes with one);
consecutive visits >= 153 days apart; the 1,115 fields / "4.2 per eye" counts all VFs those eyes
have, including visits with no usable photo, used only for target denoising and the noise floor;
folds split by patient, CIs patient-clustered.

Verified against the live doc export (2026-09-04): every OLD matches exactly once, none contains
or starts within five characters of a Zotero field, all NEW text is plain ASCII. Body +102 words.
E2's OLD spans comment anchors [e]/[f]; applying it will orphan them (intended - resolve after).

---

## E0 - Abstract, Design line  (+1)
OLD: with leak-free per-patient 5-fold cross-validation.
NEW: with 5-fold cross-validation split by patient.

## E1 - Abstract, Participants  (+15)
OLD: A total of 631 paired fundus-VF records from 263 eyes of 144 patients with glaucoma
NEW: A total of 631 fundus-VF pairs, one per clinic visit and each pairing a photograph with the field taken at that visit, from 263 eyes of 144 patients with glaucoma

## E2 - Methods, Datasets  [e][f]  (+29)
OLD: 631 fundus-VF pairs (one per visit at which both a fundus photograph and a VF were available) from 263 eyes of 144 patients.
NEW: 631 fundus-VF pairs from 263 eyes of 144 patients. One pair is one visit: a photograph and the field recorded at that same visit, included only if the visit had both. Eyes seen at several visits gave one pair per visit (median 2, range 1 to 7), at least five months apart.

## E3 - Methods, target denoising  (+16)
OLD: Every analyzed eye had at least three fields available for this fit (1,115 fields across 263 eyes; median 4 per eye, range 3 to 9), acquired a median of 7.4 months apart over a median 2.3 years of follow-up.
NEW: The fit used all 1,115 fields those 263 eyes have (median 4 per eye, range 3 to 9), acquired a median of 7.4 months apart over a median 2.3 years of follow-up. This includes visits with a field but no usable photograph, which are not among the 631 pairs and only shaped the training target.

## E4 - Methods, internal validation  (+15)
OLD: Internal validation was per-patient, per-eye 5-fold cross-validation on GRAPE: no eye or patient appeared in both training and validation,
NEW: Internal validation was 5-fold cross-validation on GRAPE, split by patient: all of a patient's visits and both eyes stayed in one fold, so no visit, eye, or patient appeared in both training and validation,

## E5 - Methods, noise floor  [p]  (+1)
OLD: From the 368 records whose eye had an earlier field (19,136 paired locations) we took the mean absolute difference between the two exams at the same location.
NEW: For each of the 368 visits whose eye had an earlier field (19,136 locations), we took the absolute difference from that eye's previous field at the same location.

## E6 - Results, Population  [k]  (+21)
OLD: (69 female, 75 male; mean age 42.5 years; 130 right and 133 left eyes). Eyes had on average 4.2 visual field tests each, a median of 7.4 months apart
NEW: (69 female, 75 male; mean age 42.5 years; 130 right and 133 left eyes), a mean of 2.4 visits per eye. Eyes had 4.2 fields each on average, more than their pairs because some visits had a field but no usable photograph. Fields were a median of 7.4 months apart

## E7 - Results, main CV sentence  (+2)
OLD: On per-patient 5-fold cross-validation (631 records, 263 eyes, 144 patients),
NEW: On 5-fold cross-validation split by patient (631 visits, 263 eyes, 144 patients),

## E8 - Figure legend (MAE heatmap)  (0)
OLD: pooled over leak-free 5-fold out-of-fold predictions from 631 records of 263 eyes
NEW: pooled over out-of-fold predictions from all 631 visits of the 263 eyes

## E9 - Methods, attention head  (0)
OLD: With only 631 paired examples
NEW: With only 631 fundus-VF pairs

## E10 - Results, test-retest  (-2)
OLD: Across the 368 records with an earlier field for the same eye (19,136 paired locations), two exams differed
NEW: Across the 368 visits whose eye had an earlier field (19,136 locations), the two exams differed

## E11 (optional) - Limitations, non-independence  (+20)
OLD: a larger, more diverse dataset may improve training.
NEW: a larger, more diverse dataset may improve training. Many eyes contribute several visits, so the 631 pairs are not fully independent; confidence intervals therefore resample patients, not visits.
