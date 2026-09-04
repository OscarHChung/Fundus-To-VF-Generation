# Test-retest / noise-floor clarity pass (2026-09-04)

Answers open comments [h] (Methods sqrt-2 step, "?"), [k] (Sophia: "if you had 631 pairs, how can
eyes have more than 1 VF included?"), [p]/[q]/[r] (Sophia: "is this really important? what did you
do with multiple fields?" + Oscar: "too confusing... maybe a one liner"), and the originating
resolved thread (Sophia: "is 3 or 4 dB a lot or a little - does it beat test-retest variability?").

All FIND strings verified to match exactly once in the live doc export (2026-09-04) and to contain
no Zotero superscripts. Edits 5A/5B are split so citations 16 and 15 stay attached to their claims.
Numbers unchanged (3.19 / 2.69 / 1.9-2.25 / 1.6 / 6.9 / 4.10). Net body change: about +90 words
(about -20 if the SHORT variant of edit 2 is used).

---

## Edit 1 - Methods, Statistical Analysis (answers [h])

FIND:
Finally, we estimated a noise floor: the lowest pointwise error any model can achieve when it is scored against a single visual field, given how variable perimetry itself is. From the 368 records whose eye had an earlier field (19,136 paired locations) we took the mean absolute difference between the two exams at the same location. Pairs are at least five months apart, so part of that difference is real progression; we therefore regressed each pair's difference on the interval between exams and read the fitted value at a zero interval, leaving measurement variability alone. That figure is the disagreement between two noisy exams, whereas a model is compared with only one, so we divided by the square root of two.

REPLACE:
Finally, we asked how much of our error is unavoidable. Perimetry is not perfectly repeatable: test the same eye twice and the two fields differ, so no model can match a single measured field exactly. We measured this in GRAPE itself. In the 368 records whose eye had an earlier field (19,136 paired locations), we took the average absolute difference between the two exams at the same location. The exams are at least five months apart, so part of that difference is real progression rather than noise; we removed it by fitting the difference against the time between exams and reading the value at a zero interval. What remains is how much two exams of the same eye disagree with each other. A model, however, is compared with one exam rather than two, and two independently noisy exams disagree by more than a single exam differs from the truth, by a factor of the square root of two. Dividing by that factor gives the lowest pointwise error any model could achieve when scored against a single measured field.

---

## Edit 2 - Results, test-retest paragraph (answers [p], [q], [r])

FIND:
Test-retest variability in GRAPE was substantial. Across the 368 records with an earlier field for the same eye (19,136 paired locations), two exams differed by 3.19 dB on average, or 2.69 dB extrapolated to a zero test interval to remove real progression. Dividing those by the square root of two puts the floor for a model scored against a single exam between 1.9 and 2.25 dB. Binned on the mean of the two exams, differences ranged from 1.6 dB near 30 dB to 6.9 dB between 5 and 15 dB.

REPLACE (full version):
Repeat testing showed how far the visual field test disagrees with itself. Most eyes were tested more than once, so 368 records had an earlier field of the same eye to compare with (19,136 paired locations). At the same location, two exams of the same eye differed by 3.19 dB on average, or 2.69 dB once the progression that occurred between them was removed. Because a model is compared with one exam rather than two, this corresponds to a best achievable pointwise error of 1.9 to 2.25 dB (Methods), about 2 dB below our pooled 4.10 dB. Disagreement between exams was smallest where sensitivity was normal (1.6 dB near 30 dB) and largest where damage was deep (6.9 dB between 5 and 15 dB), so our largest errors fall at the locations the test itself measures least reliably.

REPLACE (short version, if cutting words):
Repeat fields of the same eyes (368 records, 19,136 paired locations) differed by 3.19 dB on average, or 2.69 dB once progression between visits was removed. Because a model is compared with one exam rather than two, the best pointwise error any model could reach is 1.9 to 2.25 dB (Methods), about 2 dB below our pooled 4.10 dB. Disagreement was 1.6 dB where sensitivity was normal and 6.9 dB where damage was deep, so our largest errors fall where the test is least reliable.

---

## Edit 3 - Results, Population Characteristics (answers [k])

FIND:
Eyes had on average 4.2 visual field tests each, a median of 7.4 months apart over a median 2.3 years of follow-up, with a mean deviation of -7.2 dB, a mainly mild-to-moderate severity distribution.

REPLACE:
GRAPE follows eyes over time, so most eyes contributed several visits: the 631 records come from 263 eyes tested on average 4.2 times each, a median of 7.4 months apart over a median 2.3 years of follow-up. Each record is one visit, pairing the fundus photograph taken at that visit with the visual field measured at the same visit. Mean deviation was -7.2 dB, a mainly mild-to-moderate severity distribution.

---

## Edit 4 - Methods, Data Sources (reinforces [e] "same visit? is that true", [f])

Note: this range carries comment anchors [e] and [f]; replacing it may orphan them, so resolve
those two threads after applying.

FIND:
631 fundus-VF pairs (one per visit at which both a fundus photograph and a VF were available) from 263 eyes of 144 patients.

REPLACE:
631 fundus-VF pairs from 263 eyes of 144 patients. Eyes were photographed and tested repeatedly, and each pair is a single visit: the fundus photograph taken at that visit and the visual field measured at that same visit. Visits missing either one were not used.

---

## Edit 5A - Discussion, severe-location paragraph, before citation 16

FIND:
This is partly intrinsic. Perimetric test-retest variability grows steeply with depth of damage. The retest standard deviation is under 2 dB near 30 dB but over 7 dB near 7 dB

REPLACE:
Part of this is a property of the test rather than of the model. The more damaged a location is, the less repeatable perimetry becomes there: on repeat testing, sensitivity varies by under 2 dB where it is near 30 dB, but by over 7 dB where it is near 7 dB

---

## Edit 5B - Discussion, same paragraph, after citation 15

FIND:
Because the model is trained and scored against these noisy measurements, the test itself sets a floor on achievable error at deep locations, and our largest errors fall where measurements are least reliable. That floor, measured in GRAPE, is 1.9 to 2.25 dB (Results). Our error at normal/mild and moderate locations is therefore comparable to repeating the test, our pooled 4.10 dB sits about 2 dB above that floor, and only at the deepest locations does it clearly exceed the test's own variability.

REPLACE:
The model is trained and scored against these same imperfect measurements, so at deeply damaged locations it is judged against a number the test itself would not reproduce. Measured in GRAPE, the lowest pointwise error any model could achieve against a single field is 1.9 to 2.25 dB (Results). Our error at normal, mild, and moderate locations is in the same range as the difference between two repeat tests; our pooled 4.10 dB sits about 2 dB above that limit; and only at the deepest locations does our error clearly exceed the test's own variability.

---

## Edit 6 (optional) - Methods, training-target denoising sentence

Makes the two uses of repeat visits (smoothing training targets, measuring the floor) read as one
idea instead of two unrelated ones.

FIND:
Because a single VF is noisy, each training target was denoised location by location along that eye's own sequence of fields

REPLACE:
Because a single visual field is a noisy measurement, and most eyes had several fields, each training target was smoothed location by location along that eye's own sequence of fields

---

## Edit 7 (optional) - Abstract, Results, after the slope sentence

Only if the abstract word limit allows. Insert after "...and a variance-calibrated slope of 0.65."

INSERT:
For reference, repeat fields of the same eyes differed by 2.7 dB, so about 1.9 to 2.25 dB of pointwise error is unavoidable for any model scored against a single field.
