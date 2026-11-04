# Concision pass 2, 2026-11-03 (body 3,493 -> 3,295 words incl. headings)

Tier A (minus A8, kept: only Methods justification for the 15 dB cutoff + Zotero field) and Tier B.
Applied in one update_doc batch on tab t.0 with requiredRevisionId; export matched the local simulation exactly;
superscript (55) and link (4,878) character counts unchanged. B2a also fixes a factual error: the reported
checkpoints' loss used the legacy EIGHT-sector draft (LEGACY_SECTOR_GRID_DRAFT), not six sectors.

A1. DELETED PARAGRAPH (Results, Population): The external PAPILA cohort comprised 87 eyes with glaucoma, 68 glaucoma suspects, and 9 healthy eyes.

A2. OLD:  Fundus photographs therefore carry enough information to approximate functional loss.
    NEW: (deleted)

A3. OLD:  Our pooled error sits about 2 dB above the noise floor measured in GRAPE, and the gap is largest at the deepest locations.
    NEW: (deleted)

A4a. OLD: The model was tested on PAPILA
    NEW: PAPILA

A4b. OLD: an openly available cohort from another country, acquired on different equipment with a different perimetric protocol. To our knowledge, this is the first external test of a fundus-to-24-2 model.
    NEW: from another country and perimeter, is to our knowledge the first external test of a fundus-to-24-2 model.

A5. OLD: predictions showed more loss than measured in 142 of 164 eyes, because
    NEW: predictions showed more loss than measured, because

A6. OLD:  Regression approaches predict a value at each test location directly.
    NEW: (deleted)

A7. OLD:  They report a test set of 6,436 fundus photographs, 4,956 normal/mild, 795 moderate and 685 severe.
    NEW: (deleted)

A9. OLD:  For reference, we computed the same correlation internally on GRAPE.
    NEW: (deleted)

A10. OLD: severity composition. We re-weighted both models' stage errors to a common composition (
    NEW: severity composition (

B1. OLD: decibel scales. A sensitivity in decibels is how far the perimeter's brightest stimulus was dimmed at threshold, and that stimulus is
    NEW: decibel scales: the brightest stimulus is

B2a. OLD: a preliminary draft of the six sectors of the Garway-Heath
    NEW: a preliminary eight-sector draft of the Garway-Heath

B2b. OLD: and were largest in the arcuate and peripheral sectors. We chose the weights from the sectors with the largest errors in preliminary runs on training data, and fixed them before the final runs.
    NEW: and were largest in the arcuate and peripheral sectors, where preliminary runs on training data had the largest errors; they were fixed before the final runs.

B3. OLD: Two further outputs modified this location-by-location field. The first read the whole photograph and added one value at each location. The second, a severity correction, added a single number equally to all 52 locations. It was included because a model trained on few eyes tends to predict a near-average field for every eye; correcting the overall level widens the spread between eyes.
    NEW: Two further outputs modified this field. A whole-photograph head added one value at each location, and a severity correction added one number to all 52 locations to counter a small-data model's tendency to predict a near-average field for every eye.

B4. OLD: Mean deviation is the standard weighted average of an eye's total deviations, and mean total deviation is their unweighted average. Where we computed mean deviation ourselves, from predicted or measured sensitivities, we used
    NEW: Mean deviation is the standard weighted average of an eye's total deviations, and mean total deviation the unweighted average. Where we computed mean deviation ourselves, we used

B5. OLD: a test of eye-level severity rather than of individual locations. All 52 analyzed 24-2 locations are also tested in the 30-2 pattern, so the predicted summary covers locations the external exam measured. The two mean deviations average different sets of locations against different normative references, so we report correlation as the primary measure.
    NEW: a test of eye-level severity rather than of individual locations. The 30-2 pattern includes all 52 analyzed 24-2 locations, but the two mean deviations average different location sets against different normative references, so correlation is the primary measure.

B6. OLD: we computed the mean absolute difference between the two exams across shared locations. To remove progression, which grows with the time between exams, we regressed this difference on the inter-test interval and took its value at zero months. Dividing by √2 converts a two-exam difference into the error of a single exam, the lowest error a model scored against one exam can reach. We report this floor with and without the progression correction.
    NEW: we computed the mean absolute difference between the two exams across shared locations, then removed progression by regressing it on the inter-test interval and taking its value at zero months. Dividing by √2 gives the error of a single exam, the lowest a model scored against one exam can reach. We report this floor with and without the progression correction.
