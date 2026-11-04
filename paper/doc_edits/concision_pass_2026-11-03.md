# Concision pass 2026-11-03 (body 3,805 -> 3,493 words incl. headings)

OLD -> NEW, applied via replaceAllText on tab t.0.

1. OLD: In comparison, fundus photography is fast, inexpensive, and already used for screening – for example for diabetic retinopathy.
   NEW: Fundus photography, by contrast, is fast, inexpensive, and already used in diabetic retinopathy screening.

2. OLD: Their pooled errors furthermore depend on the severity mix of the test set. A cohort with a larger share of normal or mild eyes yields a lower pooled error than one with more severe glaucoma.
   NEW: Their pooled errors also depend on the test set's severity mix: a cohort with more normal or mild eyes yields a lower pooled error.

3. OLD: compared metrics to existing studies at same severity mixes, and tested
   NEW: compared its error with that of a published model at the same severity mix, and tested

4. OLD: Some eyes also had fields at visits without a usable photograph. These fields were never model inputs or prediction targets and instead only served to smooth the training targets and measure test-retest variability.
   NEW: Fields from visits without a usable photograph were used only to smooth the training targets and to measure test-retest variability.

5. OLD: Of its 488 eyes, 155 glaucoma/suspect eyes and 9 healthy eyes have a mean deviation, so these 164 eyes of 82 patients formed the external cohort.
   NEW: The external cohort was the 164 of its 488 eyes (82 patients) with a recorded mean deviation: 155 glaucoma or suspect and 9 healthy.

6. OLD: For comparability with prior work we predicted Humphrey 24-2 fields, so the G1 fields were remapped to the equivalent 24-2 result (
   NEW: For comparability with prior work, we remapped each G1 field to the 24-2 grid (

7. OLD: We assigned each G1 point to its nearest 24-2 location.
   NEW: Each G1 point was assigned to its nearest 24-2 location; locations receiving several points took their mean, and locations receiving none took the value of the nearest location that did.

8. OLD: GRAPE photographs are macula-centered with consistent framing, so the disc falls in a predictable part of the frame and no disc detection was needed. A box of fixed position and half-width 0.27 of the image isolated the peripapillary region.
   NEW: Because GRAPE photographs are macula-centered with consistent framing, a box of fixed position, with half-width 0.27 of the image width and height, isolated the peripapillary region without disc detection.

9. OLD: Laterality was the only other input and served only to orient the output field; no other clinical or demographic data was used.
   NEW: Laterality was the only other input and served only to orient the output field.

10. OLD: trained only small low-rank adaptation (LoRA) layers
   NEW: trained only rank-8 low-rank adaptation (LoRA) layers

11. OLD: With only 631 fundus-VF pairs a query cannot reliably discover on its own which part of the photograph corresponds to its field location, so we pointed each query at a fixed correct region before training.
   NEW: With only 631 fundus-VF pairs, a query cannot reliably learn on its own which part of the photograph corresponds to its location, so each query's attention was biased toward the correct region.

12. OLD: Each query started with most of its attention on that patch and less on patches farther away, but could still draw on other patches when the photograph warranted it.
   NEW: A fixed Gaussian bias centered on that patch (standard deviation 3 patches) was added to each query's attention scores, concentrating attention there while still letting the query draw on other patches.

13. OLD: It was included because a model trained on few eyes tends to predict a field close to the average for every eye, which compresses the differences between eyes. Correcting the overall level widens that spread. The severity correction started at zero, so training began from the per-point prediction alone.
   NEW: It was included because a model trained on few eyes tends to predict a near-average field for every eye; correcting the overall level widens the spread between eyes.

14. OLD: Training minimized the difference between predicted and measured sensitivity using Huber loss, with
   NEW: Training minimized the Huber loss between predicted and measured sensitivity, with

15. OLD: For each eye, training also rewarded agreement in shape between the 52 predicted and 52 measured values (the concordance correlation), which penalized a prediction that matched the eye's average level but not its pattern of loss.
   NEW: A per-eye concordance-correlation term between the 52 predicted and measured values penalized predictions that matched an eye's average level but not its pattern of loss.

16. OLD: For every location we fitted a Theil-Sen line (a straight line through that location's values across all of the eye's visits, thereby ignoring outliers) and took the line's value on the date being predicted. Only training eyes were smoothed. Validation and external testing were always scored against the original measured field.
   NEW: For every location we fitted a Theil-Sen line, a straight line robust to outliers, through that location's values across all of the eye's visits and took the line's value on the date being predicted. Only training targets were smoothed; validation was always scored against the measured field.

17. OLD: Each fold's model was trained in two stages, a fundus-only base model and then the reported disc-crop model initialized from it, both on that fold's training patients only; the epoch retained for each fold was the one scoring best on a combination of MAE and slope, measured on the same held-out patients whose predictions are pooled in the reported metrics.
   NEW: Each fold's model was trained in two stages on that fold's training patients only: a base model on the whole photograph, then the disc-crop model initialized from it. For each fold we kept the epoch minimizing MAE minus half the slope on that fold's held-out patients, the same patients whose predictions are pooled in the reported metrics.

18. OLD: a stretch of the predictions about their mean. The stretch matches their spread to that of the measured values and moves their center onto the measured mean. We fitted it on each fold's training patients alone and applied it unchanged to that fold's held-out predictions.
   NEW: a linear rescaling that matches the predictions' mean and standard deviation to those of the measured values, fitted on each fold's training patients and applied unchanged to its held-out predictions.

19. OLD: We converted each eye's 52 predicted sensitivities to a predicted mean deviation with the age- and location-specific normative database and mean deviation formula in PyVisualFields. We correlated that predicted mean deviation with the measured 30-2 mean deviation
   NEW: We converted each eye's 52 predicted sensitivities to a predicted mean deviation with PyVisualFields and correlated it with the measured 30-2 mean deviation

20. OLD: tested in the 30-2 pattern, whereas no Octopus G1 location is, so the summary covers
   NEW: tested in the 30-2 pattern, so the predicted summary covers

21. OLD: This correlation is the external validation, in which the model was not retrained or fine-tuned.
   NEW: The model was not retrained or fine-tuned on PAPILA.

22. OLD: against a constant prediction at GRAPE's mean, and the area under the receiver operating characteristic curve (AUC) for identifying eyes at or below -6 and -12 dB, and glaucoma from suspect eyes.
   NEW: against predicting GRAPE's mean for every eye, and the area under the receiver operating characteristic curve (AUC) for identifying eyes with measured mean deviation at or below -6 and -12 dB and for separating glaucoma from suspect eyes.

23. OLD: Because retesting the same eye never gives the same field twice, some error is unavoidable. In the pairs whose eye had an earlier field, we measured the average gap between the two exams at each shared location. Part of that gap is real progression, which grows with the time between exams, so we fitted a line of gap against that interval and read it at zero months, leaving only measurement noise. That figure still reflects two noisy exams, so we divided by √2 to get the error of a single exam – the floor any model is actually up against. The floor is reported as the range with and without the progression correction.
   NEW: Because a retested eye never gives the same field twice, some error is unavoidable. For pairs whose eye had an earlier field, we computed the mean absolute difference between the two exams across shared locations. To remove progression, which grows with the time between exams, we regressed this difference on the inter-test interval and took its value at zero months. Dividing by √2 converts a two-exam difference into the error of a single exam, the lowest error a model scored against one exam can reach. We report this floor with and without the progression correction.

24. OLD: Mean signed bias was +0.43 dB against the 4.06 dB total, so little of the error is a uniform offset. Most of it was instead a compression toward the middle of the sensitivity range (
   NEW: Mean signed bias was +0.43 dB, so little of the error was a uniform offset; most was compression toward the middle of the sensitivity range (

25. OLD: The slope for predicted against measured sensitivity measures that compression: after variance-matched calibration it was 0.65, and prior to that 0.54.
   NEW: The slope of predicted against measured sensitivity, which measures this compression, was 0.54 before and 0.65 after variance-matched calibration.

26. OLD: Standardizing each puts the lowest pointwise error a model scored against one exam could reach at 1.9 to 2.25 dB
   NEW: Divided by √2, these put the single-exam noise floor at 1.9 to 2.25 dB

27. OLD: Their published pooled figure comes from a smaller image set than their stage errors, which average 4.05 dB under their own composition. The comparison above uses 3.91 dB, the lower of the two.
   NEW: Their stage errors average 4.05 dB under their own composition; we compared against their published pooled 3.91 dB, which comes from a smaller image set.

28. OLD: The main separation between our two studies is severity composition. Once both models are scored under a common mix our error is lower in every stage.
   NEW: The main difference between the two studies is severity composition; under a common mix, our error is lower at every stage.

29. OLD: It also predicts the Octopus 59-point pattern, a different device and grid, although our own targets originate from that device before remapping and conversion. 
   NEW: (deleted)

30. OLD: it is nearly meaningless for comparing models across cohorts
   NEW: it is unreliable for comparing models across cohorts

31. OLD: , and its best configuration was never tested outside its development center
   NEW: (deleted)

32. OLD: Because both of our cohorts are public, any reader can re-run this external test. Doing so addresses the usual objection to single-source models, that they learn a camera or a population rather than a structure-function relationship.
   NEW: This external test addresses the usual objection to single-source models, that they learn a camera or a population rather than a structure-function relationship, and because both cohorts are public, anyone can re-run it.

33. OLD: ; a larger, more diverse dataset may improve training
   NEW: (deleted)

34. OLD: resized to the square input without adaptation.
   NEW: resized to the square input, distorting their aspect ratio.

35. OLD: predictions showed more loss than measured in most eyes,
   NEW: predictions showed more loss than measured in 142 of 164 eyes,

36. OLD: These works establish proof of concept, but none have released their development data, so their results cannot be independently reproduced.
   NEW: None of these studies released their development data, so their results cannot be independently reproduced.

37. OLD: averaged over all locations of the visual field
   NEW: averaged over all test locations

38. OLD: the requirement for informed consent was waived as the investigators of the original datasets already obtained informed consent.
   NEW: informed consent was waived because the original investigators had already obtained it.

39. OLD: Wherever we computed a mean deviation ourselves, from predicted or from measured sensitivities, we used
   NEW: Where we computed mean deviation ourselves, from predicted or measured sensitivities, we used

40. OLD:  Dropout was used to limit overfitting.
   NEW: (deleted)

41. OLD: with no eye or patient in both training and validation
   NEW: with no patient in both training and validation

42. OLD: we also report root-mean-square error (RMSE) and the slope and bias (predicted minus measured) of the predicted-versus-measured line.
   NEW: we also report root-mean-square error (RMSE), mean bias (predicted minus measured), and the slope of predicted against measured sensitivity.

43. OLD: But correlation and slope are not, so we report those on the sensitivity scale only.
   NEW: Correlation and slope are not, so we report them on the sensitivity scale only.

44. OLD: Intervals on re-weighted errors come from the patient-level bootstrap described below, with the comparator's published stage errors held fixed, so the interval on their error under our composition reflects uncertainty in our composition only.
   NEW: Intervals on re-weighted errors come from the patient-level bootstrap described below, holding Park et al.'s published stage errors fixed.

45. OLD: MAE was 3.75 and 3.81 dB in the temporal (papillomacular) and nasal sectors, 3.85-3.91 dB for the superonasal and superotemporal, and 4.37-4.38 dB for the inferonasal and inferotemporal.
   NEW: MAE ranged from 3.75 dB in the temporal (papillomacular) sector to 4.37-4.38 dB in the inferonasal and inferotemporal sectors.

46. OLD: so their results cannot be re-weighted to a common mix and are not directly comparable with ours.
   NEW: so their results cannot be re-weighted to a common mix.

47. OLD: Our pooled error sits about 2 dB above the noise floor measured in GRAPE; at normal/mild and moderate locations it is of the same order as the test's own variability, and only at the deepest locations does it clearly exceed it.
   NEW: Our pooled error sits about 2 dB above the noise floor measured in GRAPE, and the gap is largest at the deepest locations.

48. OLD: Of the 52 analyzed locations, 11 are the unweighted mean of two or more G1 points, which reduces measurement noise at those locations relative to a single Humphrey measurement. The 5 filled locations copy the nearest measured location rather than carrying their own measurement.
   NEW: Of the 52 analyzed locations, 11 average two or more G1 points, which lowers their noise relative to a single Humphrey measurement, and 5 receive no G1 point and carry no measurement of their own.

49. OLD: Most eyes were tested repeatedly, so 368 of the 631 pairs had
   NEW: Of the 631 pairs, 368 had

50. OLD: Moving both cutoffs by 1 dB either way changed our error at their composition by at most 0.14 dB, so the comparison does not depend on Park et al.'s exact cutoffs.
   NEW: Moving both cutoffs by 1 dB either way changed our error at their composition by at most 0.14 dB.

51. OLD: The model is trained and scored against these same imperfect measurements, so at deep locations it is judged against values the test itself would not reproduce.
   NEW: At deep locations the model is therefore trained and scored against values the test itself would not reproduce.

52. OLD: could therefore extend glaucoma assessment beyond specialized clinics and identify at-risk patients using existing photographic screening programs.
   NEW: could therefore identify at-risk patients within existing photographic screening programs.

53. OLD: One trainable query per 24-2 location, initialized at the retinal region serving it,
   NEW: One trainable query per 24-2 location, with attention biased toward the retinal region serving it,

