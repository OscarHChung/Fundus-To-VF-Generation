## E2 VF sensitivity definition
REMOVED: " VF sensitivity is the perimeter's measure of how dim a stimulus the eye can detect at that location."
INSERTED: ''

## E3 TD/MD definitions
REMOVED: 'Sensitivity is not the same as total deviation or mean deviation. Total deviation is the difference between a measured sensitivity and the value expected at that location in a healthy eye of the same age. '
INSERTED: ''

## E4 G1 remap counts (kept in Fig 1 legend + Limitations)
REMOVED: ' Of the 52 analyzed 24-2 locations, 36 received exactly one G1 point and 11 the unweighted mean of two or more G1 points. The remaining 5 points received no direct G1 data. They lie 17.5 degrees from fixation far from the closest G1 points, so each of the 5 take the value of the nearest mapped 24-2 location instead. Averaged over all 59 G1 points, each point lay 2.6 degrees from the location it was assigned to.'
INSERTED: ''

## E5 peripapillary parenthetical
REMOVED: ' (where the structural changes of glaucoma are seen)'
INSERTED: ''

## E7 query explainer
REMOVED: " A query decides how much each image patch contributes to its location's prediction, so each prediction draws mainly on the patches its query decides most relevant."
INSERTED: ''

## E8 optics of the eye
REMOVED: 'That starting point follows the optics of the eye, in which the superior field is served by the inferior retina and the nasal field by the temporal retina. '
INSERTED: ''

## E10a Huber parenthetical
REMOVED: ' (treats small differences like squared error and large ones like absolute error)'
INSERTED: ''

## E10b sector rationale (implied by next sentence)
REMOVED: ' Glaucomatous loss and model error concentrate in those sectors.'
INSERTED: ''

## E11a rotation augmentation (supplement)
REMOVED: ' The base model described below was also trained with each photograph rotated randomly within ±5 degrees while the reported model was trained on unrotated crops.'
INSERTED: ''

## E11b dropout explainer
REMOVED: 'Dropout,'
INSERTED: 'Dropout'

## E11b dropout explainer
REMOVED: 'which'
INSERTED: 'was'

## E11b dropout explainer
REMOVED: 'randomly disables parts of the network at each step'
INSERTED: 'used'

## E11b dropout explainer
REMOVED: 'overfitting, was used in both.'
INSERTED: 'overfitting.'

## E12 fold dealing (supplement)
REMOVED: ' ordered by mean field severity and'
INSERTED: ''

## E12 fold dealing (supplement)
REMOVED: 'in turn, in blocks shuffled at random, '
INSERTED: ''

## E13 HFA normal-value derivation (supplement)
REMOVED: 'which we '
INSERTED: ''

## E13 HFA normal-value derivation (supplement)
REMOVED: ' at each location as sensitivity minus total deviation, linear in age,'
INSERTED: ''

## E15a severity-mix rationale (Intro)
REMOVED: "Because pooled MAE depends on a cohort's severity mix, we"
INSERTED: 'We'

## E15b 4.05 caveat (kept in Results)
REMOVED: ' Their pooled figure covers fewer images than their stage errors, so we compare against both it and the 4.05 dB their stage errors give under their own composition.'
INSERTED: ''

## E16 PAPILA re-description (Data Sources)
REMOVED: ', an independent Spanish cohort that provides one perimetric number per eye'
INSERTED: ''

## E17 noise-floor counts (kept in Results)
REMOVED: ' 368'
INSERTED: ''

## E17 noise-floor counts (kept in Results)
REMOVED: 'of 19,136 '
INSERTED: ''

## E17 noise-floor counts (kept in Results)
REMOVED: 'locations.'
INSERTED: 'location.'

## E19a bias explainer
REMOVED: 'shows whether a model overestimates or underestimates sensitivity overall. Ours '
INSERTED: ''

## E19b (described in Methods)
REMOVED: ' (described in Methods)'
INSERTED: ''

## E21 severity-mix rationale (Intro)
REMOVED: 'Because a milder cohort yields a lower pooled MAE, we'
INSERTED: 'We'

## E23 PAPILA counts (Data Sources/Population)
REMOVED: ' (164 eyes, 82 patients)'
INSERTED: ''

## E26a 142/164 (Results)
REMOVED: '142 of 164'
INSERTED: 'most'

## E26b 2.94 vs 4.33 (Results)
REMOVED: 'to'
INSERTED: 'below'

## E26b 2.94 vs 4.33 (Results)
REMOVED: '2.94'
INSERTED: 'that'

## E26b 2.94 vs 4.33 (Results)
REMOVED: 'dB, against 4.33 dB for'
INSERTED: 'of'

## E28 GRAPE G1 remap (Methods/Limitations)
REMOVED: '; GRAPE itself supplies Octopus G1 fields that had to be remapped and converted'
INSERTED: ''
## A1 pairs are visits (Data Sources)
REMOVED: 'GRAPE followed these eyes over time, so the 631 fundus-VF pairs are visits. '
INSERTED: ''

## A2 PAPILA 164/82 (Data Sources)
REMOVED: ' of 164 eyes from 82 patients'
INSERTED: ''

## A3 restates percentages
REMOVED: ' Most fields and most locations were therefore normal/mild or moderate.'
INSERTED: ''

## A4 grading restated
REMOVED: ' We graded on mean total deviation at the same boundaries.'
INSERTED: ''

## A5 our percentages (Population)
REMOVED: ' against our 19.3% and 36.5%'
INSERTED: ''

## A6 result in Methods
REMOVED: 'Because GRAPE has no healthy eyes, predicted mean deviation ran below measured, so we'
INSERTED: 'We'

## A7 compression stated in Results
REMOVED: 'Predictions are compressed toward the middle of the range though, so the'
INSERTED: 'The'

## A8 restates Results
REMOVED: 'Predicted severity tracked measured severity there, so the'
INSERTED: 'The'

## A9 As explained in Methods
REMOVED: 'As explained in Methods, the'
INSERTED: 'The'

## A10 replicate external test (said one paragraph earlier)
REMOVED: ' so that others can replicate and extend this external test'
INSERTED: ''

## A11 image-similarity (Intro)
REMOVED: ', which report only image-similarity metrics,'
INSERTED: ''

## B1 severity head clause
REMOVED: ", shifting the eye's overall level while leaving the shape of the predicted field unchanged"
INSERTED: ''

## B2 whole-image head clause
REMOVED: ', so its adjustment could vary from location to location'
INSERTED: ''

## B3 without replacing it
REMOVED: ' without replacing it'
INSERTED: ''

## B4 two independent errors
REMOVED: ' and two independent errors'
INSERTED: ''

## B5 Humphrey decibel scale
REMOVED: ' to place it on the Humphrey decibel scale'
INSERTED: ''

## B6 (x,y) labeling
REMOVED: 'labeled every G1 and 24-2 location with its (x, y) position in degrees from fixation and '
INSERTED: ''

## B7 change band between visits
REMOVED: ', so an eye tested more than once contributes one graded field per visit and can change band between visits'
INSERTED: ''

## B8 no PAPILA in training
REMOVED: ' and no PAPILA image or perimetric value was used in training'
INSERTED: ''

## B9 CV restated in Results
REMOVED: 'In 5-fold cross-validation split by patient, pooled'
INSERTED: 'Pooled'

## B10 encoder explainer
REMOVED: ' that converts the crop into a grid of numerical descriptors, one per image patch'
INSERTED: ''
