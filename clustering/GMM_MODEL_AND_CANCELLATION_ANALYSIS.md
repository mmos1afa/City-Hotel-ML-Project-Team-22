# City Hotel final S2-103 analysis and channel-only cancellation experiment

## What the project uses

The final workflow is the S2-103 Gaussian mixture model with a decision tree that explains group assignments. It uses lead time, nights, guests and country. Booking channel describes how someone reserved after they have been assigned to a group. The cancellation estimate is documented as a separate experiment and is absent from the four-input demonstration. For setup and model selection, see the [final GMM report](GMM_FINAL_REPORT.md).

S2-103 standardizes the three numeric inputs after applying the training-derived lead-time and stay-length caps and timing power transformations. It groups rare countries before encoding them and applies the tuned feature weights. It uses five spherical components, covariance regularization of 0.07892, five initializations, seed 42 and up to 300 iterations. No PCA or reassignment rule is applied.

## How separated are the groups?

The frozen pre-2017 GMM was fitted on 33,209 bookings. It assigned 8,762 January–April 2017 bookings and 11,302 May–August bookings. The shared mixed reference measures separation in the same booking-feature space for both models.

| May–August metric | Original GMM | S2-103 |
|---|---:|---:|
| Mean mixed silhouette | 0.2832 | 0.2843 |
| Mean numeric silhouette for S2-103 | | 0.3397 |
| Mixed Davies–Bouldin index, lower is better | 1.1534 | 1.1516 |
| Negative silhouettes | 612 (5.41%) | 493 (4.36%) |
| Negative silhouette between far-ahead and larger-party alone | 107 | 30 |
| Weak fits | 1,225 (10.84%) | 1,163 (10.29%) |
| Borderline assignments | 217 (1.92%) | 187 (1.65%) |
| Bookings that switched groups at least once across ten refits | 111 | 95 |
| Switching bookings identified by the borderline flag | 110 of 111 | 95 of 95 |
| Mean later agreement over ten 80% training resamples | 99.74% | 99.78% |

The average silhouette barely changed. The benefit is fewer poorly separated assignments while preserving five recognizable groups. January–April mixed silhouette was 0.3276. The May–August weak-fit rate was higher than the approximately 5% in January–April used to set the cutoff. [Split metrics](../outputs/clustering/gmm_booking_segments_s2_103/split_metrics.csv) · [Original comparison](../outputs/clustering/gmm_constrained_optuna/later_metrics.csv) · [Two-group overlap](../outputs/clustering/gmm_representation/later.csv)

| Diagnostic | What it tells us |
|---|---|
| Overall silhouette | Across all bookings, how much closer is a booking to its assigned group than its nearest alternative group in the reference features? Higher means cleaner separation. |
| Negative silhouette | For one booking, is another group closer on average than its assigned group? Any of the other groups can count. |
| Far-ahead vs. larger-party overlap | Among bookings assigned to those two groups, is the other of the two closer on average? These 30 bookings are part of the 493 negative silhouettes. |
| Weak fit | Does the GMM give the booking a low fit score? A booking can strongly favor one group and still look unusual overall. This cutoff is each model's January–April fifth-percentile log-likelihood. |
| Borderline flag | Are the model's top two group memberships close? A narrow gap indicates that the label may be sensitive to shifts in the training data. |

## Did the borderline flag catch bookings that changed groups?

Suppose the full-training GMM gives a booking **55% membership in Far-ahead** and **45% in Larger party**. It assigns the booking to Far-ahead and flags it because the gap is **10 percentage points**. The rule flags any gap of **20 percentage points or less**. A 72% versus 28% split has a 44-point gap and stays unflagged. Membership percentages refer to booking groups. Cancellation rates describe a separate outcome.

To test whether the flag identified sensitive assignments, we kept the evaluation bookings fixed and refitted each model ten times. Each refit used a different random 80% of the 33,209 pre-2017 training bookings. We matched component labels using training bookings because the GMM can renumber its groups between fits. We counted each evaluation booking once if its group changed at least once compared with the full-training fit. The flag was calculated from that full-training fit before checking which bookings switched.

| Model and evaluation arrivals | Borderline flags | Switched at least once | Switchers already flagged | Flagged and never switched |
|---|---:|---:|---:|---:|
| Original, Jan–Apr 2017 | 115 | 61 | 61 of 61 | 54 |
| Original, May–Aug 2017 | 217 | 111 | 110 of 111 | 107 |
| **Original, both periods** | **332** | **172** | **171 of 172 (99.4%)** | **161** |
| S2-103, Jan–Apr 2017 | 109 | 71 | 71 of 71 | 38 |
| S2-103, May–Aug 2017 | 187 | 95 | 95 of 95 | 92 |
| **S2-103, both periods** | **296** | **166** | **166 of 166 (100% in this test)** | **130** |

The archived result for the original model is **171 of 172**, with one changing booking outside the flag. The final S2-103 flagged every booking that switched in these two evaluation periods. In May–August, **95 of 187 flagged bookings** switched at least once. The remaining **92** had close membership scores and kept their group in these ten refits. The flag is therefore a useful reason to show the runner-up group or review an assignment. Its coverage applies to these resamples and periods, and earlier rolling folds had misses. Five alternative initialization seeds reproduced the later S2-103 assignments. No independent City Hotel data after August 2017 was available. [Resample counts](../outputs/clustering/gmm_constrained_optuna/stability.csv) · [Individual refits](../outputs/clustering/gmm_constrained_optuna/resamples.csv) · [Earlier benchmark audit](GMM_EXPERIMENTS.md#borderline-bookings-and-sensitivity-to-the-training-sample)

The mean agreement of **99.78%** measures all later booking assignments across the ten refits. The **95 switched bookings** count unique bookings that switched in at least one refit. These totals answer different questions. Neither gives ground-truth labels for the booking groups.

## Decision tree explanation

The tree learns to copy **S2-103's group labels** using the same four booking inputs. It works through simple rules in the original units, such as checking whether the booking was made more than 155.5 days ahead. The tree was limited to six splits along a path and at least 25 training bookings per leaf.

| Bookings scored | Tree agreement with S2-103 |
|---|---:|
| Pre-2017 training bookings | 99.46% |
| January–April 2017 arrivals | 99.37% |
| May–August 2017 arrivals | 98.31% |

**98.31%** compares the tree with S2-103. **99.78%** compares S2-103 with its own refits on different training samples. They measure different things. The tree agreement shows how well it copies the GMM. It does not establish that the labels are ground truth.

In the one-row demo, enter `210,3,2,DEU`. Both models return **Far-ahead booking**. For `57,6,2,PRT`, S2-103 returns **Typical stay for two** and the tree returns **Longer stay for two**. The demo shows the disagreement and uses S2-103 for the final assignment.

## Profiles and historical cancellation rates

May–August 2017 values below use booking medians in their original units. Negative silhouette counts are calculated within the shared mixed reference.

| Group | Bookings and share | Days ahead / nights / guests | Mean silhouette | Negative | Weak fits | Cancellations |
|---|---:|---:|---:|---:|---:|---:|
| Short-notice solo | 1,357 (12.0%) | 15 / 2 / 1 | 0.357 | 0 | 14 | 277 (20.4%) |
| Typical stay for two | 4,477 (39.6%) | 55 / 3 / 2 | 0.346 | 0 | 0 | 1,461 (32.6%) |
| Larger party | 1,936 (17.1%) | 106 / 3 / 3 | 0.173 | 154 | 271 | 699 (36.1%) |
| Longer stay for two | 888 (7.9%) | 139 / 7 / 2 | 0.248 | 41 | 321 | 372 (41.9%) |
| Far-ahead booking | 2,644 (23.4%) | 215 / 3 / 2 | 0.235 | 298 | 557 | 1,160 (43.9%) |

The largest group is typical stays for two and accounts for the most cancellations by volume. Far-ahead has the highest cancellation rate and contributes 298 of 493 negative silhouettes. The longer-stay group has the highest weak-fit share at 36.1%. Larger party has the lowest average silhouette. Cancellation rates rank the groups identically in both periods, but the far-ahead rate moved from 56.3% in January–April to 43.9% in May–August. The decision tree matched S2-103 on 98.3% of later bookings. This measures how closely the tree copies the GMM. [Group diagnostics](../outputs/clustering/gmm_constrained_optuna/later_profiles.csv)

## Separate cancellation experiment

The selected experiment uses a regularized logistic model with the four booking inputs, the S2-103 group derived from them, and booking channel, including its interaction with group. It excludes arrival month. It gives more weight to recently resolved bookings, with a 180-day half-life. The later-period fit uses 41,797 outcomes with a status date before May 1, 2017. S2-103 still uses its original 33,209-booking training cohort. Booking-channel effects improved held-out log loss in each of three chronological periods. Month had inconsistent results. The selected estimates are before the optional batch calibration step.

Adding up individual cancellation probabilities gives the expected total. For example, booking risks of 20%, 30%, and 50% sum to one expected cancellation across three bookings. The 11,302 later bookings had 3,969 recorded cancellations.

| Method | Expected cancellations | Forecast minus actual | AUC | Log loss | Average weekly absolute error |
|---|---:|---:|---:|---:|---:|
| Historical group-and-channel lookup | 3,530 | −439 | 0.632 | 0.626 | 27.4 |
| Selected logistic model, channel as only extra input | 3,915 | −54 | 0.726 | 0.570 | 16.1 |
| Earlier calibrated logistic model with month | 4,043 | +74 | 0.727 | 0.570 | 14.1 |

AUC measures how well the model ranks risk. Log loss measures how well the probabilities agree with recorded outcomes. Weekly errors use the 17 complete Monday–Sunday arrival weeks. The selected model was closer than the lookup in 13 of those weeks and closer than the earlier calibrated model in 8. Its seasonal total was closer, while the earlier calibrated model had a lower weekly error. During July 17–23, the selected model predicted about 214 cancellations and 180 occurred. The older lookup was closer at 193. The selected model's largest underprediction was May 1–7, with about 241 predicted versus 306 observed.

| Group | Selected predicted rate | Actual cancellation rate |
|---|---:|---:|
| Short-notice solo | 21.0% | 20.4% |
| Typical stay for two | 29.8% | 32.6% |
| Larger party | 37.0% | 36.1% |
| Longer stay for two | 42.1% | 41.9% |
| Far-ahead booking | 45.6% | 43.9% |

The estimates were close for longer stays, while typical stays for two still accounted for the largest shortfall, about 128 cancellations. The highest risk band included 181 bookings. Their mean estimate was 78.9%, and 65.7% actually canceled. Underpredicting cancellations implies expecting more arrivals. The direction of the error can be conservative for an occupancy estimate, while the same direction would give a pessimistic estimate of which rooms might open up for resale. The small overall shortfall should therefore be considered alongside specific weeks and groups. These are retrospective arrival-cohort forecasts, with no claim that all bookings were already on the books on a particular planning day. [Model scores](../outputs/clustering/gmm_cancellation_calibration/scores.csv) · [Weekly comparison](../outputs/clustering/gmm_cancellation_calibration/forecast_full_weeks.csv) · [Probability bands](../outputs/clustering/gmm_cancellation_calibration/selected_risk_bands.csv)

## Real booking examples from the later period

| Reservation | S2-103 group | Estimated cancellation | Outcome |
|---|---|---:|---|
| Germany, online agency, 210 days ahead, 3 nights, 2 guests | Far-ahead booking | 41.4% | Canceled |
| Portugal, online agency, 297 days ahead, 12 nights, 3 guests | Longer stay for two | 87.5% | Kept |
| Germany, direct, same-day, 1 night, 2 guests | Typical stay for two | 1.7% | Canceled |

The examples illustrate the model's estimates and their limits. A high-risk booking can stay, and a low-risk booking can cancel. These estimates come from the separate archived experiment. The final tutor demo reports the S2-103 group and explanatory tree. [Booking-level comparison](../outputs/clustering/gmm_cancellation_calibration/later_booking_predictions.csv)
