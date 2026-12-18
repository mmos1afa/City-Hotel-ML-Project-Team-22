# City Hotel GMM summary for the tutor

The final run now refits S2-103 and its tree on **all 53,273 cleaned bookings** and prints [full-data profiles](../outputs/clustering/gmm_booking_segments_s2_103_full/cluster_profiles.csv). The figures below come from the earlier chronological evaluation, which used only pre-2017 bookings to fit the GMM.

I put the full analysis in a [report for your tutor](C:/ml-project/City-Hotel-ML-Project-Team-22/clustering/GMM_MODEL_AND_CANCELLATION_ANALYSIS.md). **S2-103 remains the final four-input grouping model.** The cancellation model with booking channel as its only extra input is a separate experiment, and the tutor demo still shows the group and decision tree explanation.

## 1. How good are the groups?

S2-103 was fitted on **33,209 pre-2017 bookings**. On the **11,302 May–August 2017 bookings**, its average silhouette was **0.284**, almost the same as the original GMM. The improvement was concentrated in fewer poorly separated assignments.

| May–August measure | Original GMM | Final S2-103 |
|---|---:|---:|
| Overall silhouette | 0.2832 | 0.2843 |
| Negative silhouette | 612 (5.41%) | **493 (4.36%)** |
| Direct overlap between far-ahead and larger-party bookings | 107 | **30** |
| Weak fits | 1,225 (10.84%) | **1,163 (10.29%)** |
| Borderline assignments | 217 (1.92%) | **187 (1.65%)** |
| Agreement with the full-training GMM after refits | 99.74% | **99.78%** |

A **negative silhouette** means a booking was closer on average to another group. A **weak fit** means the booking looked unusual to the GMM, even if it had a clear best group. A **borderline assignment** means the top two group membership scores were close. [Full separation and stability results](C:/ml-project/City-Hotel-ML-Project-Team-22/clustering/GMM_MODEL_AND_CANCELLATION_ANALYSIS.md#how-separated-are-the-groups)

## How to read the separation measures and flags

| Measure | What it answers |
|---|---|
| Overall silhouette | Across all bookings, how much closer are they to their assigned groups than to their closest alternative groups? |
| Negative silhouette | For one booking, is any other group closer on average than its assigned group? |
| Far-ahead vs. larger-party overlap | For a booking in one of those two groups, is the other one closer? The **30** overlaps are part of the **493** negative silhouettes for S2-103. |
| Weak fit | Does this booking look unusual to the GMM, even when one group clearly fits best? |
| Borderline flag | Are the GMM's top two group membership scores close enough that the assignment could change if the model is refitted? |

For example, if the GMM scores **Far ahead at 55%** and **Larger party at 45%**, it assigns Far ahead and raises the borderline flag. The gap is **10 percentage points**, and the rule flags gaps of **20 percentage points or less**. These are group membership scores.

We tested the flag by refitting each GMM **ten times**, each time with a different **80% sample of the training bookings**. We scored the **same evaluation bookings** every time. A booking counts as a switcher if it changed groups in at least one refit. We measured the borderline flag on the full-training fit before looking at which bookings switched.

| Model | January–April switchers caught | May–August switchers caught | Total caught |
|---|---:|---:|---:|
| Original GMM | 61 of 61 | 110 of 111 | **171 of 172** |
| Final S2-103 | 71 of 71 | 95 of 95 | **166 of 166** |

In May–August, S2-103 flagged **187** bookings. **95** switched at least once and **92** stayed in the same group across all ten refits. The flag warns that a booking is a close call. It cannot tell us in advance which individual booking will switch. These results describe the tested samples and the two 2017 periods. [Resampling results](../outputs/clustering/gmm_constrained_optuna/stability.csv)

## Decision tree explanation

The tree learns to copy **S2-103's group labels** using the same four booking inputs. It works through simple rules in the original units, such as checking whether the booking was made more than 155.5 days ahead. The tree was limited to six splits along a path and at least 25 training bookings per leaf.

| Bookings scored | Tree agreement with S2-103 |
|---|---:|
| Pre-2017 training bookings | 99.46% |
| January–April 2017 arrivals | 99.37% |
| May–August 2017 arrivals | 98.31% |

**98.31%** compares the tree with S2-103. **99.78%** compares S2-103 with its own refits on different training samples. They measure different things. The tree agreement shows how well it copies the GMM. It does not establish that the labels are ground truth.

In the one-row demo, enter `210,3,2,DEU`. Both models return **Far-ahead booking**. For `57,6,2,PRT`, S2-103 returns **Typical stay for two** and the tree returns **Longer stay for two**. The demo shows the disagreement and uses S2-103 for the final assignment.

## 2. What do the five groups look like?

All booking descriptions below are medians. The predicted cancellation column comes from the separate channel-only experiment.

| Group | Bookings and share | Days ahead / nights / guests | Silhouette | Negative silhouettes | Predicted cancellation | Actual cancellation |
|---|---:|---:|---:|---:|---:|---:|
| Short-notice solo | 1,357 · 12.0% | 15 / 2 / 1 | 0.357 | 0 | 21.0% | 20.4% |
| Typical stay for two | 4,477 · 39.6% | 55 / 3 / 2 | 0.346 | 0 | 29.8% | 32.6% |
| Larger party | 1,936 · 17.1% | 106 / 3 / 3 | 0.173 | 154 | 37.0% | 36.1% |
| Longer stay for two | 888 · 7.9% | 139 / 7 / 2 | 0.248 | 41 | 42.1% | 41.9% |
| Far-ahead booking | 2,644 · 23.4% | 215 / 3 / 2 | 0.235 | 298 | 45.6% | 43.9% |

**Far-ahead bookings** account for most negative silhouettes. **Larger parties** have the lowest average silhouette. **Typical stays for two** are the biggest group and had the most cancellations by volume, even though far-ahead bookings had the highest cancellation rate. The experiment still underestimated typical stays for two by about **128 cancellations**. [Group diagnostics](C:/ml-project/City-Hotel-ML-Project-Team-22/outputs/clustering/gmm_constrained_optuna/later_profiles.csv) · [Cancellation estimates by group](C:/ml-project/City-Hotel-ML-Project-Team-22/outputs/clustering/gmm_cancellation_calibration/profiles.csv)

## 3. How good was the cancellation forecast?

There were **3,969 actual cancellations**. The channel-only experiment used the four booking inputs, the assigned S2-103 group, and booking channel. It excluded arrival month.

| Cancellation method | Predicted total | Difference from actual | Average weekly miss | AUC |
|---|---:|---:|---:|---:|
| Historical rates by group and channel | 3,530 | 439 too few | 27.4 | 0.632 |
| **Selected model with channel as the only extra input** | **3,915** | **54 too few** | **16.1** | **0.726** |
| Earlier calibrated model with arrival month | 4,043 | 74 too many | 14.1 | 0.727 |

Your safety point depends on what the hotel is planning. **Predicting fewer cancellations means planning for more arrivals**, which can be conservative when preparing for occupancy. But the selected model also overpredicted in individual weeks. For **July 17–23**, it expected **214 cancellations**, and **180** happened. Its **full-period total was closer**, while the earlier calibrated model had a **smaller average weekly miss**. [Forecast scores](C:/ml-project/City-Hotel-ML-Project-Team-22/outputs/clustering/gmm_cancellation_calibration/scores.csv) · [All 17 weekly comparisons](C:/ml-project/City-Hotel-ML-Project-Team-22/outputs/clustering/gmm_cancellation_calibration/forecast_full_weeks.csv)

### Three real booking predictions

- **Germany, online agency, 210 days ahead, 3 nights, 2 guests:** Far-ahead booking. **41.4%** estimated cancellation chance. It canceled.
- **Portugal, online agency, 297 days ahead, 12 nights, 3 guests:** Longer stay for two. **87.5%** estimated chance. It stayed.
- **Germany, direct, same day, 1 night, 2 guests:** Typical stay for two. **1.7%** estimated chance. It canceled.

Those three bookings show why an individual probability is useful for comparing risk but can’t tell us what a particular guest will do. I verified the prediction totals, weekly comparisons, and group diagnostics. The main limitation is that the May–August cohort has been used in earlier experiments, so these results still need an independent check on fresh City Hotel bookings. [Booking-level predictions](C:/ml-project/City-Hotel-ML-Project-Team-22/outputs/clustering/gmm_cancellation_calibration/later_booking_predictions.csv)
