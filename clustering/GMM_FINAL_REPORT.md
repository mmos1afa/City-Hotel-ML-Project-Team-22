# Final City Hotel GMM model selection

## Decision and purpose

We selected S2-103, a five-component Gaussian mixture model, to segment City Hotel bookings and describe historical cancellation patterns by segment. The model kept five recognizable profiles and reduced the number of poorly separated bookings relative to the original four-input GMM. The cancellation profiles remained broadly similar.

The [model and cancellation analysis](GMM_MODEL_AND_CANCELLATION_ANALYSIS.md) includes the detailed separation diagnostics, borderline flag and resampling results, weekly forecast comparison, and individual examples from the separate cancellation experiment.

## Inputs and preprocessing

The model uses lead time, total nights, total guests and country. Lead time describes booking timing, total nights describes stay length, and total guests distinguishes party sizes. Country contributes as a nominal category with rare levels pooled below 1%. Cancellation and market segment are available for profiling after assignment. Cancellation, ADR and market segment are excluded from fitting.

| Setting | Original five-group GMM | Final S2-103 |
|---|---:|---:|
| Lead-time cap in the pre-2017 fit | 375 days | 403.37 days |
| Stay-length cap in the pre-2017 fit | 10 nights | 11.48 nights |
| Lead-time power | 1.000 | 1.024 |
| Stay-length power | 1.000 | 1.223 |
| Numeric weights for lead time, nights and guests | 1.000, 1.000, 1.000 | 0.882, 0.879, 1.130 |
| Country encoding weight | 0.750 | 1.032 |
| Components and covariance | 5, spherical | 5, spherical |
| Covariance regularization | 0.120 | 0.07892 |

The caps use the training third quartile plus a tuned multiple of the interquartile range. S2-103 applies the power transform to one plus each capped timing value, then subtracts one. The numeric inputs are standardized using training statistics before weighting. Both models use the same Helmert encoding, five initializations, up to 300 EM iterations and seed 42. Neither model uses PCA. The chronological evaluation fit used 33,209 pre-2017 bookings. The final demo refits the selected S2-103 settings on all 53,273 cleaned bookings.

## How we chose the model

The constrained search ran 600 Optuna trials across five studies. We varied the numeric and country weights, timing caps and transformations, covariance type and regularization. Shortlisted settings were evaluated on full chronological folds for May–August 2016, September–December 2016 and January–April 2017. S2-103 ranked first on the development score, which rewarded separation and penalized weak fits and negative silhouettes. Candidates had to preserve five interpretable profiles, keep every group between 5% and 55%, and meet the separation, convergence and resampling rules. See the [constrained search record](../outputs/clustering/gmm_constrained_optuna/README.md).

| Measure | Original | S2-103 |
|---|---:|---:|
| Mean development silhouette | 0.31489 | 0.31474 |
| May–August 2017 silhouette | 0.28316 | 0.28433 |
| May–August negative silhouette | 612 (5.41%) | 493 (4.36%) |
| May–August weak fits | 1,225 (10.84%) | 1,163 (10.29%) |
| May–August far-ahead vs. larger-party overlap | 107 of 4,655 (2.30%) | 30 of 4,580 (0.66%) |
| Mean May–August assignment agreement across 10 training resamples | 99.74% | 99.78% |

Silhouette uses the same reference features for both models. A negative value means a booking is closer on average to another group. The two-profile overlap calculation compares only far-ahead and larger-party assignments. Weak fits fall below each model's January–April fifth percentile of log likelihood when evaluated on the May–August cohort. The original exceeded the 5% limit for negative silhouettes on that cohort. S2-103 passed the evaluation restrictions. Its mean silhouette improved only slightly on the later period and was slightly lower on development. The main advantage was fewer poorly separated assignments while preserving the booking profiles. See the [full numerical comparison](../outputs/clustering/gmm_constrained_optuna/comparison.csv) and [two-profile comparison](../outputs/clustering/gmm_representation/later.csv).

## Cancellation profiles

The table compares both models on the same 11,302 May–August 2017 bookings. Typical behavior is the S2-103 median in original units. Cancellation percentages are observed within each assigned group.

| Profile | Typical S2-103 booking | Original count and share | S2-103 count and share | Original cancellation | S2-103 cancellation |
|---|---|---:|---:|---:|---:|
| Short-notice solo | 15 days ahead, 2 nights, 1 guest | 1,299 (11.5%) | 1,357 (12.0%) | 19.6% | 20.4% |
| Typical stay for two | 55 days ahead, 3 nights, 2 guests | 4,347 (38.5%) | 4,477 (39.6%) | 32.5% | 32.6% |
| Larger party | 106 days ahead, 3 nights, 3 guests | 1,702 (15.1%) | 1,936 (17.1%) | 35.5% | 36.1% |
| Longer stay for two | 139 days ahead, 7 nights, 2 guests | 1,001 (8.9%) | 888 (7.9%) | 40.8% | 41.9% |
| Far-ahead booking | 215 days ahead, 3 nights, 2 guests | 2,953 (26.1%) | 2,644 (23.4%) | 43.8% | 43.9% |

Both models showed the same ranking in January–April and May–August. Far-ahead cancellations in S2-103 fell from 56.3% to 43.9% between those periods. That change supports reporting rates with their dates. When historical group and market-segment rates were used to rank later individual cancellation outcomes, AUC was 0.6332 for the original and 0.6316 for S2-103. The project selected S2-103 for segmentation. These historical rates describe groups and do not establish the effects of hotel policy. See the [booking profiles](../outputs/clustering/gmm_constrained_optuna/later_profiles.csv) and [cancellation scores](../outputs/clustering/gmm_constrained_optuna/later_outcomes.csv).

## Alternatives and evaluation limits

- Timing and party-size representations changed the overlap pattern. The strongest five-group timing alternative reduced overall negatives but recorded 31 negative scores between the target groups compared with 30 for S2-103. It also recorded more weak fits. See the [feature representation experiment](../outputs/clustering/gmm_representation/README.md).
- Separate Optuna studies tuned four, six and seven groups. Four-group finalists removed the distinct longer-stay profile. Some six-group settings separated three-guest and four-guest bookings, but the additional group fell below 5%. No alternate-count finalist improved both overall separation and weak fits while satisfying the development and later restrictions. See the [cluster-count experiment](../outputs/clustering/gmm_count_optuna/README.md).
- An experimental 10% reassignment rule reduced direct overlap from 30 to 10 on May–August 2017. It is excluded from the final model. All available City Hotel files end in August 2017, and that cohort had already been used during the experiments. The 10% cutoff needs evaluation on fresh arrivals before adoption. See the [reassignment experiment](../outputs/clustering/gmm_targeted_covariance/README.md).

## Run the full-data model and reproduce the evaluations

Run these commands from the repository root with the cleaned City Hotel CSV available.

```powershell
python main.py --model gmm
python main.py --model gmm --gmm-experiment booking-segments-evaluation
python main.py --model gmm --gmm-experiment booking-segments-original
```

The default GMM command and the explicit `booking-segments-final` option fit S2-103 on all 53,273 cleaned bookings. The model settings stay fixed while the preprocessing and GMM learn from the full cohort. For this fit, the training-derived lead-time cap is 462.42 days and the stay-length cap is 11.48 nights. The run prints and saves [cluster profiles](../outputs/clustering/gmm_booking_segments_s2_103_full/cluster_profiles.csv), [historical cancellation by group and channel](../outputs/clustering/gmm_booking_segments_s2_103_full/market_channel_profiles.csv), [fit metrics](../outputs/clustering/gmm_booking_segments_s2_103_full/fit_metrics.csv), and [tree rules](../outputs/clustering/gmm_booking_segments_s2_103_full/surrogate_tree_rules.txt). The mixed silhouette of 0.3118 uses a fixed sample of 6,000 training bookings. The low-fit count uses the full fit's fifth-percentile likelihood cutoff. These are descriptive results for the fitted cohort.

The final run saves a [two-dimensional PCA scatter plot](../outputs/clustering/gmm_booking_segments_s2_103_full/gmm_clusters_pca.png). PCA is fitted on the weighted, preprocessed inputs from the full cohort. The colors use the original S2-103 assignments. The chart shows 6,000 sampled bookings. A small, seeded offset of less than half a guest spreads points that would otherwise fall on the same party-size stripes. The offset applies only to plotted coordinates. It does not change the PCA fit, GMM assignment or evaluation metrics. The [exact-position PCA plot](../outputs/clustering/gmm_booking_segments_s2_103_full/gmm_clusters_pca_all_inputs.png) shows the same sample without offsets. Add `--show-gmm-plot` to display the version with offsets in a Matplotlib window.

The run also saves a [booking-detail graph](../outputs/clustering/gmm_booking_segments_s2_103_full/gmm_cluster_assignments.png). It shows the same sampled bookings by days booked ahead and nights booked, split into one-guest, two-guest and larger-party panels. Outlined points have a borderline membership gap. The display omits country, compresses stays above five nights and offsets overlapping dots slightly. The [focused far-ahead and longer-stay graph](../outputs/clustering/gmm_booking_segments_s2_103_full/gmm_far_ahead_vs_long_stay.png) uses those same original units to make the difference between these two profiles easier to see. It includes every booking from those two groups in the 6,000-booking sample.

Each PCA axis combines the preprocessed booking inputs. PC1 captures the most variation and is driven largely by party size. PC2 captures the next most variation in a different direction and strongly reflects lead time and nights. Together they show about 67% of the variation in the weighted inputs. The percentage is explained variance. It is separate from silhouette and model accuracy. Groups can overlap when bookings share characteristics or project to nearby points despite differences in other directions. Each group has a distinct marker shape as well as a color.

The [all-groups 2D plot](../outputs/clustering/gmm_booking_segments_s2_103_full/gmm_all_clusters_2d.png) uses **PC1 and PC3** in one scatter plot. We selected these display axes after comparing PCA component pairs because they show the distinction between far-ahead bookings and longer stays more clearly than PC1 and PC2. Its legend gives each group's median lead time, nights and guest count. Dark rings mark borderline bookings using the full GMM membership scores. The same bookings, group labels, and small display offsets are used in both views. Use `--show-gmm-2d` to open the PC1–PC3 view in a window. The [guest-band chart](../outputs/clustering/gmm_booking_segments_s2_103_full/gmm_all_clusters_2d_booking_bands.png) shows the original booking units with shared lead times and nights within each guest band.

Use the [membership map](../outputs/clustering/gmm_booking_segments_s2_103_full/gmm_membership_map.png) to explain how the final GMM assigns bookings. Each of the five groups has a fixed corner, and each booking's position is the weighted average of those corners using its actual five membership scores. The ring marks a gap of at most 20 percentage points between the two highest scores. This is a picture of model output. Different combinations of five scores can map to the same point in two dimensions, so the original scores and the independent diagnostics remain useful. Add `--show-gmm-membership` to open the map when running the final GMM.

The `booking-segments-evaluation` option reproduces the original [chronological split metrics](../outputs/clustering/gmm_booking_segments_s2_103/split_metrics.csv) and [later-arrival cluster profiles](../outputs/clustering/gmm_booking_segments_s2_103/cluster_profiles.csv) with the pre-2017 fit. Use these for assessing performance over time. Cancellation rates in both reports summarize historical outcomes. The cancellation forecasting experiments are [archived separately](../outputs/clustering/gmm_cancellation_calibration/README.md).

## Stability and overfitting checks

Five independent changes to the model's random seed gave identical assignments on the 11,302 May–August bookings after matching component numbers on January–April data. Ten refits on different 80% samples of the pre-2017 training data yielded 99.78% mean assignment agreement and 99.63% agreement in the weakest refit. All refits converged.

The five profiles appeared in each month from January through August. Their proportions changed. The far-ahead segment accounted for 5.7% of February arrivals and 29.8% of July arrivals. The longer-stay segment fell to 4.4% in May even though it cleared the 5% guideline in both four-month evaluation cohorts. Silhouette also varied by period, averaging 0.3147 across development and 0.2843 in May–August. These results support stable assignments under the tested changes. A fresh cohort is still needed to check generalization independently, because the project used the May–August cohort in earlier comparisons. [Refit checks and monthly group sizes](../outputs/clustering/gmm_overfitting_audit/README.md)

### Score one reservation

Run `python main.py --model gmm --predict-booking` and enter one comma-separated row:

```text
210,3,2,DEU
```

Enter days booked ahead, nights, guests and the three-letter country code. This row produces **Far-ahead booking** from both S2-103 and the decision tree.

The decision tree copies the full-data S2-103 labels. It uses lead time, nights, and guest count in their original units plus country indicators with rare countries pooled. It has at most six splits along a path and at least 25 training bookings per leaf. To assess the explanation, we fit a separate tree on 80% of the labels and checked it on the other 20%. It agreed with S2-103 on 99.53% of those rows. We then refit the tree used in the demo on all 53,273 rows. This check measures tree agreement. The full-data GMM had already fitted those rows.

The demo prints the exact tree splits, the leaf size and purity, and the GMM's two highest membership probabilities. It flags a booking if the gap between those probabilities is at most 20 percentage points. If the tree and GMM differ, the reported group follows S2-103.
