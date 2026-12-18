# Gaussian mixture model experiments

## Objective and experiment design

The goal is to characterize City Hotel bookings by how far ahead guests book
and how long they stay. Step 1 established a fixed three-component baseline.
Step 2 asks how the fit, separation, cluster balance, and runtime change when
only the number of mixture components changes. Each candidate is fit from
scratch and evaluated on the same validation bookings. The comparison informs
a review of trade-offs before a final model is selected.

The experiment uses a one-factor-at-a-time design with a fixed reference
configuration and several evaluation criteria. The referenced research paper
was unavailable in the project workspace and conversation, so this document
describes the protocol used here without attributing it to a specific paper.

## Features, split, and preprocessing

| Item | Definition and purpose |
|---|---|
| `LeadTime` | Days from booking to scheduled arrival. It captures advance planning. |
| `TotalNights` | `StaysInWeekNights + StaysInWeekendNights`. It captures the intended stay duration in one feature. |
| Training | 33,209 cleaned bookings with scheduled arrival before 2017. |
| Validation | 8,762 cleaned bookings with scheduled arrival from January through April 2017. |
| Reserved test period | Arrivals after April 2017. Its feature values were excluded from the Step 2 loader and all current fitting, scoring, profiling, and plotting. |
| Preprocessing | Both inputs retain their original units. The workflow uses the existing deduplicated `H2_cleaned3.csv` and makes no additional scaling or transformation. |

The chronological split evaluates the fitted mixture on later bookings.
`ArrivalDateYear` and `ArrivalDateMonth` are used only to assign rows to the
split. Cancellation outcomes and other post-booking fields are excluded from
the feature matrix. The source CSV combines the periods, so the Step 2 loader
checks each record's arrival date before extracting and converting its numeric
features. Earlier exploratory analysis evaluated all 2017 bookings. The
reserved period was therefore previously accessed and should be described as
historically exposed when reporting any future test result.

## Configuration

| Setting | Step 1 | Step 2 | Meaning |
|---|---|---|---|
| `n_components` | 3 | 2, 3, 4, 5, 6, 7, 8 | Number of Gaussian components. |
| `covariance_type` | full | full | Each Gaussian has its own covariance matrix, including a cross-feature covariance. |
| `random_state` | 42 | 42 | Fixes randomized initialization. |
| `max_iter` | 100 | 100 | Maximum EM iterations per initialization. |
| `n_init` | 1 | 1 | One initialization per fitted model. |

The remaining estimator defaults are shared. In each EM iteration, the
expectation step estimates membership probabilities and the maximization step
updates the means, covariance matrices, and mixture weights using those
probabilities. Validation bookings receive the component with the largest
posterior membership probability.

## Metrics and why they are used

| Metric | Mathematical meaning and role |
|---|---|
| Silhouette score | For booking i, (bᵢ − aᵢ) / max(aᵢ, bᵢ), where aᵢ is mean Euclidean distance to bookings in its cluster and bᵢ is the smallest mean distance to another cluster. The score averages over all validation bookings. Higher values indicate clearer separation. |
| Davies–Bouldin index | For each cluster i, find the largest (Sᵢ + Sⱼ) / Mᵢⱼ over other clusters j, then average those maxima. S is the average distance to a cluster's empirical centroid and M is distance between centroids. Lower values indicate more compact, separated groups. |
| Training and validation BIC | BIC = −2 log L + p log n, where p is the number of free model parameters and n is the number of bookings in the scored split. With two features and K full-covariance Gaussians, p = 6K − 1. Training BIC is the conventional fit-versus-complexity criterion. Validation BIC applies the same formula to held-out likelihood as a descriptive penalized score. Lower is better within each split. |
| Validation average log-likelihood | (1/n) Σᵢ log[Σₖ πₖ N(xᵢ; μₖ, Σₖ)], where πₖ, μₖ, and Σₖ are the learned weight, mean, and covariance. Higher values indicate greater density assigned to unseen validation bookings. |
| Validation inertia | Σᵢ ‖xᵢ − μ_zᵢ‖², using the fitted Gaussian mean μ_zᵢ of the component assigned to booking i. GMM fits likelihood through EM and does not natively optimize inertia. Inertia is calculated manually as a supplementary measure of Euclidean compactness. The assigned component need not have the nearest mean. |
| Training time, EM iterations, convergence | Wall-clock seconds around `model.fit()`, excluding loading, validation, and plotting. The iteration count and convergence flag describe the fit. Times depend on hardware and workload. |
| Cluster counts and percentages | Count hard validation assignments and divide by the validation size. These identify dominant, small, or empty groups. Component IDs are local to each fit and can change meaning across rows. |

Raw Euclidean distance metrics can be dominated by `LeadTime` because its
numerical range is much wider than `TotalNights`. This affects silhouette,
Davies–Bouldin, and inertia. Full covariance allows each Gaussian to model
different variances and correlations, while those three external metrics still
use raw Euclidean distances.

## Step 1. Fixed baseline results

The baseline converged in **35 EM iterations**. Over all 8,762 validation
bookings it produced a silhouette of **0.323409**, Davies–Bouldin of
**0.843775**, BIC of **124,467.038299**, and average log-likelihood of
**−7.093855**. Step 2 also measures training BIC, fit time, and validation
inertia for its independent three-component refit.

Means and covariance matrices follow the feature order
`[LeadTime, TotalNights]`.

| Component | Validation bookings | Share | Training weight | Mean | Covariance matrix |
|---|---:|---:|---:|---|---|
| 0 | 4,901 | 55.935% | 0.501674 | `[63.676234, 2.963829]` | `[[1560.864265, 3.565179], [3.565179, 1.617058]]` |
| 1 | 2,435 | 27.790% | 0.289649 | `[6.427482, 2.084067]` | `[[38.743260, 2.619492], [2.619492, 1.494106]]` |
| 2 | 1,426 | 16.275% | 0.208677 | `[165.585870, 4.724390]` | `[[8191.780738, -131.698386], [-131.698386, 10.247860]]` |

The [baseline scatter plot](../outputs/clustering/gmm_baseline_validation.png)
shows the validation assignments and learned means. The visible horizontal
bands reflect integer stay lengths. The symmetric log display on the vertical
axis improves readability while the model uses the original units.

## Step 2. Component-count results

Cluster entries are in component-ID order starting at 0. Each entry shows
the number of validation bookings and its share. The
[results CSV](../outputs/clustering/gmm_component_search/results.csv)
contains full-precision metrics and separate count and percentage columns.

| K | Silhouette | Davies–Bouldin | Training BIC | Validation BIC | Validation mean log-likelihood | Validation inertia | Fit (s) | EM iterations | Converged | Validation cluster sizes and shares |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|:---:|:---|
| 2 | 0.517415 | 0.791958 | 479,297.66 | 127,311.84 | −7.259301 | 25,710,535.82 | 0.352 | 9 | Yes | 2,827 (32.26%), 5,935 (67.74%) |
| **3** | **0.323409** | **0.843775** | **466,702.92** | **124,467.04** | **−7.093855** | **22,612,649.79** | **1.011** | **35** | **Yes** | 4,901 (55.93%), 2,435 (27.79%), 1,426 (16.27%) |
| 4 | 0.274334 | 1.570688 | 462,348.37 | 123,033.53 | −7.008944 | 18,357,521.37 | 1.248 | 38 | Yes | 414 (4.72%), 1,744 (19.90%), 1,963 (22.40%), 4,641 (52.97%) |
| 5 | 0.243840 | 1.778438 | 457,518.80 | 121,935.16 | −6.943157 | 19,280,172.04 | 1.930 | 48 | Yes | 109 (1.24%), 1,076 (12.28%), 1,547 (17.66%), 2,943 (33.59%), 3,087 (35.23%) |
| 6 | 0.263433 | 2.658386 | 454,740.75 | 121,252.62 | −6.901101 | 14,902,110.48 | 2.053 | 49 | Yes | 1,724 (19.68%), 982 (11.21%), 408 (4.66%), 2,838 (32.39%), 2,692 (30.72%), 118 (1.35%) |
| 7 | 0.243344 | 8.616180 | 453,272.91 | 120,942.95 | −6.880321 | 14,768,072.04 | 2.419 | 52 | Yes | 85 (0.97%), 892 (10.18%), 314 (3.58%), 2,723 (31.08%), 2,200 (25.11%), 1,027 (11.72%), 1,521 (17.36%) |
| 8 | 0.197908 | 2.861399 | 452,450.43 | 120,778.00 | −6.867800 | 11,313,610.58 | 3.064 | 60 | Yes | 905 (10.33%), 803 (9.16%), 394 (4.50%), 2,381 (27.17%), 82 (0.94%), 1,945 (22.20%), 2,032 (23.19%), 220 (2.51%) |

### Plots and interpretation

The dashed line and enlarged markers identify the original three-component
configuration.

- [Silhouette](../outputs/clustering/gmm_component_search/silhouette.png).
  K=2 has the highest score. The general decline as K increases indicates
  weaker separation under raw Euclidean distances.
- [Davies–Bouldin](../outputs/clustering/gmm_component_search/davies_bouldin.png).
  K=2 has the lowest score. The sharp rise at K=7 shows that the worst
  spread-to-separation ratios were much larger on average.
- [Training and validation BIC](../outputs/clustering/gmm_component_search/bic.png).
  Both decline across the tested range. Read each series across K because
  the two splits have different numbers of observations.
- [Validation average log-likelihood](../outputs/clustering/gmm_component_search/log_likelihood.png).
  Validation fit improves throughout the range, with smaller gains as K
  approaches 8.
- [Validation inertia](../outputs/clustering/gmm_component_search/inertia.png).
  Inertia generally falls but rises from K=4 to K=5. The curve has no clear,
  unique elbow in this run.

### Observations and limitations

K=2 gives the strongest measured geometric separation. K=8 fits validation
density best in this range and assigns only 82 bookings to its smallest
component. The K=3 refit reproduces the original baseline metrics and counts,
with a smallest validation group of 1,426 bookings. These criteria point to
different choices, so the final component count remains open for review.

The sweep covers one chronological validation window and one initialization
per K. EM can converge to a local optimum, so convergence alone does not
establish stability. Booking durations are integer-valued, whereas the
mixture uses continuous Gaussian densities. A later reviewed experiment
could assess assignment stability across seeds and time windows, check
whether the smallest components form interpretable booking profiles, and
test the distance-scale sensitivity as a separate controlled change.

## Step 3. Effect of feature standardization

### Motivation and training distributions

Step 2 found the strongest raw-space silhouette and Davies–Bouldin scores
at K=2 and the strongest likelihood and BIC at K=8. There was no clear
inertia elbow. This step tests whether the geometric result reflects the
different feature scales, whether changing the space used for fitting
changes the assignments, and whether either change shifts the preferred K
for a given criterion.

| Training feature | Minimum | Maximum | Mean | Median | Sample standard deviation | Skewness |
|---|---:|---:|---:|---:|---:|---:|
| LeadTime | 0 | 626 | 68.360354 | 43 | 74.822860 | 1.607408 |
| TotalNights | 0 | 48 | 3.076395 | 3 | 2.059355 | 3.446137 |

The descriptive standard deviations use the sample denominator n − 1.
Skewness is the bias-adjusted sample coefficient. Both features are
right-skewed, with stronger skewness for stay duration. The standard
deviation of lead time is about 36.3 times larger. Two per-feature
differences of one standard deviation each would contribute roughly
1,320 times more squared distance from lead time than stay duration in
raw space. Standardization gives equal Euclidean weight to a one-standard-
deviation change in either feature. It preserves each feature's skewness.

### StandardScaler and data isolation

For feature j, the scaler estimates its mean μⱼ and population standard
deviation σⱼ from the training rows, then computes zⱼ = (xⱼ − μⱼ) / σⱼ.
It uses n as the variance denominator, so the scales (74.821733 days and
2.059324 nights) differ slightly from the sample standard deviations above.
The same fitted scaler transforms training rows, validation rows, and the
raw-trained Gaussian means. The inverse xⱼ = μⱼ + σⱼzⱼ returns the
standardized-trained Gaussian means to days and nights.

The eligible data are the same 33,209 training bookings and 8,762
validation bookings. The date-filtered loader excludes the reserved
period's feature values before conversion. The scaler and the GMMs fit
training rows only. Validation supplies predictions and evaluation.
The reserved period was accessed during earlier exploratory work, as noted
above, and was excluded from Step 3.

### Method and fair metric comparison

We refreshed the raw fits and fit a separate standardized model for each
K from 2 to 8. Both representations use the fixed full-covariance
configuration, seed 42, one initialization, and a 100-iteration cap. Each
model predicts in its own training representation. Both sets of hard
assignments are then scored with silhouette and Davies–Bouldin on the same
standardized validation matrix. Inertia uses that matrix and the assigned
Gaussian means in standardized coordinates for both models. It remains a
supplementary Euclidean measure because GMM maximizes likelihood.

Density comparisons use original feature units. Let J = Σⱼ log(σⱼ).
The transformation has absolute Jacobian determinant exp(−J), so the
raw-unit log density of a standardized model is log p(z) − J. Its
raw-unit BIC is therefore BIC(z) + 2nJ, using the corresponding split size
n. The raw fits require zero correction. The results CSV includes native
and corrected values. Direct comparisons use the corrected columns, and
within-representation K rankings are unchanged by the constant offset
for a given split.

### Results

Each cell below shows **raw-trained / standardized-trained**. Both
representations converged for every K. Training time measures the fit
alone and is recorded for all 14 fits in the results CSV.

| K | Silhouette | Davies–Bouldin | Inertia | Training BIC | Validation BIC | Validation mean log-likelihood | EM iterations |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 2 | 0.4142 / 0.4225 | 1.2275 / 1.2259 | 12,985.02 / 12,990.75 | 479,297.66 / 495,402.04 | 127,311.84 / 131,605.51 | −7.2593 / −7.5043 | 9 / 8 |
| 3 | 0.1999 / 0.3400 | 1.4017 / 1.0569 | 11,958.56 / 10,927.32 | 466,702.92 / 488,210.61 | 124,467.04 / 129,863.45 | −7.0939 / −7.4018 | 35 / 19 |
| 4 | 0.2305 / 0.2248 | 1.0478 / 0.9800 | 9,059.77 / 9,608.67 | 462,348.37 / 476,860.63 | 123,033.53 / 126,966.54 | −7.0089 / −7.2334 | 38 / 28 |
| 5 | 0.1882 / 0.2545 | 1.1599 / 0.8735 | 8,806.20 / 7,318.08 | 457,518.80 / 475,476.91 | 121,935.16 / 126,612.11 | −6.9432 / −7.2100 | 48 / 27 |
| 6 | 0.1758 / 0.2434 | 1.2159 / 0.9947 | 7,863.33 / 6,313.09 | 454,740.75 / 472,035.53 | 121,252.62 / 125,787.21 | −6.9011 / −7.1599 | 49 / 28 |
| 7 | 0.1583 / 0.2222 | 1.2782 / 1.6012 | 6,585.98 / 6,688.85 | 453,272.91 / 471,226.93 | 120,942.95 / 125,689.52 | −6.8803 / −7.1512 | 52 / 44 |
| 8 | 0.1417 / 0.2724 | 1.3630 / 1.1532 | 6,170.04 / 6,282.79 | 452,450.43 / 414,889.73 | 120,778.00 / 113,936.08 | −6.8678 / −6.4774 | 60 / 31 |

- [Comparison figure](../outputs/clustering/gmm_standardization/comparison.png)
  shows the six metric curves on common scales. The dashed line marks K=3.
- [Results CSV](../outputs/clustering/gmm_standardization/results.csv)
  records the full-precision metrics, both forms of the density scores, fit
  time, convergence status, and EM iterations.
- [Cluster profiles CSV](../outputs/clustering/gmm_standardization/cluster_profiles.csv)
  gives every cluster's validation count, share, and feature medians, plus
  the fitted means, marginal standard deviations, and mixture weights.
  Means and standard deviations are in days and nights. Component IDs are
  local to each fit.
- [Training distributions CSV](../outputs/clustering/gmm_standardization/training_distributions.csv)
  records the descriptive statistics and fitted scaler parameters.

### Observations and limitations

- **Silhouette still favors K=2.** Davies–Bouldin's minimum moves from K=2
  in Step 2's raw evaluation space to K=4 when the raw-trained assignments
  are scored in the shared standardized space. Standardizing model fitting
  as well shifts that minimum to K=5. This shows that the evaluation
  geometry and fitting representation can both affect the ranking.
- **Density metrics still favor K=8** within both representations.
  Corrected density metrics favor raw-trained fits at K=2 through K=7 and
  the standardized-trained fit at K=8. At standardized K=8, one Gaussian
  has a mean of 1.000 nights and a fitted standard deviation of about 0.002
  nights, with 1,398 validation assignments (16.0%). This near-point mass
  on an integer-valued feature can raise continuous density substantially.
  Higher likelihood here provides limited evidence of a better booking
  segmentation.
- **The lowest inertia is at raw-trained K=8** in the shared standardized
  space. The standardized-fit curve rises at K=7. Its inertia at K=8 is
  close to K=6, and there is no single clear elbow.
- At standardized K=3 the learned means, in days and nights, are
  (89.14, 6.58), (19.17, 2.34), and (122.13, 3.26). The corresponding
  validation groups have 455 (5.2%), 4,556 (52.0%), and 3,751 (42.8%)
  bookings. This shows how standardization changes the interpretation of
  the three-component reference, including a small longer-stay group.

Full-covariance Gaussian mixtures can represent the same density under
an invertible affine transformation when their parameters are mapped
accordingly. In these finite fits, standardization can change the
distance-based initialization and the original-unit effect of the fixed
covariance regularizer. EM can therefore reach different solutions.
This single-seed, single-period comparison does not establish stability.
The final model remains open for review.

## Step 4. Covariance regularization

### Motivation

Step 3's standardized K=8 fit assigned 1,398 validation bookings to a
component centered at one night with a standard deviation of about
0.002 nights. A Gaussian that narrow can put unusually high continuous
density on an integer-valued stay length. This step tests whether
broadening the component changes assignments, geometric separation, and
held-out density fit.

### Search and methodology

The grid contains 20 fresh fits. K is 2, 3, 5, or 8 and `reg_covar` is
0.000001, 0.0001, 0.001, 0.01, or 0.1. Every fit uses the same full
covariance, seed 42, one initialization, and 100-iteration limit. The
default-sized regularization, 0.000001, provides a reference within each K.

The loader uses 33,209 arrivals before 2017 for training and 8,762
arrivals from January through April 2017 for validation. It excludes
reserved-period feature values. One scaler is fit on the training
`LeadTime` and `TotalNights` columns and applied to both splits.
Models are fitted on the standardized training data only. Validation
metrics and profiles use predictions from these fitted models.

For each Gaussian, EM computes a covariance Sₖ from its responsibility-
weighted squared deviations around its mean. With regularization λ, the
stored covariance is Sₖ + λI, where I is the identity matrix. This adds
λ to the diagonal in standardized units and raises every eigenvalue of
that update by λ. The smallest eigenvalue measures variance along the
tightest direction. Separately, the fitted stay-length standard deviation
is the square root of the stay-length diagonal entry, then multiplied by
the training scaler's nights scale to express it in nights. These measures
describe distinct properties of the component. The floor for the marginal
spread in nights is approximately 2.0593 × √λ.

Silhouette, Davies–Bouldin, and supplementary inertia use the shared
standardized space. Training and validation BIC and mean validation
log-likelihood are saved in native and original units using Step 3's
Jacobian correction. Original-unit values are used for reporting.
Hard assignment counts, cluster means and spreads in days and nights,
and the share of exact one-night bookings are saved for every component.
The diagnostic figure tracks the component with the smallest fitted
stay-length standard deviation within each fit. Its component ID, mean,
count, and one-night share can change between fits.

The adjusted Rand index (ARI) compares validation assignments with the
0.000001 fit at the same K, allowing for component-label permutations.
An ARI of 1 indicates the same grouping, and a value near 0 indicates
chance-level agreement. This measures sensitivity to regularization on
the fixed validation set. Stability across random seeds, resamples, and
time windows is outside this single-seed comparison.

### Results

All 20 fits converged. BIC and mean log-likelihood below are in original
feature units. Silhouette, Davies-Bouldin, inertia, and the covariance
eigenvalues use the standardized space. Fit times are single-run wall-clock
measurements. Component-level results are in the linked CSV.

| K | reg_covar | Silhouette | Davies-Bouldin | Training BIC | Validation BIC | Mean validation log-likelihood | Validation inertia | Minimum eigenvalue | ARI vs. default | EM steps | Fit (s) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 2 | 0.000001 | 0.4225 | 1.2259 | 495,402.04 | 131,605.51 | -7.5043 | 12,990.75 | 0.122158 | 1.0000 | 8 | 0.286 |
| 2 | 0.000100 | 0.4225 | 1.2259 | 495,405.10 | 131,604.61 | -7.5043 | 12,989.84 | 0.122467 | 1.0000 | 8 | 0.199 |
| 2 | 0.001000 | 0.4269 | 1.2263 | 495,481.94 | 131,583.29 | -7.5030 | 12,973.74 | 0.128696 | 0.9754 | 7 | 0.165 |
| 2 | 0.010000 | 0.4429 | 1.2331 | 495,887.49 | 131,553.05 | -7.5013 | 12,962.12 | 0.158373 | 0.8802 | 5 | 0.115 |
| 2 | 0.100000 | 0.5323 | 1.2822 | 500,948.30 | 132,330.42 | -7.5457 | 13,571.91 | 0.394232 | 0.3969 | 15 | 0.311 |
| 3 | 0.000001 | 0.3400 | 1.0569 | 488,210.61 | 129,863.45 | -7.4018 | 10,927.32 | 0.0521253 | 1.0000 | 19 | 0.469 |
| 3 | 0.000100 | 0.3414 | 1.0559 | 488,218.54 | 129,861.72 | -7.4017 | 10,912.02 | 0.0525844 | 0.9904 | 19 | 0.473 |
| 3 | 0.001000 | 0.3477 | 1.0504 | 488,291.84 | 129,846.38 | -7.4008 | 10,831.39 | 0.0566741 | 0.9552 | 19 | 0.443 |
| 3 | 0.010000 | 0.3957 | 1.0027 | 489,113.79 | 129,756.45 | -7.3957 | 10,355.64 | 0.0934259 | 0.6862 | 18 | 0.425 |
| 3 | 0.100000 | 0.5056 | 0.7910 | 496,017.72 | 130,884.57 | -7.4601 | 10,565.72 | 0.317845 | 0.2045 | 8 | 0.205 |
| 5 | 0.000001 | 0.2545 | 0.8735 | 475,476.91 | 126,612.11 | -7.2100 | 7,318.08 | 0.00188981 | 1.0000 | 27 | 0.923 |
| 5 | 0.000100 | 0.2639 | 0.8697 | 475,703.56 | 126,629.87 | -7.2111 | 7,242.98 | 0.00259337 | 0.9439 | 25 | 0.844 |
| 5 | 0.001000 | 0.2921 | 0.8556 | 476,558.75 | 126,760.18 | -7.2185 | 7,022.92 | 0.00589368 | 0.8440 | 22 | 0.685 |
| 5 | 0.010000 | 0.3353 | 0.8714 | 480,608.94 | 127,503.34 | -7.2609 | 6,534.38 | 0.0303757 | 0.4790 | 17 | 0.612 |
| 5 | 0.100000 | 0.3822 | 0.8528 | 492,403.19 | 130,237.36 | -7.4169 | 6,325.93 | 0.215235 | 0.2546 | 4 | 0.202 |
| 8 | 0.000001 | 0.2724 | 1.1532 | 414,889.73 | 113,936.08 | -6.4774 | 6,282.79 | 1e-06 | 1.0000 | 31 | 1.459 |
| 8 | 0.000100 | 0.2861 | 1.0690 | 444,752.22 | 119,943.32 | -6.8202 | 5,372.38 | 0.0001 | 0.9030 | 32 | 1.544 |
| 8 | 0.001000 | 0.2863 | 0.9315 | 457,980.15 | 122,698.43 | -6.9774 | 4,960.93 | 0.001 | 0.7913 | 32 | 1.503 |
| 8 | 0.010000 | 0.2974 | 0.9632 | 472,483.62 | 125,734.22 | -7.1506 | 4,889.50 | 0.010011 | 0.4332 | 20 | 0.911 |
| 8 | 0.100000 | 0.3437 | 0.9726 | 493,101.07 | 130,261.86 | -7.4090 | 7,956.36 | 0.239202 | 0.1837 | 20 | 0.891 |

### What happened to the K=8 one-night Gaussian?

The table tracks the narrowest fitted stay-length component at each level.
The component at 0.1 is a different group. The validation data contain
1,440 one-night bookings overall.

| reg_covar | Mean nights | Fitted SD (nights) | Assigned bookings | One-night bookings | One-night share | Validation ARI vs. default |
|---:|---:|---:|---:|---:|---:|---:|
| 0.000001 | 1.0000 | 0.0021 | 1,398 | 1,398 | 100.0% | 1.000 |
| 0.000100 | 1.0000 | 0.0206 | 1,287 | 1,287 | 100.0% | 0.903 |
| 0.001000 | 1.0000 | 0.0651 | 1,176 | 1,176 | 100.0% | 0.791 |
| 0.010000 | 1.0000 | 0.2060 | 1,164 | 1,164 | 100.0% | 0.433 |
| 0.100000 | 2.8107 | 1.3249 | 77 | 26 | 33.8% | 0.184 |

Through 0.01, the one-night component broadened about 100-fold but still
contained only exact one-night stays. At 0.1, every K=8 component had
stay-length spread of at least 1.325 nights, and the highest one-night
share across its clusters was 33.8%. The minimum standardized covariance
eigenvalue rose from 0.000001 to 0.2392.

### Interpretation and limitations

- **There is a geometry-versus-density trade-off.** For K=8, raising
  regularization to 0.01 improved silhouette from 0.2724 to 0.2974,
  lowered Davies–Bouldin from 1.1532 to 0.9632, and reduced inertia from
  6,282.79 to 4,889.50. Validation mean log-likelihood fell from −6.4774
  to −7.1506. This supports the concern that the narrow Gaussian helped
  the continuous density score. The sweep changes the entire mixture,
  so it cannot isolate how much of the density change came from one
  component.
- **Broader components do not guarantee more stable assignments.** At
  0.1, ARI versus the default ranged from 0.184 to 0.397 across K. K=2
  and K=3 retained more agreement than K=5 and K=8 at 0.01. The
  assignment comparisons establish sensitivity to the penalty at
  seed 42. They do not establish stability across seeds or samples.
- **Different metrics continue to favor different configurations.**
  In this grid the highest silhouette was 0.5323 at K=2 and 0.1, the
  lowest Davies–Bouldin was 0.7910 at K=3 and 0.1, and the lowest inertia
  was 4,889.50 at K=8 and 0.01. The default K=8 fit retained the
  strongest density scores. Even after the one-night Gaussian
  disappeared, K=8 at 0.1 had a group of only 59 validation bookings
  (0.67%). The two booking features and one validation window give
  limited evidence about broader customer segments. The final model
  remains open for review.

- [Metrics plot](../outputs/clustering/gmm_regularization/metrics.png)
  compares the fit and geometric scores.
- [Diagnostics plot](../outputs/clustering/gmm_regularization/diagnostics.png)
  shows the minimum eigenvalue, narrowest fitted spread, one-night share,
  and assignment agreement.
- [Results CSV](../outputs/clustering/gmm_regularization/results.csv)
  contains all 20 fits, native and corrected density scores, convergence,
  and fit diagnostics.
- [Cluster profiles CSV](../outputs/clustering/gmm_regularization/cluster_profiles.csv)
  contains all 90 components, their validation counts and shares, one-night
  counts and shares, learned means and marginal standard deviations in
  original units, mixture weights, and standardized covariance eigenvalues.

## Step 5. Candidate feature investigation

### Scope and decision carried forward from Step 4

Step 4 showed why likelihood alone is insufficient for choosing booking
segments. At K=8 the one-night component widened from 0.0021 nights at
default regularization to 0.2060 nights at 0.01 while keeping a 100%
one-night validation share. It disappeared at 0.1, where the agreement
with the default assignments fell to ARI 0.184. Adding highly discrete
features could create the same kind of narrow component in another
dimension. Step 5 therefore profiles potential inputs before any new fit.

The analysis uses **33,209 cleaned bookings with scheduled arrivals before
2017**. The reader checks the arrival year before extracting candidate
values. Validation and reserved-period values are excluded. Nominal labels
have surrounding whitespace trimmed, with named codes such as `Undefined`
kept as observed values. No GMM, scaler, encoder, or PCA was fitted in this
step. The results describe booking records, with each row weighted equally.

### Counts, binary flags, and engineered totals

Every candidate has **zero missing values** in this cleaned training slice.
That describes the cleaned file. The repository cleaning code imputes
missing children counts and removes zero-guest bookings. All numeric
candidates represent integer-valued counts or a binary flag, even when
stored as floating-point values in the cleaned table. Frequencies and
percentages use observed bookings as the denominator.

| Feature | Data type | Unique | Zeros | Observed range | Median | Skewness | Distribution and tail |
|---|---|---:|---:|---|---:|---:|---|
| LeadTime | Days, count | 407 | 6.21% | 0–626 | 43 | 1.61 | 95th percentile 220 days. 1,283 above the 238.5-day upper IQR fence. |
| TotalNights | Nights, count | 34 | 0.55% | 0–48 | 3 | 3.45 | 83.7% stay 1–4 nights. 699 above the 7-night upper fence. |
| Adults | People, count | 5 | 0.48% | 0–4 | 2 | −0.27 | 70.56% have two adults. 160 have zero adults but still have guests. |
| Children | People, count | 4 | 91.15% | 0–3 | 0 | 3.55 | 5.09% have one child and 3.69% have two. Only 23 have three. |
| Babies | People, count | 5 | 99.22% | 0–10 | 0 | 38.64 | 252 have one and four have two. Two unusual records list nine and ten. |
| TotalGuests | People, engineered count | 7 | 0.00% | 1–12 | 2 | 0.82 | 20.79% solo, 63.03% two, 12.78% three, 3.29% four. Only two records exceed five. |
| IsRepeatedGuest | Binary 0/1 | 2 | 96.76% | 0–1 | 0 | 5.28 | 1,076 bookings have value 1. Skewness here reflects class imbalance. |
| PreviousBookingsNotCanceled | History count | 59 | 97.14% | 0–58 | 0 | 17.51 | Only 950 bookings have a positive count. The 99th percentile is 5. |
| PreviousCancellations | History count | 10 | 97.03% | 0–21 | 0 | 21.28 | Only 987 bookings have a positive count. Among these, 835 have exactly one. |

The fences are Q1 − 1.5 × IQR and Q3 + 1.5 × IQR. Counts beyond a fence
flag tails for review. The other count features have IQR zero, so the
report uses exact frequencies and tail quantiles instead of calling
every nonmodal value an outlier. Review zero-night stays and the extreme
baby counts against booking records before making any exclusion rule.

| Feature | Segmentation value and overlap | Availability and recommendation |
|---|---|---|
| LeadTime | Planning horizon. Spearman correlation with TotalNights is only 0.330, so the two describe different behaviors. | Keep as a numeric input with training-fitted standardization in future comparisons. Its right tail can influence fits. At booking creation, use the then-scheduled arrival date. |
| TotalNights | Planned trip length. Directly combines weekday and weekend stay counts, so including all three would duplicate information. | Keep with training-only standardization. Use planned nights at the chosen cutoff. The discrete one-night peak remains a known Gaussian fit risk. |
| Adults | Distinguishes solo, pair, and larger adult bookings. Strongly overlaps TotalGuests. | Keep as a profile field for the proposed subsets. Its five levels and large two-adult spike could dominate a Gaussian. Use the recorded party at the chosen cutoff. |
| Children | Identifies bookings with children. Adds composition information for parties of the same size. | Prefer a children-or-babies flag for a targeted composition comparison or descriptive profiling. A standalone count has a large zero spike. Use the party snapshot at the chosen cutoff. |
| Babies | Can inform cot or infant services. Overlaps the family signal from Children and contributes to TotalGuests. | Keep exact counts for profiling and quality checks. Consider a combined flag with Children. The 99.22% zero share and extreme values make the raw count a poor first Gaussian input. Use the chosen party snapshot. |
| TotalGuests | Captures party size with one feature. Equals Adults + Children + Babies exactly. | Test as the sole size count with training-only scaling and covariance diagnostics. Never include it alongside all three constituents, which creates exact linear dependence. Compute it from the same party snapshot. |
| IsRepeatedGuest | Loyalty or account-history signal. Spearman correlation with PreviousBookingsNotCanceled is 0.832. | Profile first. Preserve its binary meaning. Confirm it is determined from the customer profile as of booking. A rare 1 level can attract a narrow Gaussian. |
| PreviousBookingsNotCanceled | Depth of prior noncanceled booking history. Overlaps IsRepeatedGuest but can distinguish frequent bookers. | Profile first. For a later history experiment, consider a no-history indicator plus a separately handled positive count. Verify earlier outcomes were known at the cutoff. |
| PreviousCancellations | History of cancellations, distinct from the current booking's outcome. It is mostly zero and overlaps the other history fields modestly. | Profile first and distinguish a positive-count tail from the zero mass. Verify both the earlier bookings and their cancellation events predate the cutoff. Exclude the current booking outcome. |

### Nominal categories

Nominal values have no natural numerical order, so zero rates, skewness,
and numeric outliers do not apply. Frequency and rarity describe their
distributions. A rare level can still act like an outlier if encoded as a
dummy column.

| Feature | Unique | Distribution | Segmentation value, overlap, and recommended treatment |
|---|---:|---|---|
| MarketSegment | 8 | Online TA 62.10%, Offline TA/TO 16.03%, Direct 10.02%, Groups 5.41%, Corporate 4.97%, Complementary 1.10%, Aviation 0.36%, Undefined 0.01%. | Acquisition and market context. Strong overlap with DistributionChannel. Profile first. If a later acquisition-focused comparison uses one of the two, prefer MarketSegment for its added detail. Verify the segment was assigned by the scoring cutoff. |
| CustomerType | 4 | Transient 78.64%, Transient-Party 16.49%, Contract 4.32%, Group 0.55%. | Booking relationship and contracting context. Overlaps MarketSegment moderately (Cramér's V 0.303), but captures a different concept from headcount. Profile first. Verify linked-booking and contract status at the cutoff. |
| DepositType | 3 | No Deposit 98.31%, Non Refund 1.68%, Refundable 0.02%. | Payment behavior among a small minority. Its largest nominal association here is with MarketSegment (V 0.223). Exclude from booking-time feature sets. The source derives it from payments through arrival or cancellation, which may occur after scoring. |
| Meal | 4 | BB 80.33%, SC 14.50%, HB 5.15%, FB 0.02%. | Meal-package preferences. Mild overlap with MarketSegment (V 0.196). Profile first. For a later meal-focused analysis use nominal coding or a domain-approved meal-included grouping. Use the meal selected by the cutoff. |
| ReservedRoomType | 7 | A 72.98%, D 18.74%, F 3.24%, B 2.43%, E 1.84%, G 0.74%, C 0.04%. | Room preference and inventory context. No strong nominal overlap in this set (maximum V 0.152). Keep letter codes nominal and profile first. Use the room reserved at scoring time. The room eventually assigned can reflect later operations. |
| DistributionChannel | 5 | TA/TO 82.88%, Direct 11.18%, Corporate 5.63%, GDS 0.30%, Undefined 0.01%. | Sales route. Strong overlap with MarketSegment (V 0.746). Profile as an alternative to MarketSegment. Verify it reflects the channel available at scoring time. |

MarketSegment and DistributionChannel are related but have different
detail. For example, 20,509 of 20,624 Online TA bookings use the TA/TO
channel, and 3,301 of 3,327 Direct market bookings use the Direct channel.
Cramér's V measures association on a 0–1 scale. It does not establish
that either column fully determines the other.

If a later review approves nominal inputs, use a training-fitted one-hot
encoder with a clear rare-level and unknown-level policy. Avoid arbitrary
integer codes that imply distances between categories. A complete one-hot
block sums to one and is linearly dependent, so a Gaussian sensitivity
comparison would need to address that dependency as well as sparse binary
spikes. Keeping categories as profiling fields preserves their information
without creating those extra Gaussian dimensions.

### Does TotalGuests replace its parts?

- Adults and TotalGuests match on **30,062 bookings (90.52%)**. Their
  Spearman correlation is **0.863**. One size count is enough when the
  business question is how many people are on the booking.
- At the same headcount, composition can differ. Only **1.20%** of
  two-person bookings include a child or baby, compared with **41.92%**
  of three-person bookings and **98.45%** of four-person bookings. The
  three-person group is the clearest example where total size loses
  information about party composition.
- An exploratory `HasMinor` flag can preserve that distinction using
  `(Children + Babies) > 0` when both counts are known. It would be
  positive in **3,147 bookings (9.48%)**. That imbalance still makes it
  risky as a Gaussian input. Compare against the same flag used only
  for profiling.

### Recommended subsets for review

1. **Planning, stay length, and party size** (`LeadTime`, `TotalNights`,
   `TotalGuests`). Tests whether knowing headcount adds useful information
   to planning horizon and length of stay. Keep the constituent party
   counts out of the fit and report them as profiles. Watch for clusters
   that simply reproduce the one-, two-, and three-person peaks.
2. **Planning, stay length, size, and composition** (`LeadTime`,
   `TotalNights`, `TotalGuests`, `HasMinor`). Adds one interpretable
   distinction to subset 1. It can distinguish three adults from two
   adults with a child. Use it as a guarded comparison and check whether
   the binary flag drives a narrow component. Retain subset 1 with
   `HasMinor` as a profile-only reference.

Both subsets exclude the separate Adults, Children, and Babies counts
from fitting because headcount already summarizes size and the flag is
the targeted composition alternative. Keep loyalty and booking history as
profiles because the flags and raw counts are sparse and partly redundant.
Leave market, channel, customer type, meals, and room in the profiles so
that the first comparison isolates party information. Exclude DepositType
from booking-time fitting because of its payment window. A later review
can decide whether a booking-channel question deserves its own experiment.

### Timing, limitations, and artifacts

The dataset authors describe values reconstructed from the change log
near arrival where available, and DepositType derived from payments before
arrival or cancellation. A retrospective booking snapshot may therefore
contain information unavailable when the reservation was first entered.
For operational segmentation, define the scoring instant, reconstruct
inputs as of that instant, verify prior-history event dates, and exclude
current cancellation and final status. The arrival-based split is retained
here. It does not establish when each row's values first became available.
The source describes bookings from one city hotel and these statistics
summarize only its cleaned training slice.
[Antonio, Almeida, and Nunes, Hotel booking demand datasets, Table 1 and methods](https://doi.org/10.1016/j.dib.2018.11.126)

Standardization changes units, but the one-night, two-guest, and zero
spikes remain. Log transforms can compress positive tails in a future
comparison, but leave all zeros tied. Neither a high likelihood nor a
strong frequency peak alone establishes useful customer segments.

- [Numerical distributions](../outputs/clustering/gmm_feature_selection/numerical_distributions.png)
  use a log count axis to make rare values visible.
- [Categorical frequencies](../outputs/clustering/gmm_feature_selection/categorical_frequencies.png)
  show the observed shares, including rare named levels.
- [Numerical correlation plot](../outputs/clustering/gmm_feature_selection/numerical_correlation.png)
  uses Spearman rank correlation, which is appropriate for skewed counts
  and flags. Correlation does not prove redundancy on its own.
- [Feature summary](../outputs/clustering/gmm_feature_selection/feature_summary.csv),
  [complete frequencies](../outputs/clustering/gmm_feature_selection/feature_frequencies.csv),
  [correlation matrix](../outputs/clustering/gmm_feature_selection/spearman_correlation.csv),
  [party composition](../outputs/clustering/gmm_feature_selection/party_composition.csv),
  and [categorical associations](../outputs/clustering/gmm_feature_selection/categorical_associations.csv)
  contain the underlying results.

## Step 6. Controlled feature subset comparison

### Motivation and design

Step 5 showed that one guest total can replace separate headcounts for
some purposes but leaves out composition. This step tests whether that
one extra input reveals useful groups beyond lead time and stay length.
Subset A uses `LeadTime` and `TotalNights`. Subset B adds
`TotalGuests = Adults + Children + Babies`. If any party count is
missing, its total remains missing. `HasMinor` indicates whether there is
at least one child or baby when both counts are known.

Both subsets use the same 33,209 pre-2017 arrivals for training and 8,762
January through April 2017 arrivals for validation. Each subset's
`StandardScaler` is fitted only on its training columns. Both scalers
therefore use the same training means and scales for the two common
features. The sweep fits K = 2, 3, 5, and 8 separately for each subset.
Every fit uses full covariance, seed 42, one initialization, and a
100-iteration cap. Regularization is 0.01 throughout. It is a controlled
setting from Step 4, and the final regularization and model choices
remain open.

The reserved period is excluded before its feature values are extracted.
Only the listed subset columns reach the scaler and model. The separate
adult, child, and baby counts, `HasMinor`, `IsRepeatedGuest`,
`MarketSegment`, and `CustomerType` are used for validation profiles.
The earlier point-in-time limitations carry forward. Operational use
would require each field to reflect what was available at scoring time.

### Metrics and profiles

Each fitted GMM predicts on its own standardized validation inputs.
Silhouette and Davies–Bouldin are then calculated twice for the same
assignments. The primary comparison uses the common standardized
three-feature matrix. The diagnostic uses its two-feature counterpart
to show how the labels separate when guest counts are omitted from the
distance calculation. Compare A and B within each evaluation space.

Native training BIC and validation mean log-likelihood are based on the
standardized variables in each fit. Native validation inertia is the
sum of squared distances to the assigned Gaussian mean in that same
space. These metrics describe K within A or within B. The two densities
use different dimensions, and an extra coordinate adds another term
to the squared distances, so these columns do not provide apples-to-apples
comparisons between A and B. Inertia remains supplementary because EM
maximizes likelihood.

The profile table includes validation counts, shares, numeric means and
medians, and percentages for `HasMinor` and `IsRepeatedGuest`. A
separate table gives all observed levels of `MarketSegment` and
`CustomerType` by cluster. The learned means and marginal standard
deviations are in days, nights, or guests. Minimum covariance
eigenvalues are reported in the native standardized space. Subset A
has observed guest-count summaries but no fitted guest-count parameter.
One-night and two-guest counts and percentages help distinguish narrow
components from broader groups with similar average values. Cluster
IDs are local to each fit.

### Results

All eight fits converged. A reproduces the Step 4 results at 0.01 on the
two-feature metrics. Fit time measures the call to `fit()` only and
varies across runs.

| Subset | K | Common 3D silhouette | Common 3D Davies–Bouldin | Common 2D silhouette | Common 2D Davies–Bouldin | Min. standardized covariance eigenvalue | EM steps | Fit (s) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| A | 2 | 0.3196 | 1.5892 | 0.4429 | 1.2331 | 0.158373 | 5 | 0.194 |
| A | 3 | 0.2694 | 1.3510 | 0.3957 | 1.0027 | 0.093426 | 18 | 0.419 |
| A | 5 | 0.2119 | 1.3282 | 0.3353 | 0.8714 | 0.030376 | 17 | 0.568 |
| A | 8 | 0.1476 | 1.6229 | 0.2974 | 0.9632 | 0.010011 | 20 | 0.912 |
| B | 2 | 0.3223 | 1.6549 | 0.3950 | 1.3266 | 0.151892 | 5 | 0.124 |
| B | 3 | 0.2167 | 1.8455 | 0.2351 | 1.5512 | 0.076782 | 25 | 0.651 |
| B | 5 | 0.3493 | 1.1173 | −0.0605 | 8.4585 | 0.010000 | 11 | 0.454 |
| B | 8 | 0.3537 | 1.2841 | 0.0075 | 7.2579 | 0.010000 | 25 | 1.287 |

Native density and distance metrics are listed below for **within-subset
comparisons only**. In both subsets, K=8 has the lowest training BIC and
inertia and the highest validation mean log-likelihood among the tested
counts. These trends alone cannot distinguish useful booking behavior
from concentration at integer values.

| Subset | K | Native training BIC | Native validation mean log-likelihood | Native validation inertia |
|---|---:|---:|---:|---:|
| A | 2 | 161,307.75 | −2.4638 | 12,962.12 |
| A | 3 | 154,534.04 | −2.3582 | 10,355.64 |
| A | 5 | 146,029.19 | −2.2234 | 6,534.38 |
| A | 8 | 137,903.88 | −2.1131 | 4,889.50 |
| B | 2 | 254,450.25 | −3.8427 | 21,587.55 |
| B | 3 | 245,522.15 | −3.7072 | 19,591.39 |
| B | 5 | 164,841.08 | −2.4495 | 13,548.99 |
| B | 8 | 128,089.65 | −1.9398 | 10,486.10 |

### What adding TotalGuests changed

- **At K=2, the extra feature adds a useful profile distinction.** B's
  shared 3D silhouette is only slightly higher than A's (0.3223 versus
  0.3196), and its Davies–Bouldin is higher. B assigns 2,753 bookings to
  a group with a median lead time of 130 days and a 19.9% share of
  bookings with children or babies. The other group has a median of 28
  days and a 4.8% share. The fitted guest-count spreads are 0.785 and
  0.616 guests, well above the regularization floor. The profiles show
  a difference that a simple split by integer count would miss.
- **At K=5 and K=8, the better 3D geometry depends heavily on
  headcount.** Both common 3D measures improve compared with A at the
  same K. In the common 2D diagnostic, B's silhouette is near zero or
  negative and its Davies–Bouldin is much higher. At K=5, 5,374
  bookings (61.3% of validation) land in a component centered at
  exactly two guests with fitted SD 0.069 guests. All are two-guest
  bookings. At K=8, three components with the same mean and spread
  contain 5,564 two-guest bookings, or 99.6% of all 5,587 two-guest
  validation bookings. The 0.069 guest SD is at the floor implied by
  `reg_covar`. Seven of eight B components at K=8 have a guest-count
  spread at that floor.
- **Some groups have useful distinctions within a headcount.** B at K=8
  divides the two-guest bookings into groups with median lead times of
  29, 84, and 141 days. The 84-day group has a median stay of six nights,
  compared with three in the other two. The four-guest component is
  98.5% bookings with a child or baby. This provides descriptive
  information, although much of the partition follows party size and
  the family pattern already seen in Step 5.
- **The narrow direction moves from nights to guests.** A at K=8 has
  a component with 1,164 validation bookings, all one-night stays, and
  a fitted spread of 0.206 nights. No B component consists entirely of
  one-night stays. The largest such share in B is 49.5% in a solo-heavy
  group at K=8, and the narrowest fitted stay-length spread in that fit
  is about 1.00 night.

### Limitations and interpretation

TotalGuests adds information about booking composition, especially in
the lower-K fits and when interpreting groups within a headcount. The
high-K geometry and density gains also reflect narrow spikes at
integer party sizes. To justify using the feature for general
segmentation, the team would need a specific business use for those
groups and evidence of stability across fits. These results come from
one initialization and one validation window on bookings at one hotel.
The review leaves both the feature subset and the final model open.

- [Subset A 2D scatter](../outputs/clustering/gmm_feature_subsets/subset_a_2d.png)
  and [Subset B 3D scatter](../outputs/clustering/gmm_feature_subsets/subset_b_3d.png)
  show every tested K and mark the fitted Gaussian means.
- [Shared metric comparison](../outputs/clustering/gmm_feature_subsets/shared_metrics.png)
  contrasts both evaluation spaces.
  [Native metrics](../outputs/clustering/gmm_feature_subsets/native_metrics.png)
  show the trends across K within each subset.
- [Cluster profile heatmap](../outputs/clustering/gmm_feature_subsets/cluster_profiles.png)
  summarizes validation shares, including one-night, two-guest, minor,
  and repeat-guest shares.
- [Full metrics](../outputs/clustering/gmm_feature_subsets/results.csv),
  [numeric and binary profiles with fitted parameters](../outputs/clustering/gmm_feature_subsets/cluster_profiles.csv),
  and [categorical profiles](../outputs/clustering/gmm_feature_subsets/categorical_profiles.csv)
  contain the complete results.

## Step 7. Feature transformations

### Motivation and design

Step 6 found useful profile differences from adding `TotalGuests` at K=2.
At K=5 and K=8, many assignments instead followed exact headcounts. The
two-feature K=8 fit also isolated a one-night component. Step 7 tests
whether compressing the right tails of lead time and stay length changes
that behavior while keeping the existing feature subsets.

| Preprocessing | LeadTime | TotalNights | TotalGuests in B |
|---|---|---|---|
| Scaler only | Standardize | Standardize | Standardize |
| Log LeadTime | log1p, then standardize | Standardize | Standardize |
| Log LeadTime and TotalNights | log1p, then standardize | log1p, then standardize | Standardize |

Both subsets use the existing 33,209 pre-2017 training bookings and 8,762
January–April 2017 validation bookings. Reserved-period features are
excluded by the loader. Each scaler is fitted on its transformed
training inputs only. The same scaler is applied to validation. Both
log variants are deterministic and use only nonnegative inputs.
Only the specified subset columns reach the scaler or model. `HasMinor`,
the individual party counts, repeat status, market, and customer type
remain profile fields.

Each variant uses K=2, 3, 5, and 8, full covariance, `reg_covar=0.01`,
seed 42, one initialization, and a 100-iteration limit. The current
run reuses the eight scaler-only metrics and profile tables from Step 6
and fits 16 new models. If the Step 6 files are unavailable, the runner
regenerates the eight references in memory. The saved results identify
how each row was obtained. The runner checks the archived grid, penalty,
and split sizes, so use the archive only with the same dataset and split.

### Mathematical details and comparisons

`log1p(x) = log(1 + x)` preserves zeros. Its derivative, 1 / (1 + x),
shrinks equal raw increments more at larger x. Standardization by
itself preserves skewness and exact ties. Log1p changes tail spacing
but also preserves ties, so an exact one-night or two-person concentration
can persist. `TotalGuests` keeps its original spacing before scaling.

All assignments are evaluated for silhouette and Davies–Bouldin in
one reference space. Its coordinates are the three original features
standardized using training statistics. Native inertia sums squared
distances to the assigned component means in each fitted space.
Compare that inertia across K only within the same subset and
transformation.

For density comparisons within a subset, let sⱼ be the feature's fitted
scaler scale and let L be the logged features. For a booking x,

```text
correction(x) = sum_j log(s_j) + sum_{j in L} log(1 + x_j)
log density in original units = log density in fitted units - correction(x)
corrected training BIC = native training BIC + 2 * sum_training correction(x)
```

Validation average log-likelihood subtracts the mean validation
correction. The nonconstant term comes from the derivative of log1p.
Raw and corrected scores are saved. The corrected scores share units
only when the modeled variables also match, so compare A and B geometry
in the shared metric space and compare density only within A or within B.

The profile CSV keeps observed validation means, medians, and category
shares separate from fitted parameters. For an unscaled Gaussian in
log1p units with marginal mean m and variance v, the original-unit mean
is exp(m + v/2) − 1. Its original-unit standard deviation is
exp(m + v/2) × sqrt(exp(v) − 1). This accounts for the nonlinear inverse.
Unlogged variables use the usual inverse scaling. Covariance
eigenvalues are computed in each fit's native standardized space.
All Gaussian moments are continuous approximations to the recorded
booking counts.

### Training distribution changes

| Feature | Original skewness | After selected log1p | Original 99th percentile / maximum | After selected log1p 99th percentile / maximum |
|---|---:|---:|---:|---:|
| LeadTime | 1.6074 | −0.6864 | 316 / 626 days | 5.7589 / 6.4410 |
| TotalNights | 3.4461 | 0.1676 | 10 / 48 nights | 2.3979 / 3.8918 |
| TotalGuests | 0.8153 | 0.8153 | 4 / 12 guests | 4 / 12 guests (unchanged) |

The absolute skewness of both logged features declined. Lead time
became mildly left-skewed and still has a spike at same-day bookings.
Stay length became much more symmetric but still has visible gaps
between integer values. For example, a change from 100 to 110 days
has a smaller log-scale distance than a change from 10 to 20 days.
This reduces the leverage of the longest lead times before
standardization, while preserving ties.

### Results

All 24 configurations converged, including the eight archived references.
Silhouette and Davies-Bouldin use the common original-feature space.
BIC and likelihood are corrected to original units and are comparable
within a subset. Inertia and minimum covariance eigenvalues use
the native standardized space.

| Subset | K | Transformation | Silhouette | Davies-Bouldin | Native inertia | Corrected training BIC | Corrected validation mean log-likelihood | Minimum eigenvalue | EM steps |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|
| A | 2 | scaler-only | 0.3196 | 1.5892 | 12,962.12 | 495,887.49 | -7.5013 | 0.158373 | 5 |
| A | 2 | log-lead | 0.2853 | 1.7217 | 14,624.08 | 476,357.83 | -7.2269 | 0.292762 | 25 |
| A | 2 | log-lead-nights | 0.1411 | 1.9706 | 9,988.89 | 465,580.71 | -7.0649 | 0.279278 | 12 |
| A | 3 | scaler-only | 0.2694 | 1.3510 | 10,355.64 | 489,113.79 | -7.3957 | 0.0934259 | 18 |
| A | 3 | log-lead | 0.1446 | 1.5265 | 8,429.62 | 469,525.97 | -7.1030 | 0.271071 | 5 |
| A | 3 | log-lead-nights | 0.1330 | 1.7769 | 9,153.29 | 465,063.71 | -7.0543 | 0.248045 | 18 |
| A | 5 | scaler-only | 0.2119 | 1.3282 | 6,534.38 | 480,608.94 | -7.2609 | 0.0303757 | 17 |
| A | 5 | log-lead | 0.0888 | 1.9462 | 5,627.20 | 466,311.15 | -7.0543 | 0.178403 | 8 |
| A | 5 | log-lead-nights | 0.1019 | 2.9179 | 6,563.31 | 445,231.77 | -6.8160 | 0.01 | 14 |
| A | 8 | scaler-only | 0.1476 | 1.6229 | 4,889.50 | 472,483.62 | -7.1506 | 0.010011 | 20 |
| A | 8 | log-lead | 0.0624 | 2.3745 | 3,459.95 | 462,784.09 | -7.0132 | 0.0649156 | 14 |
| A | 8 | log-lead-nights | 0.0261 | 3.7902 | 5,567.69 | 441,732.67 | -6.7705 | 0.01 | 21 |
| B | 2 | scaler-only | 0.3223 | 1.6549 | 21,587.55 | 564,776.29 | -8.5150 | 0.151892 | 5 |
| B | 2 | log-lead | 0.2025 | 12.4908 | 25,867.30 | 493,104.29 | -7.4127 | 0.01 | 41 |
| B | 2 | log-lead-nights | 0.1574 | 2.0630 | 18,552.67 | 533,944.31 | -8.0805 | 0.269636 | 14 |
| B | 3 | scaler-only | 0.2167 | 1.8455 | 19,591.39 | 555,848.19 | -8.3795 | 0.0767822 | 25 |
| B | 3 | log-lead | 0.1600 | 1.6918 | 16,751.98 | 536,111.84 | -8.0836 | 0.243109 | 9 |
| B | 3 | log-lead-nights | 0.3347 | 1.3551 | 15,625.50 | 440,206.10 | -6.6864 | 0.01 | 14 |
| B | 5 | scaler-only | 0.3493 | 1.1173 | 13,548.99 | 475,167.12 | -7.1218 | 0.01 | 11 |
| B | 5 | log-lead | 0.1922 | 1.1996 | 11,488.47 | 441,217.48 | -6.6644 | 0.01 | 7 |
| B | 5 | log-lead-nights | 0.2002 | 1.4114 | 11,172.51 | 435,382.97 | -6.6032 | 0.01 | 10 |
| B | 8 | scaler-only | 0.3537 | 1.2841 | 10,486.10 | 438,415.70 | -6.6121 | 0.01 | 25 |
| B | 8 | log-lead | 0.1847 | 1.3017 | 9,209.52 | 436,699.21 | -6.5954 | 0.01 | 16 |
| B | 8 | log-lead-nights | 0.1317 | 1.3975 | 9,070.86 | 419,371.21 | -6.3266 | 0.01 | 16 |

### Interpretation and limitations

- **Better density fit did not consistently improve separation.** Logging
  both features at K=8 produced the strongest corrected training BIC
  and validation mean log-likelihood in each subset. For A at K=8,
  mean validation log-likelihood rose from −7.1506 to −6.7705, while
  silhouette fell from 0.1476 to 0.0261 and Davies–Bouldin rose from
  1.6229 to 3.7902. Across all four K values, the scaler-only A fit
  had stronger geometry than either transformed A fit.
- **Logging nights reinforced the one-night concentration in A.**
  Logging lead time only removed the pure one-night assignment at K=8,
  but still left a group of 720 bookings with a median lead time of
  one day and a 71.5% one-night share. Logging both features instead
  put all 1,440 one-night validation bookings into a pure one-night
  component at K=5 and K=8. Its fitted mean and SD were approximately
  1.002 and 0.088 nights, compared with 1.000 and 0.206 nights for the
  scaler-only K=8 component. None of the B variants created a pure
  one-night component at the tested K values.
- **Headcount concentration persisted in B.** At K=8, all three
  transformations assigned at least 5,558 of the 5,587 two-person
  bookings to clusters made up exclusively of two-person bookings.
  Logging both captured all 5,587 at K=3, K=5, and K=8. The narrowest
  fitted guest-count SD stayed near 0.069 people. The concentration CSV
  also counts components whose guest-count SD is within 1% above the
  theoretical floor, calculated as the training population SD of guest
  count times sqrt(0.01). At K=8 those counts were seven, five, and
  seven for scaler-only, lead-time log, and both logs, respectively.
- **A stronger geometry score can still reflect exact counts.** B at
  K=3 with both logs improved silhouette from 0.2167 to 0.3348 and
  Davies–Bouldin from 1.8455 to 1.3551 relative to scaler-only B at K=3.
  Its two-person group contained all 5,587 two-person bookings. The
  other groups were predominantly solo and larger parties, with median
  lead times of 14 and 57 days and median stays of two and three nights.
  Around 50.2% of the larger-party group included a minor. These
  profiles are interpretable, but part of the apparent separation is
  a headcount split.

This comparison uses one seed, one chronological validation period, and
one fixed regularization. Its continuous densities approximate integer
booking values. The inverse-transformed distributions are left
untruncated, so original-unit means and spreads can reflect long
modeled tails. Compare them with observed cluster medians. Neither
reduced skewness nor a stronger density score settles which groups
are useful or stable. The final transformation and model remain open
for review.

- [Training histograms](../outputs/clustering/gmm_feature_transformations/training_histograms.png)
  show the original and logged distributions.
- [Shared geometry plots](../outputs/clustering/gmm_feature_transformations/shared_metrics.png)
  and [corrected density plots](../outputs/clustering/gmm_feature_transformations/corrected_density.png)
  illustrate the differences between the two criteria.
- [Exact-count assignments](../outputs/clustering/gmm_feature_transformations/concentration.png)
  show how many validation bookings are in clusters with a 100%
  one-night or two-guest share.
- [Fit metrics](../outputs/clustering/gmm_feature_transformations/results.csv),
  [original-unit cluster profiles](../outputs/clustering/gmm_feature_transformations/cluster_profiles.csv),
  [categorical profiles](../outputs/clustering/gmm_feature_transformations/categorical_profiles.csv),
  [training distribution statistics](../outputs/clustering/gmm_feature_transformations/training_distributions.csv),
  and [concentration diagnostics](../outputs/clustering/gmm_feature_transformations/concentration.csv)
  contain the full results.

## Step 8. PCA for the three-feature GMM

### Motivation and setup

Step 7 reduced skewness with log1p, but the high-K groups still often
followed exact counts. At K=8, all three treatments of Subset B put at
least 5,558 of 5,587 two-guest bookings into pure two-guest clusters.
Logging both timing features also reinforced the one-night cluster
in Subset A. For Step 8, StandardScaler is the provisional preprocessing
choice. This step tests whether projecting the three-feature input onto
two directions changes the clusters. Model A and Model B below both
start from Step 6's **Subset B**. Model A keeps all three standardized
features. Model B fits on the first two principal components.

Both workflows use `LeadTime`, `TotalNights`, and `TotalGuests`.
The same loader supplies 33,209 pre-2017 arrivals for training and
8,762 January–April 2017 bookings for validation. It excludes
reserved-period feature values. The scaler fits only on training
features. PCA fits only on those standardized training values.
Validation uses the fitted training scaler and PCA directions.
`HasMinor`, the separate guest counts, repeat guest, market segment,
and customer type remain profile fields.

Every GMM uses K=2, 3, 5, or 8, full covariance, `reg_covar=0.01`,
seed 42, one initialization, and a 100-iteration cap. The Step 6
archive does not contain validation assignments or fitted model objects.
Model A was deterministically refit to recover the assignments for
the scatter plots. Its metrics were checked against the archive and
reused after matching. Wall-clock fit time is from the new run.

### What PCA learns and how the comparison works

PCA finds orthogonal directions of decreasing variance in the centered
standardized training matrix. This run uses a full singular value
decomposition and does not whiten. For a standardized booking vector
z, a component score is the dot product of z minus the training PCA
center with that component's direction. The signed coefficients in
the results table are unit-length axis loadings. Multiplying an entire
component by −1 reverses its orientation while preserving the same axis.

The explained variance ratio is each axis's variance divided by the
total across all three. The sum for PC1 and PC2 is the fraction of
**training variance** retained. It measures how much numerical variation
survives projection. Variance is a proxy and does not measure how much
segmentation information survived.

Both models predict in their own fitted space. Silhouette and
Davies–Bouldin evaluate both sets of assignments in the same
standardized original three-feature space. Native inertia uses
distances to the means in each model's fitted coordinates. Training BIC
and mean validation log-likelihood also use those native coordinates.
Compare these three native metrics across K **within a model family**.
Projection drops a dimension and cannot be reversed uniquely, so it
does not admit a change-of-variables correction that makes 2D density
scores comparable to 3D scores.

Cluster profiles summarize original validation bookings. Model B's
Gaussian means and marginal standard deviations are mapped back to
booking units on the retained plane. With retained loading rows W,
PC mean m and covariance C map to standardized mean Wᵀm plus the
PCA center and covariance WᵀCW. Inverse scaling restores days, nights,
and guests. The projection sets discarded PC3 variation to zero.
The back-projected fitted spreads should therefore be read separately
from the observed means and medians. Minimum covariance eigenvalues
and condition numbers are calculated in each model's native space.
They describe tight directions and the ratio of widest to tightest
variance without treating the rank-two back-projection as a full
three-feature density.

### Results

PC1 and PC2 retained **72.45% of standardized training variance**.
Dropping PC3 discarded **27.55%**. The variance is spread across all
three directions, so the reduction has a real cost.

| PC | Explained variance ratio | Cumulative variance | LeadTime loading | TotalNights loading | TotalGuests loading | Interpretation |
|---|---:|---:|---:|---:|---:|---|
| PC1 | 41.38% | 41.38% | 0.614 | 0.632 | 0.472 | Higher scores combine longer lead time, longer stays, and larger parties. Lead time and nights contribute most. |
| PC2 | 31.07% | 72.45% | −0.400 | −0.266 | 0.877 | Party size dominates. Higher scores favor more guests relative to lead time and stay length. |
| PC3 | 27.55% | 100.00% | −0.680 | 0.727 | −0.089 | Contrasts longer stays with longer lead times. It contains little party-size signal. This is the direction Model B drops. |

All eight GMMs converged. Silhouette and Davies–Bouldin below use the
shared three-feature validation matrix. The eigenvalue and condition
number describe the fitted covariance matrices in each model's own
coordinates. The reported extrema are across that fit's components.

| Model | K | Silhouette | Davies–Bouldin | Minimum eigenvalue | Maximum condition number | EM steps | Fit (s) |
|---|---:|---:|---:|---:|---:|---:|---:|
| A | 2 | 0.3223 | 1.6549 | 0.151892 | 5.41 | 5 | 0.340 |
| A | 3 | 0.2167 | 1.8455 | 0.076782 | 9.12 | 25 | 0.672 |
| A | 5 | 0.3493 | 1.1173 | 0.010000 | 85.11 | 11 | 0.570 |
| A | 8 | 0.3537 | 1.2841 | 0.010000 | 162.66 | 25 | 1.335 |
| B | 2 | 0.3247 | 1.6120 | 0.324532 | 1.96 | 6 | 0.128 |
| B | 3 | 0.3676 | 1.2660 | 0.310501 | 2.70 | 6 | 0.191 |
| B | 5 | 0.3590 | 1.7321 | 0.012407 | 49.10 | 8 | 0.357 |
| B | 8 | 0.3029 | 1.7418 | 0.011495 | 63.62 | 11 | 0.576 |

The following metrics use different spaces between A and B. Compare
K only within each letter. The smaller fit times are from a single run
and do not include fitting PCA or standardizing data.

| Model | K | Native validation inertia | Native training BIC | Native mean validation log-likelihood |
|---|---:|---:|---:|---:|
| A | 2 | 21,587.55 | 254,450.25 | −3.8427 |
| A | 3 | 19,591.39 | 245,522.15 | −3.7072 |
| A | 5 | 13,548.99 | 164,841.08 | −2.4495 |
| A | 8 | 10,486.10 | 128,089.65 | −1.9398 |
| B | 2 | 13,086.96 | 185,049.11 | −2.7533 |
| B | 3 | 8,744.26 | 183,453.88 | −2.7331 |
| B | 5 | 5,887.07 | 105,990.07 | −1.5631 |
| B | 8 | 4,128.52 | 90,174.53 | −1.3265 |

### What changed in the clusters

- **The clearest geometric improvement is at K=3.** PCA changed
  silhouette from 0.2167 to 0.3676 and Davies–Bouldin from 1.8455 to
  1.2660. It improved both slightly at K=2, yielded mixed scores at
  K=5, and worsened both at K=8. The two metrics favor different
  configurations across the entire grid.
- **The PCA K=3 profiles show useful differences beyond pure counts.**
  The 1,890-booking group has a median lead time of 144 days, compared
  with 27 days in the 5,450-booking group. Both groups have a median
  of two guests. The third group contains 1,422 bookings, has a median
  of three guests, and 50.1% include a child or baby. None of these
  clusters has a single exact guest or stay count.
- **PCA preserved most of the high-K headcount partition.** The number
  of bookings in pure two-guest clusters rose from 5,374 to 5,538 at
  K=5 and fell only from 5,564 to 5,550 at K=8. The latter is 99.3%
  of the 5,587 validation bookings for two guests. At K=8, 8,656
  bookings in A and 8,605 in B were in clusters confined to one exact
  guest count of any size. PC2 retains a large guest-count loading,
  and the same count bands remain visible in the projection.
- **Stay-length concentration did not change consistently.** Neither
  model forms a pure one-night cluster at the tested K values. At K=8,
  the highest one-night share falls from 49.5% to 38.6%, but it rises
  slightly at K=2. No fit forms a pure cluster at another stay length.

| Model B, K=3 cluster | Validation bookings | Share | Median lead time | Median nights | Median guests | Bookings with a minor |
|---|---:|---:|---:|---:|---:|---:|
| 0 | 1,890 | 21.6% | 144 days | 4 | 2 | 5.4% |
| 1 | 5,450 | 62.2% | 27 days | 3 | 2 | 0.4% |
| 2 | 1,422 | 16.2% | 52.5 days | 3 | 3 | 50.1% |

The two-PC fits had lower maximum covariance condition numbers in this
run. That is consistent with dropping a direction and does not show
that the assignments are more stable or less count-driven. PCA
maximizes training variance, not separation or booking usefulness.
The discarded timing contrast may matter to the hotel. This is one
chronological validation window and one initialization per fit. The
final preprocessing choice remains open.

- [Scree plot](../outputs/clustering/gmm_pca/scree.png) and
  [PCA directions CSV](../outputs/clustering/gmm_pca/pca_components.csv)
  show explained and cumulative variance and loadings.
- [PCA scatter plots](../outputs/clustering/gmm_pca/pca_assignments.png)
  show all validation assignments in one shared projection. Model A
  uses the projection for display only. Colors identify clusters
  within each fit.
- [Shared metrics and count diagnostics](../outputs/clustering/gmm_pca/comparison.png)
  show separation scores, the largest one-night share, and the number
  of bookings in all-two-guest clusters.
- [Metrics CSV](../outputs/clustering/gmm_pca/results.csv),
  [numeric cluster profiles](../outputs/clustering/gmm_pca/cluster_profiles.csv),
  and [categorical profiles](../outputs/clustering/gmm_pca/categorical_profiles.csv)
  record all fits and component-level results.

## Step 9. Coarse-to-fine feature and preprocessing search

### Objective and feature groups

Steps 1–8 are preliminary investigations and their artifacts remain
available. They showed that exact counts can drive a Gaussian fit
even after standardization, logging, or PCA. They also showed that
the three-feature, two-PC K=3 model had stronger shared-space geometry
without pure guest-count clusters at that K. This search screens
preprocessing and features together and keeps that Step 8 result as a
reference. The shortlist supports a later round of tuning.

The families below start from timing or party-size inputs. They cover
the approved fields without combining every field in every fit.

| Family | Fitted fields | Question |
|---|---|---|
| timing | LeadTime, TotalNights | Reference based on planning and stay length. |
| party-size | Timing + TotalGuests | Reference that adds one measure of party size. |
| party-composition | Party size + HasMinor | Does a child-or-baby flag distinguish parties of the same size? |
| repeat-guest | Party size + IsRepeatedGuest | Does previous guest status add a loyalty-related distinction? |
| market | Party size + MarketSegment | Does booking market add context beyond timing and party size? |
| customer-type | Party size + CustomerType | Do contractual and linked-booking categories change the groups? |
| room-meal | Party size + ReservedRoomType + Meal | Do reserved preferences define recognizable booking groups? |
| party-market | Party size + HasMinor + MarketSegment | Can party composition and market context work together? |

The three constituent counts form TotalGuests and are used to calculate
HasMinor. They are excluded as separate fit dimensions. DistributionChannel
overlaps strongly with MarketSegment. DepositType has a payment window that
can extend beyond the intended booking-time cutoff. Current cancellation,
final status, and assigned room also remain excluded. Step 5 describes why
booking-time use would require point-in-time versions of the fields used
here, including the reserved room and meal selections.

### Preprocessing recipes and mathematics

Each family receives an untransformed standard-scaling anchor and three
rotating combinations from the remaining recipes. For each nominal family,
the anchor is also tested with categorical weights 0.5 and 1.0 as a matched
comparison. This produces 36 pipeline specifications and avoids a full
Cartesian product of choices.

| Recipe | Scaler | Nonlinear transform on lead time and nights | Upper IQR clip | Numeric PCA target |
|---:|---|---|---|---:|
| 0 | Standard | None | Off | Off |
| 1 | Robust | None | On | 80% |
| 2 | MinMax | Log1p | Off | 90% |
| 3 | Standard | Yeo–Johnson | Off | 95% |
| 4 | Robust | Yeo–Johnson | On | Off |
| 5 | MinMax | None | On | 80% |
| 6 | Standard | Log1p | Off | Off |
| 7 | Robust | Log1p | Off | 90% |
| 8 | MinMax | Yeo–Johnson | Off | 95% |

The numeric order is optional clipping, optional nonlinear transformation,
scaling, then optional PCA. A clipping bound is Q3 + 3 × IQR, learned from
training and applied only to LeadTime and TotalNights with nonzero training
IQR. This tests a conservative upper-tail cap without deleting rows.
Thresholds and counts of affected rows are recorded. TotalGuests, binary
flags, and nominal fields bypass clipping and power transformations.
The unclipped bookings still supply profiles and the shared evaluation
geometry.

`log1p(x)` compresses large positive values. On nonnegative x, the
Yeo–Johnson transform is ((x + 1)^λ − 1) / λ, with log1p at λ = 0.
Its λ is fitted on training values. Standard scaling uses training mean
and SD. Robust scaling uses the median and IQR, with a safe nonzero scale
on a constant or zero-IQR feature. MinMax scaling maps the training
range to [0, 1], and later values can lie outside that range. All three
scalers work on numeric fields, including TotalGuests. The binary flags
remain at 0 and 1. PCA keeps the minimum number of numeric axes that meet
the requested variance threshold, without whitening. A target that
retains all axes uses the original scaled coordinates. Nominal and binary
blocks bypass PCA. The separate Step 8 reference retains exactly two axes.

Nominal levels below 1% of training observations are pooled. One-hot levels
are converted into orthonormal contrasts spanning the centered indicator
space, which removes the sum-to-one dependency. Multiplying these
contrasts by w / sqrt(2) gives distance w between any two known levels
of a field. This avoids giving fields extra distance simply for having
more levels. An unknown level uses the fitted infrequent bucket if one
exists or the block centroid otherwise. The equal-distance coding avoids
implying an order between categories. With full covariance, changing a
block's scale also changes initialization geometry and the original-unit
effect of the fixed covariance penalty. The weights are experimental
settings and are not estimates of business importance.

### Screening, advancement, and scoring

All preprocessing is fitted on the 33,209 pre-2017 bookings. Predictions
and profiles use the same 8,762 January–April 2017 bookings as earlier
steps. The date-gated reader excludes reserved-period feature values.
The coarse pass fits four pairs for every pipeline, (K, reg_covar) of
(2, 0.001), (3, 0.01), (5, 0.001), and (8, 0.01). To reduce bias from
the fractional grid, the best eligible recipe per family can advance.
Remaining places go to the strongest eligible pipelines up to ten.
Those pipelines are expanded to all eight K and regularization
combinations. Already fitted pairs are reused. Every fit uses full
covariance, seed 42, one initialization, and a 100-iteration cap.

Silhouette and Davies–Bouldin are calculated on the same seeded sample
of 1,000 validation positions for every screening fit. They use two
fixed evaluation spaces. The numeric reference is the three original
numeric features standardized on training data. The mixed reference
adds both unscaled binary flags and all four nominal blocks at weight
0.5, regardless of the features used to fit a candidate. The mixed
space values differences across the allowed booking attributes. The
numeric space shows how assignments separate without those attributes.
The saved positions enable exact reproduction.

Native training BIC, mean validation log-likelihood, and validation
inertia are calculated on full eligible splits and compared only
within the same pipeline representation. A combination of clipping,
power transformation, encoding, and projection can change scale,
support, or dimension. Native metrics do not rank different pipelines.
Inertia is a supplementary sum of squared distances to assigned means.
Fit time excludes preprocessing and evaluation. Covariance diagnostics
include native minimum eigenvalues and maximum condition numbers.
EM convergence, iterations, and cluster sizes are reported for each fit.

Concentration checks use all validation observations. A supported
cluster is flagged if at least 95% share one exact guest or night count,
nominal level, or binary value and that share is at least 15 percentage
points above the validation prevalence. The cluster must represent at
least 0.5% of bookings. The saved profiles show the dominant value, its
share and uplift, and medians in the original booking units. Profiles
and concentration flags support human interpretation. They do not
establish which groups would be useful for the hotel.

For advancement a fit must converge, every validation cluster must
contain at least 0.5% of bookings, and all four sample geometry scores
must be defined. The screening score weights the mean percentile rank
across the four geometry metrics at 72%, one minus the largest
concentration-flagged share at 18%, and smallest-cluster support capped
at 3% at 10%. Five distinct pipelines are retained by complementary
criteria. They represent balance, numeric geometry, mixed geometry,
low concentration, and a smaller K. A fit with more than half of
bookings in clusters flagged within any one concentration group stays
in the screening table without taking a shortlist slot. A candidate
with adjusted Rand index at least 0.99 against an already shortlisted
assignment also stays in screening, since it adds little partition
diversity. The shortlist's rank and score columns still reflect the
screening sample. Its four geometry scores are
then recomputed on all 8,762 validation rows, alongside the two Step 6
references and the Step 8 reference. Since earlier artifacts lack
aligned labels, the references are refitted for the new comparison.
Compatible archived metrics are reused after an equality check against
the refits. Full validation is still a model-development comparison.

### Results

The screen completed **144 coarse fits and 40 expansion fits**. All
184 converged. Of the coarse fits, 130 met the geometry and minimum
cluster-support checks, and 36 of the 40 expansion fits met those
checks. The separate Step 8 reference fit also converged. All three
archived comparisons matched the refits within numerical tolerance.

The table gives the five retained configurations and three references.
Higher silhouette and lower Davies–Bouldin (DB) are better, within
each common space. “Balanced” in the CSV refers to the weighted
screening score, which caps the support reward at 3%.

| Fit | Configuration and purpose | Numeric silhouette | Numeric DB | Mixed silhouette | Mixed DB |
|---|---|---:|---:|---:|---:|
| P07-K3-R0.01 | Party size, MinMax, upper clipping, 80% PCA target. Strongest overall geometry. | 0.4392 | 0.9087 | 0.4054 | 0.9704 |
| P02-K3-R0.01 | Timing, RobustScaler, upper clipping, 80% PCA target. Both numeric axes retained. | 0.2899 | 1.2630 | 0.2500 | 1.3905 |
| P10-K2-R0.001 | Party composition, Yeo–Johnson, StandardScaler, 95% PCA target. All three numeric axes retained. | 0.3179 | 1.3837 | 0.3379 | 1.3116 |
| P13-K2-R0.01 | Repeat guest with party size and StandardScaler. Low flagged concentration. | 0.1548 | 1.2206 | 0.1386 | 1.3760 |
| P27-K2-R0.01 | Room and meal plus party size, StandardScaler, nominal weight 0.5. Two-component nominal comparator. | 0.3411 | 2.4033 | 0.3260 | 2.4771 |
| P01-K3-R0.01 | Step 6 two-feature scaler-only reference. | 0.2694 | 1.3510 | 0.2315 | 1.4777 |
| P05-K3-R0.01 | Step 6 three-feature scaler-only reference. | 0.2167 | 1.8455 | 0.1823 | 1.9736 |
| STEP8-K3-R0.01 | Step 8 three-feature StandardScaler, fixed two PCs. | 0.3676 | 1.2660 | 0.3287 | 1.3647 |

### Complete inventory of the 36 screening pipelines

This table is derived from the saved pipeline and screening CSVs. Each
metric cell gives **numeric / mixed**, with **(K, reg_covar)** shown for
each optimum. Numeric geometry uses the three standardized original
numeric features. Mixed geometry adds the same unscaled flags and
fixed-weight nominal blocks for every fit. All scores in the table use
the same **1,000 validation bookings**. Full-validation scores are
reported separately for the shortlist and references. Best values are
selected independently from all completed fits for that pipeline.
A dagger (†) marks an optimum from a fit that failed the screening
eligibility checks, even though it converged. Exact ties use the
smaller K and then the smaller regularization. Expanded rows had
more opportunities to find an optimum than coarse-only rows.

- **Coarse (4)** tested (2, 0.001), (3, 0.01), (5, 0.001), and
  (8, 0.01). **Expanded (8)** also tested (2, 0.01), (3, 0.001),
  (5, 0.01), and (8, 0.001). All rows used full covariance,
  random_state=42, n_init=1, and max_iter=100.
- Scaling applies to numeric fields only. HasMinor and IsRepeatedGuest
  remain 0/1. Nominal encoding pools levels below 1% in training and
  maps the indicators to Helmert contrasts. A known category change
  has Euclidean distance w within each field's block. Outlier handling
  caps only LeadTime and TotalNights. None means that technique was not
  applied to the fit, including PCA requests that kept every axis.

| ID | Exact input features | Categorical encoding | Outlier handling | Transformation | Scaling | PCA used by GMM | GMM grid | Best silhouette, numeric / mixed | Best DB, numeric / mixed | Reason included |
|---|---|---|---|---|---|---|---|---|---|---|
| P01 | LeadTime, TotalNights | None | None | None | StandardScaler | None | Coarse (4) | 0.3155 (2, 0.001) / 0.2794 (2, 0.001) | 1.2496 (5, 0.001) / 1.4154 (5, 0.001) | Two-feature timing reference. |
| P02 | LeadTime, TotalNights | None | Upper IQR cap at 375 days and 10 nights | None | RobustScaler | None (80% target kept all 2 axes) | Expanded (8) | 0.2969 (2, 0.01) / 0.2615 (2, 0.01) | 1.2431 (3, 0.01) / 1.3728 (3, 0.01) | Timing: test robust scaling with conservative upper clipping and an 80% PCA target. |
| P03 | LeadTime, TotalNights | None | Upper IQR cap at 375 days and 10 nights | Yeo–Johnson on LeadTime and TotalNights | RobustScaler | None | Coarse (4) | 0.2040 (2, 0.001) / 0.1750 (2, 0.001) | 1.4142 (2, 0.001) / 1.5772 (2, 0.001) | Timing: test a learned timing transform with clipping and robust scaling while keeping all scaled axes. |
| P04 | LeadTime, TotalNights | None | None | Log1p on LeadTime and TotalNights | StandardScaler | None | Coarse (4) | 0.1550 (2, 0.001) / 0.1342 (2, 0.001) | 1.8409 (3, 0.01) / 2.0000 (3, 0.01) | Timing: test logged timing while keeping the anchor scaler and all axes. |
| P05 | LeadTime, TotalNights, TotalGuests | None | None | None | StandardScaler | None | Coarse (4) | 0.3443 (8, 0.01) / 0.2889 (5, 0.001) | 1.0322 (5, 0.001) / 1.1485 (5, 0.001) | Three-feature reference that adds headcount. |
| P06 | LeadTime, TotalNights, TotalGuests | None | None | Log1p on LeadTime and TotalNights | MinMaxScaler | 90% target → 2 PCs (94.88% retained) | Coarse (4) | 0.1527 (2, 0.001) / 0.1335 (2, 0.001) | 2.0392 (2, 0.001) / 2.2267 (2, 0.001) | Party size: test logged timing with range scaling and a 90% PCA target. |
| P07 | LeadTime, TotalNights, TotalGuests | None | Upper IQR cap at 375 days and 10 nights | None | MinMaxScaler | 80% target → 2 PCs (94.76% retained) | Expanded (8) | 0.4826 (2, 0.01) / 0.4502 (2, 0.01) | 0.9500 (3, 0.01) / 1.0174 (3, 0.01) | Party size: test range scaling after upper clipping with an 80% PCA target. |
| P08 | LeadTime, TotalNights, TotalGuests | None | None | Log1p on LeadTime and TotalNights | RobustScaler | None (90% target kept all 3 axes) | Coarse (4) | 0.2350 (5, 0.001) / 0.2065 (5, 0.001) | 1.5657 (3, 0.01) / 1.6942 (3, 0.01) | Party size: test logged timing with robust scaling and a 90% PCA target. |
| P09 | LeadTime, TotalNights, TotalGuests, HasMinor | None | None | None | StandardScaler | None | Coarse (4) | 0.3337 (2, 0.001) / 0.3533 (2, 0.001) | 1.4103 (3, 0.01) / 1.4611 (3, 0.01) | Isolate the addition of HasMinor against the headcount reference. |
| P10 | LeadTime, TotalNights, TotalGuests, HasMinor | None | None | Yeo–Johnson on LeadTime and TotalNights | StandardScaler | None (95% target kept all 3 axes) | Expanded (8) | 0.2791 (2, 0.001) / 0.3064 (2, 0.001) | 1.1213 (5, 0.01) / 1.2780 (5, 0.01) | Party composition: test a learned timing transform with standard scaling and a high-retention PCA target. |
| P11 | LeadTime, TotalNights, TotalGuests, HasMinor | None | None | Log1p on LeadTime and TotalNights | StandardScaler | None | Expanded (8) | 0.2791 (2, 0.001) / 0.3064 (2, 0.001) | 1.3680 (2, 0.001) / 1.2874 (2, 0.001) | Party composition: test logged timing while keeping the anchor scaler and all axes. |
| P12 | LeadTime, TotalNights, TotalGuests, HasMinor | None | None | Yeo–Johnson on LeadTime and TotalNights | MinMaxScaler | None (95% target kept all 3 axes) | Expanded (8) | 0.2791 (2, 0.001) / 0.3064 (2, 0.001) | 1.2120 (8, 0.01)† / 1.2836 (8, 0.01)† | Party composition: test a learned timing transform with range scaling and a high-retention PCA target. |
| P13 | LeadTime, TotalNights, TotalGuests, IsRepeatedGuest | None | None | None | StandardScaler | None | Expanded (8) | 0.2874 (5, 0.01) / 0.2530 (5, 0.001) | 1.1770 (2, 0.01) / 1.2447 (2, 0.001) | Isolate the addition of repeat status against the headcount reference. |
| P14 | LeadTime, TotalNights, TotalGuests, IsRepeatedGuest | None | Upper IQR cap at 375 days and 10 nights | Yeo–Johnson on LeadTime and TotalNights | RobustScaler | None | Coarse (4) | 0.1901 (5, 0.001) / 0.2334 (5, 0.001) | 1.3195 (2, 0.001) / 1.2447 (2, 0.001) | Repeat status: test a learned timing transform with clipping and robust scaling while keeping all scaled axes. |
| P15 | LeadTime, TotalNights, TotalGuests, IsRepeatedGuest | None | None | Log1p on LeadTime and TotalNights | RobustScaler | None (90% target kept all 3 axes) | Coarse (4) | 0.1826 (5, 0.001) / 0.2413 (5, 0.001) | 1.3195 (2, 0.001) / 1.2447 (2, 0.001) | Repeat status: test logged timing with robust scaling and a 90% PCA target. |
| P16 | LeadTime, TotalNights, TotalGuests, IsRepeatedGuest | None | Upper IQR cap at 375 days and 10 nights | None | RobustScaler | None (80% target kept all 3 axes) | Coarse (4) | 0.2242 (5, 0.001) / 0.2591 (5, 0.001) | 1.3195 (2, 0.001) / 1.2447 (2, 0.001) | Repeat status: test robust scaling with conservative upper clipping and an 80% PCA target. |
| P17 | LeadTime, TotalNights, TotalGuests, MarketSegment | Rare pooling + Helmert, w=0.5 per nominal field | None | None | StandardScaler | None | Expanded (8) | 0.2848 (5, 0.01) / 0.2451 (5, 0.01) | 1.8342 (8, 0.01) / 1.8277 (8, 0.01) | Test whether market context adds separation at the lower nominal weight. |
| P18 | LeadTime, TotalNights, TotalGuests, MarketSegment | Rare pooling + Helmert, w=0.5 per nominal field | Upper IQR cap at 375 days and 10 nights | None | MinMaxScaler | 80% target → 2 PCs (94.76% retained) | Coarse (4) | 0.0934 (2, 0.001) / 0.1090 (2, 0.001) | 4.3694 (8, 0.01)† / 2.6929 (8, 0.01)† | Booking market: test range scaling after upper clipping with an 80% PCA target. |
| P19 | LeadTime, TotalNights, TotalGuests, MarketSegment | Rare pooling + Helmert, w=0.5 per nominal field | None | Yeo–Johnson on LeadTime and TotalNights | MinMaxScaler | None (95% target kept all 3 axes) | Coarse (4) | 0.0554 (2, 0.001) / 0.0796 (2, 0.001) | 4.1669 (8, 0.01)† / 3.1930 (8, 0.01)† | Booking market: test a learned timing transform with range scaling and a high-retention PCA target. |
| P20 | LeadTime, TotalNights, TotalGuests, MarketSegment | Rare pooling + Helmert, w=0.5 per nominal field | None | Log1p on LeadTime and TotalNights | MinMaxScaler | 90% target → 2 PCs (94.88% retained) | Coarse (4) | 0.0934 (2, 0.001) / 0.1090 (2, 0.001) | 3.9375 (8, 0.01)† / 3.0426 (8, 0.01)† | Booking market: test logged timing with range scaling and a 90% PCA target. |
| P21 | LeadTime, TotalNights, TotalGuests, MarketSegment | Rare pooling + Helmert, w=1 per nominal field | None | None | StandardScaler | None | Coarse (4) | 0.1418 (5, 0.001) / 0.1431 (5, 0.001) | 3.0783 (8, 0.01) / 2.7685 (8, 0.01) | Booking market: increase only the anchor's nominal weight. |
| P22 | LeadTime, TotalNights, TotalGuests, CustomerType | Rare pooling + Helmert, w=0.5 per nominal field | None | None | StandardScaler | None | Coarse (4) | 0.3510 (8, 0.01) / 0.2852 (8, 0.01) | 1.1254 (8, 0.01) / 1.2172 (8, 0.01) | Test whether booking type adds separation at the lower nominal weight. |
| P23 | LeadTime, TotalNights, TotalGuests, CustomerType | Rare pooling + Helmert, w=0.5 per nominal field | None | Log1p on LeadTime and TotalNights | StandardScaler | None | Expanded (8) | 0.3359 (3, 0.01) / 0.2902 (3, 0.01) | 1.3554 (3, 0.01) / 1.4369 (5, 0.01)† | Customer type: test logged timing while keeping the anchor scaler and all axes. |
| P24 | LeadTime, TotalNights, TotalGuests, CustomerType | Rare pooling + Helmert, w=0.5 per nominal field | Upper IQR cap at 375 days and 10 nights | None | RobustScaler | None (80% target kept all 3 axes) | Coarse (4) | 0.0911 (8, 0.01) / 0.1318 (8, 0.01) | 1.9357 (2, 0.001) / 1.9873 (2, 0.001) | Customer type: test robust scaling with conservative upper clipping and an 80% PCA target. |
| P25 | LeadTime, TotalNights, TotalGuests, CustomerType | Rare pooling + Helmert, w=0.5 per nominal field | None | Yeo–Johnson on LeadTime and TotalNights | StandardScaler | None (95% target kept all 3 axes) | Coarse (4) | 0.3359 (3, 0.01) / 0.2902 (3, 0.01) | 1.3554 (3, 0.01) / 1.5054 (3, 0.01) | Customer type: test a learned timing transform with standard scaling and a high-retention PCA target. |
| P26 | LeadTime, TotalNights, TotalGuests, CustomerType | Rare pooling + Helmert, w=1 per nominal field | None | None | StandardScaler | None | Coarse (4) | -0.0603 (8, 0.01)† / 0.0128 (8, 0.01)† | 1.9357 (2, 0.001) / 1.9873 (2, 0.001) | Customer type: increase only the anchor's nominal weight. |
| P27 | LeadTime, TotalNights, TotalGuests, ReservedRoomType, Meal | Rare pooling + Helmert, w=0.5 per nominal field | None | None | StandardScaler | None | Expanded (8) | 0.3119 (2, 0.01) / 0.2992 (2, 0.01) | 1.9015 (3, 0.01) / 1.9723 (3, 0.01) | Test reserved room and meal preferences at the lower nominal weight. |
| P28 | LeadTime, TotalNights, TotalGuests, ReservedRoomType, Meal | Rare pooling + Helmert, w=0.5 per nominal field | None | Log1p on LeadTime and TotalNights | RobustScaler | None (90% target kept all 3 axes) | Coarse (4) | 0.0807 (2, 0.001) / 0.0963 (2, 0.001) | 3.9037 (2, 0.001) / 3.5232 (3, 0.01) | Room and meal preferences: test logged timing with robust scaling and a 90% PCA target. |
| P29 | LeadTime, TotalNights, TotalGuests, ReservedRoomType, Meal | Rare pooling + Helmert, w=0.5 per nominal field | None | Log1p on LeadTime and TotalNights | MinMaxScaler | 90% target → 2 PCs (94.88% retained) | Coarse (4) | 0.0878 (2, 0.001) / 0.1056 (2, 0.001) | 3.4776 (2, 0.001) / 3.2074 (2, 0.001) | Room and meal preferences: test logged timing with range scaling and a 90% PCA target. |
| P30 | LeadTime, TotalNights, TotalGuests, ReservedRoomType, Meal | Rare pooling + Helmert, w=0.5 per nominal field | Upper IQR cap at 375 days and 10 nights | Yeo–Johnson on LeadTime and TotalNights | RobustScaler | None | Coarse (4) | 0.1470 (2, 0.001) / 0.1538 (2, 0.001) | 2.8983 (2, 0.001) / 2.9345 (2, 0.001) | Room and meal preferences: test a learned timing transform with clipping and robust scaling while keeping all scaled axes. |
| P31 | LeadTime, TotalNights, TotalGuests, ReservedRoomType, Meal | Rare pooling + Helmert, w=1 per nominal field | None | None | StandardScaler | None | Coarse (4) | 0.1931 (3, 0.01) / 0.1963 (3, 0.01) | 2.2800 (3, 0.01) / 2.3642 (3, 0.01) | Room and meal preferences: increase only the anchor's nominal weight. |
| P32 | LeadTime, TotalNights, TotalGuests, HasMinor, MarketSegment | Rare pooling + Helmert, w=0.5 per nominal field | None | None | StandardScaler | None | Coarse (4) | 0.2629 (2, 0.001) / 0.2769 (2, 0.001) | 1.7280 (3, 0.01) / 1.7884 (3, 0.01) | Test whether market and minor status add complementary information at the lower nominal weight. |
| P33 | LeadTime, TotalNights, TotalGuests, HasMinor, MarketSegment | Rare pooling + Helmert, w=0.5 per nominal field | None | Yeo–Johnson on LeadTime and TotalNights | MinMaxScaler | None (95% target kept all 3 axes) | Expanded (8) | 0.2791 (2, 0.001) / 0.3064 (2, 0.001) | 1.3680 (2, 0.001) / 1.2874 (2, 0.001) | Party composition and market: test a learned timing transform with range scaling and a high-retention PCA target. |
| P34 | LeadTime, TotalNights, TotalGuests, HasMinor, MarketSegment | Rare pooling + Helmert, w=0.5 per nominal field | None | Yeo–Johnson on LeadTime and TotalNights | StandardScaler | None (95% target kept all 3 axes) | Coarse (4) | 0.1246 (8, 0.01) / 0.1127 (8, 0.01) | 2.8089 (3, 0.01) / 2.6084 (3, 0.01) | Party composition and market: test a learned timing transform with standard scaling and a high-retention PCA target. |
| P35 | LeadTime, TotalNights, TotalGuests, HasMinor, MarketSegment | Rare pooling + Helmert, w=0.5 per nominal field | Upper IQR cap at 375 days and 10 nights | None | MinMaxScaler | 80% target → 2 PCs (94.76% retained) | Coarse (4) | 0.2791 (2, 0.001) / 0.3064 (2, 0.001) | 1.3680 (2, 0.001) / 1.2874 (2, 0.001) | Party composition and market: test range scaling after upper clipping with an 80% PCA target. |
| P36 | LeadTime, TotalNights, TotalGuests, HasMinor, MarketSegment | Rare pooling + Helmert, w=1 per nominal field | None | None | StandardScaler | None | Coarse (4) | 0.1841 (5, 0.001) / 0.1790 (5, 0.001) | 2.2943 (8, 0.01) / 2.1371 (8, 0.01) | Party composition and market: increase only the anchor's nominal weight. |

#### How the combinations were chosen

The feature families, nine preprocessing recipes, and matched nominal
weight comparison were **manually designed** from Steps 5–8. Assignment
was then **systematic and deterministic**. Each family received recipe
0 and three of recipes 1–8. For the families in their listed order,
using a zero-based family index i, the three recipe IDs were
1 + i, 1 + ((i + 3) mod 8), and 1 + ((i + 5) mod 8).
Nominal families received one additional copy of recipe 0 at weight
1.0, paired with their weight-0.5 anchor. No other recipe used weight
1.0. That gives 8 × 4 + 4 = 36 pipelines. Which pipelines advanced
to eight GMM fits was determined by the recorded screening criteria.

The search deliberately excluded the remaining crossed recipes. There
were 864 possible rows if every family were crossed with all three
scalers, three transformations, two clipping options, four PCA options,
and both weights for the four nominal families. Only the nine recipe
patterns above and their assigned families were used. For example,
StandardScaler plus clipping, MinMax with neither a nonlinear transform nor clipping, and
Yeo–Johnson plus the 90% PCA target were absent. This design also
excluded power transformations on binary, nominal, and guest-count
features, clipping outside the two timing variables, PCA on nominal
or binary blocks, and alternative encodings or covariance types.
It excluded the individual guest counts as fitted inputs,
DistributionChannel, DepositType, and post-booking outcome fields for
the reasons in the feature audit. Step 8's fixed two-PC fit remains a
separate reference outside these 36 pipelines.

### Which configurations merit detailed tuning?

- **P07 for separation and niche timing profiles.** It had the best
  full-validation values on all four shared-space geometry metrics.
  It assigned 91.2% of bookings to a broad group, 2.5% to a group
  with a median of nine nights, and 6.3% to a group with a median
  lead time of 250.5 days. This can be useful for identifying fringe
  booking patterns. Keep cluster balance visible when assessing
  whether it serves the broader segmentation goal.
- **P02 for interpretable timing groups.** Its validation shares
  were 10.6%, 25.2%, and 64.3%. The median stays and lead times
  point to a seven-night group, an early-planning group (138 days),
  and a shorter-lead group (24 days). It improved all four geometry
  metrics over the timing reference and had no flagged concentration.
- **P10 for a targeted family comparison.** Its two groups reproduce
  the HasMinor flag exactly. Mixed-space geometry improved over the
  Step 6 references, but the flag alone gives the same partition.
  Carry it as a control if identifying bookings with minors is useful.
  Its Log1p counterpart P11 gave identical assignments (ARI 1.00).
- **P13 and P27 as exploratory comparators.** P13's smaller group
  had a median lead time of four days, one night, and one guest.
  It was 19.9% repeat bookings, compared with 0.03% in the larger
  group. Its silhouettes are weak. P27's smaller group was 34.1%
  bookings with a minor, compared with 5.3% in the larger group.
  Its shared-space Davies–Bouldin scores are high. Continue these
  two if loyalty or room and meal profiles are priorities.

Keep Step 8 alongside P07 and P02 in the detailed round. It gives
stronger geometry than most finalists, with a different PCA basis.
Neither the shortlist nor those priorities designate a final model.

### What the combined search showed

The P07 pipeline capped LeadTime at 375 days and TotalNights at
10 nights, affecting 370 training and 114 validation bookings.
All remained in the data. After MinMax scaling, the training SDs
were 0.197 for lead time, 0.178 for nights, and 0.063 for guests.
The two retained PCs explained 94.76% of the resulting variance,
and the dropped PC loaded 0.999 on guest count. P07's separation
may therefore reflect a timing-focused projection, with a compressed
tail and little remaining exact-headcount information. The rotating
grid cannot isolate each change's effect on the improvement. The
guest-count range includes rare large parties, which can affect
MinMax scaling and this PCA result.

Of the six 80% recipes, three reduced the numeric dimension. Three
of six reduced it at 90%. All six 95% recipes kept the full numeric
dimension. Those full-rank requests passed through their scaled
coordinates. The Step 8 reference kept two PCs explicitly and
explained 72.45% of the variance under StandardScaler.

In the four matched nominal families, weight 0.5 had higher mean
numeric and mixed sample silhouette than weight 1.0 across the four
coarse model settings. The higher weight had a lower mean flagged
share in those same comparisons, so separation and concentration
again gave different signals. For example, the customer-type anchor
averaged mixed silhouette 0.195 at weight 0.5 and −0.051 at 1.0.
Another customer-type recipe achieved strong numeric separation
but put 82.3% of validation bookings in flagged exact-count
clusters. It remains visible in screening as P23-K3-R0.01.

### Limitations and artifacts

The concentration and near-duplicate shortlist checks were added
after the first pass exposed an exact duplicate and a high-scoring
count-dominated candidate. The same 184 screening fits underpin the
revised shortlist. The selection is exploratory and uses the same
validation period for development. The common mixed feature weights,
clipping fences, and concentration cutoffs are judgment calls. The
screen uses one initialization and a fractional recipe grid. It does
not quantify variation across starts, validation windows, or all
preprocessing combinations. Full validation can also reorder the
sample-based geometry scores.

- [Pipeline recipes and advancement](../outputs/clustering/gmm_coarse_to_fine/pipelines.csv),
  [complete coarse and expanded fit metrics](../outputs/clustering/gmm_coarse_to_fine/screening.csv),
  and [Step 8 screening reference](../outputs/clustering/gmm_coarse_to_fine/reference_screening.csv)
  document the search.
- [Full-validation shortlist and references](../outputs/clustering/gmm_coarse_to_fine/shortlist.csv),
  [all cluster profiles](../outputs/clustering/gmm_coarse_to_fine/cluster_profiles.csv),
  and [fixed sample positions](../outputs/clustering/gmm_coarse_to_fine/sample_positions.csv)
  contain the validation evidence.
- [Screening trade-off plot](../outputs/clustering/gmm_coarse_to_fine/screening_tradeoffs.png)
  shows why strong geometry alone did not determine progression.
  [Full-validation comparison](../outputs/clustering/gmm_coarse_to_fine/full_validation.png)
  compares the retained fits and references in both shared spaces.

## Step 10. Final GMM hyperparameter optimization

### Pipelines and fixed budget

| Pipeline | Features | Outlier handling | Scaling | PCA |
|---|---|---|---|---|
| P07 | LeadTime, TotalNights, TotalGuests | Upper training Q3 + 3 × IQR on timing variables | MinMaxScaler | 80% variance target, no whitening |
| P02 | LeadTime, TotalNights | Same | RobustScaler | None, matching the preliminary fit that kept both axes |
| STEP8 | LeadTime, TotalNights, TotalGuests | None | StandardScaler | Exactly two PCs, no whitening |
| P07-B | LeadTime, TotalNights, TotalGuests | Same as P07 | MinMaxScaler | None |
| P07-C | LeadTime, TotalNights | Same as P07 | MinMaxScaler | None |

None of these pipelines uses a nonlinear transform, binary inputs, or
nominal inputs. P07-B removes only PCA. P07-C also removes TotalGuests.
Numeric clipping bounds, scaling parameters, and PCA directions are
all fitted on the training bookings. The existing training caps are
375 lead-time days and 10 nights. The 80% target for P07 retains two
PCs explaining 94.76% of its scaled training variance. As before, the loader supplies
pre-2017 arrivals for training and January–April 2017 arrivals for
validation. Reserved-period features are excluded. The earlier
exploratory use of that period remains disclosed in Step 1.

The coarse grid contains 180 fits. Each pipeline crosses K=2 through 10
with all four covariance types, giving 36 fits per pipeline. Index
pipelines as P07, P02, STEP8, P07-B, P07-C and covariance types as full,
tied, diag, spherical, starting from zero. For each pair, the index
into [0.000001, 0.0001, 0.001, 0.01, 0.1] is
(K − 2 + covariance index + pipeline index) modulo 5. Each K meets
four penalties within a pipeline and all five across pipelines.

For each pipeline, the two highest-ranked converged leaders with
different covariance types seed expansion. First try all covariance
switches at the leader's K and penalty. Then try K−1, K, and K+1
crossed with the previous, current, and next penalties at the leader's
covariance. Clip neighbors to the stated search space, skip tested
combinations, and stop at 14 additional fits per pipeline. This caps
screening at 250 fits. Every screening fit uses max_iter=300,
n_init=1, and seed 42. The screening CSV is the record of the actual
combinations tested, including fits that did not converge.

For a matched feature and preprocessing comparison, P07, P07-B,
and P07-C are also scored on full validation at the same settings as
the Step 9 P07 reference, K=3, full covariance, and reg_covar=0.01.
These three control fits use the Step 10 screening initialization and
iteration settings. They do not enter the ranking. Comparing the
individually optimized pipelines alone would mix preprocessing changes
with differences in fitted hyperparameters.

### Criteria fixed before ranking

The four shared-space geometry metrics are numeric and mixed silhouette
and numeric and mixed Davies–Bouldin, with smaller Davies–Bouldin ranked
higher. Their percentile ranks are averaged. Screening uses the exact
Step 9 sample of 1,000 positions. The top two distinct converged
partitions per pipeline are evaluated on all 8,762 validation bookings.
A partition with ARI ≥0.995 relative to the first is skipped for the
second slot. Full-validation ranking uses the same screening formula.

The screening score weights geometry at **60%**, the profile diagnostic
at **20%**, conditioning at **10%**, and complexity at **10%**. The
profile diagnostic is 70% one minus the largest booking share flagged
across exact-count, nominal, and binary concentration, and 30% one minus
the largest cluster share. Shares are fractions in these formulas.
This soft penalty permits unequal groups and supplements the original
booking profiles. It does not measure business usefulness directly.

The conditioning term is 1 / (1 + log10(maximum covariance condition
number)). A covariance's condition number is its largest eigenvalue
divided by its smallest. Full and tied covariance spectra come from
eigendecomposition. Diagonal spectra are the sorted variances, and
spherical spectra repeat a single variance in each dimension.
The complexity term is 1 / (1 + free parameters / 20).
The parameter count is K−1 weights, Kd means, and the covariance
parameters permitted by the chosen structure. Regularization adds
variance in fitted coordinates. The same numeric value can impose very
different effective floors under RobustScaler, MinMaxScaler, or PCA.
For a feature divided by scale s, the added marginal variance is
reg_covar × s² in original units. With MinMaxScaler, s is the training
range. With PCA, the variance is added along retained PC directions.
A spherical covariance has condition number 1 by construction, so that
term measures numerical shape without establishing that a spherical
model is a better description of the bookings.

The strongest full-validation configuration per pipeline enters the
stability round. Each is refit with n_init=5 at seeds 42, 101, 202, 303,
and 404. All ten unordered seed pairs are compared using ARI on the
same bookings. The five seed runs also report full-validation geometry
and cluster sizes. To compare per-cluster size variation, labels are
matched to seed 42 by maximizing their total overlap. Low overlap
indicates that a matched size range does not necessarily describe
the same bookings.

Final ranking uses **40% geometry**, **30% stability**, **15% profile**,
**7.5% conditioning**, and **7.5% complexity**. Geometry percentile
ranks use mean scores across seeds. Profile and condition inputs also
use seed means. Stability uses 70% mean ARI and 30% minimum ARI, clipped
to [0, 1]. The seed-42 fit must converge and at least four of five seeds
must converge for a recommendation. The displayed assignment and profile
for each recommendation are from seed 42. Human interpretation and
review remain necessary before adoption.

### Evaluation units and original baseline

Both shared evaluation spaces match Step 9. Native training BIC and
mean validation log-likelihood are comparable only within the same
representation. Native inertia is Euclidean distance squared to the
assigned means in that representation and is supplementary to GMM's
likelihood objective. None of these three native metrics enter the
ranking across pipelines. The raw two-feature, K=3, full-covariance
Step 1 baseline is refit at its original reg_covar=0.000001,
max_iter=100, n_init=1, and seed 42. Its assignments are rescored in
both common spaces.

### Results

The search used **180 coarse fits, 70 fine fits, 25 stability fits,
one original baseline refit, and three matched controls**. All 279
fits converged. The ten full-validation screening comparisons reuse
already fitted models. Convergence alone was insufficient for a
recommendation. After increasing n_init to five, the P07-B nominee
assigned every validation booking to one component at every seed.
It had ARI 1.00 because all seeds gave the same uninformative
partition. Silhouette and Davies–Bouldin are undefined for it.

#### Shared full-validation metrics and ranking

The geometry columns are for seed 42. The final selection score uses
the five-seed summaries defined above. The baseline uses its original
settings and is outside the ranking. Each recommended fit has
11 free parameters, compared with 17 for the original baseline.

| Rank | Pipeline | K | Covariance | reg_covar | Numeric silhouette | Numeric DB | Mixed silhouette | Mixed DB | Largest cluster | Selection score |
|---:|---|---:|---|---:|---:|---:|---:|---:|---:|---:|
| 1 | P07 | 3 | spherical | 0.01 | 0.4505 | 0.9406 | 0.4174 | 0.9931 | 91.6% | 0.9322 |
| 2 | P07-C | 3 | spherical | 0.01 | 0.4496 | 1.0203 | 0.4170 | 1.0796 | 91.4% | 0.7967 |
| 3 | P02 | 3 | tied | 0.1 | 0.4113 | 0.9858 | 0.3759 | 1.0653 | 86.6% | 0.7113 |
| 4 | STEP8 | 3 | tied | 0.1 | 0.4345 | 1.1451 | 0.4174 | 1.1944 | 90.4% | 0.4580 |
| — | P07-B | 6 | full | 0.1 | Undefined | Undefined | Undefined | Undefined | 100.0% | Ineligible |
| — | Original baseline | 3 | full | 0.000001 | 0.1326 | 1.9732 | 0.1082 | 2.1869 | 55.9% | Reference |

All three recommendations improved all four shared geometry metrics
over the original baseline. The baseline, however, split bookings
more evenly at **55.9%, 27.8%, and 16.3%**. The recommendations
describe a large mainstream group and two much smaller timing groups.
They fit an objective focused on identifying exceptions more clearly
than an objective focused on similarly sized marketing segments.
The three recommendations had no flagged exact-count, nominal, or
binary concentration at seed 42. The diagnostic's thresholds still
allow moderate concentrations.

#### Native fit and covariance details

These are descriptive native-space values. Do not rank the rows
against each other by density or inertia. Fit times exclude
preprocessing and evaluation. The smallest eigenvalue and largest
condition number are extrema over the fitted components.

| Pipeline | Fit dimensions | Native validation inertia | Native training BIC | Native validation mean log-likelihood | Min. eigenvalue | Max. condition number | EM iterations | Fit (s) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| P07 | 2 | 386.20 | −42,190.16 | 0.6686 | 0.03022 | 1.000 | 15 | 0.653 |
| P07-C | 2 | 396.07 | −42,371.30 | 0.6709 | 0.02965 | 1.000 | 18 | 0.652 |
| P02 | 2 | 6,639.92 | 152,679.94 | −2.2669 | 0.37052 | 1.684 | 7 | 0.539 |
| STEP8 | 2 | 12,509.21 | 186,767.37 | −2.7847 | 0.65921 | 1.472 | 13 | 0.515 |
| P07-B | 3 | 618.66 | −6,091.52 | 0.1138 | 0.10389 | 1.396 | 5 | 0.679 |
| Original baseline | 2 | 22,612,649.79 | 466,702.92 | −7.0939 | 1.31080 | 1,008.051 | 35 | 0.349 |

#### Seed stability and cluster profiles

All five seeds converged for every nominee. Geometry mean and sample
SD are across the five runs. ARI statistics are across the ten pairs
and the SD is a sample SD. The pairs share seeds, so these numbers
are descriptive stability measures.

| Pipeline | ARI mean / SD / min | Numeric silhouette mean ± SD | Numeric DB mean ± SD | Mixed silhouette mean ± SD | Mixed DB mean ± SD |
|---|---|---|---|---|---|
| P07 | 1.000 / 0.000 / 1.000 | 0.4505 ± 0.0000 | 0.9406 ± 0.0000 | 0.4174 ± 0.0000 | 0.9931 ± 0.0000 |
| P07-C | 0.971 / 0.025 / 0.951 | 0.4498 ± 0.0003 | 0.9875 ± 0.0448 | 0.4170 ± <0.0001 | 1.0441 ± 0.0486 |
| P02 | 0.979 / 0.027 / 0.947 | 0.4125 ± 0.0027 | 0.9848 ± 0.0021 | 0.3773 ± 0.0030 | 1.0641 ± 0.0027 |
| STEP8 | 0.623 / 0.485 / 0.060 | 0.4125 ± 0.0491 | 1.1823 ± 0.0837 | 0.3894 ± 0.0625 | 1.2464 ± 0.1164 |
| P07-B | 1.000 / 0.000 / 1.000 | Undefined | Undefined | Undefined | Undefined |

The table below follows seed-42 cluster IDs. Size ranges are from
the five overlap-matched seeds. Lead time, nights, and guests are
medians calculated on unclipped validation bookings in original units.

| Pipeline | Cluster | Seed-42 bookings | Share | Five-seed share range | Lead time | Nights | Guests | Interpretation |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| P07 | 0 | 8,029 | 91.63% | 91.63–91.63% | 40 days | 3 | 2 | Broad group of shorter stays. |
| P07 | 1 | 268 | 3.06% | 3.06–3.06% | 65 days | 8 | 2 | Longer stays, with 19.0% including a child or baby. |
| P07 | 2 | 465 | 5.31% | 5.31–5.31% | 262 days | 3 | 2 | Very early bookings with shorter stays. |
| P07-C | 0 | 411 | 4.69% | 4.69–5.34% | 269 days | 3 | 2 | Very early bookings. |
| P07-C | 1 | 8,007 | 91.38% | 91.38–91.62% | 40 days | 3 | 2 | Broad group of shorter stays. |
| P07-C | 2 | 344 | 3.93% | 3.04–3.93% | 105 days | 8 | 2 | Longer stays booked farther ahead than P07's long-stay group. |
| P02 | 0 | 441 | 5.03% | 5.03–5.10% | 46 days | 7 | 2 | Longer stays with shorter lead times than the early group. |
| P02 | 1 | 730 | 8.33% | 7.27–8.33% | 232 days | 3 | 2 | Very early bookings. |
| P02 | 2 | 7,591 | 86.64% | 86.64–87.63% | 38 days | 3 | 2 | Broad group of shorter stays. |

P07 merits first review for its shared geometry and exactly repeated
assignments. P07-C is the simpler operational alternative. It removes
PCA and guest count while retaining almost the same silhouettes,
with worse Davies–Bouldin and slightly more variation across seeds.
P02 creates the largest combined minority groups of the three and
is a useful choice if the hotel wants more bookings assigned to those
profiles. P02 uses RobustScaler and a shared full covariance matrix
across clusters. Its condition number is still low and its typical
one-night and two-guest concentrations stay below the flag thresholds.

The strong scores among some n_init=1 candidates did not imply robust
partitions. P07-B led the scored screening finalists before it
collapsed with more initializations. STEP8's low minimum ARI shows
that it can reach materially different partitions under the selected
tied covariance and penalty. Neither observation is a claim about
every possible fit under those preprocessing pipelines.

#### Matched P07 feature and PCA comparison

All three fits below use K=3, full covariance, reg_covar=0.01, one
initialization, and seed 42. Geometry is evaluated on full validation.

| Pipeline | Numeric silhouette | Numeric DB | Mixed silhouette | Mixed DB | Largest cluster |
|---|---:|---:|---:|---:|---:|
| P07 | 0.4392 | 0.9087 | 0.4054 | 0.9704 | 91.2% |
| P07-B | 0.4351 | 0.9027 | 0.4008 | 0.9644 | 90.9% |
| P07-C | 0.3769 | 1.1160 | 0.3406 | 1.2101 | 81.4% |

With the same settings, adding TotalGuests without PCA improves both
common-space silhouette and DB (P07-C to P07-B) and increases the
dominant group's share. Adding the PCA after that (P07-B to P07) changes
the scores only slightly. These effects apply to this matched setting
and need not hold at the separately optimized settings.
[Matched metrics](../outputs/clustering/gmm_final_optimization/controlled_ablation.csv) ·
[Matched cluster profiles](../outputs/clustering/gmm_final_optimization/ablation_profiles.csv)

#### Limitations and artifacts

The search examined a fractional grid and one validation period.
Seed stability measures initialization sensitivity on the same data.
It does not establish stability under a different season or new
customers. Clipping preserves bookings in the reference evaluation
and profiles, but affects the modeled timing tails. All three
recommendations emphasize a similar pattern. A segmentation goal
requiring balanced or externally validated groups may favor a
different choice. The original baseline remains a useful balance
reference. The reserved period was excluded here, and its previous
exploratory exposure remains documented. These are recommendations
for review.

- [All screening fits](../outputs/clustering/gmm_final_optimization/screening.csv),
  [full validation at one initialization](../outputs/clustering/gmm_final_optimization/full_validation.csv),
  [pipeline definitions](../outputs/clustering/gmm_final_optimization/pipelines.csv),
  and [sample positions](../outputs/clustering/gmm_final_optimization/sample_positions.csv).
- [Recommendations and all stability nominees](../outputs/clustering/gmm_final_optimization/finalists.csv),
  [all seed runs](../outputs/clustering/gmm_final_optimization/stability_runs.csv),
  [pairwise ARI](../outputs/clustering/gmm_final_optimization/stability_pairs.csv),
  [matched seed sizes](../outputs/clustering/gmm_final_optimization/stability_cluster_sizes.csv),
  and [size variation summaries](../outputs/clustering/gmm_final_optimization/stability_size_summary.csv).
- [Cluster profiles and covariance spectra](../outputs/clustering/gmm_final_optimization/cluster_profiles.csv)
  and [original baseline](../outputs/clustering/gmm_final_optimization/baseline.csv).
- [Shared metric comparison](../outputs/clustering/gmm_final_optimization/validation_comparison.png),
  [stability plot](../outputs/clustering/gmm_final_optimization/stability.png),
  and [cluster assignment plots](../outputs/clustering/gmm_final_optimization/cluster_assignments.png).

## Step 11. Broader joint search and segmentation trade-offs

### Scope and budget

Step 10's three recommendations had a dominant timing group containing
86.6–91.6% of bookings. That can help identify exceptional bookings,
but it gives the hotel relatively few ways to distinguish mainstream
bookings. This step reopens all 36 Step 9 pipelines under every
covariance type before making any recommendation for review.

The same date-gated loader supplies 33,209 training and 8,762 validation
bookings. Preprocessing fits training only. The reserved period is
excluded here, and the historical exploratory-access disclosure still
applies. Screening uses the original 1,000 validation positions,
verified against Step 9's saved sample. The common numeric and mixed
distance spaces are also unchanged.

At each pipeline, the fractional grid crosses K=2, 3, and 5 with full,
tied, diagonal, and spherical covariance. For each pair, regularization
alternates between 0.001 and 0.01 by the parity of the sum of the
zero-based pipeline, K, and covariance indices. Each K has two fits
at each regularization within each pipeline. Successive pipelines use
complementary halves of the grid. All coarse fits use n_init=1,
seed 42, and max_iter=100 so compatible scheduled Step 9 fits can be
reused without refitting. Reuse requires matching preprocessing,
split sizes, sample, and fit settings. Reused component profiles
preserve the archived diagnostics.

### Targeted additions

The eight alternatives below keep the same field coding and training
preprocessing order as their anchors. Numeric weights are applied
after scaling and before PCA, when PCA is present. The clip multipliers
apply only to the nonzero-IQR timing features.

| ID | Anchor | Single change investigated |
|---|---|---|
| X01 | P05 | Add upper IQR clipping to StandardScaler. |
| X02 | P05 | Use MinMaxScaler with no clipping or nonlinear transformation. |
| X03 | P05 | Scale the standardized TotalGuests coordinate by 0.5. |
| X04 | P05 | Scale the standardized TotalGuests coordinate by 1.5. |
| X05 | P09 | Retain two numeric PCs, keeping the binary minor flag outside PCA. |
| X06 | P07 | Retain exactly one numeric PC. |
| X07 | P02 | Set the upper cap to Q3 + 1.5 × IQR. |
| X08 | P02 | Set the upper cap to Q3 + 4.5 × IQR. |

The 44 designs give 528 screening entries before archive reuse.
The detailed search advances two distinct pipelines in each of three
trade-off categories, with a pipeline used at most once. Within a
leader's neighborhood, it tries all covariance types at its K and
penalty, the other penalties from 0.0001, 0.001, 0.01, and 0.1 at
the leader's K and covariance, and K±1 within 2–6 at its original
covariance and penalty. Detail fits use max_iter=300. Up to two
detail candidates per pipeline are rescored on all validation rows.
The earlier P02 timing fit (K=3, full, reg_covar=0.01, seed 42,
n_init=1, max_iter=100) is also rescored as the balance reference.

### Pareto front, category rules, and stability

The Pareto comparison uses the two shared silhouettes and two
shared Davies–Bouldin indices, largest and smallest cluster shares,
the largest flagged concentration share across the three Step 9
diagnostics, and free parameter count. A fit is dominated only if
another eligible fit is at least as good on every objective and
strictly better on one. For the stability finalists, mean and
minimum ARI are added and geometry, sizes, and concentration use
seed means. The concentration checks and original-unit profiles
are retained for interpretation. Concentration alone does not
establish whether a group is meaningful.

The separation category gives preference to a Pareto fit and
orders geometry by the mean percentile rank of the four scores.
The broader segmentation category first seeks a largest group of
at most 75%, a smallest group of at least 5%, and flagged
concentration of at most 50%, then compares geometry. The compromise
category first seeks largest at most 85%, smallest at least 3%,
and concentration at most 50%. It then maximizes the weakest of
geometry rank, one minus the largest-cluster fraction, one minus
flagged concentration, and minimum ARI when available. The broader
and compromise categories aim for mean ARI at least 0.80 and
minimum ARI at least 0.65 after stability testing. If no remaining
candidate meets a target, the result table marks that explicitly.
These thresholds are comparison aids and can be reviewed with the
hotel's use case. The three rows describe different trade-offs
and do not designate a final model.

The best detailed full-validation candidate per pipeline is refit
with five initializations at seeds 42, 101, 202, 303, and 404.
Pairwise ARI is calculated on identical validation bookings.
Cluster sizes are aligned to seed 42 by maximizing overlap. All
five runs must converge and yield defined geometry for a finalist
to be eligible, so consistently single-cluster partitions cannot
win with perfect ARI. Native inertia, likelihood, and BIC are
reported within representations. They do not enter the Pareto
calculation or rank across unlike pipelines.

### Conditioning audit

The old 10% conditioning term gives the maximum possible contribution
to every spherical fit by construction. To measure its practical
effect, Step 11 replays the Step 10 screening score on the same
eligible rows, then removes just that term and redistributes its
weight proportionally. It compares rank shifts and top-20 representation
by covariance type. Neither version determines Step 11 recommendations.
Covariance eigenvalues and condition numbers remain visible as
diagnostics. A low condition number can indicate an absence of severe
anisotropy, while also being a mathematical requirement of one
covariance family.

### Results

The archived run screened 44 feature and preprocessing configurations in
528 records, including 63 reused Step 9 fits. It advanced six pipelines
to detailed validation and ran five stability fits per finalist.
The saved category recommendations were:

| Goal | Pipeline | Components | Covariance | `reg_covar` | Largest group, seed mean | Mean ARI |
|---|---|---:|---|---:|---:|---:|
| Separation | X02 | 2 | Diagonal | 0.01 | 98.9% | 1.000 |
| Customer segmentation | P16 | 5 | Spherical | 0.01 | 34.2% | 0.806 |
| Compromise | P24 | 5 | Spherical | 0.01 | 36.9% | 0.864 |

The largest group in X02 contained nearly all bookings, so P16 and P24
were more relevant to the goal of describing several common booking
patterns. The CSV archive contains the full comparison.

### Limitations and artifacts

This is a fractional search. Across pipelines it covers both penalties
for each K and covariance pair, but within a pipeline the untested half
of the coarse grid can still contain better fits. A Pareto point is
efficient only relative to the compared rows and chosen objectives.
The range of feasible partitions also depends on the original-space
and mixed-space definitions, the flagged-concentration thresholds, and
the six-pipeline budget for detailed search. Seed stability on one
validation period does not show stability across seasons, hotels,
or changes to the booking population.

- [Pipeline definitions](../outputs/clustering/gmm_tradeoffs/pipelines.csv),
  [full screening records and Pareto flags](../outputs/clustering/gmm_tradeoffs/screening.csv),
  and [fixed screening sample](../outputs/clustering/gmm_tradeoffs/sample_positions.csv).
- [Detailed screening](../outputs/clustering/gmm_tradeoffs/detailed_screening.csv),
  [full-validation detailed candidates](../outputs/clustering/gmm_tradeoffs/detailed_full_validation.csv),
  [finalist evidence](../outputs/clustering/gmm_tradeoffs/finalists.csv),
  [category recommendations](../outputs/clustering/gmm_tradeoffs/recommendations.csv),
  and [earlier P02 reference](../outputs/clustering/gmm_tradeoffs/reference.csv).
- [Cluster profiles and conditioning diagnostics](../outputs/clustering/gmm_tradeoffs/cluster_profiles.csv),
  [seed metrics](../outputs/clustering/gmm_tradeoffs/stability_runs.csv),
  [pairwise ARI](../outputs/clustering/gmm_tradeoffs/stability_pairs.csv),
  and [overlap-aligned seed cluster sizes](../outputs/clustering/gmm_tradeoffs/seed_cluster_sizes.csv).
- [Conditioning replay](../outputs/clustering/gmm_tradeoffs/conditioning_audit.csv)
  and [summary](../outputs/clustering/gmm_tradeoffs/conditioning_summary.csv).
- [Pareto plots](../outputs/clustering/gmm_tradeoffs/pareto_tradeoffs.png),
  [conditioning plot](../outputs/clustering/gmm_tradeoffs/conditioning_audit.png),
  [recommendation comparison](../outputs/clustering/gmm_tradeoffs/recommendations.png),
  and [assignment plots](../outputs/clustering/gmm_tradeoffs/assignments.png).

## Step 12. Select the original P16 candidate

P16 and P24 found similar booking patterns. P16 used fewer parameters
(29 versus 39), had slightly higher shared mixed silhouette averaged
over seeds (0.215 versus 0.212), and had a smaller largest group. P24 had
higher average agreement across seeds and a lower flagged concentration
share. P16 was selected for the initial integration and later-period
check in Steps 13 and 14.

## Step 13. Run the selected P16 configuration

The selected command runs the customer-segmentation recommendation from
Step 11 independently of its archived CSVs. It fits on the 33,209 bookings
arriving before 2017 and scores the 8,762 January–April 2017 validation
bookings. P16 uses LeadTime, TotalNights, TotalGuests, and the unchanged
IsRepeatedGuest flag. Training-derived upper IQR clipping is applied to
LeadTime and TotalNights, followed by RobustScaler and the 80% numeric PCA
target; the saved fit retained all three numeric dimensions. The fixed GMM
uses five spherical components, reg_covar=0.01, five initializations,
300 iterations, and seed 42.

Run it with:

```powershell
python main.py --model gmm --gmm-experiment selected
```

The command reports validation metrics and original-unit cluster profiles,
and writes `results.csv` and `cluster_profiles.csv` to
`outputs/clustering/gmm_selected/` (or beneath the directory supplied with
`--gmm-output-dir`). The seed-42 Step 11 profiles are the reference; component
IDs can differ while cluster profiles and shares match.

## Step 14. Evaluate P16 on later arrivals

### Purpose and method

This is unsupervised segmentation of City Hotel bookings. Step 14 asks
whether P16's five booking profiles remain interpretable after April 2017.
Every booking receives a component assignment, even if its likelihood is
weak; assignment counts alone do not show whether the groups describe the
data well.

Run the evaluation independently of the archived results:

```powershell
python main.py --model gmm --gmm-experiment selected-evaluation
```

The current cleaned file contains 33,209 training bookings from
2015-07-01 through 2016-12-31, 8,762 validation bookings from 2017-01-01
through 2017-04-30, and 11,302 later bookings from 2017-05-01 through
2017-08-31. The date gates assign each source row to at most one split.
Preprocessing and the model are fit once on the pre-2017 training bookings.
That fixed P16 pipeline uses training-derived upper IQR clipping on
LeadTime and TotalNights, RobustScaler, the 80% PCA target (which retains
all three numeric dimensions), and the unchanged IsRepeatedGuest flag.
The model has five spherical components, reg_covar=0.01, five
initializations, max_iter=300, and random_state=42. The same fitted
preprocessing and component IDs are used for both evaluation periods.

The command saves [cluster comparison](../outputs/step14_final/gmm_selected_evaluation/cluster_comparison.csv)
and [split metrics](../outputs/step14_final/gmm_selected_evaluation/split_metrics.csv)
in the separate verification output directory used for this run. By
default, it writes to `outputs/clustering/gmm_selected_evaluation/`, or
beneath the directory supplied with `--gmm-output-dir`. The comparison contains
original-unit medians and repeat-guest rates, counts, shares, share changes,
and supported concentration flags. Split metrics include date ranges,
clipping, mean per-booking log-likelihood, and the share below the
validation log-likelihood 5th percentile. The cutoff is a descriptive
reference, not a significance test.

### Results

The validation counts and shares reproduce the P16 seed-42 Step 11 result
with the same component IDs. Between validation and later arrivals, the
largest frequency shifts were component 1, down from 35.8% to 21.9%
(-13.9 percentage points), and component 3, up from 14.1% to 31.4%
(+17.3 points). Component 0's short-notice solo profile remains
recognizable: its median lead time is 11 days, party size remains one, and
its share falls from 13.6% to 9.5%; its median stay shifts from two nights
to one. Component 4 also changes in profile, with median lead time rising
from 63 to 129 days and median stay from five to six nights, while its
median party size remains three. The evidence therefore indicates both a
change in how often the learned patterns appear and some changes in the
booking profiles within those groups.

Mean log-likelihood decreases from -3.295 in validation to -4.025 later.
Using the validation 5th-percentile cutoff of -7.180, 5.0% of validation
bookings and 9.9% of later bookings fall below it. The weak-fit tail is
therefore more common in the later slice under this descriptive check.

### Limitations

The later period was accessed in earlier exploratory work and excluded
from P16 fitting and selection in the recorded Step 11 workflow; it is
historically exposed, not a previously untouched test set. This comparison
describes only the cleaned City Hotel bookings and the periods above. It
does not establish performance at other hotels or in future periods.

The shared [cleaning script](../clean_data.py) prepares H2_cleaned2 by
imputing missing Children with the whole-input median, replacing missing
Country values, removing zero-guest bookings and ADR=5400 rows, and parsing
reservation-status dates (invalid dates become missing). It then removes
exact duplicate rows to produce H2_cleaned3 and replaces literal NULL
Agent and Company values with Unknown. These data-dependent imputations
and row filters happen before the chronological split; in particular,
Children imputation uses the whole input rather than training only. The
raw H2.csv and intermediate H2_cleaned2.csv are not available in this
workspace, so the provenance of the current
`data/cleaned/H2_cleaned3.csv` cannot be independently confirmed. No method
in this evaluation is attributed to the cited paper.

## Step 15. Explore improvements to the selected GMM

### Development setup

These follow-up experiments trained on the same 33,209 arrivals before
2017. January–April 2017 supplied 8,762 validation bookings. The
screening runs used a fixed sample of 1,000 validation bookings for
separation metrics. The finalist runs scored all 8,762 in the same
shared mixed reference space. Cluster-size and concentration summaries
always use all validation bookings. Seeds were 42, 101, 202, 303, and 404
when five runs were used. ADR and cancellation were used for descriptive
profiles after group assignment.

May–August was already seen in earlier exploration. An intermediate
check also compared party-size weights on those bookings. The joint
grid below used January–April only. Treat any new May–August comparison
as a later-period check on historically exposed data.

### Results that led to the joint search

| Comparison | Main GMM finding |
|---|---|
| Add one or two features to P16 | On the shared screening sample, adding MarketSegment or ReservedRoomType improved silhouette from 0.222 to 0.247 or 0.246 respectively. Both had seed agreement close to 1. |
| Scaling and transformation | Standard scaling with MarketSegment gave 0.286 on the sample. Log transforms on lead time and nights lowered shared silhouette for both leading feature sets. |
| Group count and covariance | Five spherical groups scored 0.286 on the sample, compared with 0.228 for four and 0.263 for six under the matched settings. Diagonal covariance scored lower at all three group counts. |
| Weekend and engineered features | Adding an IncludesWeekend flag did not improve GMM separation or stability. Weekend share adjusted for stay length gave 0.279 versus 0.277 in a matched three-seed full-data comparison, with lower stability. Arrival weekday, minor share, and planning time adjusted for stay length showed no clear gain. |
| Party-size weight | Reducing the weight from 1.0 to 0.75 dropped full silhouette from 0.272 to 0.232. Exact-count concentration fell from 46.1% to zero, while the distinct short-notice solo profile merged into a broader group. |
| Covariance and regularization | Tied and full covariance produced groups below 5% in at least one screening fit. With spherical covariance, increasing regularization from 0.01 to 0.05 improved full silhouette from 0.272 to 0.309 and mean seed ARI from 0.871 to 0.997. |
| Intermediate regularization | Full silhouettes at 0.02, 0.03, and 0.04 were 0.305, 0.307, and 0.308. The largest group grew from 41.3% to 42.4% across that range. |

### Automatic joint tuning

The model inputs were LeadTime, TotalNights, TotalGuests, IsRepeatedGuest,
and MarketSegment. The trial configurations used clipping on lead time
and nights with training-derived limits of 375 days and 10 nights,
standard scaling for the numeric inputs, full weight for TotalGuests,
and no log transform or PCA. MarketSegment used the existing
training-fitted categorical encoder, with rare levels pooled. All fits
used spherical covariance, five initializations, and at most 300
iterations.

The grid crossed 4, 5, and 6 groups, regularization values 0.02, 0.035,
and 0.05, and market weights 0.25, 0.50, and 0.75. The weight controls the
distance between different known market categories in the encoded space.
All 27 configurations were screened at seed 42. For advancement, the
smallest group had to contain at least 5% of validation bookings and the
largest at most 50%. The two best eligible configurations and the best
eligible configuration at each group count advanced, with duplicates
removed. Two earlier settings were added as controls.

| Groups | Regularization | Market weight | Shared sample silhouette | Smallest group | Largest group | Converged |
|---:|---:|---:|---:|---:|---:|---|
| 5 | 0.05 | 0.75 | 0.3158 | 12.6% | 43.9% | Yes |
| 5 | 0.05 | 0.25 | 0.3153 | 13.0% | 42.6% | Yes |
| 5 | 0.035 | 0.75 | 0.3151 | 13.4% | 42.3% | Yes |
| 5 | 0.05 | 0.5 | 0.3151 | 12.9% | 42.6% | Yes |
| 5 | 0.035 | 0.5 | 0.3147 | 13.6% | 42.1% | Yes |
| 5 | 0.035 | 0.25 | 0.3146 | 13.7% | 42.1% | Yes |
| 5 | 0.02 | 0.75 | 0.3131 | 14.1% | 41.6% | Yes |
| 5 | 0.02 | 0.25 | 0.3112 | 14.1% | 41.1% | Yes |
| 5 | 0.02 | 0.5 | 0.3111 | 14.1% | 41.3% | Yes |
| 4 | 0.05 | 0.75 | 0.2946 | 14.5% | 48.8% | Yes |
| 4 | 0.05 | 0.5 | 0.2934 | 14.5% | 48.7% | Yes |
| 4 | 0.05 | 0.25 | 0.2908 | 13.3% | 56.5% | Yes |
| 4 | 0.035 | 0.75 | 0.2899 | 14.3% | 47.8% | Yes |
| 4 | 0.035 | 0.5 | 0.2893 | 14.2% | 47.5% | Yes |
| 4 | 0.035 | 0.25 | 0.2844 | 13.8% | 54.4% | Yes |
| 4 | 0.02 | 0.75 | 0.2810 | 13.8% | 45.6% | Yes |
| 4 | 0.02 | 0.5 | 0.2744 | 13.7% | 44.7% | Yes |
| 6 | 0.05 | 0.5 | 0.2724 | 7.6% | 33.1% | Yes |
| 6 | 0.035 | 0.75 | 0.2692 | 8.7% | 31.6% | Yes |
| 6 | 0.035 | 0.5 | 0.2683 | 9.1% | 31.3% | Yes |
| 6 | 0.035 | 0.25 | 0.2680 | 9.3% | 31.0% | Yes |
| 6 | 0.05 | 0.25 | 0.2664 | 6.4% | 27.2% | Yes |
| 6 | 0.05 | 0.75 | 0.2664 | 6.4% | 28.0% | Yes |
| 6 | 0.02 | 0.75 | 0.2663 | 9.5% | 30.5% | Yes |
| 6 | 0.02 | 0.5 | 0.2659 | 9.6% | 30.3% | Yes |
| 6 | 0.02 | 0.25 | 0.2656 | 9.6% | 30.1% | Yes |
| 4 | 0.02 | 0.25 | 0.2148 | 13.9% | 35.3% | Yes |

### Full-validation finalists

Scores and cluster shares below are averaged across five seeds. ARI
measures how consistently the same bookings are grouped across seeds.
The flagged share is the percentage of all validation bookings assigned
to groups where one exact guest or night count covers at least 95% of
the group and is at least 15 percentage points more common than overall.
The profiling check also requires the group to cover at least 0.5% of
bookings.

| Groups | Reg. | Market weight | Shared silhouette | Davies–Bouldin | Smallest | Largest | Exact-count flagged | Mean ARI | Min ARI | Converged |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| 5 | 0.05 | 0.75 | 0.3112 | 1.084 | 12.6% | 43.9% | 59.4% | 1.0 | 1.0 | 5/5 |
| 5 | 0.05 | 0.25 | 0.3091 | 1.0803 | 13.0% | 42.6% | 58.1% | 1.0 | 1.0 | 5/5 |
| 4 | 0.05 | 0.75 | 0.2875 | 1.3642 | 13.6% | 53.7% | 35.6% | 0.8116 | 0.686 | 5/5 |
| 6 | 0.05 | 0.5 | 0.2627 | 1.1143 | 7.5% | 33.3% | 65.8% | 0.9968 | 0.9921 | 5/5 |
| 5 | 0.02 | 0.5 | 0.305 | 1.0891 | 14.1% | 41.3% | 56.5% | 0.9997 | 0.9993 | 5/5 |
| 5 | 0.05 | 0.5 | 0.3089 | 1.082 | 12.9% | 42.7% | 58.1% | 0.9968 | 0.9921 | 5/5 |

Five groups gave the strongest separation in this search. The
highest-silhouette candidate (0.05 regularization, 0.75 market weight)
scored 0.3112. The provisional selection (0.02 regularization, 0.50
market weight) scored 0.3050, with a smaller largest group and lower
exact-count concentration. Both had near-perfect seed agreement.
Silhouette remained modest and the 0.006 difference is too small to
settle which configuration generalizes better.

The provisional selection produced the following seed-42 profiles.
Rates and durations are described in the original booking units.

| Booking profile | Share | Median lead time | Median nights | Median guests |
|---|---:|---:|---:|---:|
| Short-notice solo | 15.14% | 10 days | 2 | 1 |
| Far-ahead bookings for two | 14.57% | 180 days | 3 | 2 |
| Mid-lead stays for two | 41.35% | 35 days | 3 | 2 |
| Longer stays for two | 14.85% | 46 days | 6 | 2 |
| Larger parties, half with a minor | 14.08% | 51 days | 3 | 3 |

The follow-up search was run locally using the existing project helpers.
The results above record the trial settings and scores. There is
currently no dedicated command or saved output CSV for this joint grid.

### Later-period comparison of the two finalists

Each fixed configuration was refit on the same 33,209 pre-2017 bookings at
seeds 42, 101, 202, 303, and 404. Each fit assigned both January–April
validation bookings and all 11,302 arrivals from May–August 2017.
Preprocessing and model parameters came from training. The same
training-fitted mixed reference space was used to compare separation.
All 10 fits converged and all five components received later bookings.
The weak-fit rate is the share of later bookings below that fit's
January–April fifth-percentile log-likelihood threshold.

| Regularization | Market weight | Jan–Apr silhouette | May–Aug silhouette | May–Aug Davies–Bouldin | May–Aug largest group | May–Aug exact-count flagged | May–Aug weak fits | May–Aug mean ARI |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0.02 | 0.50 | 0.3050 | 0.2644 | 1.1648 | 32.3% | 41.0% | 10.9% | 0.9996 |
| 0.05 | 0.75 | 0.3112 | 0.2737 | 1.1585 | 33.4% | 44.3% | 10.6% | 1.0000 |

The five profiles remained recognizable under both settings. The table
below shows the 0.02/0.50 seed-42 fit, with January–April on the left of
each arrow and May–August on the right. ADR and cancellation are
observed descriptions calculated after grouping.

| Booking profile | Share | Median lead time | Median nights | Median guests | Median ADR | Cancellation rate |
|---|---:|---:|---:|---:|---:|---:|
| Short-notice solo | 15.1% → 10.6% | 10 → 12 days | 2 → 2 | 1 → 1 | 88.00 → 116.83 | 17.9% → 17.7% |
| Far-ahead bookings for two | 14.6% → 32.3% | 180 → 192 days | 3 → 3 | 2 → 2 | 99.00 → 116.10 | 51.0% → 42.8% |
| Mid-lead stays for two | 41.4% → 30.4% | 35 → 38 days | 3 → 3 | 2 → 2 | 96.00 → 137.11 | 29.1% → 31.3% |
| Longer stays for two | 14.8% → 13.0% | 46 → 122 days | 6 → 7 | 2 → 2 | 94.52 → 132.00 | 35.9% → 38.9% |
| Larger parties, about half with a minor | 14.1% → 13.7% | 51 → 82 days | 3 → 3 | 3 → 3 | 144.34 → 190.05 | 36.8% → 35.2% |

For the segmentation goal, retain 0.02 regularization and 0.50 market
weight as the recommended GMM. Its later-period silhouette was 0.0093
below the higher-separation option. It had a smaller largest group and
fewer bookings in exact-count groups in both periods, with near-identical
assignments across seeds. Both models showed more overlap and roughly
twice the validation reference share of weak fits on later bookings.
This is a descriptive temporal check on a historically exposed period.

Reproduce the recommended configuration at seed 42 with:

```powershell
python main.py --model gmm --gmm-experiment tuned-evaluation
```

The command writes the cluster comparison, split metrics, and weak-fit
breakdowns by month and cluster to
`outputs/clustering/gmm_tuned_evaluation/` by default. The split metrics
include separation scores in the shared mixed reference space. The
earlier Step 13 and Step 14 commands reproduce the original P16 fits.

### Detailed record of the follow-up approaches

Steps 1–14 above document the original GMM development and selection.
The tables below record the subsequent trial batches, including variants
that performed worse. Unless marked full validation, silhouette is the
shared mixed-space score on the fixed 1,000-booking validation sample.
Group shares and ARI use all 8,762 validation bookings. Scores are seed
means unless stated otherwise. K-Means appears only as a comparison in
batches where it was run. GMM remains the project model.

#### Audit of all 31 source columns and controlled feature additions

The column audit described every field against the original P16
validation assignments before adding inputs. It considered party
composition, weekday and weekend stays, market/channel, customer type,
room and meal, country, booking history, arrival dates, booking process
fields, and booking outcomes. Party composition and a separate weekend
indicator could add information within equal-size parties and
equal-length stays. Market and room type showed distinct profiles.
Customer type already had a tuned alternative in P24. Related fields
such as Agent and DistributionChannel can duplicate the market signal.
Arrival date fields supported the chronological comparison. Outcome
and operational fields, including current cancellation and assigned
room, stayed out of fitting. ADR and current cancellation describe the
resulting groups.

Each following row used P16's five-component spherical GMM, original
clipping and robust scaling, and regularization 0.01 across five seeds.
Added binary features used 0/1 values and categorical features used
the existing encoding at weight 0.50. The customer-type variant replaced
the repeat-guest flag.

| Feature variant | Shared silhouette | Mean ARI | Smallest–largest mean group |
|---|---:|---:|---:|
| P16 | 0.222 | 0.806 | 12.3%–34.2% |
| + HasMinor | 0.207 | 0.798 | 12.2%–29.9% |
| + IncludesWeekend | 0.207 | 0.962 | 8.8%–33.7% |
| + MarketSegment | 0.247 | 1.000 | 9.6%–32.1% |
| + ReservedRoomType | 0.246 | 1.000 | 9.7%–32.2% |
| CustomerType swap | 0.217 | 0.864 | 12.6%–36.9% |
| + HasMinor + IncludesWeekend | 0.207 | 0.977 | 8.6%–33.0% |
| + HasMinor + MarketSegment | 0.242 | 0.904 | 10.2%–32.2% |

MarketSegment and ReservedRoomType advanced because they improved both
separation and seed agreement. HasMinor distinguished some larger
parties but reduced overall separation when added alone.

#### Scaling and transformations

The GMM trials held the five-component spherical model and
regularization 0.01 fixed. Training-derived clipping preceded scaling
and any transformation; the log option applied to lead time and nights
together after clipping. The P16 80% PCA setting retained every numeric
dimension, so the comparison used the same full-rank numeric coordinates
without explicitly fitting PCA. The nominal weight was 0.50. K-Means
benchmarks used five groups and matching robust-scaled features.
All rows used five seeds.

| Model | Feature addition | Scaler | Transform | Shared silhouette | Mean ARI |
|---|---|---|---|---:|---:|
| GMM | P16 | robust | none | 0.222 | 0.806 |
| GMM | MarketSegment | robust | none | 0.247 | 1.000 |
| GMM | MarketSegment | robust | log1p | 0.146 | 0.943 |
| GMM | MarketSegment | standard | none | 0.286 | 0.871 |
| GMM | MarketSegment | standard | log1p | 0.141 | 0.999 |
| GMM | MarketSegment | minmax | none | -0.019 | 1.000 |
| GMM | MarketSegment | minmax | log1p | 0.003 | 0.954 |
| GMM | ReservedRoomType | robust | none | 0.246 | 1.000 |
| GMM | ReservedRoomType | robust | log1p | 0.139 | 0.884 |
| GMM | ReservedRoomType | standard | none | 0.267 | 0.702 |
| GMM | ReservedRoomType | standard | log1p | 0.137 | 0.993 |
| GMM | ReservedRoomType | minmax | none | 0.095 | 1.000 |
| GMM | ReservedRoomType | minmax | log1p | 0.013 | 0.797 |
| KMeans | P16 | robust | none | 0.250 | 0.836 |
| KMeans | MarketSegment | robust | none | 0.252 | 0.998 |
| KMeans | ReservedRoomType | robust | none | 0.257 | 0.744 |

Standard scaling with MarketSegment was the best GMM in this batch.
The tested log and MinMax recipes were weaker on the common evaluation
space. A transform of lead time alone is a separate question.

#### Component count and covariance

This batch kept MarketSegment at weight 0.50, with regularization 0.01
for GMM. It compared 4, 5, and 6 components for spherical and diagonal
GMMs, with matched K-Means benchmarks and a robust-scaled GMM control.
All rows used five seeds.

| Model | Scaler | Groups | Covariance | Shared silhouette | Mean ARI | Largest mean group |
|---|---|---:|---|---:|---:|---:|
| GMM | robust | 5 | spherical | 0.247 | 1.000 | 32.2% |
| GMM | standard | 4 | spherical | 0.228 | 0.635 | 36.9% |
| GMM | standard | 4 | diag | 0.038 | 0.629 | 68.9% |
| GMM | standard | 5 | spherical | 0.286 | 0.871 | 31.4% |
| GMM | standard | 5 | diag | 0.118 | 1.000 | 43.9% |
| GMM | standard | 6 | spherical | 0.263 | 1.000 | 29.4% |
| GMM | standard | 6 | diag | 0.037 | 0.818 | 55.5% |
| KMeans | standard | 4 | — | 0.304 | 0.871 | 46.7% |
| KMeans | standard | 5 | — | 0.315 | 1.000 | 41.8% |
| KMeans | standard | 6 | — | 0.273 | 1.000 | 32.3% |

Five spherical components led the GMM comparisons. Diagonal covariance
consistently reduced separation at the tested settings. K-Means was
also evaluated on the full validation set as a reference, where shared
silhouette was 0.3104 versus 0.2724 for the matched five-group GMM.
The largest mean group was 41.8% versus 31.4%, and exact-count flagged
shares were 57.9% versus 46.1%.

#### Weekend indicator and engineered features

The first weekend test added a 0/1 IncludesWeekend column at weight
0.50 or 1.00. Both models used the same five-group, standard-scaled
MarketSegment setup as before. ARI versus baseline compares
assignments at matched seeds.

| Model | Weekend weight | Shared silhouette | Mean seed ARI | Mean ARI versus baseline |
|---|---:|---:|---:|---:|
| GMM | 0 | 0.286 | 0.871 | 1.000 |
| GMM | 0.5 | 0.249 | 0.735 | 0.592 |
| GMM | 1 | 0.230 | 0.735 | 0.702 |
| KMeans | 0 | 0.315 | 1.000 | 1.000 |
| KMeans | 0.5 | 0.315 | 1.000 | 0.996 |
| KMeans | 1 | 0.302 | 0.843 | 0.885 |

The full-weight feature could separate weekend and weekday stays even
within a fixed length, but reduced overall separation and stability.
The half-weight feature barely changed the K-Means assignments.

The next screen compared six engineered representations and a control
at three seeds (42, 101, 202). The adjusted weekend share subtracted
the training mean at the same number of nights, then used a multiplier
of two. The arrival weekday used sine and cosine coordinates at
weight 0.35. Minor share was the fraction of the party made up of
children or babies. Adjusted planning time replaced ordinary lead
time with clipped log lead time relative to the training median for
stays of similar length and then standardized it.

| Feature representation | GMM sample silhouette | K-Means sample silhouette |
|---|---:|---:|
| Control | 0.2901 | 0.3152 |
| Adjusted weekend share | 0.2869 | 0.3060 |
| Arrival weekday | 0.2681 | 0.3060 |
| Minor share | 0.2823 | 0.3152 |
| Adjusted planning time | 0.1406 | 0.1453 |
| Adjusted weekend share and arrival weekday | 0.2817 | 0.3150 |
| Minor share and adjusted planning time | 0.1421 | 0.1450 |

On all validation bookings, adjusted weekend share moved GMM silhouette
from 0.2774 to 0.2786 over three seeds, with lower seed stability.
Minor share reproduced the K-Means score of 0.3104, and its GMM
follow-up fell to silhouette 0.2530 and mean ARI 0.8092 over five seeds.
These features stayed out of the selected GMM.

#### Guest-count weight and regularization

Party-size weights below multiply the standardized TotalGuests column.
All other settings were fixed for a five-seed comparison.

| Model | Guest-count weight | Shared silhouette | Mean ARI | Exact-count flagged |
|---|---:|---:|---:|---:|
| GMM | 1.00 | 0.286 | 0.871 | 46.1% |
| GMM | 0.75 | 0.241 | 1.000 | 0.0% |
| GMM | 0.50 | 0.182 | 0.862 | 0.0% |
| GMM | 0.25 | 0.169 | 0.992 | 0.0% |
| KMeans | 1.00 | 0.315 | 1.000 | 57.9% |
| KMeans | 0.75 | 0.253 | 0.999 | 0.0% |
| KMeans | 0.50 | 0.176 | 0.993 | 0.0% |
| KMeans | 0.25 | 0.177 | 0.996 | 0.0% |

Of the reduced weights, 0.75 gave the strongest sample separation.
On full validation it achieved 0.2320 for GMM and 0.2447 for K-Means.
The GMM's short-notice solo group merged with broader short-notice
bookings. In a separate seed-42 GMM check, May–August silhouette was
0.2316 at original weight and 0.1804 at 0.75, so the original guest
weight was kept for tuning.

The next GMM screen held the group count at five, used MarketSegment
weight 0.50, and compared spherical, tied, and full covariance across
three seeds. The smallest column shows the smallest group found across
those seeds.

| Covariance | Regularization | Shared silhouette | Smallest across seeds | Mean ARI |
|---|---:|---:|---:|---:|
| spherical | 0.001 | 0.283 | 13.7% | 0.770 |
| spherical | 0.01 | 0.290 | 14.0% | 0.786 |
| spherical | 0.05 | 0.315 | 12.8% | 0.995 |
| tied | 0.001 | 0.201 | 2.7% | 0.511 |
| tied | 0.01 | 0.295 | 2.8% | 0.997 |
| tied | 0.05 | 0.310 | 2.7% | 1.000 |
| full | 0.001 | -0.006 | 2.0% | 1.000 |
| full | 0.01 | 0.214 | 1.9% | 0.889 |
| full | 0.05 | 0.302 | 4.0% | 0.966 |

On the full validation set and five seeds, spherical regularization
0.05 improved silhouette from 0.2724 to 0.3089 relative to 0.01.
The largest group grew from 31.4% to 42.7%. Intermediate regularization
values produced the following full-validation results.

| Regularization | Shared silhouette | Mean ARI | Largest mean group | Exact-count flagged |
|---:|---:|---:|---:|---:|
| 0.02 | 0.3050 | 0.9997 | 41.3% | 56.5% |
| 0.03 | 0.3070 | 0.9997 | 41.9% | 57.2% |
| 0.04 | 0.3082 | 0.9988 | 42.4% | 57.7% |

The smaller middle values retained most of the separation gain with
slightly more balanced groups. The automatic grid and later-period
comparison above record the final comparison of regularization, market
weight, and group count.

### Benchmark diagnostic and recommended next experiment

The seed-42 benchmark reproduced the selected GMM's silhouette
(0.3050 in January–April and 0.2644 in May–August). Weak fits increased
from 439 of 8,762 (5.0%) to 1,225 of 11,302 (10.8%). July and August
had rates of 15.8% and 14.5%, compared with 5.7% in May and 7.8% in June.
The far-ahead group accounted for 686 of 1,225 later weak fits. Its
weak-fit bookings had a median lead time of 328.5 days versus 179 days
among its other bookings. The longer-stay group had the highest later
weak-fit rate (23.0%); its weak fits typically booked 184 days ahead
for eight nights, versus 110 days and six nights among the others.

This points to a focused next test: apply a mild square-root transform
to LeadTime alone and compare it with the current benchmark. Stay
length can remain separate in that first test, since the longer-stay
group suggests both features may matter. Use development data for
tuning and check that the far-ahead and longer-stay profiles remain
recognizable. The existing benchmark provides
[monthly and group counts](../outputs/clustering/gmm_tuned_evaluation/weak_fits_by_month_and_cluster.csv)
and [profiles of weak and other fits](../outputs/clustering/gmm_tuned_evaluation/weak_fit_profiles.csv).

### Lead-time-only square-root transformation

This test asked whether compressing long lead times would strengthen
the selected GMM. Both versions used the same 33,209 training bookings,
8,762 January–April validation bookings, and five seeds. Lead time was
first clipped at the original training-derived bound of 375 days, then
square-root transformed before standardization in the challenger.
Stay length, party size, binary and categorical inputs, and all model
settings stayed fixed. Both versions were scored in the same shared
mixed reference space. May–August was outside this comparison.

| Lead-time representation | Full-validation silhouette | Davies–Bouldin | Mean ARI | Largest mean group | Exact-count flagged |
|---|---:|---:|---:|---:|---:|
| Clipped days, benchmark | 0.3050 | 1.0891 | 0.9997 | 41.3% | 56.5% |
| Square root of clipped days | 0.2501 | 1.1660 | 1.0000 | 29.5% | 43.6% |

The challenger was stable and more balanced, but separation declined.
The far-ahead group's median went from 180 days in the benchmark to
116 days in the broad earlier-booking group after transformation, with
the share rising from 14.6% to 26.8% (seed 42). Keep the benchmark's
lead-time representation. A possible follow-up is a tail-only
transformation that preserves the distinctions between ordinary lead
times and compresses only the extreme end. Derive the threshold from
training bookings and compare the resulting profiles on development
data first.

### Compressing only unusually long lead times

This test followed the square-root comparison. It applied a piecewise
transform to clipped lead time before standardization. Values at or
below the threshold were preserved. Each extra day above it counted
as 0.50 or 0.75 days. The two thresholds were the 90th and 95th raw
training percentiles (177 and 220 days). The existing 375-day clipping
bound and the other features and model settings were fixed. All
comparisons used the same pre-2017 training data and January–April
validation data. May–August was outside this comparison.

The four variants and benchmark were screened on the fixed validation
sample at seeds 42, 101, and 202. ARI uses the entire validation set.

| Lead-time threshold | Slope above threshold | Shared sample silhouette | Mean ARI |
|---|---:|---:|---:|
| Benchmark | 1.00 | 0.3112 | 0.9995 |
| 177 days (90th training percentile) | 0.50 | 0.2366 | 0.7114 |
| 177 days (90th training percentile) | 0.75 | 0.2735 | 0.7077 |
| 220 days (95th training percentile) | 0.50 | 0.3066 | 1.0000 |
| 220 days (95th training percentile) | 0.75 | 0.2102 | 1.0000 |

The strongest challenger and benchmark were checked on all 8,762
validation bookings across five seeds. The tail silhouette is the
average individual silhouette for the 407 bookings above 220 days,
computed against all validation bookings in the shared mixed space.
The far-ahead share reports how many of those 407 bookings were
assigned to the component with the highest median lead time.

| Configuration | Full silhouette | Tail silhouette | Davies–Bouldin | Largest group | Exact-count flagged | Tail assigned to far-ahead group | Mean ARI |
|---|---:|---:|---:|---:|---:|---:|---:|
| Benchmark | 0.3050 | 0.3579 | 1.0891 | 41.3% | 56.5% | 96.1% | 0.9997 |
| 220 days, 0.50 slope | 0.3013 | 0.3389 | 1.0932 | 40.2% | 55.3% | 93.4% | 1.0000 |

The best challenger preserved the five profiles and slightly reduced
largest-group share and exact-count concentration. It weakened
separation overall and for the specific long-lead bookings that
motivated the test. At seed 42 the far-ahead group's median went from
180 to 173 days, and its share went from 14.6% to 15.9%. Keep the
existing lead-time preprocessing. The next targeted experiment can
test the nights cap independently: the later weak fits in the
longer-stay group typically lasted eight nights, versus six among its
other bookings. Check the stay-length distribution and report how
many bookings each cap affects before interpreting the result.

### Ten-night versus fourteen-night cap

The fixed GMM benchmark assigned all 67 May–August bookings above
10 nights to its longer-stay group at seed 42, and all 67 fell below
the January–April likelihood cutoff. Of these, 62 lasted 11–14 nights
and five lasted more than 14 nights. They made up 19.8% of the longer-stay
group's 338 weak fits and 5.5% of the 1,225 weak fits overall. The
other 271 weak fits in that group lasted at most 10 nights. These
counts show where the cap applies; they do not establish that the cap
caused the weak fits.

The comparison changed only the stay-length cap before standardization.
It kept the 375-day lead-time cap, the same four other inputs, and the
selected five-component spherical model. The 10-night cap affected 258
training bookings and 84 validation bookings. The 14-night cap affected
105 and 37 respectively. Both candidates trained on pre-2017 bookings
and were checked on all January–April bookings across five seeds. No
14-night challenger was scored on May–August.

| Night cap | Overall silhouette | Silhouette on the 84 stays above 10 nights | Davies–Bouldin | Mean ARI | Largest mean group | Exact-count flagged |
|---:|---:|---:|---:|---:|---:|---:|
| 10 | 0.3050 | 0.2096 | 1.0891 | 0.9997 | 41.3% | 56.5% |
| 14 | 0.2690 | 0.1268 | 1.2029 | 0.7308 | 37.3% | 59.1% |

The 14-night cap produced silhouette of about 0.305 in three runs
and 0.214 in the other two. Keep the 10-night limit: it preserved the
longer-stay profile and was more stable and better separated, including
for bookings above 10 nights. The next check is to evaluate the fixed
benchmark across chronological development windows and see whether
the same booking profiles recur before investing in more feature tuning.

### Expanding-window check of the five booking profiles

The selected configuration was held fixed across three chronological
development folds. Each fold refit the preprocessing and model using
only bookings before its evaluation window. All five seeds were used,
with five initializations each. The folds cover different periods and
training-set sizes, so changes cannot be attributed solely to season
or sample size. The folds are a retrospective robustness check on data
already used in this project.

| Evaluation window | Earlier training bookings | Evaluation bookings | Shared mixed silhouette | Mean seed ARI | Weak-fit share |
|---|---:|---:|---:|---:|---:|
| 2016-05-01 to 2016-08-31 | 13,983 | 9,909 | 0.223 | 0.787 | 13.5% |
| 2016-09-01 to 2016-12-31 | 23,892 | 9,317 | 0.259 | 0.685 | 7.6% |
| 2017-01-01 to 2017-04-30 | 33,209 | 8,762 | 0.305 | 1.000 | 5.0% |

For this check a booking was marked as a weak fit if its likelihood was
below the fifth percentile of likelihoods **on that run's training
bookings**. This reference differs from the January–April validation
cutoff used in the May–August benchmark. Shared reference-space
preprocessing was also fitted using only each fold's training
bookings.

For interpretation only, seed-42 components were matched one-to-one to
the five previously named benchmark profiles by closeness of median
lead time, nights and guests. The matching was a descriptive aid and
does not establish that groups are identical across folds or seeds.
Each cell shows median lead time (days), nights, guests, and the
share of that group below its training-based threshold.

| Profile | May–Aug 2016 | Sep–Dec 2016 | Jan–Apr 2017 |
|---|---|---|---|
| short-notice solo | 7 d / 1 n / 1 guests / 0.2% | 13 d / 1 n / 1 guests / 1.1% | 10 d / 2 n / 1 guests / 0.1% |
| far-ahead for two | 156 d / 3 n / 2 guests / 27.4% | 210.5 d / 3 n / 2 guests / 21.8% | 180 d / 3 n / 2 guests / 13.0% |
| mid-lead for two | 19 d / 2 n / 2 guests / 0.4% | 45 d / 3 n / 2 guests / 0.0% | 35 d / 3 n / 2 guests / 0.3% |
| longer stays for two | 75 d / 5 n / 2 guests / 25.6% | 66 d / 7 n / 2 guests / 34.1% | 46 d / 6 n / 2 guests / 14.2% |
| larger parties | 51 d / 3 n / 3 guests / 12.7% | 51 d / 3 n / 3 guests / 5.1% | 51 d / 3 n / 3 guests / 6.1% |

The seed-42 profiles were recognizable in all three folds, but seed
agreement was weaker in both 2016 windows. Far-ahead and longer-stay
groups repeatedly had higher weak-fit rates than the short-notice solo
and mid-lead groups. Keep the current benchmark. The next focused test
can compare five and fifteen initializations across the same folds to
see whether the weaker seed agreement comes from different starting
solutions. Preserve the selected recipe for that comparison.

### Joint tuning across the three chronological windows

The earlier joint grid selected settings using January–April 2017.
This follow-up used all three expanding-window development folds
described above, with the same training boundaries and fixed set of
five spherical components. The grid crossed regularization 0.01,
0.02 and 0.05 with MarketSegment weights 0.25, 0.50 and 0.75. All
other inputs, standard scaling, clipping, and the five model
initializations stayed fixed.

Screening used three seeds (42, 101 and 202) and the same 1,000
evaluation bookings per fold for each candidate. Eligible fits
converged and produced group shares from 5% to 55%. The two best
eligible candidates by mean silhouette and the benchmark were
checked with two additional seeds on the full evaluation windows.
Fold means below weight each time window equally. ARI uses the full
evaluation bookings in its window.

| Regularization | Market weight | Mean sample silhouette | Mean seed ARI |
|---:|---:|---:|---:|
| 0.01 | 0.25 | 0.2325 | 0.7478 |
| 0.01 | 0.50 | 0.2438 | 0.8677 |
| 0.01 | 0.75 | 0.2368 | 0.7360 |
| 0.02 | 0.25 | 0.2479 | 0.8251 |
| 0.02 | 0.50 | 0.2619 | 0.9175 |
| 0.02 | 0.75 | 0.2750 | 0.9200 |
| 0.05 | 0.25 | 0.3003 | 0.9810 |
| 0.05 | 0.50 | 0.2936 | 0.8786 |
| 0.05 | 0.75 | 0.3026 | 0.9902 |

| Regularization | Market weight | May–Aug 2016 silhouette | Sep–Dec 2016 silhouette | Jan–Apr 2017 silhouette | Mean full silhouette | Mean seed ARI |
|---:|---:|---:|---:|---:|---:|---:|
| 0.02 | 0.50 | 0.2226 | 0.2591 | 0.3050 | 0.2622 | 0.8239 |
| 0.05 | 0.75 | 0.2744 | 0.3217 | 0.3112 | 0.3024 | 0.9913 |
| 0.05 | 0.25 | 0.2690 | 0.3186 | 0.3091 | 0.2989 | 0.9829 |

The 0.05/0.75 candidate improved silhouette in every window relative
to the 0.02/0.50 benchmark. Agreement rose especially in
September–December 2016, from 0.685 to 1.000. Seed-42 inspection
retained the five recognizable profiles. In the three windows the
short-notice solo profile had median lead times of 7, 12 and 11
days, while the longer-stay profile had median lengths of 7, 6 and
6 nights. The largest group in the candidate's full runs ranged
from 33.7% to 43.9% across windows. Its January–April exact-count
flagged share was 59.4% at seed 42, versus 56.5% for the benchmark.
Using the training-based weak-fit threshold at seed 42, the
candidate also had more weak fits in May–August 2016 (16.7% versus
13.5%); improved separation and stability did not resolve every
weak fit.

Recommend 0.05 regularization and 0.75 market weight as the new
lead GMM based on these development folds. The 2017 May–August
comparison earlier in this report already showed the same
candidate had slightly higher silhouette and a higher exact-count
flagged share than the benchmark. No settings were tuned using
that period in this follow-up. The current `tuned-evaluation`
command remains the original 0.02/0.50 benchmark. A separate
reproduction entry point for the new lead is the next integration
step.

### Feature contribution and feature-addition decision

This batch answers which inputs contribute to the five booking
profiles under the current recipe. It uses the three chronological
development windows above and fixes five spherical components,
0.05 regularization, and five initializations. Numeric features use
the same standard scaling and original clips when present.
MarketSegment and ReservedRoomType each use categorical weight 0.75
when present. Each removal changes one input and each addition or
substitution is reported separately. The two common evaluation spaces
were kept fixed within each fold. Both contain information from the
original numeric inputs, so removal estimates are evidence about
preserving the project's common booking geometry rather than universal
feature importance.

Screening averaged three seeds and the same 1,000 evaluation
bookings per fold. The strongest addition and the repeat-guest
removal were checked against the current recipe on full evaluation
windows at five seeds.

| Variant | Shared numeric sample silhouette | Shared mixed sample silhouette | Mixed change vs. control | Mean seed ARI |
|---|---:|---:|---:|---:|
| Current | 0.3692 | 0.3026 | 0.0000 | 0.9902 |
| Remove LeadTime | 0.2419 | 0.1892 | -0.1134 | 0.9999 |
| Remove TotalNights | 0.3143 | 0.2526 | -0.0500 | 1.0000 |
| Remove TotalGuests | 0.2278 | 0.1810 | -0.1216 | 0.9950 |
| Remove IsRepeatedGuest | 0.3588 | 0.2919 | -0.0107 | 0.8995 |
| Remove MarketSegment | 0.3626 | 0.2952 | -0.0074 | 0.9509 |
| Add ReservedRoomType | 0.3729 | 0.3074 | 0.0048 | 0.9888 |
| Replace market with room | 0.3700 | 0.3023 | -0.0003 | 0.9999 |

| Variant | May–Aug 2016 mixed silhouette | Sep–Dec 2016 | Jan–Apr 2017 | Mean full mixed silhouette | Mean seed ARI | Largest group in any run |
|---|---:|---:|---:|---:|---:|---:|
| Current | 0.2744 | 0.3217 | 0.3112 | 0.3024 | 0.9913 | 43.9% |
| Add ReservedRoomType | 0.2746 | 0.3281 | 0.3200 | 0.3076 | 0.9932 | 46.5% |
| Remove IsRepeatedGuest | 0.2577 | 0.3200 | 0.3088 | 0.2955 | 0.9321 | 42.9% |

Keep LeadTime, TotalNights and TotalGuests as the core inputs. Removing
any of the three reduced separation across all three windows. Guest
count and lead time had the largest effects. Retain IsRepeatedGuest
for the current recipe because removing it reduced full separation and
overall seed agreement, with most of the stability loss in the first
window. MarketSegment had a smaller positive contribution in the
screen. Room type can substitute for MarketSegment with nearly the same
sample score, so either can be prioritized based on the business
question and availability at booking time.

ReservedRoomType is the strongest tested addition to the current
recipe, with a full mixed silhouette gain of 0.0051. Its gain in the
first window was only 0.0002, and the largest group grew to 46.5% in
January–April 2017. The seed-42 profiles still followed the same five
recognizable patterns. Keep the five-input recipe as the default.
Advance room type only if profiling at comparable party size and stay
length shows a distinction useful for room planning. Keep ADR and
cancellation as outcome summaries. Previous tests of HasMinor,
weekend and other engineered features remain documented above.

### Decisions for all 31 source columns

The goal is to find recurring, interpretable booking patterns. Three
numeric inputs form the core: LeadTime, TotalNights (weekday plus weekend
nights), and TotalGuests (adults plus children plus babies). The
previous single-feature removal experiments established their importance
in the five-input GMM. This follow-up compared eligible additions to the
same three-input core.

| Source column | Role in this study | Reason |
|---|---|---|
| `IsCanceled` | Outcome profile | Observed cancellation rate after assignment. |
| `LeadTime` | Core input | Booking lead time. Removal weakened separation across all windows. |
| `ArrivalDateYear` | Time split | Defines chronological training and evaluation windows. |
| `ArrivalDateMonth` | Time split and profile | Supports period checks and seasonality summaries. |
| `ArrivalDateWeekNumber` | Calendar profile | Overlaps other arrival-date fields. |
| `ArrivalDateDayOfMonth` | Calendar source | Builds arrival dates; the prior arrival-weekday test showed no clear gain. |
| `StaysInWeekendNights` | Derived-feature source | Part of TotalNights and the tested IncludesWeekend flag. |
| `StaysInWeekNights` | Derived-feature source | Part of TotalNights together with weekend nights. |
| `Adults` | Derived-feature source | Part of TotalGuests. |
| `Children` | Derived-feature source | Part of TotalGuests and HasMinor. |
| `Babies` | Derived-feature source | Part of TotalGuests and HasMinor. |
| `Meal` | Tested categorical input | Captures meal preferences and was also tested with the leading single addition. |
| `Country` | Tested categorical input | Exploratory geographic context. Use the recorded booking field, with rare categories pooled. |
| `MarketSegment` | Tested categorical input | Booking-market context and an input in the current benchmark. |
| `DistributionChannel` | Tested categorical input | Sales-route alternative. It overlaps strongly with MarketSegment. |
| `IsRepeatedGuest` | Tested binary input | The current benchmark uses it for repeat-guest status. |
| `PreviousCancellations` | History profile | Sparse and dependent on when previous outcomes were recorded. |
| `PreviousBookingsNotCanceled` | Derived-feature source | Tested a flag for any previous noncanceled booking. Verify history was available at the chosen scoring time. |
| `ReservedRoomType` | Tested categorical input | Booked room preference. Check whether the value was available at the chosen scoring time. |
| `AssignedRoomType` | Operations profile | The room ultimately assigned can reflect later operations. |
| `BookingChanges` | Operations profile | Changes can occur after the booking was made. |
| `DepositType` | Operations profile | May reflect payments made after the intended scoring cutoff. |
| `Agent` | Acquisition profile | A high-cardinality ID that can duplicate booking-route information. |
| `Company` | Acquisition profile | A high-cardinality ID, unknown for about 94% of training bookings. |
| `DaysInWaitingList` | Operations profile | Depends on events that can occur after booking. |
| `CustomerType` | Tested categorical input | Captures transient, linked, group or contract booking context. |
| `ADR` | Rate profile | Summarize recorded daily rates after grouping. |
| `RequiredCarParkingSpaces` | Service profile | Rare and may reflect requests recorded after booking. |
| `TotalOfSpecialRequests` | Service profile | Useful for describing service needs; request timing requires verification before operational use. |
| `ReservationStatus` | Outcome profile | Final reservation status. |
| `ReservationStatusDate` | Outcome profile | Date associated with the reservation status. |

HasMinor means the booking includes at least one child or baby.
IncludesWeekend means it includes a weekend night.
HasPriorKeptBooking means at least one previous booking was recorded
as noncanceled. Derived history and other snapshot fields may need
point-in-time verification for a scoring system used at booking time.

### Matched selection from the three-feature core

The GMM and preprocessing were fixed: five spherical groups,
regularization 0.05, five initializations, standard scaling and the
original training-derived clipping. Trial binary inputs used 0/1 and
categorical inputs used the same training-fitted encoding at weight
0.75, pooling rare levels. Country and DistributionChannel values were
stripped of surrounding whitespace. The three expanding-window
development splits and common reference spaces were the same as in the
previous comparisons. The shared numeric space contains the three core
inputs; the shared mixed space is the existing common project space. It
does not contain Country, so the Country gain was measured without
adding geographic distances to the score.

Three seeds screened each variant on the same 1,000 bookings per fold.
All ten single additions were tested. The three best eligible singles by
mixed silhouette (Country, ReservedRoomType and Meal) were then crossed
in pairs. The current five-input configuration was scored as a control.
Eligible variants converged and had no group under 5% or over 55% in
any seed-window run.

| Addition to the core | Shared numeric sample silhouette | Shared mixed sample silhouette | Mean seed ARI |
|---|---:|---:|---:|
| None (three-feature core) | 0.2996 | 0.2415 | 0.6225 |
| `IsRepeatedGuest` | 0.3626 | 0.2952 | 0.9509 |
| `MarketSegment` | 0.3588 | 0.2919 | 0.8995 |
| `ReservedRoomType` | 0.3685 | 0.3009 | 0.9842 |
| `HasMinor` | 0.3582 | 0.2920 | 0.9820 |
| `IncludesWeekend` | 0.3545 | 0.2898 | 0.9097 |
| `CustomerType` | 0.3659 | 0.2979 | 0.9952 |
| `DistributionChannel` | 0.3673 | 0.2995 | 0.9715 |
| `Meal` | 0.3677 | 0.2998 | 0.9882 |
| `Country` | 0.3747 | 0.3088 | 0.9998 |
| `HasPriorKeptBooking` | 0.3614 | 0.2938 | 0.9827 |
| `IsRepeatedGuest` + `MarketSegment` | 0.3692 | 0.3026 | 0.9902 |
| `Country` + `ReservedRoomType` | 0.3722 | 0.3053 | 1.0000 |
| `Country` + `Meal` | 0.3755 | 0.3098 | 0.9999 |
| `ReservedRoomType` + `Meal` | 0.3668 | 0.2995 | 0.9907 |

The leading single, leading pair, the strongest room-planning candidate,
and the two controls were evaluated on full windows using five seeds.
Window means give each period equal weight.

| Addition to the core | May–Aug 2016 | Sep–Dec 2016 | Jan–Apr 2017 | Mean full mixed silhouette | Mean seed ARI |
|---|---:|---:|---:|---:|---:|
| None (three-feature core) | 0.1874 | 0.2978 | 0.2697 | 0.2516 | 0.7164 |
| `IsRepeatedGuest` + `MarketSegment` | 0.2744 | 0.3217 | 0.3112 | 0.3024 | 0.9913 |
| `Country` | 0.2767 | 0.3286 | 0.3221 | 0.3091 | 0.9999 |
| `Country` + `Meal` | 0.2767 | 0.3300 | 0.3235 | 0.3101 | 1.0000 |
| `ReservedRoomType` | 0.2713 | 0.3174 | 0.3072 | 0.2987 | 0.9905 |

Country was the best single addition. Meal added only 0.0010 to the
mean full silhouette when paired with Country, while removing Country
from that pair returned Meal's weaker single-feature screening score.
This favors the four-input Country configuration over the five-input
pair when using separation and simplicity together. ReservedRoomType
was the best single option if the goal is explaining room demand and
room type is known at the scoring time. It did not beat the current
five-input control in the full-window comparison.

### Later-period check of the selected feature sets

The four candidates below were fit on the 33,209 pre-2017 bookings
and evaluated on all 11,302 May–August 2017 bookings at five seeds.
This period had already been explored earlier in the project.
Silhouette, ARI and largest-group share summarize the five seeds.
Exact-count flagged share is for seed 42.

| Addition to the core | Shared mixed silhouette | Mean seed ARI | Largest group across seeds | Exact-count flagged, seed 42 |
|---|---:|---:|---:|---:|
| `IsRepeatedGuest` + `MarketSegment` | 0.2737 | 1.0000 | 33.4% | 44.3% |
| `Country` | 0.2786 | 1.0000 | 34.5% | 45.6% |
| `Country` + `Meal` | 0.2790 | 1.0000 | 34.7% | 45.9% |
| `ReservedRoomType` | 0.2696 | 0.9873 | 32.5% | 43.2% |

The Country model retained the familiar five profile shapes. The
table shows later-period original-unit profiles at seed 42.

| Later-period share | Median lead time | Median nights | Median guests |
|---:|---:|---:|---:|
| 11.2% | 13 days | 2 | 1 |
| 34.5% | 44 days | 3 | 2 |
| 14.7% | 88 days | 3 | 3 |
| 11.3% | 129 days | 7 | 2 |
| 28.4% | 203 days | 3 | 2 |

The four-input combination (LeadTime, TotalNights, TotalGuests,
Country) is the empirical feature-selection winner when prioritizing
separation and simplicity. Its gain over the current five-input model
was modest in development and in the later check. In the short-notice
solo group, for example, the most common country accounted for 37.7%
with Country in the model and 37.9% with the current benchmark. The
geographic distributions and the behavioral profile shapes therefore
give little evidence of a new type of booking. Use the four-input
configuration if the project accepts geography as contextual input.
Retain the five-input behavioral benchmark if the intended use does
not call for geography. Keep Meal and ReservedRoomType as profile
fields for the general booking-pattern objective. No existing command
was changed for this feature-selection comparison.

### Exhaustive feature-set screening and staged GMM tuning

The follow-up moved from sequential feature addition to testing every
subset of size 2 through 10 from a practical pool of ten inputs:
LeadTime, TotalNights, TotalGuests, Country, IsRepeatedGuest,
MarketSegment, ReservedRoomType, HasMinor, IncludesWeekend and Meal.
The earlier 31-column decisions remain the record for exclusions and
profiling. ADR and cancellation were outside the model inputs.

**Screen.** All 1,013 feature sets were run with three preprocessing
recipes, for 3,039 screening rows. The recipes were standard scaling,
robust scaling, and standard scaling with log1p on lead time alone.
Timing caps came from earlier training bookings and were applied
before any transform. Numeric scaling was fitted on training;
categorical blocks used the existing training-fitted encoder and
weight 0.75, and binary features used 0/1. Recipes coincide when they
differ only in treatment of an absent feature. This screen fixed five
spherical components and regularization 0.05. It used 2,200 earlier
training bookings for fitting and 600 September–December 2016
evaluation bookings, at seed 42 with one initialization. Reference
distances used the same mixed space across the candidates.
2,261 rows met the screen's convergence and 5%–55% group size criteria.
The best eligible result for each feature-set size is below.

| Inputs | Preprocessing | Screening silhouette | Feature set |
|---:|---|---:|---|
| 2 | robust | 0.2725 | `LeadTime`, `TotalGuests` |
| 3 | robust | 0.2821 | `LeadTime`, `TotalGuests`, `Country` |
| 4 | standard | 0.3114 | `LeadTime`, `TotalGuests`, `Country`, `Meal` |
| 5 | standard | 0.3270 | `LeadTime`, `TotalNights`, `TotalGuests`, `Country`, `MarketSegment` |
| 6 | standard | 0.3278 | `LeadTime`, `TotalNights`, `TotalGuests`, `Country`, `ReservedRoomType`, `Meal` |
| 7 | standard | 0.3288 | `LeadTime`, `TotalNights`, `TotalGuests`, `Country`, `IsRepeatedGuest`, `MarketSegment`, `ReservedRoomType` |
| 8 | standard | 0.3295 | `LeadTime`, `TotalNights`, `TotalGuests`, `Country`, `IsRepeatedGuest`, `MarketSegment`, `ReservedRoomType`, `Meal` |
| 9 | standard | 0.3171 | `LeadTime`, `TotalNights`, `TotalGuests`, `Country`, `IsRepeatedGuest`, `MarketSegment`, `ReservedRoomType`, `HasMinor`, `IncludesWeekend` |
| 10 | standard | 0.2549 | `LeadTime`, `TotalNights`, `TotalGuests`, `Country`, `IsRepeatedGuest`, `MarketSegment`, `ReservedRoomType`, `HasMinor`, `IncludesWeekend`, `Meal` |

**Tune.** The best eligible screen for each feature count, the
leading overall screens, and the two controls yielded 17 distinct
feature-plus-preprocessing configurations. Six GMM settings per
configuration gave 102 candidates. The grid included 4, 5 and 6 groups
under spherical covariance, a diagonal five-group alternative, and
regularization 0.02, 0.05 and 0.08 at the spherical five-group setting.
Each ran on the three expanding-window development folds, with up to
4,500 earlier training bookings and 1,000 evaluation bookings per fold
at seed 42 and one initialization.

**Confirm.** The three highest-ranked eligible feature sets and two
controls were fitted on all training bookings and evaluated on all
bookings in their respective windows. The full comparison used seeds
42, 101, 202, 303 and 404, with five initializations each. All final
candidates used standard scaling and spherical covariance. The first
column counts inputs; the largest-group column shows the worst
development window and seed. The 9-input candidate breached the 55%
maximum group-size criterion. The other four candidates were checked
on all 11,302 May–August 2017 bookings at the same five seeds.
May–August had been explored in earlier project work.

| Inputs | Feature set | Groups | Regularization | Mean full development silhouette | Largest development group | May–Aug 2017 silhouette |
|---:|---|---:|---:|---:|---:|---:|
| 9 | `LeadTime`, `TotalNights`, `TotalGuests`, `Country`, `IsRepeatedGuest`, `MarketSegment`, `ReservedRoomType`, `HasMinor`, `IncludesWeekend` | 4 | 0.05 | 0.3233 | 58.1% | — |
| 7 | `LeadTime`, `TotalNights`, `TotalGuests`, `Country`, `IsRepeatedGuest`, `MarketSegment`, `ReservedRoomType` | 5 | 0.08 | 0.3150 | 49.6% | 0.2828 |
| 7 | `LeadTime`, `TotalNights`, `TotalGuests`, `Country`, `IsRepeatedGuest`, `MarketSegment`, `Meal` | 5 | 0.08 | 0.3150 | 49.5% | 0.2826 |
| 4 | `LeadTime`, `TotalNights`, `TotalGuests`, `Country` | 5 | 0.05 | 0.3091 | 47.1% | 0.2786 |
| 5 | `LeadTime`, `TotalNights`, `TotalGuests`, `IsRepeatedGuest`, `MarketSegment` | 5 | 0.05 | 0.3024 | 43.9% | 0.2737 |

The two seven-input versions are nearly tied. The room-type version
retained the short-notice solo, far-ahead, mid-lead, longer-stay and
larger-party profiles. Its mean development seed ARI was 0.9998 and
its later-period seed ARI was 0.9998. A high silhouette alone did not
earn selection: the nine-input model scored higher while putting
58.1% of one development window into a single group.

### Matched test of whether the extra inputs helped

The four-input model contains LeadTime, TotalNights, TotalGuests and
Country. The seven-input model adds IsRepeatedGuest, MarketSegment
and ReservedRoomType. Both were checked at both regularization
values, using five spherical groups, standard scaling and the same
five seeds. Later-period concentration is measured at seed 42.

| Inputs | Regularization | Mean full development silhouette | May–Aug 2017 silhouette | Largest May–Aug group | Exact-count flagged in May–Aug |
|---:|---:|---:|---:|---:|---:|
| 4 | 0.05 | 0.3091 | 0.2786 | 34.5% | 45.6% |
| 4 | 0.08 | 0.3137 | 0.2814 | 36.4% | 47.7% |
| 7 | 0.05 | 0.3113 | 0.2808 | 35.5% | 46.8% |
| 7 | 0.08 | 0.3150 | 0.2828 | 37.3% | 48.8% |

At 0.08 regularization, the seven-input configuration's gain over
the four-input model was about 0.0013 in development and 0.0014 in
May–August. The four-input GMM at 0.08 regularization is the preferred
general booking-segmentation configuration for this search. It had
nearly the same separation, perfect later seed agreement, and a
slightly smaller largest later group. Keep the seven-input version as
an alternative for a project that explicitly needs room and channel
information. The GMM's separation remained modest under both. The
screen covered every feature subset under the three named recipes.
The full-data tuning and checks focused on shortlisted candidates.

Run records and original-unit profiles:
[screening](../outputs/clustering/gmm_feature_combinations/screening.csv),
[tuning](../outputs/clustering/gmm_feature_combinations/tuning.csv),
[full results by window](../outputs/clustering/gmm_feature_combinations/finalists_by_window.csv),
[finalist profiles](../outputs/clustering/gmm_feature_combinations/finalist_profiles_seed42.csv),
[later-period results](../outputs/clustering/gmm_feature_combinations/later_period.csv),
[matched development comparison](../outputs/clustering/gmm_feature_combinations/matched_feature_check.csv),
and [matched later comparison](../outputs/clustering/gmm_feature_combinations/matched_feature_later.csv).
These were experimental runs. The existing CLI still runs its
previously documented configurations.

### Diagnosing the modest silhouette

This check used the selected four inputs, original clipping, standard
scaling, spherical covariance and 0.08 regularization. Fits used
all 33,209 pre-2017 training bookings. January–April supplied all 8,762
validation bookings, scored in the same mixed reference space. Each
group-count candidate used three seeds (42, 101 and 202) and five
initializations per seed.

| Components | Mean silhouette | Largest group, mean | Largest group, worst seed |
|---:|---:|---:|---:|
| 2 | 0.3584 | 77.7% | 77.7% |
| 3 | 0.3427 | 67.7% | 67.7% |
| 4 | 0.3372 | 59.7% | 61.2% |
| 5 | 0.3261 | 49.0% | 49.0% |

Fewer components improved the metric but put more than 55% of bookings
in one group at every tested smaller group count. The five-group
seed-42 silhouette below was calculated per booking and grouped by
assigned component. A negative value means the booking had a smaller
average reference-space distance to another group than to its assigned
group. This is a geometric diagnostic without known true labels.

| Booking profile | Bookings | Mean silhouette | Negative silhouette | Most common nearest alternative |
|---|---:|---:|---:|---|
| far-ahead for two | 995 | 0.2804 | 6.7% | mid-lead for two |
| short-notice solo | 1424 | 0.3985 | 0.0% | mid-lead for two |
| longer stays for two | 780 | 0.0354 | 45.9% | mid-lead for two |
| mid-lead for two | 4289 | 0.3877 | 0.0% | short-notice solo |
| larger parties | 1274 | 0.2513 | 0.2% | mid-lead for two |

The longest-stay group had overlapping geometry with the mid-lead
two-guest group. The longer-stay bookings had a median of seven
nights, but both profiles had two guests and similar enough values on
other inputs that many bookings were near the broader group. This
check maintained five groups for the broad segmentation goal. Any
future attempt to improve separation should target this overlap and
use an additional behaviorally relevant input if one is available.
The earlier X02 exception-focused result shows that a score above
0.5 was reachable in this data at the cost of placing almost every
booking in a single group.

### Feature ranking by shifting one input at a time

Sebastian Sarasti's [Feature Selection for Clustering article](https://medium.com/@sebitas.alejo/feature-selection-for-clustering-7db2c8a1e405)
and the [FeatClus source](https://github.com/sebassaras02/featclus/blob/master/src/featclus/model.py)
describe a sensitivity test. For each feature, shifting its values down
by a fixed number of rows breaks its alignment with the other booking
fields. The newly missing top rows are removed, clustering is refit,
and the shifted silhouette scores are averaged. Importance is the
absolute difference between that average and the original silhouette.
A ranking therefore measures the size of the effect in a particular
model. A shift can raise or lower the score.

The article-style local reproduction applied MinMax scaling, PCA
retaining 80% of variance, and default DBSCAN to a randomized
2,200-booking sample of pre-2017 arrivals. The shifts were 25, 50,
75 and 100 rows. The same ten candidate inputs as the combination
search were used. For multi-level booking categories, their encoded
columns moved together, preserving valid category representations.
As in the published scoring code, silhouette was measured in the
input representation rather than the PCA coordinates. The unshifted
run produced 105 groups, 13.1% noise, and silhouette -0.6198;
excluding noise gave -0.6114. This default DBSCAN result is not
directly comparable to the shared mixed-space GMM validation metrics.

| Rank | Input | Mean shifted silhouette | Absolute change | Mean noise |
|---:|---|---:|---:|---:|
| 1 | `LeadTime` | -0.5612 | 0.0586 | 13.6% |
| 2 | `MarketSegment` | -0.6625 | 0.0427 | 20.0% |
| 3 | `Meal` | -0.6478 | 0.0280 | 19.0% |
| 4 | `Country` | -0.5954 | 0.0243 | 13.9% |
| 5 | `ReservedRoomType` | -0.6419 | 0.0221 | 17.1% |
| 6 | `HasMinor` | -0.6401 | 0.0204 | 16.8% |
| 7 | `IncludesWeekend` | -0.6341 | 0.0143 | 13.7% |
| 8 | `TotalGuests` | -0.6082 | 0.0116 | 17.0% |
| 9 | `TotalNights` | -0.6159 | 0.0038 | 13.6% |
| 10 | `IsRepeatedGuest` | -0.6188 | 0.0010 | 13.7% |

For the GMM adaptation, each chronological fold used the same
five-component spherical configuration at regularization 0.08, the
same ten candidate inputs, standard scaling, and training-fitted
categorical encoding at weight 0.75. Each fit used 4,900 rows from a
randomized 5,000-row training sample, dropping the first 100 positions
uniformly so the control and all shifted fits had equal row counts.
Only training was shifted. Preprocessing was learned from the
unaltered training fold before shifting, and the evaluation bookings
and their shared distance space were unchanged. Four shifts across
three folds gave 12 comparisons per input. The ranking follows the
article's absolute change, with signed mean drop shown for interpretation.

| GMM rank | Input | Mean silhouette drop |
|---:|---|---:|
| 1 | `LeadTime` | 0.0280 |
| 2 | `ReservedRoomType` | 0.0248 |
| 3 | `Country` | 0.0242 |
| 4 | `HasMinor` | 0.0185 |
| 5 | `TotalGuests` | 0.0139 |
| 6 | `MarketSegment` | 0.0125 |
| 7 | `TotalNights` | 0.0076 |
| 8 | `Meal` | 0.0065 |
| 9 | `IsRepeatedGuest` | 0.0061 |
| 10 | `IncludesWeekend` | 0.0044 |

The three highest-ranked prefixes were then fitted on full training
windows using five initializations and three seeds (42, 101, 202)
and scored on all evaluation bookings in each of the same three
development windows. Means weight the windows equally. Smallest
and largest group shares show the extremes over the nine runs.
May–August 2017 was outside this experiment.

| Candidate | Inputs | Mean full mixed silhouette | Smallest group | Largest group | Mean seed ARI |
|---|---|---:|---:|---:|---:|
| Top 3 | LeadTime, ReservedRoomType, Country | 0.0671 | 2.1% | 66.1% | 0.9186 |
| Top 4 | LeadTime, ReservedRoomType, Country, HasMinor | 0.1520 | 3.2% | 63.0% | 0.9588 |
| Top 5 | LeadTime, ReservedRoomType, Country, HasMinor, TotalGuests | 0.2750 | 3.7% | 49.7% | 1.0000 |
| Four-feature benchmark | LeadTime, TotalNights, TotalGuests, Country | 0.3137 | 7.5% | 49.0% | 0.9999 |

Lead time was influential in both rankings. Room type and Country
ranked highly in the adapted GMM, while nights and guests ranked lower
than in their removal tests. The ranking describes how much an input
influenced a ten-input fit when its relationship with other inputs was
broken, so it cannot resolve redundancy or identify the best small
feature set on its own. The full-window benchmark outperformed all
three ranked prefixes and met the previously used size criteria.
Keep lead time, stay length, party size and Country for the current
segmentation goal. Use shift importance as a diagnostic if it is useful
for explaining the model.

Saved intermediate results:
[article-style ranking](../outputs/clustering/gmm_article_feature_selection/article_style_dbscan_ranking.csv),
[GMM ranking](../outputs/clustering/gmm_article_feature_selection/gmm_shift_ranking.csv),
[all GMM shifts](../outputs/clustering/gmm_article_feature_selection/gmm_shifts.csv),
and [full validation runs](../outputs/clustering/gmm_article_feature_selection/validation.csv).

### Comparison informed by published hotel segmentation studies

Chalupa and Petricek clustered reservations from a four-star Prague
hotel for a pricing study. Their inputs included lead time, stay
length, distribution channel, reservation and arrival day, average
room rate and payment conditions. The method was Two-Step clustering,
so the study provides feature ideas and segment examples rather than
a directly comparable GMM score.
[Study](https://journals.sagepub.com/doi/10.1177/13567667221122107)

A separate Prague study by the same authors used a log-likelihood
criterion for mixed continuous and nominal inputs. It explicitly
distinguished early-bookers, long-stayers, last-minute travellers
and several pricing or channel groups. This supports inspecting
timing and channel profiles and motivates considering a mixture
with a categorical likelihood in future.
[Full report](https://dergipark.org.tr/en/download/article-file/3651080)

The original dataset paper defines lead time as the difference
between the recorded arrival date and entry into the property
management system. We therefore reconstructed weekday of booking
entry from arrival date minus raw lead time. The paper also
describes reported ADR as lodging transactions divided by nights and
notes that some fields can reflect changes before arrival. ADR and
cancellation were retained for describing the clusters. They were
excluded from the fit. Verify which values were available at initial
booking before interpreting this as a live segmentation model.
[City Hotel dataset and definitions](https://repositorio.iscte-iul.pt/server/api/core/bitstreams/88f580a0-b8a6-4e35-9910-cba3968e3351/content)

The local adaptation kept the current GMM (five spherical groups,
regularization 0.08, standard scaling, five initializations) fixed.
The benchmark used LeadTime, TotalNights, TotalGuests and Country.
Channel used the same nominal encoder and 0.75 weight as Country.
Booking and arrival weekdays used sine/cosine coordinates of radius
0.35. Benchmark and five variants were trained on earlier bookings
and scored on the three full development windows in the fixed mixed
reference space, with seeds 42, 101 and 202.

| Variant | May–Aug 2016 | Sep–Dec 2016 | Jan–Apr 2017 | Mean silhouette | Mean seed ARI | Largest group across runs |
|---|---:|---:|---:|---:|---:|---:|
| Benchmark | 0.2817 | 0.3333 | 0.3261 | 0.3137 | 0.9999 | 49.0% |
| Booking weekday | 0.2624 | 0.3340 | 0.3264 | 0.3076 | 0.9280 | 49.1% |
| Both weekdays | 0.2828 | 0.3343 | 0.3268 | 0.3146 | 0.9999 | 49.2% |
| Add distribution channel | 0.2830 | 0.3340 | 0.3266 | 0.3145 | 0.9994 | 49.2% |
| Channel and booking weekday | 0.2830 | 0.3344 | 0.3268 | 0.3148 | 0.9996 | 49.2% |
| Channel in place of country | 0.2799 | 0.3191 | 0.3220 | 0.3070 | 0.9997 | 48.6% |

Adding channel and booking weekday gave the highest score, by only
0.0010 relative to the benchmark. In the January–April seed-42
profiles, the same short-notice solo, longer-stay, far-ahead,
larger-party and mid-lead groups were still identifiable. A profile
difference worth reporting is that 17.7% of the short-notice solo
group used the direct channel versus 4.8% of the far-ahead group.
Those are observed channel shares, not the purpose of travel. The
benchmark remains the recommendation for general booking segmentation.
May–August 2017 was outside this comparison.
[Summary](../outputs/clustering/gmm_hotel_study_comparison/comparison.csv)
and [January–April profiles](../outputs/clustering/gmm_hotel_study_comparison/booking_profiles_seed42.csv).

### Two timing features versus broader booking groups

A classmate reported a silhouette near 0.47 from three clusters built
from lead time and nights. The classmate's exact data split, scaling,
model and score space were not available. This local comparison uses
the same 33,209 pre-2017 training and 8,762 January–April validation
bookings for all configurations, with seeds 42, 101 and 202, five
initializations, and the training-derived clips. Three-component
timing models were tried with standard, robust and MinMax scaling
using spherical covariance and regularization 0.08. The P02-style
reference used robust scaling, full covariance, and regularization
0.01. The four-input benchmark used standard scaling, five spherical
components, and regularization 0.08.

| Run | Silhouette in its own fitted space | Common mixed silhouette | Largest mean group | Mean seed ARI |
|---|---:|---:|---:|---:|
| Timing standard | 0.4315 | 0.2723 | 66.0% | 0.4861 |
| Timing robust | 0.4330 | 0.2812 | 70.2% | 0.4831 |
| Timing minmax | Undefined | Undefined | 100.0% | 1.0000 |
| Timing P02 reference | 0.3509 | 0.2091 | 57.2% | 0.4946 |
| Four-input benchmark | 0.3114 | 0.3261 | 49.0% | 1.0000 |

The MinMax fit assigned all validation bookings to one component at
each seed. Its silhouette is undefined. Other native-space scores are
useful for understanding each fit but compare different distances.

The following controlled check crossed two versus four inputs with
three versus five groups, using the same standard scaling, spherical
covariance and regularization 0.08. The common timing space uses
clipped and standardized lead time and nights for every comparison.
The common mixed space is the project's broader reference geometry.

| Inputs | Groups | Common timing silhouette | Common mixed silhouette | Largest mean group |
|---:|---:|---:|---:|---:|
| 2 | 3 | 0.4315 | 0.2723 | 66.0% |
| 2 | 5 | 0.3710 | 0.1690 | 48.7% |
| 4 | 3 | 0.0692 | 0.3427 | 67.7% |
| 4 | 5 | 0.0514 | 0.3261 | 49.0% |

Three groups improved the timing-only model in the common timing
space. At seed 42, it found a mainstream group (76.0%, median lead
time 31 days and three nights), a far-ahead group (13.7%, 189 days
and three nights) and a longer-stay group (10.2%, 65 days and seven
nights). All three had a median party size of two. The groups are
useful for planning around booking timing and stay length.

With the four inputs, the three-group version led on the shared mixed
score but put 67.7% of bookings in one group. The four-input five-group
GMM gives the broader booking profiles and stays within the 55% maximum
group-size rule. These checks illustrate that both the number of
groups and the evaluation space affect silhouette. They cannot
establish which of the classmate's choices produced the reported 0.47.

### Matched Country versus ReservedRoomType comparison

Both versions used LeadTime, TotalNights and TotalGuests, with either
Country or ReservedRoomType as the fourth input. Training-only clips,
standard scaling, the categorical distance weight of 0.75, and five
spherical components with regularization 0.08 were fixed. Each fit used
five initializations. Both variants were evaluated at seeds 42, 101,
202, 303 and 404 in the same three full chronological development
windows and the May–August 2017 period. The mixed reference includes
room type and omits Country; the numeric reference uses the three core
behavioral inputs. May–August had been explored before this comparison.

| Fourth feature | Evaluation window | Numeric silhouette | Mixed silhouette | Mean seed ARI | Largest group across seeds |
|---|---|---:|---:|---:|---:|
| Country | May–Aug 2016 | 0.3378 | 0.2817 | 1.0000 | 33.2% |
| Country | Sep–Dec 2016 | 0.4042 | 0.3333 | 0.9998 | 44.3% |
| Country | Jan–Apr 2017 | 0.3975 | 0.3261 | 1.0000 | 49.0% |
| Country | May–Aug 2017 | 0.3395 | 0.2814 | 1.0000 | 36.4% |
| ReservedRoomType | May–Aug 2016 | 0.3351 | 0.2783 | 1.0000 | 32.0% |
| ReservedRoomType | Sep–Dec 2016 | 0.4006 | 0.3297 | 0.9996 | 43.9% |
| ReservedRoomType | Jan–Apr 2017 | 0.3938 | 0.3220 | 1.0000 | 48.1% |
| ReservedRoomType | May–Aug 2017 | 0.3376 | 0.2790 | 1.0000 | 35.5% |

Country had higher silhouette in both spaces in each window. The
development mean mixed silhouettes were 0.3137 for Country and
0.3100 for room type. Room type gave slightly more balanced sizes.
The two models assigned very similar bookings together. Mean paired
ARI across seeds was 0.942, 0.976 and 0.966 in the three development
windows.

For room planning, the seed-42 conditional profile compared room
shares among three-night stays for parties of two or three. Each
reported group-by-stratum cell contained at least 100 bookings.
For two guests staying three nights, the January–April D-room shares
in the far-ahead and mid-lead groups were 14.8% and 18.0% with room
type in the fit. The Country model already showed the same contrast
(14.0% and 18.1%). In May–August, the corresponding shares were
18.1% and 22.1% for the room model and 17.5% and 22.5% for Country.
This is a difference in booked room mix within comparable stays,
and adding room type did little to sharpen it in this comparison.
For the general booking-pattern goal, retain Country and profile
reserved room type after assignment. Booking-time availability of
country still requires verification before operational use.

[Matched comparison](../outputs/clustering/gmm_country_vs_room/comparison.csv)
and [room shares within comparable bookings](../outputs/clustering/gmm_country_vs_room/room_share_within_matching_bookings.csv).

### Train and profile the final booking-segmentation benchmark

Run `python main.py --model gmm --gmm-experiment booking-segments`.
The command fits LeadTime, TotalNights, TotalGuests and Country on
pre-2017 bookings at seed 42. The numeric features are clipped where
applicable and standardized using training data. Country uses the
training-fitted nominal encoder at weight 0.75. The model uses five
spherical components, five initializations, and regularization 0.08.
The same fitted model assigns both January–April and May–August
bookings to groups. May–August was already examined in earlier work.

The command saves the shared-space metrics, original-unit group
profiles, and full room and meal distributions to
`outputs/clustering/gmm_booking_segments/`. Room type, meal, presence of
minors, recorded ADR and observed cancellation describe the assigned
groups. No outcome is passed into the fitting or prediction matrices.
ADR medians use available recorded rates. Cancellation rates are
observed shares. The existing P16 and tuned MarketSegment commands
reproduce their respective earlier benchmarks.

The saved seed-42 run trained on 33,209 bookings. It scored 0.3261
on 8,762 January–April validation bookings and 0.2814 on 11,302
May–August bookings in the shared mixed reference space. The share
below the validation likelihood cutoff rose from 5.0% to 10.7%.
In January–April, about half of the larger-party group included a
child or baby, and that group had median recorded ADR 144.50.
The short-notice solo group's median ADR was 86.40. These are
descriptive comparisons after assignment.

[Saved metrics](../outputs/clustering/gmm_booking_segments/split_metrics.csv),
[cluster profiles](../outputs/clustering/gmm_booking_segments/cluster_profiles.csv),
and [room and meal distributions](../outputs/clustering/gmm_booking_segments/room_and_meal_profiles.csv).

### Mixed continuous, count and categorical components

This comparison kept lead time, nights, guests and Country and five
groups. The benchmark was the selected spherical GMM with regularization
0.08. Two experimental mixture models used a Gaussian density for
the clipped, standardized lead time and categorical probabilities for
Country. One used Poisson probabilities for clipped nights and for
guest count minus one. The other estimated smoothed probabilities for
the individual integer counts. Rare and previously unseen country
levels were pooled, categorical probabilities used a 0.5 pseudocount,
and Gaussian variance had a floor of 0.08. The component likelihood
factored over the four fields. This changes both the distributions
and their effective influence relative to the original distance-weighted
encoding; it does not isolate an effect of one feature.

Each experimental fit was initialized from the corresponding GMM's
training membership probabilities and refined using expectation
maximization. No evaluation bookings were used for fitting. Three
seeds were run in each of the three development windows and the
historically exposed May–August 2017 window. Every comparison scored all
evaluation bookings in the same shared mixed space.

| Model | May–Aug 2016 silhouette | Sep–Dec 2016 | Jan–Apr 2017 | May–Aug 2017 | Longest group median nights, Jan–Apr | Smallest Jan–Apr group |
|---|---:|---:|---:|---:|---:|---:|
| Current GMM | 0.2817 | 0.3333 | 0.3261 | 0.2814 | 7 | 8.9% |
| Poisson counts | 0.0799 | 0.0695 | 0.0526 | 0.0811 | 3 | 2.1% |
| Count probabilities | 0.0911 | 0.0845 | 0.0875 | 0.0837 | 4 | 3.3% |

The mixed-type fits substantially reduced overall separation in all
four windows. They cleared the exact-count concentration flag in
these runs and consistently grouped across seeds, but neither retained
the distinct seven-night profile. In the January–April Poisson model,
all five groups had a median party size of two and the longest group
median was three nights. The smoothed count model produced a
one-night solo profile and a longest median of four nights. Retain
the existing GMM for broad booking segmentation. Any future attempt
at improving separation should have a specific additional distinction
to test, such as verified travel purpose, rather than relying on
these two mixed-type recipes.

[Comparison](../outputs/clustering/gmm_mixed_type_comparison/comparison.csv),
[all runs](../outputs/clustering/gmm_mixed_type_comparison/validation.csv),
and [seed-42 profiles](../outputs/clustering/gmm_mixed_type_comparison/group_profiles_seed42.csv).

### Feature bundles evaluated for separation and hotel usefulness

This follow-up kept the three core inputs and explored features that
might support a hotel decision. The 16 eligible additions were
Country, MarketSegment, DistributionChannel, CustomerType,
ReservedRoomType, Meal, PreviousBookingsNotCanceled,
PreviousCancellations, TotalOfSpecialRequests, IsRepeatedGuest,
HasMinor, IncludesWeekend, a parking-request flag, WeekendShare,
BookingWeekday and ArrivalWeekday. Training used 159 distinct
feature sets, including singles, nonredundant pairs, and domain
bundles for rooms and meals, families, booking calendars, acquisition,
repeat history and service needs. Deliberate combinations with
related features also included a version of the classmate's inputs.
ADR and cancellation were used only for evaluation and reporting.
Deposit, assigned room, later changes, reservation outcomes and
sparse company/agent identifiers followed the earlier column audit.
Verify whether history, parking and special requests were recorded
by the chosen scoring time before using them in a live model.

### Preprocessing and tuning

- **Standard / log counts.** Clip and standardize the core numeric
  fields using training. Cap each added nonnegative count at its
  training 99th percentile among positive values, apply log1p,
  standardize, cap at three standard deviations, and apply weight 0.50.
  Categorical distances are weighted 0.75.
- **Robust / bounded counts.** Use robust scaling for the core.
  Log-transform the capped added counts and scale them by their
  training-derived upper limit, with amplitude 0.75. Use category
  weight 0.50.
- **Log lead / count bands.** Apply log1p to clipped lead time alone
  before standard scaling. Use three count categories (0, 1 and 2+).
  Core categoricals use weight 0.50 and count bands use 0.65.
- All recipes pool rare nominal values using the existing encoder,
  use bounded binary flags and weekend share at weight 0.65, and
  encode weekdays with sine and cosine at radius 0.35. Weekday of
  booking is reconstructed from arrival minus raw lead time.

There were 477 screening configurations across the three development
windows. Each fast screen used 2,200 training bookings and 600 evaluation
bookings per window at seed 42, with one initialization. The top results
by separation and each of the two profiling measures advanced, along
with thematic leaders, specific history and service variants, and the
current benchmark. The 136 tuning configurations compared four, five
and six groups, spherical, tied or diagonal covariance at the specified
grid points, and regularization from 0.02 to 0.12. Tuning used up to
4,300 earlier training and 1,000 evaluation bookings per fold.
All finalists were refit on full chronological folds across five seeds.
The shortlist used the existing 5%–55% group-size criteria.

### How usefulness was checked

The model never saw ADR or cancellation during fitting or prediction.
After grouping, the diagnostic compared recorded log ADR and
cancellation across assigned groups, first subtracting the average
among bookings of similar party size and stay length in each evaluation
window. Party strata were one, two, and three or more guests; stay
strata were under three, three to five, and six or more nights.
The “cancellation variation” column is the descriptive fraction of
remaining cancellation variation associated with the groups. It is
not prediction accuracy or evidence of causality. Extra groups have
more opportunity to show differences on this measure, so stability
and the actual profiles also matter. Full profile tables include rates,
cancellations, families, weekends, room D, no meal, direct bookings,
requests, noncanceled booking history and parking.

| Added inputs | Groups | Regularization | Full development silhouette | Mean seed ARI | Cancellation variation | Later silhouette |
|---|---:|---:|---:|---:|---:|---:|
| Country | 5 | 0.08 | 0.3137 | 0.9999 | 1.27% | 0.2814 |
| Country, MarketSegment, ReservedRoomType, IsRepeatedGuest | 5 | 0.12 | 0.3154 | 1.0000 | 1.24% | 0.2839 |
| Country, MarketSegment | 5 | 0.12 | 0.3154 | 0.9999 | 1.21% | — |
| Country | 5 | 0.12 | 0.3149 | 0.9999 | 1.23% | — |
| HasMinor, WeekendShare, BookingWeekday, ArrivalWeekday | 6 | 0.08 | 0.1193 | 0.7713 | 2.52% | 0.1145 |
| Country, TotalOfSpecialRequests | 5 | 0.12 | 0.3147 | 1.0000 | 1.28% | — |

The seven-input geometry winner improved silhouette by only 0.0017
over the benchmark and by only 0.0005 over the same four inputs at
the matched regularization of 0.12. It reproduced the familiar
profiles. The family/calendar alternative had more cancellation
contrast in development and May–August but substantially more
overlap and lower seed stability. For example, in both 2017 periods
it split a short-notice, low-cancellation group with a median of two
guests from its one-guest group. This may be worth describing for a
cancellation-focused question, but did not improve broad booking
segmentation.

### Matched test of requests and booking history

The following hold the country-based benchmark, standard / log counts,
five spherical components and regularization 0.12 fixed. They compare
three seeds and every booking in the three development windows and the
historically explored May–August period. This isolates the additions
from the stronger regularization.

| Added inputs | Development silhouette | Later silhouette | Development cancellation variation | Later cancellation variation |
|---|---:|---:|---:|---:|
| Country | 0.3149 | 0.2832 | 1.23% | 0.91% |
| Country, TotalOfSpecialRequests | 0.3147 | 0.2829 | 1.28% | 0.96% |
| Country, PreviousBookingsNotCanceled | 0.3151 | 0.2832 | 1.24% | 0.90% |
| Country, PreviousBookingsNotCanceled, TotalOfSpecialRequests | 0.3148 | 0.2830 | 1.28% | 0.97% |

Adding requests, prior noncanceled booking count, or both barely
changed the five profiles. In the benchmark, 14.0% of the short-notice
solo group in January–April and 18.8% in May–August had a prior
noncanceled booking. This stayed around 14.0% and 18.7% in the
combined model, respectively. The far-ahead group's request rates
were 60.2% and 57.6% in the benchmark, versus 59.2% and 56.7% with
both additions. Differences adjusted for party and stay bands are
saved in the accompanying table as well.

Keep the four-input benchmark for general booking segmentation. The
service and booking-history fields add useful descriptions, while
these experiments show little reason to use them to form the groups.
The separate calendar result supports a different, more cancellation-
focused question. The highest full development silhouette remained
about 0.315.

Artifacts:
[screening](../outputs/clustering/gmm_meaningful_feature_search/screening.csv),
[tuning](../outputs/clustering/gmm_meaningful_feature_search/tuning.csv),
[full results by window](../outputs/clustering/gmm_meaningful_feature_search/finalists_by_window.csv),
[finalist profiles](../outputs/clustering/gmm_meaningful_feature_search/finalists_profiles_seed42.csv),
[later results](../outputs/clustering/gmm_meaningful_feature_search/later.csv),
[matched service/history results](../outputs/clustering/gmm_meaningful_feature_search/service_history_matched.csv),
and [matched profiles](../outputs/clustering/gmm_meaningful_feature_search/service_history_profiles_seed42.csv).
The main search can be rerun from the project root with
`python -m outputs.clustering.gmm_meaningful_feature_search.reproduce --output-dir outputs/clustering/gmm_meaningful_recheck`.
The existing model command is unchanged.

## Exhaustive search over 16 candidate additions

Every model included LeadTime, TotalNights and TotalGuests. The screen
tested all 65,536 subsets of the 16 additions listed in the previous
section, including the core-only and all-19-input cases. The saved mask
uses the order Country, MarketSegment, DistributionChannel, CustomerType,
ReservedRoomType, Meal, PreviousBookingsNotCanceled, PreviousCancellations,
TotalOfSpecialRequests, IsRepeatedGuest, HasMinor, IncludesWeekend,
NeedsParking, WeekendShare, BookingWeekday and ArrivalWeekday.

### Search and validation

1. The exhaustive screen used the standard / log counts recipe, five
   spherical components and regularization 0.08. It drew the same 512
   earlier training bookings and 192 September–December 2016 validation
   bookings for every fit, with sample seed 42. A core-only fit supplied
   the initial responsibilities. Batched EM took 22 steps per subset and
   marked a subset converged when the last change in mean training log
   likelihood was below 0.002. The screen ranked 7,094 subsets with
   convergence and group shares between 5% and 55%. Under this budget and
   recipe, no subset with 15–19 total inputs passed the size rule.
2. The shortlist included leaders by separation and both profiling
   measures, the best eligible subset at each represented size, and
   controls from the previous experiment. It contained 29 distinct feature
   sets. Each used all three earlier preprocessing recipes, giving 87
   configurations. The next stage tested 126 settings of four, five or six
   groups, spherical, diagonal or tied covariance, and regularization
   0.04, 0.08 or 0.12. Diagonal and tied covariance used five groups and
   0.08. The preprocessing and tuning stages used 4,300 training and
   1,000 validation bookings per fold from the three development windows:
   May–August 2016, September–December 2016 and January–April 2017.
3. Five configurations advanced to all bookings in all three development
   folds. Each used five starting seeds (42, 101, 202, 303 and 404), five
   initializations per fit and up to 300 EM iterations, for 75 fits.
   Silhouette used the same mixed reference space as the previous
   experiments, so all rows used a common distance measure. The later
   May–August 2017 check used training through December 2016. That
   period had also been examined in previous experiments.

ADR and cancellation were excluded from the fit. The two descriptive
profiling measures are the fractions of within-party-size and stay-band
variation associated with the groups. The screen evaluates every feature
subset once. The comparison across preprocessing recipes, hyperparameters
and full windows covers the shortlisted subsets. The 5%–55% group-size
rule reflects the broad booking segmentation objective.

### Separation and booking profiles

The best eligible silhouette in the small screen was 0.3389 for
PreviousCancellations with IncludesWeekend or WeekendShare. Those
sample scores are exploratory. Across all bookings and seeds, the
seven-input model with regularization 0.12 had the highest silhouette
among the finalists.

| Inputs added to the three core inputs | Preprocessing | Groups | Regularization | Development silhouette | Development seed ARI | ADR variation | Cancellation variation | Later silhouette |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Country | Standard / log counts | 5 | 0.08 | 0.3137 | 0.9999 | 0.36% | 1.27% | 0.2814 |
| Country, MarketSegment, ReservedRoomType, IsRepeatedGuest | Standard / log counts | 5 | 0.12 | 0.3154 | 1.0000 | 0.40% | 1.24% | 0.2839 |
| Country, MarketSegment, ReservedRoomType, IsRepeatedGuest | Standard / log counts | 5 | 0.08 | 0.3150 | 0.9996 | 0.39% | 1.21% | — |
| IsRepeatedGuest | Standard / log counts | 6 | 0.08 | 0.2595 | 0.9456 | 0.42% | 1.39% | — |
| HasMinor, WeekendShare, BookingWeekday, ArrivalWeekday | Log lead / count bands | 6 | 0.08 | 0.1193 | 0.7713 | 0.63% | 2.52% | 0.1145 |

All finalists converged. The six-group IsRepeatedGuest model reached
a smallest development group of 4.10%, below the 5% rule. The
family/calendar model met the size rule and had the largest descriptive
cancellation contrast. Its later-period cancellation variation was 1.77%
versus 0.85% for the benchmark, with seed ARI of 0.7311 versus 1.0000.
In January–April 2017 at seed 42, its short-notice two-guest group had
median lead time of two days and 11.9% observed cancellations. Its
long-stay group had a median of seven nights and 46.8% observed cancellations.

The seven-input separation winner retained the five familiar booking
profiles. In January–April 2017 at seed 42, the short-notice solo group
had a median lead time of 12 days and 18.6% observed cancellations,
compared with 11 days and 18.7% for the benchmark. The far-ahead group
had a median lead time of 207 days and 54.9% observed cancellations,
compared with 202 days and 53.6%. The seven-input model gained 0.0017
silhouette in development and 0.0025 in the later check. Holding
regularization at 0.08 gave a development gain of 0.0013. The earlier
matched test at 0.12 gave a gain of about 0.0005.

Keep LeadTime, TotalNights, TotalGuests and Country for general
segmentation. The evidence for the extra features is stronger in
descriptive profiling and in the separate cancellation-focused
family/calendar experiment. Use the four-input profiles with observed
ADR and cancellation to report the five segments across time.

[All feature subsets](../outputs/clustering/gmm_exhaustive_feature_search/screening.csv),
[preprocessing comparisons](../outputs/clustering/gmm_exhaustive_feature_search/preprocessing_comparison.csv),
[hyperparameter comparisons](../outputs/clustering/gmm_exhaustive_feature_search/tuning.csv),
[development results by window and seed](../outputs/clustering/gmm_exhaustive_feature_search/finalists_by_window.csv),
[development profiles](../outputs/clustering/gmm_exhaustive_feature_search/finalists_profiles_seed42.csv),
[later-period results](../outputs/clustering/gmm_exhaustive_feature_search/later.csv),
and [later-period profiles](../outputs/clustering/gmm_exhaustive_feature_search/later_profiles_seed42.csv).

From the project root, set `OPENBLAS_NUM_THREADS`, `OMP_NUM_THREADS`
and `MKL_NUM_THREADS` to 1 and run
`python -B -m outputs.clustering.gmm_exhaustive_feature_search.reproduce --output-dir outputs/clustering/gmm_exhaustive_recheck`.
Choose a fresh output directory for each repeat.

## Exhaustive feature screening under three preprocessing recipes

The first exhaustive screen compared each feature subset with standard
scaling and log-transformed counts. The follow-up screened the same
65,536 subsets with robust scaling and with log-transformed lead time
and count bands. This added 131,072 fits and brought the combined
coverage to 196,608 subset–recipe combinations. Each screen used the
earlier training and September–December 2016 validation samples of
512 and 192 bookings, five spherical components, regularization 0.08,
and 22 EM updates. The recipe's core-only GMM supplied the starting
responsibilities. The score used the same reference-space distances.

| Screening recipe | Subsets tested | Small-sample fits meeting convergence and size rules |
|---|---:|---:|
| Standard / log counts | 65,536 | 7,094 |
| Robust / bounded counts | 65,536 | 0 |
| Log lead / count bands | 65,536 | 10 |

The 10 eligible log-lead fits also passed under standard preprocessing.
Under robust preprocessing, the largest value of the smallest-group
share was 4.17%, so the 5% threshold excluded every variant in that
screen. The better sampled follow-up treated this result as sensitive
to the sample and initialization. The main shortlist included leaders
from each recipe by separation, feature count and the two profiling
metrics, controls and near misses with smallest shares of at least 4%
and largest shares of at most 57%. It compared all three recipes for
41 feature sets and tuned 140 GMM configurations.

An additional size-threshold sensitivity run admitted alternate-recipe
leaders with exploratory cluster shares between 3% and 65%, beyond
those already on the main shortlist. It compared all three recipes for
49 sets, including the benchmark, and tuned 77 configurations. Both
shortlists used 4,300 training bookings and 1,000 validation bookings
per development window and applied the original 5%–55% size rule at
that stage. Tuning compared four, five and six clusters. All finalists
then used the full earlier training bookings and the full validation
windows at five seeds and five initializations. ADR and cancellation
were used for post-fit profiling. The later May–August 2017 bookings
had been evaluated in previous experiments.

### Full-data results

The main comparison had seven finalists and the size-threshold
sensitivity check had six. The larger development evaluation used
105 and 90 fits, respectively. The later checks used 25 and 15 fits.

| Feature set and recipe | Groups | Regularization | Development silhouette | Later silhouette |
|---|---:|---:|---:|---:|
| Four-feature benchmark, standard | 5 | 0.08 | 0.313709 | 0.281396 |
| Four-feature benchmark, standard | 5 | 0.12 | 0.314888 | 0.283156 |
| Earlier seven-feature finalist, standard | 5 | 0.12 | 0.315387 | 0.283934 |
| Newly recovered twelve-feature finalist, standard | 5 | 0.08 | 0.315444 | 0.283065 |
| Eligible ten-feature robust finalist, spherical | 5 | 0.08 | 0.241457 | 0.220159 |
| Eligible twelve-feature log-lead finalist, spherical | 5 | 0.04 | 0.162935 | 0.162687 |

The newly recovered set added MarketSegment, DistributionChannel,
ReservedRoomType, Meal, PreviousBookingsNotCanceled, IsRepeatedGuest,
HasMinor and NeedsParking to the four-feature benchmark. Its smallest
cluster in the quick standard screen was 4.17%. It advanced from the
relaxed log-lead screen through the adjusted ADR association ranking,
then achieved its strongest separation with the standard recipe.
In the full development folds, the smallest cluster share was 6.85%.
This is an example of a useful candidate recovered by making the
shortlist less dependent on one recipe and one small-sample cutoff.

The new finalist raised development silhouette by 0.001734 over the
matched four-feature setup at 0.08 and by 0.000556 over the
four-feature result at 0.12. In the later period it scored slightly
below the four-feature 0.12 setup and the earlier seven-feature
finalist. Its assignments closely agreed with the four-feature 0.08
setup in development (mean adjusted Rand index 0.9594). At seed 42
in January–April, both models found the same five recognizable
profiles. The longer-stay group retained a seven-night median and
its observed cancellation share was 43.62% versus 42.44%. The
short-notice solo group's cancellation share was 18.70% versus 18.68%.

The seven-feature robust family/calendar model reached 0.275487 in the
full development check and exceeded the size limits. The eligible
twelve-feature log-lead model separated cancellations more strongly
in the descriptive comparison (2.19% of residual cancellation
variation versus 1.27% for the benchmark), with a lower silhouette
of 0.162935. The six-group family/calendar model remained the
strongest on development cancellation contrast at 2.52%. The
highest ADR-profile candidate from the main shortlist breached both
size limits in full runs. Both all-19-feature log-lead candidates
from the size sensitivity check exceeded the maximum group size.

Retain the four-feature, five-group model for general booking
segmentation. The search recovered a previously rejected combination
with a small separation gain and closely matching profiles. The
three recipes, fixed settings in the exhaustive screens, and
shortlisted settings in the larger runs define the search scope.

[Standard screen](../outputs/clustering/gmm_exhaustive_feature_search/screening.csv),
[robust screen](../outputs/clustering/gmm_cross_recipe_feature_search/screening_robust_bounded_counts.csv),
[log-lead screen](../outputs/clustering/gmm_cross_recipe_feature_search/screening_log_lead_count_bands.csv),
[main shortlist](../outputs/clustering/gmm_cross_recipe_feature_search/shortlist.csv),
[main development results](../outputs/clustering/gmm_cross_recipe_feature_search/finalists_by_window.csv),
[main later-period results](../outputs/clustering/gmm_cross_recipe_feature_search/later.csv),
[sensitivity shortlist](../outputs/clustering/gmm_cross_recipe_feature_search/size_sensitivity/shortlist.csv),
[sensitivity development results](../outputs/clustering/gmm_cross_recipe_feature_search/size_sensitivity/finalists_by_window.csv),
[sensitivity later-period results](../outputs/clustering/gmm_cross_recipe_feature_search/size_sensitivity/later.csv),
and [sensitivity profiles](../outputs/clustering/gmm_cross_recipe_feature_search/size_sensitivity/finalists_profiles_seed42.csv).

From the repository root, set the BLAS and OpenMP thread limits to 1
as for the first exhaustive run and use the reproduction module.

```powershell
python -B -m outputs.clustering.gmm_cross_recipe_feature_search.reproduce --output-dir outputs/clustering/gmm_cross_recipe_recheck
python -B -m outputs.clustering.gmm_cross_recipe_feature_search.reproduce --size-sensitivity --saved-screens outputs/clustering/gmm_cross_recipe_recheck --output-dir outputs/clustering/gmm_cross_recipe_recheck/size_sensitivity
```

## Feature selection methods from the linked guide and clustering survey

The candidate pool was the same 19 booking inputs used in the preceding
search. Any method could omit any of the three core features. Nominal
fields and weekday coordinates were selected as whole feature blocks.
The four-feature, five-cluster GMM with standard scaling and 0.08
regularization was the common control. ADR and cancellation were used
for post-fit descriptions and were excluded from rankings and GMM fits.

The [feature selection guide](https://www.geeksforgeeks.org/machine-learning/feature-selection-techniques-in-machine-learning/)
and [clustering survey](https://link.springer.com/article/10.1007/s10462-019-09800-w)
motivated eight label-free methods:

| Method | Implementation |
|---|---|
| Variance ranking | Sum within-block variances after mapping each scalar feature to a 0–1 range and nominal or cyclic blocks to unit maximum distance |
| Mean absolute deviation | Average distance to the feature block mean using the same normalized representation |
| Pearson redundancy filter | Rank by variance and discard scalar inputs correlated at absolute Pearson r of 0.85 or higher with a higher-ranked retained scalar input |
| Laplacian Score | Favor training feature blocks that vary least over a heat-weighted, 15-neighbor graph relative to their weighted variance |
| Multi-Cluster Feature Selection (MCFS) | Regress five nontrivial graph eigenvectors on standardized inputs with LARS, using the largest absolute coefficient per original feature block |
| Forward selection | Add the feature yielding the best common-space GMM score at each step |
| Backward elimination | Start with all 19 inputs and drop one whole feature at each step based on the resulting GMM score |
| Genetic search | Score populations of 32 feature subsets using the GMM, retaining six elite candidates and generating new subsets by tournament selection, crossover and bit mutation for 12 generations |

The [Laplacian Score paper](https://papers.nips.cc/paper_files/paper/2005/hash/b5b03f06271f8917685d14cea7c6c50a-Abstract.html)
and [MCFS paper](https://people.csail.mit.edu/chiyuan/papers/KDD2010-MCFS.pdf)
provide the original graph methods. The implementations here adapt
them to mixed hotel inputs by scoring whole feature blocks. The
training-only ranking sample comprised 2,400 bookings from before
May 2016. The supervised guide examples, including label-based
information gain, chi-square, Fisher score, Lasso, and tree
importance, require an outcome. A standard estimator-importance RFE
also requires feature importances that this GMM does not expose.
Backward elimination used refitting and cluster evaluation instead.

The wrapper screen used the standard recipe and five spherical groups
with regularization 0.08. Each of the three chronological folds used
2,200 earlier bookings and 600 validation bookings. Eligibility required
convergence and every cluster share between 5% and 55%. Ineligible fits
could still guide the search when no eligible alternative existed, with
a penalty for exceeding those bounds. The enlarged comparison crossed
20 unique feature sets with all three preprocessing recipes (60
configurations). It used 4,300 training and 1,000 validation bookings
per fold. The 40 tuning configurations covered four, five and six
spherical groups and regularization 0.04, 0.08 and 0.12. Full finalists
used all eligible bookings in each development window, five seeds and
five initializations. The later 2017 check reused the previously
examined May–August bookings.

### Results and decisions

| Method that selected the finalist | Features | Groups | Full development silhouette | Later silhouette |
|---|---:|---:|---:|---:|
| Four-feature benchmark | 4 | 5 | 0.313709 | 0.281396 |
| Variance and Pearson filter | 8 | 5 | -0.019815 | — |
| Mean absolute deviation | 12 | 5 | -0.016299 | — |
| Laplacian Score | 5 | 5 | 0.309520 | — |
| MCFS | 12 | 5 | 0.312657 | — |
| Forward selection | 11 | 5 | 0.314970 | 0.283049 |
| Backward elimination | 12 | 5 | 0.315147 | 0.283033 |
| Genetic search | 15 | 5 | 0.312932 | 0.281450 |

The variance and mean-absolute-deviation ranks favored nominal and
calendar fields and did not recover the booking geometry used for
general segmentation. At its 0.85 cutoff, Pearson did not remove a
field and shared the variance finalist. Its smallest group reached
3.20% in development. The five-feature Laplacian result retained lead
time, nights and guests and added previous kept and canceled bookings.
MCFS retained all three core inputs in its strongest candidate as well.
The wrapper search evaluated 162 distinct subsets in forward selection,
184 in backward elimination and 306 in the genetic search, with
overlap between methods. Eight finalists accounted for 120
full-development fits. Four models received 20 later-period fits.

Backward elimination gave the highest full development score, 0.001437
above the benchmark. It selected the four benchmark features and added
DistributionChannel, Meal, PreviousCancellations, IsRepeatedGuest,
HasMinor, NeedsParking, WeekendShare and ArrivalWeekday. Its average
adjusted Rand agreement with the benchmark was 0.9479. At seed 42
in January–April, both models had the familiar short-notice solo,
mid-lead for two, longer stays for two, larger-party and far-ahead
profiles. The longer-stay group had a median of seven nights in both.
Its observed cancellation share was 43.36% versus 42.44%. The
short-notice solo profile's observed cancellation share was 18.70%
versus 18.68%.

### Matched size comparison

Backward elimination also produced a four-feature set that replaced
Country with Meal. Its sample score justified a separate comparison
under identical preprocessing and five spherical groups with
regularization 0.08. Across the full development folds and five
seeds, Meal scored 0.308312 versus 0.313709 for Country. In the later
period Meal scored 0.277232 versus 0.281396. Keep Country with lead
time, stay length and party size for the four-feature GMM. The
selector finalists offered no meaningful gain in overall separation
and behavioral profiles relative to the simpler model.

[Filter ranks](../outputs/clustering/gmm_feature_selection_methods/filter_rankings.csv),
[wrapper search trace](../outputs/clustering/gmm_feature_selection_methods/selection_trace.csv),
[preprocessing by method](../outputs/clustering/gmm_feature_selection_methods/selection_comparison.csv),
[GMM tuning](../outputs/clustering/gmm_feature_selection_methods/tuning.csv),
[full development results](../outputs/clustering/gmm_feature_selection_methods/finalists.csv),
[finalist origins](../outputs/clustering/gmm_feature_selection_methods/finalist_origins.csv),
[later-period results](../outputs/clustering/gmm_feature_selection_methods/later.csv),
[seed-42 profiles](../outputs/clustering/gmm_feature_selection_methods/finalists_profiles_seed42.csv),
and [matched four-feature comparison](../outputs/clustering/gmm_feature_selection_methods/size_matched/finalists.csv).

From the repository root, use single-threaded BLAS and OpenMP settings
as in the preceding experiment.

```powershell
python -B -m outputs.clustering.gmm_feature_selection_methods.reproduce --output-dir outputs/clustering/gmm_feature_selection_methods_recheck
python -B -m outputs.clustering.gmm_feature_selection_methods.reproduce --size-matched-only --output-dir outputs/clustering/gmm_feature_selection_methods_recheck/size_matched
```

## Step 1 of four-feature weighting: reproduce the benchmark

The booking-segments CLI reproduced the saved metrics and profiles
in a separate output directory. The benchmark fits lead time, stay
length, guest count and Country in five spherical groups, using
standard scaling, training-fitted timing caps, Country weight 0.75
and regularization 0.08. The chronological comparison uses five
seeds per period. May–August 2017 is the previously examined later
period and uses the same training cutoff as January–April 2017.

The overlap check identifies the two-guest group with the longest
median stay and the remaining two-guest group with the shortest
median lead time. Distances use the common mixed reference space
fitted on earlier training bookings. A negative silhouette means
that a booking is closer on average to another group than to the
assigned group. The last column counts only bookings whose closest
alternative was the typical two-guest group, as a percentage of the
longer-stay group.

| Evaluation period | Overall silhouette | Longer-stay group median nights | Longer-stay group silhouette | Negative silhouettes within longer stays | Closer to typical stays for two |
|---|---:|---:|---:|---:|---:|
| May–August 2016 | 0.2817 | 7 | 0.1351 | 22.2% | 15.0% |
| September–December 2016 | 0.3333 | 7 | 0.0656 | 38.0% | 18.8% |
| January–April 2017 | 0.3261 | 7 | 0.0354 | 45.9% | 26.5% |
| May–August 2017 | 0.2814 | 7 | 0.1974 | 15.4% | 10.5% |

The overall mean across the three development windows was 0.313709.
The typical two-guest group had a median of two nights in the first
period and three nights in the other periods. January–April was the
clearest case of the longer-stay group overlapping with the typical
two-guest group. These measurements are the comparison baseline for
the stay-length weighting test.

[Reproduced CLI metrics](../outputs/clustering/gmm_weighting_baseline/gmm_booking_segments/split_metrics.csv),
[group overlap by window](../outputs/clustering/gmm_weighting_baseline/overlap_by_window.csv),
and [seed-level comparison](../outputs/clustering/gmm_weighting_baseline/overlap_by_window_seed.csv).

From the repository root, use single-threaded BLAS and OpenMP settings
for the two commands below.

```powershell
python -B main.py --model gmm --gmm-experiment booking-segments --gmm-output-dir outputs/clustering/gmm_weighting_baseline_recheck
python -B -m outputs.clustering.gmm_weighting_baseline.reproduce --output-dir outputs/clustering/gmm_weighting_baseline_recheck
```

## Step 2 of four-feature weighting: test the influence of stay length

The comparison multiplied standardized TotalNights by 1.00, 1.25,
or 1.50 before fitting and prediction. It used the four benchmark
features, training-fitted clipping and scaling, Country weight 0.75,
five spherical groups, and regularization 0.08. All 60
weight–window–seed fits converged and met the 5%–55% group size rule.
Both heavier weights were evaluated in the same mixed reference
space as the benchmark. For each window and seed, the candidate
clusters were matched to the weight-1.00 clusters by maximizing
overlap of assigned bookings.

| Stay-length weight | Development silhouette | Longer-stay group silhouette, development | Longer-stay bookings closer to typical stays, development | Later silhouette | Later longer-stay bookings closer to typical stays |
|---|---:|---:|---:|---:|---:|
| 1.00 | 0.3137 | 0.0787 | 20.1% | 0.2814 | 10.5% |
| 1.25 | 0.2477 | -0.0071 | 34.9% | 0.2161 | 18.5% |
| 1.50 | 0.2293 | -0.0136 | 34.7% | 0.2136 | 17.3% |

Development means weight the three periods equally. Both higher
weights reduced overall silhouette and increased overlap between the
two target groups in every period. The median of the matched
longer-stay group was seven nights throughout. In January–April 2017,
the median of the matched typical group moved from three to four
nights for both heavier weights, narrowing the gap. At seed 42,
the matched short-notice group also changed from a median of one
guest to two. Of 780 bookings from the original longer-stay group,
124 moved to the matched typical group at 1.25 and 65 moved there
at 1.50. Mean adjusted Rand agreement across development seeds was
0.9999, 0.9248, and 0.9967 for weights 1.00, 1.25, and 1.50.

Keep the benchmark weight of 1.00. A regularization comparison
at that weight can use the same overall and group-level overlap
measures.

[Summary](../outputs/clustering/gmm_stay_length_weight/summary.csv),
[results by window](../outputs/clustering/gmm_stay_length_weight/by_window.csv),
[results by seed](../outputs/clustering/gmm_stay_length_weight/by_window_seed.csv),
[group profiles](../outputs/clustering/gmm_stay_length_weight/profiles_seed42.csv),
and [booking transitions](../outputs/clustering/gmm_stay_length_weight/transitions_seed42.csv).

Run from the project root with single-threaded BLAS and OpenMP
settings and a fresh output directory.

```powershell
python -B -m outputs.clustering.gmm_stay_length_weight.reproduce --output-dir outputs/clustering/gmm_stay_length_weight_recheck
```

## Step 3 of four-feature weighting: compare regularization

The matched experiment compared regularization 0.08 and 0.12 with
five spherical groups, the benchmark preprocessing, Country weight
0.75, and TotalNights weight 1.00. It ran five seeds for each setting in
each of the three chronological development windows and the later
May–August 2017 period. Cluster matching and reference-space
distances followed Step 2. All 40 fits converged and satisfied the
5%–55% group-size rule.

| Window | Overall silhouette, 0.08 | Overall silhouette, 0.12 | Longer-stay bookings closer to typical stays, 0.08 | Longer-stay bookings closer to typical stays, 0.12 |
|---|---:|---:|---:|---:|
| May–August 2016 | 0.2817 | 0.2810 | 15.0% | 8.7% |
| September–December 2016 | 0.3333 | 0.3359 | 18.8% | 15.2% |
| January–April 2017 | 0.3261 | 0.3277 | 26.5% | 25.3% |
| Development mean | 0.3137 | 0.3149 | 20.1% | 16.4% |
| May–August 2017 | 0.2814 | 0.2832 | 10.5% | 3.9% |

At 0.12 the targeted overlap decreased in every window. The overall
silhouette rose slightly on average and in the later period, with a
small decline in the first development window. The longer-stay group
kept a seven-night median in every window. In development, its mean
share decreased from 8.25% to 7.30% and it retained 88.5% of the
original group. Its average group silhouette improved from 0.0787
to 0.0982. In the later period, the group silhouette improved from
0.1974 to 0.2215. Seed agreement was essentially unchanged.

In January–April at seed 42, the longer-stay group decreased from
780 to 704 bookings. It retained a median of seven nights and two
guests, and the matched typical group retained its three-night
median. The familiar short-notice solo, larger-party, and far-ahead
profiles were still visible. The reduction in overlap coincided
with a smaller, more distinct longer-stay group. Carry 0.12 forward
as the preferred experimental setting for this comparison.

[Summary](../outputs/clustering/gmm_stay_overlap_regularization/summary.csv),
[results by window](../outputs/clustering/gmm_stay_overlap_regularization/by_window.csv),
[group profiles](../outputs/clustering/gmm_stay_overlap_regularization/profiles_seed42.csv),
and [booking transitions](../outputs/clustering/gmm_stay_overlap_regularization/transitions_seed42.csv).

Run from the project root with the same single-threaded BLAS and
OpenMP settings as the weighting experiment.

```powershell
python -B -m outputs.clustering.gmm_stay_overlap_regularization.reproduce --output-dir outputs/clustering/gmm_stay_overlap_regularization_recheck
```

## Step 4 of four-feature weighting: remove or downweight Country

This comparison used regularization 0.12, five spherical groups,
standard scaling and clipping, and a stay-length weight of 1.00.
It used the same chronological windows, five seeds, cluster matching,
and fixed reference-space distances as Steps 2 and 3. The original
Country encoding weight was 0.75. The half-weight alternative used
0.375. The three-feature alternative omitted the encoded columns
entirely. Results were assessed using the same 5%–55% group-size
criterion.

| Country setting | Development silhouette | Later silhouette | Largest development group | Longer-stay bookings closer to typical stays, development | Later overlap |
|---|---:|---:|---:|---:|---:|
| Original weight 0.75 | 0.3149 | 0.2832 | 50.2% | 16.4% | 3.9% |
| Half weight 0.375 | 0.3149 | 0.2831 | 50.1% | 16.5% | 3.9% |
| Removed | 0.2730 | 0.2473 | 68.0% | 20.4% | 3.2% |

Without Country, separation declined in every evaluation period. The
development mean agreement across seeds dropped from approximately
1.00 to 0.855. The three-feature model violated the group-size rule
in two development periods and the later period. In January–April at
seed 42, the group matched to typical two-guest stays rose from
4,396 to 5,725 bookings, while the larger-party group decreased from
1,299 to 283 bookings. Across seeds, the largest January–April group
reached 68.0%.

Halving Country's weight gave nearly identical results. It reassigned
0.13% of bookings on average after matching clusters. In January–April
at seed 42, the longer-stay group contained 699 bookings at half
weight and 704 at the original weight, with a median of seven nights
at both settings. Its median was seven nights in each of the four
windows at either nonzero weight.

Retain Country with the existing 0.75 weight and carry
regularization 0.12 forward. The tested range supports keeping the
geographic input for this GMM. Both nonzero weights produced
comparable segmentations.

A seed-42 follow-up estimated group cancellation rates from the
33,209 training bookings with add-one smoothing. The rates were
applied to the 8,762 January–April and 11,302 May–August bookings.

| Country weight | Jan–Apr log loss | May–Aug log loss | Jan–Apr ROC AUC | May–Aug ROC AUC |
|---|---:|---:|---:|---:|
| 0.75 | 0.61839 | 0.64282 | 0.61266 | 0.58137 |
| 0.375 | 0.61831 | 0.64285 | 0.61315 | 0.58125 |
| Removed | 0.61748 | 0.64300 | 0.60537 | 0.57539 |

Country improved separation in both evaluation periods under the
same reference distances, which exclude Country. With and without
Country, May–August silhouette was 0.28316 and 0.24849, respectively.
The cancellation log loss changed little. This is evidence for
retaining Country for segmentation in these periods. The comparison
does not establish performance at another hotel or after a shift
in booking markets.

[Summary](../outputs/clustering/gmm_country_weight_check/summary.csv),
[results by window](../outputs/clustering/gmm_country_weight_check/by_window.csv),
[group profiles](../outputs/clustering/gmm_country_weight_check/profiles_seed42.csv),
and [booking transitions](../outputs/clustering/gmm_country_weight_check/transitions_seed42.csv).

From the repository root, use the single-threaded BLAS and OpenMP
settings from the earlier weighting experiments.

```powershell
python -B -m outputs.clustering.gmm_country_weight_check.reproduce --output-dir outputs/clustering/gmm_country_weight_recheck
```

## Step 5 of four-feature weighting: refine cluster separation

The comparison used lead time, stay length, party size and Country in
five groups. The benchmark was spherical covariance, regularization
0.12, Country weight 0.75, and unit weights for the numeric inputs.
The screen tested spherical, diagonal, tied and full covariance at
regularization 0.04, 0.08, 0.12 and 0.16. Four additional settings
tried stay-length weights 0.85 and 0.95, and lead-time weights 0.85 and
1.15, one change at a time at spherical covariance and 0.12.
These 20 configurations were screened on 4,800 training and 1,200
validation bookings per development window at three seeds.

The best eligible overall and weighting setting, and the eligible
setting with the least target overlap among recognizable profiles,
advanced to the full runs alongside the benchmark. A separate full
check examined the highest screen silhouette for each nonspherical
covariance family even when a fit had missed the size cutoff. Both
stages used the full four validation periods and five seeds. The two
phases accounted for 60 and 80 full fits, respectively. Training
cutoffs, reference distances and cluster matching followed Step 4.

| Configuration | Development silhouette | Later silhouette | Development longer-stay bookings closer to typical stays | Smallest development group | Largest development group |
|---|---:|---:|---:|---:|---:|
| Spherical, nights 1.00, regularization 0.12 | 0.314888 | 0.283156 | 16.4% | 6.77% | 50.17% |
| Spherical, nights 0.95, regularization 0.12 | 0.315272 | 0.282980 | 16.9% | 6.59% | 50.17% |
| Spherical, nights 0.85, regularization 0.12 | 0.315279 | 0.282147 | 13.1% | 5.36% | 50.78% |
| Diagonal, regularization 0.12 | 0.3019 | 0.2757 | 9.9% | 3.14% | 54.93% |
| Tied, regularization 0.16 | 0.2323 | 0.2072 | 22.2% | 3.32% | 76.55% |
| Full, regularization 0.12 | 0.2974 | 0.2713 | 12.2% | 2.62% | 55.08% |

A stay-length weight of 0.85 narrowed the longer-stay group. In
development it retained 80.0% of the benchmark longer-stay bookings,
and its average share decreased from 7.30% to 5.85%. Its median
stay remained seven nights. The overall score improved by about
0.0004 in development and decreased by about 0.0010 in May–August
2017. The 0.95 weight gave a comparable development score and
slightly greater average target overlap than the benchmark.
Diagonal and full covariance reduced the target overlap in the
full development data, with a smaller matched group and worse overall
separation. The leading diagonal, tied and full configurations each
violated the 5%–55% group-size rule in development.

Keep unit stay-length weighting and spherical covariance at
regularization 0.12 for broad segmentation. Weight 0.85 remains an
option for a narrower long-stay definition within the search scope.
The comparison covers these weighting and covariance settings.

[Screened settings](../outputs/clustering/gmm_separation_refinement/screen.csv),
[full weight results by window](../outputs/clustering/gmm_separation_refinement/finalists_by_window.csv),
[weight profiles](../outputs/clustering/gmm_separation_refinement/finalists_profiles_seed42.csv),
and [full covariance results by window](../outputs/clustering/gmm_separation_refinement/covariance_check/finalists_by_window.csv).

Use single-threaded BLAS and OpenMP settings from the previous
experiments and run the commands from the repository root.

```powershell
python -B -m outputs.clustering.gmm_separation_refinement.reproduce --output-dir outputs/clustering/gmm_separation_refinement_recheck
python -B -m outputs.clustering.gmm_separation_refinement.reproduce --check-covariances-from outputs/clustering/gmm_separation_refinement_recheck/screen.csv --output-dir outputs/clustering/gmm_separation_refinement_recheck/covariance_check
```

## Soft stay-length cap before PCA

This matched test used the four-feature, five-group spherical GMM with
regularization 0.12, Country weight 0.75, and standard scaling. It
compared the existing upper cap with a soft cap. The training-derived
threshold was 10 nights in every window. The soft version replaced
a raw value above the threshold with the threshold plus log1p of the
excess. For example, 12 and 20 raw nights became about 11.10 and
12.40 before standardization. The lead-time cap used the same
training-derived rule in both versions. Standardization was fitted
separately using the earlier bookings in each fold.

All 40 fits converged and met the 5%–55% group-size rule. The 298
bookings above the cap represented 0.76% of the 39,290 evaluated
bookings. The comparison kept the same reference distances and
matched group assignments to the hard-cap baseline.

| Measure | Hard cap | Soft cap |
|---|---:|---:|
| Development silhouette | 0.314888 | 0.315485 |
| Later silhouette | 0.283156 | 0.282812 |
| Development silhouette of bookings above 10 nights | 0.269737 | 0.274690 |
| Later silhouette of bookings above 10 nights | 0.313910 | 0.318323 |
| Development longer-stay bookings closer to typical stays | 16.4% | 17.5% |
| Later longer-stay bookings closer to typical stays | 3.90% | 3.91% |

The soft cap slightly increased the silhouette of bookings above the
cutoff. All 298 were assigned to the matched longer-stay group with
either cap in every seed. Although the transform directly changed
only values above the cutoff, refitting the scaler and GMM moved
some other bookings. On average the soft cap changed roughly 43
assignments per development window and 68 in the later window.
The longer-stay group retained its seven-night median, and the
typical two-guest group retained its three-night median.

Keep the existing hard cap as the lead preprocessing for the PCA
comparison. The soft cap had a small development gain followed by
a later-period decline, and it did not improve the targeted
overlap with the typical group.

[Summary](../outputs/clustering/gmm_stay_cap_comparison/summary.csv),
[results by period](../outputs/clustering/gmm_stay_cap_comparison/by_window.csv),
[seed-level results](../outputs/clustering/gmm_stay_cap_comparison/by_window_seed.csv),
and [group profiles](../outputs/clustering/gmm_stay_cap_comparison/profiles_seed42.csv).

From the repository root, use the single-threaded BLAS and OpenMP
settings from the earlier weighting experiments.

```powershell
python -B -m outputs.clustering.gmm_stay_cap_comparison.reproduce --output-dir outputs/clustering/gmm_stay_cap_recheck
```

## Numeric PCA comparison for the four-feature GMM

The comparison used five spherical groups, regularization 0.12,
Country weight 0.75, standard scaling, and the existing training
clipping rules. The PCA version replaced the three scaled numeric
columns with their first two non-whitened principal components.
PCA was fitted on the training rows only in each fold. The encoded
Country block remained separate. The unprojected and projected GMMs
were evaluated on the same full bookings using the same fixed
reference space and five seeds per period.

| Measure | Original numeric inputs | Two PCA components |
|---|---:|---:|
| Development silhouette | 0.314888 | 0.241988 |
| Later-period silhouette | 0.283156 | 0.232046 |
| Longer-stay group silhouette in development | 0.098181 | 0.045691 |
| Median nights in the matched January–April longer-stay group | 7 | 5 |
| Smallest development group | 6.77% | 4.35% |

The first two components retained 72.7%–73.9% of standardized numeric
variance across training windows. The discarded January–April
component had loadings of about -0.66 for LeadTime, +0.74 for
TotalNights and -0.16 for TotalGuests. It contrasted booking far
ahead with staying longer. The overall silhouette declined in all
four periods.

The PCA fit did not preserve the original longer-stay profile. At
seed 42 in January–April, the matched group shifted from a median
lead time of 52 days and seven nights to a median lead time of 250
days and five nights. About 23% of the baseline longer-stay bookings
were retained in that matched group across seeds. Although its
closest-rival share specifically toward the typical two-guest group
dropped to zero, this occurred with a substantially different
profile and much lower general separation. All 40 fits converged.
The PCA model fell below the 5% minimum group share in development.

Use the original numeric inputs as the basis for joint GMM tuning.
This matched comparison isolated PCA at the selected spherical
setting.

[Summary](../outputs/clustering/gmm_numeric_pca_comparison/summary.csv),
[results by window](../outputs/clustering/gmm_numeric_pca_comparison/by_window.csv),
[PCA directions and variance](../outputs/clustering/gmm_numeric_pca_comparison/pca_loadings.csv),
and [group profiles](../outputs/clustering/gmm_numeric_pca_comparison/profiles_seed42.csv).

From the repository root, use the single-threaded BLAS and OpenMP
settings from the earlier weighting experiments.

```powershell
python -B -m outputs.clustering.gmm_numeric_pca_comparison.reproduce --output-dir outputs/clustering/gmm_numeric_pca_recheck
```

## Joint tuning of the four-feature GMM

The study used LeadTime, TotalNights, TotalGuests and Country with
training-derived timing caps, standard scaling, and the original
numeric inputs. The spherical five-group benchmark used
regularization 0.12, numeric weights of 1.00 and Country weight 0.75.
All comparisons used the same mixed reference space and the same
chronological boundaries.

The screen covered 480 settings. There were 20 settings for each
combination of three through eight groups and spherical, diagonal,
tied or full covariance. Four per combination held the feature
weights at the benchmark values and tried regularization 0.04,
0.08, 0.12 and 0.18. The other 16 used seeded Latin hypercube
sampling over the following five ranges, varying weights and
regularization together.

| Setting | Approximate range |
|---|---:|
| Regularization, log scale | 0.015–0.240 |
| LeadTime weight | 0.72–1.35 |
| TotalNights weight | 0.72–1.50 |
| TotalGuests weight | 0.72–1.40 |
| Country encoding weight | 0.25–1.20 |

The initial screen used 2,900 training and 650 validation bookings
per development window, two starts, a 120-iteration cap and seed 42.
The shortlist included strong settings overall and per covariance
and group count, plus candidates near the group-size limits. They
were rechecked with 5,200 training and 1,100 validation bookings per
window, three seeds, three starts and a 220-iteration cap. Models
required all groups to contain 5%–55% of validation bookings to qualify
under the broad-segmentation criterion. Full finalists included
leaders by geometry, different covariance types and group counts
when present, a targeted overlap candidate and a size-rule near miss.
These used full training and validation data, five seeds, five
initializations and a 300-iteration cap. An additional check used
10 starts and a 600-iteration cap at seed 42. Seed agreement was
evaluated as stability. The May–August 2017 period had been evaluated
previously and provided the later-period comparison.

### Full-data results

The study completed 1,440 screening fits, 288 larger-sample fits
for 32 shortlisted settings, 180 full-data fits for nine finalists,
and eight longer-budget fits. Of 480 screened settings, 49 met the
initial group-size and convergence rules. Thirteen of the 32
shortlisted settings passed on the larger sample. The benchmark was
retained as a control after its sampled smallest cluster reached
4.64%. On full development data its smallest cluster was 6.77%.

| Setting | Groups | Covariance | Development silhouette | Later silhouette | Smallest development group | Largest development group | Development seed ARI |
|---|---:|---|---:|---:|---:|---:|---:|
| Selected benchmark, regularization 0.12 | 5 | Spherical | 0.314888 | 0.283156 | 6.77% | 50.17% | 0.9999 |
| Original benchmark, regularization 0.08 | 5 | Spherical | 0.313709 | 0.281396 | 7.52% | 48.95% | 0.9999 |
| Lower regularization 0.04 | 5 | Spherical | 0.301388 | 0.271899 | 9.75% | 42.74% | 0.9913 |
| Highest scoring four-group finalist | 4 | Spherical | 0.314597 | 0.303126 | 6.99% | 62.44% | 0.8405 |
| Highest scoring full-covariance finalist | 5 | Full | 0.297447 | 0.271290 | 2.62% | 55.08% | 0.9811 |
| Targeted five-group weighting finalist | 5 | Spherical | 0.278150 | 0.254892 | 5.38% | 42.66% | 0.9267 |
| Tied-covariance finalist | 4 | Tied | 0.274878 | 0.247534 | 3.03% | 64.00% | 0.9645 |
| Highest scoring six-group finalist | 6 | Spherical | 0.252444 | 0.222874 | 5.74% | 36.65% | 0.9940 |
| Diagonal-covariance finalist | 3 | Diagonal | 0.007630 | -0.012424 | 21.69% | 46.65% | 0.8773 |

The four-group finalist used regularization 0.1168 and weights
about 1.33 for LeadTime, 1.14 for TotalNights, 1.15 for TotalGuests
and 0.55 for Country. It scored highest in May–August 2017, while
its largest group exceeded 55% in two development periods. At
seed 42 in January–April, the early/typical group comprised 62.38%
of bookings and there was no separate short-notice solo group.
This model provided weaker stability than the selected benchmark.

The six-group model identified two distinct profiles of typical
two-guest stays. In January–April at seed 42, one had median lead
time 20 days and observed cancellation share 26.5%. The other had
median lead time 92 days and observed cancellation share 35.4%.
It retained a recognizable seven-night group and passed the size
rule. Its overall silhouette was lower in development and in the
later period. It offers a more detailed booking-timing split at the
cost of broader geometric separation.

The 10-start, 600-iteration rerun covered the two highest-scoring
eligible configurations. Both converged within 53 iterations in
each window. Across all eight reruns, the largest absolute change
in silhouette relative to the five-start seed-42 fit was below
0.00005.

Select five spherical groups and regularization 0.12 with numeric
weights 1.00 and Country weight 0.75 for general segmentation.
It had the highest full development silhouette and the strongest
combination of usable group sizes, stability and familiar profiles
in this search. The dedicated booking-segments-original command
runs the 0.12 configuration. The booking-segments command
reproduces the original 0.08 benchmark.

[All configurations](../outputs/clustering/gmm_joint_four_feature_search/configurations.csv),
[initial screening scores](../outputs/clustering/gmm_joint_four_feature_search/screen.csv),
[larger-sample scores](../outputs/clustering/gmm_joint_four_feature_search/recheck.csv),
[full-data summary](../outputs/clustering/gmm_joint_four_feature_search/finalists.csv),
[results by window](../outputs/clustering/gmm_joint_four_feature_search/full_by_window.csv),
[booking profiles](../outputs/clustering/gmm_joint_four_feature_search/finalists_profiles_seed42.csv),
and [longer-budget check](../outputs/clustering/gmm_joint_four_feature_search/starts_check.csv).

Use single-threaded BLAS and OpenMP settings and run from the
repository root.

```powershell
python -B -m outputs.clustering.gmm_joint_four_feature_search.reproduce --output-dir outputs/clustering/gmm_joint_four_feature_recheck
```

## Reproduce the original five-group benchmark

The current final model is S2-103. See the [GMM model selection report](GMM_FINAL_REPORT.md)
for its configuration and results. This section records the original five-group benchmark.

From the repository root, run the original benchmark with the cleaned City
Hotel dataset available.

```powershell
python main.py --model gmm --gmm-experiment booking-segments-original
```

The model uses LeadTime, TotalNights, TotalGuests and Country. It uses
five spherical components, regularization 0.12, standard scaling,
unit numeric weights and Country encoding weight 0.75. Preprocessing
is fitted on bookings before 2017. This run used training-derived
caps of 375 days and 10 nights, seed 42, five initializations and
up to 300 EM iterations. The same model evaluates January–April
and May–August 2017. The three development windows used for tuning
are recorded in the joint-tuning section.

| Evaluation period | Bookings | Mixed-space silhouette |
|---|---:|---:|
| January–April 2017 | 8,762 | 0.3277 |
| May–August 2017 | 11,302 | 0.2832 |

The five January–April profiles below use original booking units.
All numeric descriptions are medians. ADR and cancellation are
measured after assignment.

| Booking profile | Booked ahead | Nights | Guests | Median ADR | Observed cancellations |
|---|---:|---:|---:|---:|---:|
| Short-notice solo | 12 days | 2 | 1 | 86.40 | 18.8% |
| Typical stay for two | 41 days | 3 | 2 | 95.20 | 29.6% |
| Longer stay for two | 52 days | 7 | 2 | 96.90 | 43.2% |
| Larger party | 52 days | 3 | 3 | 144.00 | 37.3% |
| Far-ahead booking | 205 days | 3 | 2 | 99.00 | 54.3% |

The profiles were recognizable in the later period. Their sizes
and outcomes shifted. The far-ahead group grew from 10.7% to 26.1%
of bookings, while its observed cancellation share moved from
54.3% to 43.8%. These figures describe the bookings in those periods.

The final CLI reproduced the joint-tuning geometry and all ten
period-by-group profiles. The historical benchmark can be reproduced
with `--gmm-experiment booking-segments` at regularization 0.08.

[Original benchmark metrics](../outputs/clustering/gmm_booking_segments_final/split_metrics.csv),
[original group profiles](../outputs/clustering/gmm_booking_segments_final/cluster_profiles.csv),
and [room and meal profiles](../outputs/clustering/gmm_booking_segments_final/room_and_meal_profiles.csv).

## GMM component merging into five booking segments

This experiment adapted the training-posterior entropy rule from
[Baudry et al., Combining Mixture Components for Clustering](https://doi.org/10.1198/jcgs.2010.08111).
The fitted GMM began with 6, 8, 10, 12 or 16 Gaussian components.
For each training fit, the pair producing the largest decrease
in entropy of the training posterior memberships was merged
until five segments remained. For evaluation, posterior
probabilities were summed within the learned merged groups.
The experiment fixed the reporting cut at five segments.
The original method uses BIC to guide the initial component count
and also provides ways to choose a cut from the resulting hierarchy.

The four selected inputs, scaling, timing caps, Country encoding and
common evaluation space matched the final booking model. The screen
crossed the five component counts with spherical, diagonal and full
covariance and regularization 0.08 and 0.12. All 30 settings and the
direct five-component benchmark were evaluated in the three
development windows on 4,500 training and 1,000 validation bookings
with two initializations. The full comparison advanced the benchmark,
the strongest screening candidates by covariance and overall score,
and a candidate nominated by training BIC. It used five seeds and all
bookings in each period. The result tables include each fit's
unmerged silhouette and its silhouette after the merge.

| Initial GMM | Development silhouette before merging | Development silhouette after merging | Later silhouette after merging | Largest development group |
|---|---:|---:|---:|---:|
| Direct five-component spherical benchmark | 0.3149 | 0.3149 | 0.2832 | 50.2% |
| 16 spherical | 0.2527 | 0.2747 | 0.2053 | 96.1% |
| 6 diagonal | 0.2641 | 0.2571 | 0.2285 | 61.9% |
| 6 full | 0.2745 | 0.2477 | 0.2101 | 64.1% |
| 10 diagonal | 0.2588 | 0.2264 | 0.1953 | 68.6% |

The experiment completed 93 screen fits and 100 full fits. All four
merged finalists breached the 5%–55% size rule on full development data
and scored below the direct five-component benchmark. The strongest
merged development silhouette came from the 16-component spherical
GMM. Merging improved its geometry relative to its original
16 components, while consolidating up to 96.1% of evaluation bookings
in one group. Its matched longer-stay group retained about 15.5% of
the original longer-stay bookings in development. Keep the existing
five-component model for broad booking segmentation.

[Screening results](../outputs/clustering/gmm_component_merging/screen.csv),
[full scores](../outputs/clustering/gmm_component_merging/summary.csv),
[seed-level fits](../outputs/clustering/gmm_component_merging/finalists_by_window_seed.csv),
[group profiles](../outputs/clustering/gmm_component_merging/profiles_seed42.csv),
and [training merge paths](../outputs/clustering/gmm_component_merging/merge_paths_seed42.csv).

From the repository root, use single-threaded BLAS and OpenMP settings.

```powershell
python -B -m outputs.clustering.gmm_component_merging.reproduce --output-dir outputs/clustering/gmm_component_merging_recheck
```

## Matched comparison with the peer quantile pipeline

This experiment reconstructed the peer's reported six-group K-Means
pipeline using LeadTime, TotalNights, TotalGuests, WeekendRatio and
TotalOfSpecialRequests. WeekendRatio was weekend nights divided by
total nights, with a denominator of at least one. The reconstruction
used 1,000 quantiles with a normal output distribution, two unwhitened
PCA components, seed 42 and ten K-Means initializations. The peer's
exact executable pipeline was unavailable. Five- and six-component
spherical GMMs were also fit on the same transformed inputs using
regularization 0.12 and five initializations. All models fit only on
the original 33,209 pre-2017 bookings. The evaluation used the same
8,762 January–April and 11,302 May–August bookings.

| Model | Jan–Apr quantile PCA silhouette | Jan–Apr shared mixed silhouette | May–Aug quantile PCA silhouette | May–Aug shared mixed silhouette |
|---|---:|---:|---:|---:|
| Quantile K-Means, six groups | 0.7878 | -0.0659 | 0.7970 | -0.0680 |
| Quantile GMM, six groups | 0.7697 | -0.0514 | 0.7709 | -0.0626 |
| Quantile GMM, five groups | 0.7681 | -0.0488 | 0.7728 | -0.0503 |
| Final booking GMM, five groups | -0.1394 | 0.3277 | -0.1472 | 0.2832 |

A depth-six decision tree trained before 2017 on only WeekendRatio and
TotalOfSpecialRequests matched the quantile K-Means labels on 100% of
bookings in both periods. It matched the five-component quantile GMM
labels on 99.2% and 99.4% of bookings. The K-Means groups all had a
median of two guests in January–April and median stays of one to four
nights, while their observed cancellation rates still differed. The
final booking model preserved separate short-notice solo, seven-night
and larger-party medians. The two evaluation spaces reflect different
feature priorities, and the rank reversal is evidence that the
reported silhouette gap depends strongly on the scoring representation.

[Shared experiment discussion](https://share.gemini.google/uyma2oHStppQ)
and [reproduction script](../outputs/clustering/gmm_peer_quantile_check/reproduce.py).

From the repository root, run
`python -B -m outputs.clustering.gmm_peer_quantile_check.reproduce`
with the same single-threaded settings as earlier runs.

## Borderline bookings and sensitivity to the training sample

The final four-feature GMM was fitted on all 33,209 pre-2017 bookings
and then on ten 80% samples drawn without replacement (26,567 bookings
per fit, sampling seeds 100 through 109). Preprocessing was refitted on
each sample. The model settings and model seed were fixed to isolate
changes due to the training sample. Component labels were matched to
the reference model by maximizing assignment overlap on pre-2017
bookings. The 2017 evaluation rows did not determine the label mapping.

The posterior gap is the largest model membership probability minus
the second largest. A gap at or below 0.20 was the exploratory
borderline flag. The result files also report thresholds of 0.10 and
0.30. A gap is a model-based margin rather than an estimate of
correctness against known classes.

| Evaluation window | Mean agreement with full-training fit | Borderline bookings | Bookings that switched at least once |
|---|---:|---:|---:|
| January–April 2017 | 99.83% | 115 of 8,762 (1.31%) | 61 (0.70%) |
| May–August 2017 | 99.74% | 217 of 11,302 (1.92%) | 111 (0.98%) |

Of 172 bookings that switched in at least one fit, 171 were flagged
as borderline. Roughly half the flagged bookings switched (61 of
115 and 110 of 217 by period). The most common directed switch in
both periods was from typical stays for two to far-ahead bookings.
In the January–April longer-stay group, 16 of 704 bookings changed
assignment in at least one fit. Stability measures sensitivity to the
tested training samples, while silhouette measures geometric overlap.
The results support retaining the current model and using the
posterior gap as an exploratory flag for ambiguous assignments.

[Period summary](../outputs/clustering/gmm_borderline_bookings/by_period.csv),
[results by group](../outputs/clustering/gmm_borderline_bookings/by_group.csv),
[threshold comparison](../outputs/clustering/gmm_borderline_bookings/by_threshold.csv),
and [switches between groups](../outputs/clustering/gmm_borderline_bookings/transitions.csv).

Run from the repository root with single-threaded BLAS and OpenMP.

```powershell
python -B -m outputs.clustering.gmm_borderline_bookings.reproduce --output-dir outputs/clustering/gmm_borderline_bookings_recheck
```

## Targeted WeekendShare check

The experiment tested whether the share of stay nights falling on a
weekend helped separate typical stays for two from far-ahead bookings.
It used the final five-group GMM, original preprocessing, pre-2017
training data and the same two 2017 evaluation windows. The additional
feature used the raw fraction from 0 to 1 at weights 0.25 and 0.50.
A separate run appended a column of zeros. A spherical GMM can react
to the number of columns even when an added column has no variation.
The zero-column check controls for that effect.

The fixed comparison cohort comprised bookings whose top two groups
in the final benchmark were typical stays for two and far-ahead
bookings, with a membership gap of at most 0.20. This selected 40
January–April bookings and 107 May–August bookings. Group labels were
matched on pre-2017 data. Each configuration also used the same ten
80% training resamples as the borderline-booking experiment.

| Version | Jan–Apr silhouette | May–Aug silhouette | Jan–Apr cohort switching between target groups | May–Aug cohort switching between target groups |
|---|---:|---:|---:|---:|
| Original four-feature model | 0.32774 | 0.28316 | 22 of 40 | 59 of 107 |
| Extra zero column | 0.32803 | 0.28321 | 19 of 40 | 54 of 107 |
| WeekendShare at 0.25 | 0.32798 | 0.28323 | 19 of 40 | 54 of 107 |
| WeekendShare at 0.50 | 0.32805 | 0.28317 | 20 of 40 | 55 of 107 |

The 0.25 weight matched the zero-column control on switches, and
0.50 produced one more switch in each period. Overall scores and
profiles were nearly identical. The apparent gain over the original
model was reproduced by the control, so this experiment found no
incremental separation from WeekendShare at the tested weights.
Retain the four inputs and use WeekendShare to describe groups.

[Comparison](../outputs/clustering/gmm_weekend_share_check/comparison.csv),
[profiles](../outputs/clustering/gmm_weekend_share_check/profiles.csv),
and [results by resample](../outputs/clustering/gmm_weekend_share_check/by_resample.csv).

Run from the repository root with single-threaded BLAS and OpenMP.

```powershell
python -B -m outputs.clustering.gmm_weekend_share_check.reproduce --output-dir outputs/clustering/gmm_weekend_share_recheck
```

## Weekend share and special requests together

This matched comparison kept the final GMM settings and the same
pre-2017 training and 2017 evaluation bookings. WeekendShare used
weight 0.25. Special requests were capped at the training 99th
percentile among positive counts, log transformed, divided by the
log-transformed cap, and given weight 0.25 or 0.50. Preprocessing was
refitted within each of the ten 80% training resamples. Every
challenger added exactly two columns. Unused columns were filled
with zeros so the zero-column control isolated the effect of adding
dimensions without adding information.

| Added inputs | Jan–Apr silhouette | May–Aug silhouette | Jan–Apr switches among 40 borderline bookings | May–Aug switches among 107 borderline bookings |
|---|---:|---:|---:|---:|
| None, original benchmark | 0.32774 | 0.28316 | 22 | 59 |
| Two zero columns | 0.32818 | 0.28321 | 17 | 50 |
| Weekend share only | 0.32818 | 0.28322 | 16 | 51 |
| Requests only | 0.32818 | 0.28322 | 16 | 51 |
| Both at 0.25 | 0.32819 | 0.28321 | 17 | 51 |
| Both, with requests at 0.50 | 0.32820 | 0.28323 | 17 | 52 |

Switch counts use the same fixed baseline-borderline cohort between
typical two-guest stays and far-ahead bookings as the WeekendShare
check. They count bookings that switched between the two groups at
least once across the ten resamples. Neither joint setting improved
the switch count over the two-zero-column control. The higher request
weight made a difference of less than 0.00003 in global silhouette
relative to that control in either period. More than 99.8% of
full-fit assignments agreed with the original model. Retain the
four-feature model and use these fields for post-fit descriptions.

[Comparison](../outputs/clustering/gmm_weekend_requests_check/comparison.csv),
[profiles](../outputs/clustering/gmm_weekend_requests_check/profiles.csv),
and [results by resample](../outputs/clustering/gmm_weekend_requests_check/by_resample.csv).

Run from the repository root with single-threaded BLAS and OpenMP.

```powershell
python -B -m outputs.clustering.gmm_weekend_requests_check.reproduce --output-dir outputs/clustering/gmm_weekend_requests_recheck
```

## Quantile transformation and PCA on the selected inputs

This matched diagnostic used the final five-component spherical GMM
at regularization 0.12 and seed 42, with five initializations.
It compared the original training-capped numeric inputs under
standard scaling with a normal-output 1,000-quantile transform, and
with that transform followed by two unwhitened PCA components. The
Country block stayed separate at weight 0.75. All preprocessing was
fitted on the same pre-2017 training bookings. The classifiers were
scored on identical 2017 rows in the fixed mixed reference space
and in each model's own fitting space.

| Preprocessing | Jan–Apr fixed silhouette | May–Aug fixed silhouette | Jan–Apr own-space silhouette | Jan–Apr smallest–largest group |
|---|---:|---:|---:|---:|
| Original | 0.32774 | 0.28316 | 0.31140 | 8.03%–50.17% |
| Quantile | 0.02877 | 0.03308 | 0.37598 | 2.01%–69.40% |
| Quantile and two PCs | 0.03284 | 0.07036 | 0.37808 | 2.02%–45.31% |

In the quantile transform, one guest mapped to about -5.20, two
guests to 0.06 and three guests to 1.29. The PCA kept 88.7% of
transformed numeric variance. Both quantile-based models produced
small same-day one-night clusters. In January–April, the quantile
and PCA variant's group medians had one or two guests and no group
had a median of seven nights. Own-space scores increased, while
common-space scores and general-purpose profile clarity fell.
The conclusion applies to these fixed-setting diagnostics.

[Reproduction script](../outputs/clustering/gmm_selected_quantile_check/reproduce.py).

## Does party size add useful information to the final GMM?

A matched check dropped TotalGuests from the final five-component
GMM while keeping the other inputs, regularization, training split
and seed 42 fixed. Of the 33,209 training bookings, 6,903 were for
one guest and 20,931 were for two guests. The remaining 5,375 were
for at least three guests.

| Fit | January–April 2017 silhouette | May–August 2017 silhouette |
|---|---:|---:|
| Final GMM with TotalGuests | 0.32774 | 0.28316 |
| Matched model without TotalGuests | 0.18609 | 0.18189 |

Both scores use the same mixed reference space, which includes
party size because the project aims to distinguish booking
behaviors. In January–April the final model identified a short-notice
solo profile with 1,429 bookings and a larger-party profile with
1,299 bookings and a median of three guests. Without TotalGuests,
all five profiles had median party size two. The seven-night profile
was still visible. Keep TotalGuests for the broad booking GMM.
This comparison does not assess the value of the feature under
a different model or scoring definition.

[Reproduction script](../outputs/clustering/gmm_total_guests_check/reproduce.py).

## Training deduplication after selecting features

The complete-row cleaning step and this experiment remove different
kinds of duplicates. Two reservations can differ in the original
CSV while sharing all values in a model's selected columns.

Use `--gmm-deduplicate-selected` with `feature-subsets`,
`coarse-to-fine`, `final-optimization`, `segmentation-tradeoffs`,
`booking-segments`, `booking-segments-final` or `optuna`.
The split is made first. Each candidate retains the first training
row for each exact combination of its selected values, before
fitting the training clips, scaler and encoder. The final booking
GMM includes Country in that comparison. Rows made equal later by
clipping, encoding or PCA do not cause further deletions. Scores
use the same evaluation bookings and reference distances as the
original experiments. Deduplicated runs write beneath a separate
`deduplicated` directory.

```powershell
python main.py --model gmm --gmm-experiment booking-segments-original --gmm-deduplicate-selected
```

| Final GMM input handling | Training rows | Jan–Apr silhouette | May–Aug silhouette |
|---|---:|---:|---:|
| One row per booking | 33,209 | 0.3277 | 0.2832 |
| One row per selected input combination | 17,610 | 0.3289 | 0.2846 |

The deduplicated fit removed 15,599 matching training input rows.
All 8,762 January–April and 11,302 May–August evaluation bookings
were scored. The five January–April profiles remained recognizable.
This variant gives each distinct input combination one vote during
training, whereas the booking-level fit gives frequent combinations
more influence. These are results under the existing settings,
before tuning specifically for the deduplicated training data.

A 16-trial Optuna check used the deduplicated training folds. No
trial met the existing group-size and convergence rules in all
development windows. The fixed configuration converged but
assigned 58.62% of September–December 2016 bookings to one
group, above the 55% limit. The results above are the fixed
configuration, not a newly selected Optuna winner.

[Deduplicated fit results](../outputs/clustering/deduplicated/gmm_booking_segments_final/split_metrics.csv)
and [group profiles](../outputs/clustering/deduplicated/gmm_booking_segments_final/cluster_profiles.csv).

## Joint GMM tuning after deduplicating the training inputs

We screened 480 deduplicated configurations against the original
booking-level GMM. All used LeadTime, TotalNights, TotalGuests, and
Country. The search varied 3–8 components, spherical/diagonal/tied/full
covariance, covariance regularization, and the four feature weights.
The clipping, standardization, and category-encoding rules stayed fixed
so the comparison would isolate changes to training rows and GMM settings.
Each pipeline learned its preprocessing from its own training rows.

- Removed repeated four-input combinations within each training window.
  The successive training sets went from 13,983 to 7,467, 23,892 to
  13,191, and 33,209 to 17,610 rows.
- Screened on up to 2,900 training rows and 650 evaluation bookings
  per window. Rechecked 28 settings with up to 5,200 training rows and
  1,100 evaluation bookings across three seeds. Ran nine finalists on
  the full datasets across five seeds with five starts per fit.
- Ranked on May–August 2016, September–December 2016, and January–April
  2017. The reference distances and evaluation bookings were shared
  across models. May–August 2017 was a separate comparison using the
  pre-2017 training period and had already been examined in earlier
  experiments. The existing size rule required groups between 5% and
  55% in every development window and seed, with all fits converged.
  ADR and cancellation were used only for describing fitted groups.

| Full-data model, five starts | Development silhouette | Later silhouette | Development size range across seeds and windows |
|---|---:|---:|---:|
| Original five-group GMM | 0.3149 | 0.2832 | 6.77–50.17% |
| Same settings, deduplicated | 0.3111 | 0.2870 | 1.45–63.47% |
| Closest tuned five-group result, `joint_5_spherical_08` | 0.3125 | 0.2764 | 4.80–49.11% |
| Highest-scoring tuned result that met the size rule, `joint_5_spherical_05` | 0.2351 | 0.2154 | 7.61–37.97% |
| Highest silhouette overall, `grid_4_spherical_0.04` | 0.3480 | 0.3221 | 7.41–64.96% |

The closest tuned five-group model retained the five familiar booking
profiles in both 2017 periods at seed 42 and had nearly identical
assignments across seeds. Its longer-stay group fell to 4.80% in the
earliest window and its later silhouette fell by 0.0067. The strongest
size-qualified tuned model put the short-notice bookings into a group
with a median of two guests in both 2017 periods. The four-group model
still identified longer stays, far-ahead bookings, and larger parties.
It had no separate solo-booking group and put 64.96% of January–April
2017 into its typical-stay group. Profile names in the CSV indicate the
closest matching original group. Use the raw medians to interpret each
group.

A follow-up repeated five models with ten starts per fit and an EM
iteration cap of 600 across all five seeds. The same-settings
deduplicated model then converged and met the size rule throughout
development. Its seed agreement (mean adjusted Rand index) rose from
0.8460 to 0.9981 and its development size range narrowed to
5.98–51.61%. It retained the five booking profiles in all four periods
at seed 42. It scored 0.3134 in development and 0.2846 in the later
period, versus 0.3149 and 0.2832 for the original with the same ten
starts. The deduplicated model scored 0.2739 in the earliest window
versus 0.2810 for the original. The four-group model still led on
silhouette and exceeded the size limit. Across the periods and profiles
tested, the experiment supports keeping the original model. The
deduplicated model with ten starts is a viable alternative if the goal
is to give each unique input combination equal weight.

[Search configurations](../outputs/clustering/gmm_deduplicated_joint_search/configurations.csv) ·
[Screening metrics](../outputs/clustering/gmm_deduplicated_joint_search/screen.csv) ·
[Larger-sample recheck](../outputs/clustering/gmm_deduplicated_joint_search/recheck.csv) ·
[Full-data results by window and seed](../outputs/clustering/gmm_deduplicated_joint_search/full_by_window_seed.csv) ·
[Booking profiles](../outputs/clustering/gmm_deduplicated_joint_search/finalists_profiles_seed42.csv) ·
[Ten-start results by window and seed](../outputs/clustering/gmm_deduplicated_joint_search/extended_starts_by_window_seed.csv) ·
[Reproduction script](../outputs/clustering/gmm_deduplicated_joint_search/reproduce.py).

To rerun from the repository root, supply a fresh output directory.

```powershell
$env:OPENBLAS_NUM_THREADS = '1'
$env:OMP_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
python -B -m outputs.clustering.gmm_deduplicated_joint_search.reproduce --output-dir outputs/clustering/gmm_deduplicated_joint_search_rerun
```

## K-Means versus GMM on identical inputs

The comparison fit both algorithms on the same 33,209 pre-2017 bookings.
It used full, unchanged evaluation sets of 8,762 January–April and
11,302 May–August 2017 bookings. Both algorithms received the same
training-fitted matrix within each experiment. Five groups were fixed
for booking behavior and eight for the two service comparisons to
match the previous use cases. The results apply to those group counts.

- **Booking behavior** used LeadTime, TotalNights, TotalGuests and
  Country with the final booking recipe and the existing mixed
  reference distances.
- **Package exploration** used Adults, Children, Babies, weekday
  nights, weekend nights, reserved room type and meal. Both algorithms
  scored assignments using the same scaled numeric and one-hot
  category columns that they used for fitting.
- **All eleven service inputs** added lead time, repeat-guest status,
  market segment and distribution channel to the package inputs.
  This repeats the comparison with the full service feature list on
  the same temporal splits. The results are not a rerun of the prior
  K-Means split.
- **Selection and reporting** used seed 42 and up to 2,200 January–April
  rows to screen four covariance types and four regularization values
  for the GMM. Candidates with 1–65% group shares and convergence
  were preferred during this screening. The finalists were rerun
  with five initializations, and the reported silhouette and profiles
  use the full held-out windows at seed 42. Seeds 101 and 202 were
  used to check agreement with seed 42.

| Inputs | Algorithm | Jan–Apr silhouette | May–Aug silhouette |
|---|---|---:|---:|
| Booking behavior | K-Means | 0.3103 | 0.2698 |
| Booking behavior | Original GMM | 0.3277 | 0.2832 |
| Package exploration | K-Means | 0.2655 | 0.2649 |
| Package exploration | Tuned GMM | 0.2668 | 0.2593 |
| All eleven service inputs | K-Means | 0.1797 | 0.1518 |
| All eleven service inputs | Tuned GMM | 0.1799 | 0.1640 |

Both booking models found the five familiar profiles in January–April.
K-Means found a longer-stay group with a median of six nights and
36.10% observed cancellations. GMM's longer-stay group had a median of
seven nights and 43.18% observed cancellations. These describe
different cluster memberships and do not rank cancellation prediction.

For package exploration, the two algorithms had similar silhouette.
K-Means used seven of eight groups in both periods at seed 42.
The tuned GMM used all eight with groups as small as 0.46% of bookings.
Both found a family profile dominated by room code F and meal code BB.
In January–April the K-Means profile had 325 bookings, 189 of which
included a child or baby, a weekend night and BB. The corresponding
GMM profile had 310 bookings, 179 of which had that combination.
Neither comparison measures whether guests would buy a newly offered
package. On the full eleven inputs, the selected GMM had higher agreement
across seeds and slightly higher later silhouette. Both models found
similar family profiles. Direct counting found 496 January–April and
628 May–August bookings with a child or baby, at least one weekend
night, and meal code BB, regardless of the clustering method. The
experiment supports keeping the original GMM for the four-input
booking task. The package comparisons did not establish a K-Means
advantage.

[Screened settings](../outputs/clustering/kmeans_gmm_head_to_head/screen.csv) ·
[Full comparison](../outputs/clustering/kmeans_gmm_head_to_head/comparison.csv) ·
[Profiles](../outputs/clustering/kmeans_gmm_head_to_head/profiles.csv) ·
[Reproduction script](../outputs/clustering/kmeans_gmm_head_to_head/reproduce.py).

From the repository root in PowerShell, use a fresh output directory.

```powershell
$env:OPENBLAS_NUM_THREADS = '1'
$env:OMP_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
python -B -m outputs.clustering.kmeans_gmm_head_to_head.reproduce --output-dir outputs/clustering/kmeans_gmm_head_to_head_rerun
```

## Guest count and cancellation at the same lead time and stay length

This is a booking-level outcome check of TotalGuests. It uses all
8,762 January–April 2017 and 11,302 May–August 2017 evaluation bookings
from the final booking workflow. Cancellation is the observed IsCanceled
outcome. No GMM is fitted. Compare one guest and three or more guests
separately against two guests.

The main analysis compares bookings with exactly the same LeadTime and
TotalNights. It requires at least three bookings in both party-size
groups in both periods for each lead-time and stay-length combination.
The same combinations and weights are used in both windows within
each comparison. A combination is weighted by the smallest of its
four booking counts to emphasize combinations with overlap. Rates are
averages of the within-combination rates using those weights. The
intervals are approximate 95% intervals from stabilized binomial
variance estimates within combinations.

| Comparison | Jan–Apr matched rates | Jan–Apr gap (pp) | May–Aug matched rates | May–Aug gap (pp) |
|---|---|---:|---|---:|
| One guest vs. two | 13.0% vs. 15.8% | −2.9 (−5.8 to +0.2) | 12.0% vs. 19.7% | −7.8 (−11.1 to −4.5) |
| Three or more vs. two | 31.2% vs. 24.1% | +7.1 (+2.0 to +12.3) | 30.9% vs. 27.1% | +3.8 (−1.7 to +9.3) |

The comparisons cover 74 shared combinations for solo bookings and
59 for larger parties. They cover different sets of combinations, so
their two-guest reference rates need not agree. The sample with
three or more guests includes 280 January–April and 303 May–August
bookings after exact matching. Minimums of one and five per cell,
and matching lead-time bands with exact stay length, kept the signs
of both comparisons in both periods. Adding exact country matching
left just three combinations for larger parties and is too sparse
to interpret for that comparison.

Solo bookings had lower matched cancellation rates in both periods,
with a clearer gap in May–August across exact-matching specifications.
The larger-party rate was higher in the first period. The later
estimate was smaller and compatible with no difference. This supports
keeping a solo profile for descriptive reporting. It does not establish
a causal effect of party size or measure out-of-time cancellation
prediction gains. Results apply to bookings in the matched combinations.

[Matched rates](../outputs/clustering/guest_size_cancellation/matched_rates.csv) ·
[Matched lead-time and stay combinations](../outputs/clustering/guest_size_cancellation/exact_matched_patterns.csv) ·
[Unadjusted rates](../outputs/clustering/guest_size_cancellation/unadjusted_rates.csv) ·
[Reproduction script](../outputs/clustering/guest_size_cancellation/reproduce.py).

From the repository root, run the experiment with a fresh output directory.

```powershell
python -B -m outputs.clustering.guest_size_cancellation.reproduce --output-dir outputs/clustering/guest_size_cancellation_rerun
```

## Candidate GMM features with and without PCA and Optuna tuning

We screened 23 feature sets under six preprocessing recipes for 138
pipelines. The four-input benchmark used LeadTime, TotalNights,
TotalGuests and Country. The screen included timing-only controls,
13 additional fields one at a time, related bundles, and a combined
set. The extra fields covered repeat-guest status, prior cancellations
and completed bookings, party composition, weekend share, arrival
month, booking channel and segment, customer type, room type, meal,
special requests and parking. ADR and current cancellation never
entered the fitted GMM. Fields whose availability at booking
creation could not be established should remain exploratory.

We reused training-fitted clipping and scaling for the core inputs.
The recipes crossed standard or log-transformed timing with no PCA,
PCA on numeric inputs, or PCA on the full encoded matrix. Both PCA
settings retained at least 90% of training variance. Sparse history
counts used log transforms before scaling. Rare categories were
pooled and encoded without imposing an order. Low weights kept extra
fields from dominating the core inputs. Repeated feature combinations
were retained as bookings, following the benchmark comparison.

The screen used up to 2,100 training rows and 650 evaluation rows per
fold. The 12 shortlisted pipelines went into 48 Optuna trials, using
up to 3,800 training rows and 950 evaluation rows per fold. Optuna
varied group count (4–7), all four covariance types, regularization
and extra-feature weight. The objective rewarded silhouette in the
shared mixed reference space and lower cancellation log loss, with
penalties for nonconvergence or groups outside 5–55%. Cancellation
log loss is an outcome check based on cancellation frequencies
estimated within the training groups, with smoothing. Those
frequencies were applied to evaluation bookings after assigning
them to a group.

The development windows were May–August 2016, September–December
2016, and January–April 2017, with expanding earlier training.
May–August 2017 was a separate comparison using the pre-2017
training set. It had already been used by earlier project experiments.
Finalists were rechecked on the full partitions with two seeds and
five starts per fit. Fourteen Optuna trials met the screening
convergence and group-size rules. No full-matrix PCA trial did at
that stage, so its best objective was carried forward as an
exploratory comparison.

| Full-data model | Dev. silhouette | Later silhouette | Dev. cancellation log loss | Later cancellation log loss |
|---|---:|---:|---:|---:|
| Four-feature benchmark | 0.3149 | 0.2832 | 0.6137 | 0.6428 |
| Tuned four features, numeric PCA | 0.3152 | 0.2833 | 0.6133 | 0.6429 |
| Same tuned settings, PCA off | 0.3152 | 0.2833 | 0.6133 | 0.6429 |
| Add meal, no PCA | 0.3154 | 0.2832 | 0.6135 | 0.6429 |
| Room and service bundle, full-matrix PCA | 0.2623 | 0.2604 | 0.6140 | 0.6420 |
| Add special requests, log timing and numeric PCA | 0.1226 | 0.0920 | 0.6019 | 0.6384 |

Numeric PCA kept all three benchmark numeric axes, and switching it
off with the other settings fixed reproduced the full-data scores.
Adding meal also left performance essentially unchanged. The room
and service model reduced the fit to four or five dimensions but
lost separation. The special-request model improved cancellation
log loss slightly, had small groups below 5% on full data, and
no longer had a distinct seven-night profile in January–April.
Keep the original four-input GMM without PCA for the segmentation
task. This result covers the recipes and feature bundles tested.

[Candidates and feature definitions](../outputs/clustering/gmm_candidate_pca_optuna/features.csv) ·
[Screening scores](../outputs/clustering/gmm_candidate_pca_optuna/screen.csv) ·
[Optuna trials](../outputs/clustering/gmm_candidate_pca_optuna/optuna_trials.csv) ·
[Full-data results](../outputs/clustering/gmm_candidate_pca_optuna/full_metrics.csv) ·
[Profiles](../outputs/clustering/gmm_candidate_pca_optuna/profiles.csv) ·
[Paired checks](../outputs/clustering/gmm_candidate_pca_optuna/paired_checks.csv).

From the repository root with the project requirements installed,
use these commands for the main experiment. The paired check reads
the results from the default output folder.

```powershell
$env:OPENBLAS_NUM_THREADS = '1'
$env:OMP_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
python -B -m outputs.clustering.gmm_candidate_pca_optuna.reproduce --output-dir outputs/clustering/gmm_candidate_pca_optuna_rerun
python -B -m outputs.clustering.gmm_candidate_pca_optuna.paired_check
```

## Market segment, recorded nightly rates and cancellation

This outcome check uses the standard 8,762 January–April and 11,302
May–August 2017 evaluation bookings. ADR is the recorded nightly
rate among bookings marked Check-Out with positive ADR. All bookings
are included in the cancellation analysis. No GMM was refitted.

The primary comparisons match each segment against Online TA within
arrival month, lead-time band, exact stay length, party-size band
(one, two, or three or more), and reserved room type. Each matched
cell requires at least three bookings per segment and is weighted
by the smaller cell count. ADR gaps average differences in cell
medians, and cancellation gaps average differences in cell rates.

| Segment vs. Online TA | Jan–Apr ADR gap | May–Aug ADR gap | Jan–Apr cancellation gap | May–Aug cancellation gap |
|---|---:|---:|---:|---:|
| Direct | −2.48 | −2.22 | −11.63 pp | −13.83 pp |
| Offline TA/TO | −14.40 | −30.99 | −19.93 pp | −15.91 pp |
| Corporate | −13.65 | −49.86 | −5.43 pp | −6.64 pp |
| Groups | +3.11 | −0.90 | −9.07 pp | +6.66 pp |

Offline travel agency/tour operator bookings retained a lower ADR
when also matching meal and assigned room type. Direct had a
smaller gap in the primary comparison and a larger one among the
remaining matched bookings after adding meal. Corporate ADR
differences also persisted, with smaller matched samples.
Negotiated prices, promotions, fees, and cancellation motives are
unobserved. Observed rate differences do not measure commissions
or the causal effect of booking through a segment.

Direct and offline bookings canceled less often after matching,
including when restricted to No Deposit. The Groups comparison
changed direction across periods. All 79 January–April and all
106 May–August Groups bookings coded Non Refund were marked
canceled. The later Groups gap also reversed when restricting both
segments to No Deposit. Treat DepositType as a recorded marker
in this check. Its relationship with cancellation does not
establish whether any deposit policy caused the cancellations.

MarketSegment is a useful descriptive profile field. This analysis
does not establish that adding it to the GMM improves clustering
or cancellation forecasts.

[Segment totals](../outputs/clustering/market_segment_outcomes/segment_profiles.csv) ·
[Matched comparisons](../outputs/clustering/market_segment_outcomes/matched_comparisons.csv) ·
[Booking mix](../outputs/clustering/market_segment_outcomes/segment_mix.csv) ·
[Reproduction script](../outputs/clustering/market_segment_outcomes/reproduce.py).

Run from the project root with a fresh output directory.

```powershell
python -B -m outputs.clustering.market_segment_outcomes.reproduce --output-dir outputs/clustering/market_segment_outcomes_rerun
```

## Country and market segment for cancellation-only profiling

The final booking workflow reports observed cancellations as its
only outcome. ADR is no longer read or included in its group
profiles. Earlier ADR experiments remain documented.

We fit four versions of the GMM with the same training and
evaluation bookings, five spherical components and regularization
0.12. The core inputs were LeadTime, TotalNights and TotalGuests.
The four versions used the core alone, plus Country (weight 0.75),
plus MarketSegment (weight 0.50), or plus both. The score applies
smoothed group rates from 33,209 pre-2017 training bookings to the
8,762 January–April and 11,302 May–August 2017 evaluation bookings.
Scores shown below use seed 42, with seed 101 as a stability check.
The shared silhouette reference excludes both tested fields, so
these silhouette scores use a different reference from some
previous project experiments.

We also fit booking-level logistic cancellation models to test
whether the model learns useful cancellation signals from these
fields directly. These used flexible transformations for lead time
and stay length, categorical guest count and arrival month, and
the same four combinations of optional features. Each model was
fit on the same pre-2017 bookings. Lower log loss means better
probabilities. Higher ROC AUC means better ranking.

| Inputs | GMM silhouette Jan–Apr / May–Aug | GMM log loss Jan–Apr / May–Aug | Logistic AUC Jan–Apr / May–Aug | Logistic log loss Jan–Apr / May–Aug |
|---|---:|---:|---:|---:|
| Core only | 0.2826 / 0.2561 | 0.6175 / 0.6430 | 0.6548 / 0.6063 | 0.5966 / 0.6375 |
| Core + Country | 0.3417 / 0.2936 | 0.6184 / 0.6428 | 0.6956 / 0.6655 | 0.5818 / 0.6194 |
| Core + MarketSegment | 0.3405 / 0.2925 | 0.6190 / 0.6427 | 0.7026 / 0.6425 | 0.5739 / 0.6211 |
| Core + both | 0.3423 / 0.2941 | 0.6182 / 0.6428 | 0.7418 / 0.7067 | 0.5512 / 0.5912 |

Both fields improved the direct cancellation model separately and
together in both periods. This is predictive association on these
bookings and does not establish a causal effect. The GMM compresses
all input details into only five profiles and predicts the same rate
for everyone in a profile. Once that happens the four versions
give very similar cancellation probability scores.

The market-only alternative produced five recognizable profiles
and very similar assignments to the original Country-based GMM
(adjusted Rand index 0.986 and 0.972). In May–August it found
1,268 short-notice solo bookings with 18.9% canceled, 1,071
longer-stay bookings with 40.7% canceled, and 2,993 far-ahead
bookings with 43.4% canceled. The Country model found 1,299,
1,001 and 2,953 respectively, with 19.6%, 40.8% and 43.8%
canceled. Removing both fields reduced separation and shrank
the larger-party profile to 455 bookings in May–August.

For reporting, retain the current GMM and show MarketSegment
within its profiles. In the May–August typical-stay-for-two
profile, rates were 20.3% for Direct (566 bookings), 23.8% for
Offline TA/TO (362), and 35.4% for Online TA (3,260). Appending
MarketSegment to the Country GMM did not meaningfully improve
its group-based cancellation scores.

[Scores](../outputs/clustering/gmm_cancellation_features/scores.csv) ·
[Cancellation profiles](../outputs/clustering/gmm_cancellation_features/profiles.csv) ·
[Market segment within profiles](../outputs/clustering/gmm_cancellation_features/profile_market_mix.csv) ·
[Reproduction script](../outputs/clustering/gmm_cancellation_features/reproduce.py).

From the project root, reproduce with a fresh output directory.

```powershell
$env:OPENBLAS_NUM_THREADS = '1'
$env:OMP_NUM_THREADS = '1'
python -B -m outputs.clustering.gmm_cancellation_features.reproduce --output-dir outputs/clustering/gmm_cancellation_features_rerun
```

## MarketSegment added to the four-feature GMM under the original scoring

This paired comparison used LeadTime, TotalNights, TotalGuests,
and Country in both models. The five-input alternative added
MarketSegment with encoding weight 0.50. Both models used the same
core preprocessing, chronological training rows, regularization
0.12, five spherical components, five initializations, and seeds
42, 101, 202, 303, and 404. Group cancellation rates were estimated
from the training bookings and applied to the evaluation bookings.

The silhouette scores use the original fixed mixed reference from
gmm_search_spaces. This reference includes MarketSegment for both
models. It does not include Country. Compare the other feature
study for a reference that excludes both fields.

| Evaluation window | Four-feature silhouette | Five-feature silhouette | Share reassigned, after matching groups |
|---|---:|---:|---:|
| May–August 2016 | 0.28102 | 0.28151 | 0.56% |
| September–December 2016 | 0.33590 | 0.33625 | 0.21% |
| January–April 2017 | 0.32774 | 0.32845 | 0.38% |
| Development mean | 0.31489 | 0.31540 | 0.38% |
| May–August 2017 | 0.28316 | 0.28361 | 0.51% |

All fits converged and group sizes met the 5–55% rule. Both
models retained the five recognizable profiles in all evaluated
windows. In the later window the five-input version had cancellation
log loss 0.64283 against 0.64282 for the original and ROC AUC
0.58183 against 0.58137. For example, the short-notice solo
group had 19.6% observed cancellation in both versions, and its
median booking remained one guest, two nights, and 14 days ahead.

Retain the four-feature model for the cancellation-only report.
The slight silhouette gain is consistent across these windows,
with practically unchanged booking profiles and cancellation scores.
Use MarketSegment to describe cancellation variation within each
profile. These results pertain to the tested encoding and weight
at the City Hotel.

[Summary](../outputs/clustering/gmm_market_original_scoring/summary.csv) ·
[Window and seed scores](../outputs/clustering/gmm_market_original_scoring/scores.csv) ·
[Cancellation profiles](../outputs/clustering/gmm_market_original_scoring/profiles.csv) ·
[Reproduction script](../outputs/clustering/gmm_market_original_scoring/reproduce.py).

From the project root, use a fresh output directory.

```powershell
$env:OPENBLAS_NUM_THREADS = '1'
$env:OMP_NUM_THREADS = '1'
python -B -m outputs.clustering.gmm_market_original_scoring.reproduce --output-dir outputs/clustering/gmm_market_original_scoring_rerun
```

## Broad preprocessing and Optuna search on the final four features

The feature set stayed fixed at LeadTime, TotalNights, TotalGuests
and Country. The search compared 233 preprocessing recipes at two
initial covariance regularizations, for 466 screened pipelines.
It included separate lead-time and stay-length transforms (raw,
log, square root, Yeo–Johnson and quantile transforms), standard,
robust, min-max, max-absolute and unscaled numeric data, no clipping
or alternative IQR and percentile caps, alternative Country
encoding and rare-category pooling levels, and no PCA, numeric PCA,
and PCA on the full encoded matrix with and without whitening.
The recipe table records the tested combinations. It is a broad
screen of plausible combinations, not a full factorial.

The 24 shortlisted recipes entered 84 Optuna trials. Optuna
searched cluster count (3–8), four covariance types, covariance
regularization, and individual LeadTime, TotalNights, TotalGuests,
and Country weights. The screening and Optuna scores used samples
of the three development windows. The objective rewarded silhouette
in the original reference space, lower cancellation log loss, and
presence of the five expected profile patterns. It penalized
nonconvergence and groups outside 5–55%. Fifty-seven of the Optuna
trials met the size and convergence rules on the sampled development
folds. The original and four finalists were fit on full training
windows using five starts and seeds 42, 101, and 202. May–August 2017
was evaluated after selection. That window has been used in earlier
project experiments.

| Full-data model | Dev. silhouette | Later silhouette | Dev. cancellation log loss | Later cancellation log loss |
|---|---:|---:|---:|---:|
| Original, IQR clipping and standard scaling | 0.31489 | 0.28316 | 0.61371 | 0.64282 |
| 99th-percentile caps and tuned weights, no PCA (trial 48) | 0.30900 | 0.28346 | 0.61366 | 0.64340 |
| Standard scaling and numeric PCA (trial 14) | 0.30120 | 0.27190 | 0.61458 | 0.64173 |
| Full-matrix PCA and tuned weights (trial 76) | 0.30020 | 0.26836 | 0.61301 | 0.64120 |
| Raw lead time, logged nights and no scaling (trial 13) | 0.05214 | 0.04087 | 0.59734 | 0.62819 |

The percentile-cap alternative kept five recognizable profiles and
improved later silhouette by only 0.00030 while having weaker
development separation and slightly worse later cancellation scores.
Numeric PCA retained all numeric dimensions. Full-matrix PCA
reduced the model to five or six dimensions and kept the main
profiles, with a larger loss in separation. The unscaled
cancellation-focused pipeline had lower cancellation log loss in
both periods, but all five January–April and May–August groups had
median party size two and no distinct seven-night profile. Its
better cancellation score is evidence for a different objective.

Retain the original four-feature, five-group GMM without PCA
for booking segmentation, and continue reporting cancellation
as the outcome. This experiment does not change the deployed
workflow settings.

[Preprocessing recipes](../outputs/clustering/gmm_preprocessing_optuna/recipes.csv) ·
[Screen results](../outputs/clustering/gmm_preprocessing_optuna/screen.csv) ·
[Optuna trials](../outputs/clustering/gmm_preprocessing_optuna/optuna_trials.csv) ·
[Finalists](../outputs/clustering/gmm_preprocessing_optuna/finalists.csv) ·
[Full-data scores](../outputs/clustering/gmm_preprocessing_optuna/full_scores.csv) ·
[Booking profiles](../outputs/clustering/gmm_preprocessing_optuna/profiles.csv).

Run from the project root with the project dependencies installed
and a fresh output directory.

```powershell
$env:OPENBLAS_NUM_THREADS = '1'
$env:OMP_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
python -B -m outputs.clustering.gmm_preprocessing_optuna.reproduce --output-dir outputs/clustering/gmm_preprocessing_optuna_rerun
```

## Agency cancellation timing within the final GMM groups

The final four-input, seed-42 GMM assigned the 8,762 January–April
and 11,302 May–August 2017 bookings to their usual five profiles.
We joined agency IDs and reservation outcomes after assignment.
Early cancellations occurred more than seven calendar days before
arrival. Late cancellations occurred zero to seven days before
arrival, inclusive. No-shows and flagged bookings without a
classifiable cancellation date have separate counts. Rates divide
by all bookings for that agency in that group and period.
Blank agency IDs are retained in the totals as unrecorded.

The shortlist gives the top three agencies by early and late count
with at least 20 bookings and by early and late rate with at least
30 bookings. Agency 9 had the most early and late cancellations
among recorded agencies in each later-period group. Its late
cancellation rates ranged from 0.7% to 3.6%. The highest rates in
some groups came from small samples. For example, in the later
solo profile agency 10 had seven late cancellations among 41
bookings. In the typical-stay-for-two profile agency 14 had 25
among 405, compared with nine among 327 in January–April.
These are historical profiles for identifying booking patterns.

[Agency counts and rates](../outputs/clustering/gmm_agency_profiling/agencies.csv) ·
[Top agencies by count and rate](../outputs/clustering/gmm_agency_profiling/top_agencies.csv) ·
[Group totals](../outputs/clustering/gmm_agency_profiling/group_totals.csv) ·
[Market segment breakdown](../outputs/clustering/gmm_agency_profiling/market_segments.csv).

```powershell
python -B -m outputs.clustering.gmm_agency_profiling.reproduce --output-dir outputs/clustering/gmm_agency_profiling_rerun
```

### Agency 9 date concentration and Agency 14 matched comparison

This follow-up focuses on the typical-stay-for-two profile. Agency 9's
97 late May–August cancellations were spread across 68 cancellation
dates and 59 scheduled arrival dates. The arrival week starting May 1
had the highest calendar-week count, 16 late cancellations among 253
bookings. The busiest scheduled arrival day was May 3 with five among
33. January–April had 127 late cancellations across 71 cancellation
dates and 67 arrival dates.

Agency 14's raw later rate was 6.17% compared with 3.61% for Agency 9.
Matching arrival month, lead-time band, exact nights, guest count, and
reserved room type gave rates of 5.76% and 3.91%, respectively, using
94 patterns and 298 Agency 14 bookings. The weighted gap was +1.85
percentage points, with an approximate 95% interval of −1.62 to +5.31.
In January–April the gap was −2.03 points. Matching arrival week or
adding country produced positive later estimates on smaller samples,
with both intervals crossing zero. The primary comparison requires
two bookings from each agency in a pattern and weights patterns by
the smaller agency count.

[Agency 9 dates](../outputs/clustering/gmm_agency_profiling/agency_9_late_dates.csv) ·
[Agency 14 matched rates](../outputs/clustering/gmm_agency_profiling/agency_14_matched_comparison.csv) ·
[Reproduction script](../outputs/clustering/gmm_agency_profiling/check_9_and_14.py).

## Reproduce the experiments

From the repository root in PowerShell, with the project dependencies
installed and `data/cleaned/H2_cleaned3.csv` available:

```powershell
$env:OMP_NUM_THREADS = '2'
$env:OPENBLAS_NUM_THREADS = '2'
$env:MPLBACKEND = 'Agg'
.\.venv\Scripts\python.exe main.py --model gmm --gmm-experiment baseline
.\.venv\Scripts\python.exe main.py --model gmm --gmm-experiment components
.\.venv\Scripts\python.exe main.py --model gmm --gmm-experiment standardization
.\.venv\Scripts\python.exe main.py --model gmm --gmm-experiment regularization
.\.venv\Scripts\python.exe main.py --model gmm --gmm-experiment feature-selection
.\.venv\Scripts\python.exe main.py --model gmm --gmm-experiment feature-subsets
.\.venv\Scripts\python.exe main.py --model gmm --gmm-experiment feature-transformations
.\.venv\Scripts\python.exe main.py --model gmm --gmm-experiment pca
.\.venv\Scripts\python.exe main.py --model gmm --gmm-experiment coarse-to-fine
.\.venv\Scripts\python.exe main.py --model gmm --gmm-experiment final-optimization
.\.venv\Scripts\python.exe main.py --model gmm --gmm-experiment segmentation-tradeoffs
.\.venv\Scripts\python.exe main.py --model gmm --gmm-experiment selected
.\.venv\Scripts\python.exe main.py --model gmm --gmm-experiment selected-evaluation
.\.venv\Scripts\python.exe -m pytest -q
```

The first command that invokes Python regenerates the original baseline plot.
The second writes the Step 2 CSV and plots to
`outputs/clustering/gmm_component_search/`. The third writes the Step 3
metrics, cluster profiles, training distributions, and plot to
`outputs/clustering/gmm_standardization/`. The fourth writes Step 4
metrics, component profiles, and two figures to
`outputs/clustering/gmm_regularization/`. The fifth writes the training
feature audit to `outputs/clustering/gmm_feature_selection/`. The sixth
writes Step 6 results, profiles, and figures to
`outputs/clustering/gmm_feature_subsets/`. The seventh writes Step 7
results to `outputs/clustering/gmm_feature_transformations/` without
overwriting the Step 6 archive. The eighth saves the PCA report tables
and figures under `outputs/clustering/gmm_pca/`. The ninth writes the
coarse and expanded search tables, profiles, and full-validation
shortlist under `outputs/clustering/gmm_coarse_to_fine/`. The tenth
writes final screening, stability, profiles, and recommendation
artifacts under `outputs/clustering/gmm_final_optimization/`.
The eleventh writes the broader screen, Pareto and conditioning
diagnostics, detailed profiles, stability runs, and comparison figures
under `outputs/clustering/gmm_tradeoffs/`.
The twelfth command reports and saves the fixed P16 run to
`outputs/clustering/gmm_selected/`.
The thirteenth evaluates the same fitted P16 model on later arrivals and
saves its split metrics and cluster comparison to
`outputs/clustering/gmm_selected_evaluation/`.
Run an experiment's CLI command on its own to regenerate its outputs.

Use `--gmm-experiment eda` with `--model gmm` to regenerate the training
feature statistics, Spearman correlation, and input scatter plot. Append
`--gmm-output-dir <directory>` to any GMM command to write a separate copy
of its artifacts. The shared CLI replaces the former module commands.

| Former command | Replacement |
|---|---|
| `python -m clustering.gmm_experiment` | `python main.py --model gmm --gmm-experiment baseline` |
| `python -m clustering.gmm_eda` | `python main.py --model gmm --gmm-experiment eda` |
| `python -m clustering.gmm_component_search` | `python main.py --model gmm --gmm-experiment components` |
| `python -m clustering.gmm_standardization` | `python main.py --model gmm --gmm-experiment standardization` |

## Implementation layout

`features.py` defines the GMM inputs. `preprocessing.py` prepares the
temporal split, fits the training scaler, and converts component coordinates
between feature spaces. `models.py` defines the fixed configuration and
fits the estimators. `evaluation.py` calculates fit, separation, and stability
metrics, including component alignment across seeds. `tuning.py` defines the
experiment configurations and runs the baseline and comparisons.
`profiling.py` summarizes feature and cluster statistics.
`visualization.py` generates the figures. `main.py` dispatches the
requested workflow and writes the artifacts.
