# Tutor walkthrough for GMM, Ward, and the report

Start with the three command paths below. The eight file sections then explain
each function, including the helpers that belong to earlier experiments.
The visualization file is a companion to the eight workflow files.

## What to open from the results ZIP

| File | What to show |
| --- | --- |
| `RESULTS.md` | The matched baseline comparison, cancellation profiles, Ward misses and subgroups, and a row-by-row Ward test with tree agreement and actual completions. |
| `plots/booking_test_results.png` | The booking models' shared-space 2017 silhouette scores and the tuned GMM's test group sizes and observed cancellation rates. Group share divides by all 20,064 test bookings. Cancellation rate divides by bookings in that group. |
| `plots/baseline_comparison.png` | A direct comparison of the two no-PCA booking baselines on the same held-out sample. |
| `plots/ward_test_results.png` | Average 30-day and 14-day forecast misses for both Ward settings, and the test count and percentage for each group. |
| `plots/tuned_ward_test_forecasts.png` | Actual completed bookings beside the tuned forecast for each of the 34 weeks. The two panels show how the forecast changes when the real 14-day count becomes available. |
| `plots/tuned_gmm_full_booking_groups.png` | The chosen five-group picture. It displays 6,000 sampled bookings from the fit on all 53,273 reservations. The outlines mark borderline assignments. The chart describes the fitted profiles. |
| `plots/tuned_ward.png` and `plots/ward_dendrogram.png` | The 76 historical weeks and how the tree splits into three groups. The training tree contains 4 quiet, 30 builds-up, and 42 busy-early weeks. |
| `tables/booking_scores.csv`, `tables/tuned_gmm_scores.csv`, and `tables/tuned_gmm_profiles.csv` | Exact booking test scores, cluster counts, medians, and observed cancellations. Keep the original GMM scoring space separate from the common comparison space. |
| `tables/ward_scores.csv` and `tables/ward_forecasts.csv` | Both models' average misses and the forecast, actual outcome, and signed error for every test week. Positive error means the forecast was high. |

The GMM scored **0.1415** on the shared 5,000-booking test sample. Its
original mixed-feature scores were **0.3276** for January–April and **0.2843**
for May–August. There is no ground-truth cluster label in this comparison.
Silhouette measures separation using the chosen feature distances, and the
tree agreement measures how closely the tree copies the model labels.
The cancellation rates are calculated from outcomes after assignment.

For Ward, the baseline and tuned versions both missed by **30.87 bookings**
on average at 30 days. At 14 days, their average misses were **15.72** and
**15.85**, respectively. Both assigned **zero** test weeks to the quiet group,
**9 of 34 (26.5%)** to builds-up, and **25 of 34 (73.5%)** to busy early.
The quiet pattern appears in the historical tree. The test supplies no forecast
error estimate for that group.

## What happens when you run GMM

```powershell
python main.py gmm "210,3,2,DEU"
```

1. `main()` calls `run_project()`. The `gmm` branch passes the text to
   `show_gmm_booking()` and `parse_booking()` turns it into 210 days ahead,
   three nights, two guests, and country DEU.
2. `explain_booking_prediction()` calls `fit_tuned_gmm()`. The loader
   splits bookings by scheduled arrival and the live fit uses the **33,209
   pre-2017 bookings**. The entered row is held separately for prediction.
3. `fit_tuned_booking_model()` calls `prepare_booking_segment_inputs()`.
   It caps the two timing fields using historical quartiles, applies the tuned
   powers, standardizes the numeric fields, and encodes country as a nominal
   input. It applies the saved feature weights to both matrices.
4. `fit_component_model()` fits the spherical five-component GMM.
   `predict_proba()` gives five membership scores. The largest score gives
   the group. A gap of at most 20 percentage points between the first and
   second scores flags a borderline assignment.
5. The small decision tree learns to copy GMM labels using readable booking
   counts and country indicators. The code measures agreement on a random
   stratified 20% of the historical bookings and then refits the explanation
   tree on all historical bookings. The live example prints both answers
   and the tree's split path. Here, both say **Far-ahead booking**.

**What to say.** “The GMM assigns a booking to a profile. The explanation
tree is a readable approximation. A membership score describes fit to a
group. The cancellation percentage comes from observed outcomes for bookings
assigned to that group.”

With `--csv`, `predict_booking_csv()` checks the columns, fits once on
history, and assigns every supplied row. The output includes the top two
GMM groups, membership, borderline flag, and tree agreement.

## What happens when you run Ward

```powershell
python main.py ward --target 400
```

1. `main()` routes to `run_week_prediction()`. With no row or CSV, it
   replays **April 17, 2017**. `build_weeks()` uses arrival dates, lead
   times, and recorded cancellation dates to reconstruct the active booking
   counts. `replay_week()` prepares the inputs and saves the actual count
   for the final comparison.
2. `pre_2017_weeks()` limits the history to finished pre-2017 weeks.
   `lookback()` also requires their outcomes to be available at least
   30 days before the replayed week.
3. `seasonal_ward_matrices()` builds two views. For past weeks, the tree
   sees the full booking curve up to arrival Monday, the eventual backlog
   on that Monday, and season. For matching the incoming week, the model
   can use its 90-, 60-, and 30-day counts and season. Both comparisons use
   preprocessing fitted on the eligible history.
4. `match_ward()` grows a Ward hierarchy, cuts it into three groups, and
   picks the nearest eligible historical group using the early counts.
   `split_branch()` exposes the two child subgroups when each has at least
   four historical weeks. The example matches **Busy early, subgroup 3.2**.
5. `predict_week()` adds the parent group's median remaining pickup to the
   **306** active bookings at day 30. It forecasts **420.5**. At day 14
   it uses the real count of **307** plus the chosen subgroup's median
   remaining pickup, giving **381**. The actual week completed **341**
   bookings. The estimates missed by **79.5** and **40**, respectively.
6. With a target of **400** and pickup of **+1** versus the subgroup's typical
   **+23** by day 14, the demo asks the hotel to investigate the slowdown.
   `explain_ward_with_tree()` prints a rule that approximates the parent
   assignment. Ward supplies the forecast. The tree matched only **4 of 9**
   later historical decisions in this example's tree check.

**What to say.** “We used complete curves from finished weeks to find
historical patterns. At 30 days the new week is matched using only the counts
the hotel has then. At 14 days we update the estimate with the real count
and keep the original historical reference. The update gives the manager a
reason to review the pace.”

A manual row supplies the Monday and all four counts through day 14. The
14-day pace check shows the child branches of the group chosen at 30 days.
Without a hotel target the check reports whether booking growth is behind
its historical reference. With `--csv`,
`predict_week_csv()` accepts either weekly snapshots or reservation rows,
reconstructs counts where needed, and saves one row per arrival week.
The forecasts use booking counts, so the hotel needs separate room-capacity
information to turn them into inventory decisions.

## What happens when you run the report

```powershell
python main.py report
```

1. `run_evaluation()` calls `compare_ward_models()` first. It replays
   the same 34 weeks with season weights **1.00** and **0.95** through
   the live forecast function and saves errors at both horizons.
2. `run_baselines()` fits the shared booking preprocessing on the same
   5,000 historical bookings for Ward and spherical GMM. It evaluates
   each method with the full feature matrix and with PCA retaining 90%
   of training variance. The common score uses the same held-out sample.
3. `evaluate_tuned_gmm()` fits the tuned booking model once and applies it
   to 2017 bookings. It scores both time periods and the shared baseline
   sample. It writes group profiles and counts observed cancellations
   within the assigned test groups.
4. `save_tables()` writes the CSVs. `render_project_results()` formats the
   numbers into the readable results file. `save_report()` asks
   `visualization.py` to produce the selected model displays and the
   test-result charts, then packages them with the three Markdown guides
   and the local fitted model snapshots in
   `outputs/clustering/project_comparison/project_results.zip`.

The report uses the settings already recorded in `tuning.py`. Tuning took
place during the earlier experiments.

## The eight files, function by function

### 1. `main.py`

| Function | What it does |
| --- | --- |
| `main` | Starts the program and sends the current subcommands to `run_project`. It supports the earlier flag-based commands. |
| `run_project` | Parses the command, single row, CSV, output path, and weekly options, then calls the requested workflow. |
| `add_input_options` | Gives the prediction commands the same single-row, CSV, and output options. |
| `input_csv` | Reads the supplied CSV and keeps 2017 or later if an arrival-year column is present. |
| `show_gmm_booking` | Parses a booking, requests its GMM and tree outputs, and prints them. |
| `show_baselines` | Runs all booking baseline variants and prints and saves their scores. |
| `run_evaluation` | Collects the tables for `compare`, `evaluate`, or `report`. |
| `save_tables` | Writes the named DataFrames to the comparison folder as CSVs. |
| `save_predictions` | Prints a result preview and saves prediction rows when a CSV or output path is supplied. |
| `save_report` | Produces the plots and writes the CSVs, PNGs, and guides to one ZIP. |
| `save_project_models` | Saves fitted GMM and Ward snapshots for the private report ZIP. |
| `__getattr__` | Supports imports that used earlier experiment names from `main.py`. |

### 2. `clustering/features.py`

| Function or class | What it does |
| --- | --- |
| `get_feature_config` | Returns the older clustering workflow's numeric, binary, and categorical column lists. |
| `select_clustering_features` | Selects those columns for the earlier K-Means workflow. |
| `select_gmm_features` | Keeps lead time and adds weekday and weekend nights to get total nights. |
| `total_gmm_guests` | Adds adults, children, and babies. Incomplete party data stays missing. |
| `select_baseline_features` | Builds the shared booking inputs, including weekend and family flags. |
| `read_booking_row` | Parses a comma-separated input row and checks its field count. |
| `checked_counts` | Validates count columns and converts valid values to integers. |
| `baseline_inputs` | Accepts raw or prepared booking rows and validates the nine baseline inputs. |
| `gmm_inputs` | Accepts raw or prepared booking rows and normalizes the four tuned GMM inputs. |
| `select_gmm_candidate_features` | Builds the wider feature set used in exploratory GMM comparisons. |
| `select_gmm_subset_profiles` | Builds the GMM feature subsets and extra fields used for profiling. |
| `build_weeks` | Reconstructs arrival Mondays, six active-count snapshots, completed bookings, and when the outcome becomes available. |
| `WeekInput.__post_init__` | Validates that the arrival week starts on Monday and the supplied counts are nonnegative integers. |
| `WeekInput.as_frame` | Returns the Monday and the three early counts used to match an upcoming week. |
| `parse_week_date` | Converts a date written as YYYY-MM-DD into a timestamp. |
| `parse_week` | Converts one text row into a `WeekInput`, with the 14-day count optional. |

### 3. `clustering/preprocessing.py`

| Function | What it does |
| --- | --- |
| `build_baseline_preprocessor` | Builds the shared numeric standardization, binary passthrough, and one-hot encoding used in the booking comparison. |
| `build_preprocessor` | Builds the earlier K-Means preprocessing with its own feature list. |
| `fit_transform_features` | Fits that earlier preprocessor and returns the transformer and a named numeric table. |
| `save_clustering_artifacts` | Saves fitted objects from archived workflows as joblib files. |
| `_gmm_booking_period` | Classifies a source row as pre-2017, January–April 2017, or later. |
| `_iter_booking_fields` | Reads the requested fields from eligible CSV rows while keeping the original row index. |
| `load_experiment_features` | Loads the older lead-time and nights experiment split. |
| `_parse_gmm_profile_fields` | Converts numeric text, trims category text, and marks blanks as missing. |
| `load_training_feature_candidates` | Loads pre-2017 rows for exploratory feature selection. |
| `load_gmm_subset_profiles` | Loads feature and profile columns for earlier training and validation experiments. |
| `load_gmm_selected_evaluation_profiles` | Loads all three arrival periods with original row indexes and dates for the selected GMM. |
| `fit_feature_scaler` | Fits standardization to the supplied training rows. |
| `standardize_gmm_splits` | Uses one fitted scaler for both the training and validation tables. |
| `fit_gmm_pca` | Fits PCA on historical inputs and returns the first two coordinates for the earlier PCA experiment. |
| `gmm_projected_unit_moments` | Projects a PCA-fit Gaussian's means and spreads back toward the original booking units. |
| `log1p_gmm_features` | Applies log of one plus the value to selected count features. |
| `gmm_component_coordinates` | Expresses a fitted Gaussian's centers and spreads in original or standardized units. |
| `gmm_original_unit_moments` | Recovers original-unit means and spreads after a log-feature fit. |
| `encode_gmm_category` | Pools rare values and represents categories numerically, with a controlled distance between categories. |
| `fit_country_coordinates` | Fits the category encoder and its weighted contrast coordinates. |
| `gmm_search_spaces` | Builds the fixed numeric and mixed distance spaces used for GMM evaluation. |
| `prepare_gmm_search_inputs` | Runs the requested clipping, transformation, scaling, PCA, and encoding choices for a search trial. |
| `prepare_booking_segment_inputs` | Fits the numeric and country transformations for the tuned GMM and applies them to test or live rows. |
| `apply_booking_timing` | Caps and power-transforms the two timing columns. |
| `transform_saved_gmm_inputs` | Applies the preprocessing stored in the fitted GMM snapshot to validated booking rows. |
| `booking_segment_feature_weights` | Builds the vector of feature weights applied to the numeric and country columns. |
| `lookback` | Keeps weeks whose outcomes were available by the incoming week's decision cutoff. |
| `pre_2017_weeks` | Limits Ward history to weeks and outcomes available before 2017. |
| `season_coordinates` | Encodes each week on a circular calendar using sine and cosine, keeping December near January. |
| `scaled_season` | Standardizes the seasonal coordinates using the historical weeks. |
| `seasonal_ward_matrices` | Builds the full historical curves for the Ward tree and the early-count matrices for matching. |

### 4. `clustering/tuning.py`

The current workflow reads settings from this file each time it fits. The
tuned GMM uses five spherical components, covariance regularization about
**0.0789**, five initializations, at most 300 iterations, and seed 42.
The weekly Ward values are three groups, original season weight **1.00**,
and tuned season weight **0.95**. The booking baselines share five groups
and the same training sample. `__getattr__` supports the old experiment
imports.

### 5. `clustering/models/__init__.py`

| Function | What it does |
| --- | --- |
| `make_kmeans` | Creates the estimator for the archived K-Means runs. |
| `fit_kmeans` | Fits that estimator and returns the model and labels. |
| `fit_booking_ward` | Fits Ward on individual bookings and assigns test bookings to the nearest fitted center. |
| `make_gmm` | Creates a GMM from the supplied settings. |
| `fit_gmm` | Fits a GMM and returns labels and membership scores. |
| `fit_component_model` | Fits a GMM with a given component count and covariance settings and times the fit. |
| `fit_surrogate_tree` | Fits a small decision tree to imitate booking cluster labels. |
| `surrogate_inputs` | Combines readable numeric inputs with encoded country for the explanation tree. |
| `surrogate_fidelity` | Measures the tree's accuracy and macro F1 against the supplied model labels. |
| `explain_tree_row` | Prepares a booking and asks the shared tree reader for its rule path. |
| `booking_condition` | Formats a numeric threshold or country test in readable text. |
| `explain_tree_path` | Follows a fitted tree to its leaf and reports the rule path, group, and leaf statistics. |

### 6. `clustering/models/gmm.py`

| Function | What it does |
| --- | --- |
| `parse_booking` | Validates the four fields for a single booking. |
| `fit_tuned_booking_model` | Prepares and weights the matrices, then fits the tuned GMM used by live prediction and evaluation. |
| `fit_tuned_gmm` | Loads history, fits the GMM and its explanation tree, names the groups, and prepares live outputs when requested. |
| `explain_booking_prediction` | Formats one prediction with membership, runner-up, borderline status, and tree details. |
| `predict_booking_csv` | Validates a batch, fits once on history, and returns one result per input booking. |

### 7. `clustering/models/ward.py`

| Function | What it does |
| --- | --- |
| `match_ward` | Fits and cuts the historical hierarchy, orders groups by week-start backlog, and finds the closest eligible group for the early counts. |
| `fit_ward_groups` | Fits the hierarchy and orders the main groups by week-start backlog. |
| `split_branch` | Locates the chosen group's two child branches and keeps them if both have at least four historical weeks. |
| `tree_inputs` | Builds the early-count and seasonal inputs for the Ward explanation tree. |
| `format_week_condition` | Turns one tree threshold into a readable booking-count or season rule. |
| `explain_ward_with_tree` | Learns earlier rolling Ward assignments and checks agreement on later historical decisions. |
| `predict_week` | Produces a 30-day forecast and, when supplied, a 14-day update and target comparison. Both the report and live demo use this function. |
| `replay_week` | Finds an arrival Monday in historical data and returns its input counts and observed outcome. |
| `predict_week_csv` | Accepts either weekly counts or reservations and returns one forecast row per arrival week. |
| `run_week_prediction` | Runs the live or replay example and prints the group, subgroups, tree, forecast, and pace update. |

### 8. `clustering/evaluation/__init__.py`

| Function | What it does |
| --- | --- |
| `run_baselines` | Runs the four shared booking-baseline variants. |
| `evaluate_tuned_gmm` | Scores held-out GMM assignments in the original and shared feature spaces, then builds profiles and observed cancellation counts. |
| `gmm_tree_scores` | Compares the explainer's labels with the GMM's labels on held-out bookings. |
| `compare_ward_models` | Replays the same test weeks for both season weights and summarizes absolute and signed forecast errors. |
| `ward_historical_profiles` | Describes the main branches and usable subgroups of the tuned historical tree. |
| `markdown_table` | Writes report rows as a Markdown table. |
| `render_project_results` | Assembles the baseline, GMM, and Ward result tables for the tutor. |
| `score_labels` | Computes individual silhouette values in the common and fitted model spaces. |
| `fit_assignments` | Fits the requested booking baseline and returns training labels, test labels, and fit diagnostics where available. |
| `_run_booking_comparison` | Coordinates sampling, shared preprocessing, the optional 90%-variance PCA fit, and the baseline result tables. |
| `selected_gmm_predictions` | Fits the selected GMM and assigns the evaluation bookings. |
| `booking_profiles` | Summarizes group size, median numeric values, flag rates, and common categories. Its local `most_common` helper returns the most frequent observed category. |
| `profile_names` | Turns cluster medians into descriptions such as Larger party and Far-ahead booking. |
| `median_pickup` | Gets the median difference between eventual completed bookings and the active count at a checkpoint. |
| `pace_profile` | Builds the weekly reference profile and the typical changes before and after day 14. |
| `compute_cluster_metrics` | Reports geometry metrics and inertia for earlier K-Means runs. |
| `_compute_cluster_geometry` | Calculates silhouette and Davies–Bouldin scores. |
| `summarize_cluster_sizes` | Counts labels and converts those counts to percentages. |
| `compare_models` | Combines dictionaries of experiment metrics into a table. |
| `evaluate_cluster_geometry` | Checks the labels and measures separation in one specified feature space. |
| `evaluate_gmm_search_geometry` | Scores a GMM trial in both fixed reference spaces. |
| `evaluate_gmm` | Adds BIC and mean log likelihood to the GMM's validation geometry scores. |
| `density_metrics` | Compares training and validation density metrics and translates them back to original feature units where supported. |
| `gmm_log_density_corrections` | Calculates the correction caused by scaling and log transformation. |
| `validation_inertia` | Sums squared distances from evaluation rows to their assigned component centers. |
| `minimum_covariance_eigenvalues` | Reports the smallest fitted variance direction for each Gaussian. |
| `covariance_condition_numbers` | Reports the ratio of largest to smallest fitted variance for every component. |
| `gmm_covariance_spectra` | Retrieves each component's sorted covariance eigenvalues across the supported covariance types. |
| `gmm_parameter_count` | Counts free mixture weights, means, and covariance parameters. |
| `validation_assignment_agreement` | Calculates adjusted Rand agreement between two cluster assignments, independent of their numbering. |
| `align_gmm_cluster_sizes` | Aligns components from two runs by shared bookings and reports matched group counts. |
