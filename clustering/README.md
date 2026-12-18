# Clustering — Milestone 1 Progress Report

## Final discussion commands

```powershell
python main.py report
python main.py compare
python main.py baselines
python main.py evaluate
python main.py gmm "210,3,2,DEU"
python main.py ward --target 400
```

`report` saves the evaluated tables, figures, README, and testing notes in
`outputs/clustering/project_comparison/project_results.zip`.
See the [project README](../README.md) for the current run instructions
and the [testing notes](TESTING_NOTES.md) for the verified scores.

`baselines` calls `run_baselines` in `clustering/evaluation/__init__.py` and runs four five-group booking models:
Ward and spherical GMM, each with all inputs and with PCA retaining at
least 90% of training variance. They fit on the same 5,000 pre-2017
bookings and score the same 5,000 bookings sampled from the 20,064 test
arrivals. Silhouette is available in both the common booking space and
each model's fitted space. `compare` adds the original and tuned weekly
Ward forecasts for
the same 34 arrival weeks from January through August 2017. Ward may use
only weeks with outcomes available before January 1, 2017 and by the
forecast's 30-day cutoff. The earliest test forecasts therefore use a
smaller portion of the pre-2017 history. No 2017 weeks join training.
Weekly forecast errors are reported separately from booking-level scores.

`evaluate` reports just the two tuned models, using [evaluation/__init__.py](evaluation/__init__.py).
For GMM, it fits all pre-2017 bookings and reports the original mixed-feature
silhouette on January–April and May–August 2017. It also reports a separate
score on the 5,000-row sample and distance space used by the booking baselines.
For Ward, it reports the tuned 30-day and 14-day forecast errors across the 34 test weeks.
The command saves GMM scores and profiles plus Ward scores and forecasts.

`gmm` shows the selected GMM group, membership scores and explanation tree
rules for one reservation using the same pre-2017 training period.
`ward` replays April 17 by default, with forecast 420.5 under this split. To enter
another week, pass `"Monday,90-day count,60-day count,30-day count[,14-day count]"`.
The optional hotel target enables the 14-day pace comparison. Saved scores
and profiles are under `outputs/clustering/project_comparison`. Earlier
experiments remain accessible through the `--model` commands.

### Files used in the final workflow

| File | Role |
| --- | --- |
| [main.py](../main.py) | Reads the command or CSV and prints and saves the results. |
| [features.py](features.py) | Selects and derives booking inputs and reconstructs weekly booking snapshots. |
| [preprocessing.py](preprocessing.py) | Fits scaling, encoding, and transformations on historical rows, and prepares the test inputs. |
| [tuning.py](tuning.py) | Stores the settings chosen for the final models. |
| [models/__init__.py](models/__init__.py) | Holds the shared booking-model fit and decision-tree explanation helpers. |
| [models/gmm.py](models/gmm.py) | Assigns individual reservations to the five tuned GMM groups. |
| [models/ward.py](models/ward.py) | Matches an arrival week to its group and forecasts booking pickup. |
| [evaluation/__init__.py](evaluation/__init__.py) | Runs the baseline and tuned comparisons, computes scores, and describes the groups. |

Read the files from features through evaluation to explain the ML sequence.
To run the demos, also have `data/cleaned/H2_cleaned3.csv` and install the
dependencies from `requirements.txt`. The empty clustering package marker
stays in the repository. Earlier searches and reports remain available through
`experiment_search.py`, `experiment_cli.py`, and the archived commands.

### Testing one row or a CSV

```powershell
python main.py baselines "210,3,2,0,1,0,Online TA,BB,A"
python main.py baselines --csv bookings.csv
python main.py gmm --csv bookings.csv
python main.py ward --csv reservations.csv --target 400
```

- **Baselines.** Enter lead time, nights, guests, special requests,
  HasWeekend, HasFamily, MarketSegment, Meal and ReservedRoomType in that
  order. A CSV can use the nine named features or the source booking columns
  from the hotel dataset. The program returns one group per variant per booking.
- **Tuned GMM.** The CSV can use source booking columns or
  `LeadTime,TotalNights,TotalGuests,Country`. The program fits on pre-2017
  arrivals once per command and scores all supplied bookings.
- **Tuned Ward.** Give it source reservation rows with
  `ArrivalDateYear,ArrivalDateMonth,ArrivalDateDayOfMonth,LeadTime,IsCanceled,ReservationStatus,ReservationStatusDate`.
  It reconstructs active counts at 90, 60, 30 and 14 days before each arrival
  Monday. Include the complete reservation list for each week you want to
  replay, including canceled bookings. You can also supply
  `week,active_90,active_60,active_30,active_14` directly. Leave `active_14`
  blank if that count is unavailable. The batch output has one row per week.
  The single-week command also prints the explanation tree.

CSV input stays separate from fitting. When arrival years are available,
the commands evaluate 2017 and later. Batch results are saved under
`outputs/clustering/project_comparison/predictions`, or pass
`--output results.csv` to choose a path.

## Archived K-Means and full-covariance GMM baseline

Run `python main.py --model baseline-original` to reproduce that earlier
comparison. Set `--baseline-clusters 3` to run both with three groups.

| Features | Preprocessing |
| --- | --- |
| LeadTime, TotalNights, TotalGuests, TotalOfSpecialRequests | Standard scaling |
| HasWeekend, HasFamily | Keep as 0/1 |
| MarketSegment, Meal, ReservedRoomType | One-hot encoding |

`HasWeekend` means at least one weekend night. `HasFamily` means at least
one child or baby on the booking. Both models fit the same feature matrix
from pre-2017 arrivals. We fit the preprocessing on those rows and reuse
it on the single test set of 2017 arrivals. We score both models on the
same seeded sample of up to 5,000 test bookings. Cluster profiles use all
test bookings.

The comparison code lives in `clustering/evaluation/baselines.py`. Feature engineering,
preprocessing, model fitting and scoring use the existing project modules.
The command saves scores and profiles to `outputs/clustering/shared_baseline`
and the fitted transformer and estimators to `artifacts/clustering/shared_baseline`.

The earlier full-data report, `python main.py --model gmm`, fits the GMM and its explanation tree on the
complete cleaned City Hotel dataset and print the profiles. Use
`--gmm-experiment booking-segments-evaluation` to reproduce the separate chronological evaluation.
See the [GMM model selection report](GMM_FINAL_REPORT.md) for the explanation,
comparison with the original model, and cancellation profiles.

The earlier GMM experiment uses `LeadTime` and `TotalNights`. It computes `TotalNights`
by adding `StaysInWeekNights` and `StaysInWeekendNights` for each booking.
It fits raw, unscaled features from arrivals before 2017 and evaluates on
January through April 2017. It uses three components, full covariance,
seed 42, one initialization, and at most 100 EM iterations.
Run `python main.py --model gmm --gmm-experiment baseline` from the repository root with
`data/cleaned/H2_cleaned3.csv` in place. The command reports the validation
silhouette score, Davies–Bouldin index, BIC, average log-likelihood, and
cluster counts. It also prints the learned means, covariances, mixture
weights, and convergence details, and saves
`outputs/clustering/gmm_baseline_validation.png`.

Run `python main.py --model kmeans` for K-Means or `python main.py --model gmm --help` for
the available GMM options. Experiment methodology, results, and reproduction
commands are in [GMM experiments](GMM_EXPERIMENTS.md).

## Booking-level PCA comparison

Run `python -m clustering.evaluation.baselines` to compare five-group GMM and
five-group Ward with all prepared inputs and with PCA retaining at least 90%
of training variance. Both fit on the same seeded sample of 5,000 pre-2017
bookings and assign the same 20,064 test bookings. Ward assigns test rows to
their nearest training cluster center. Full-training GMM is reported
separately. The spherical GMM runs check the effect of changing covariance.
Use `python -m clustering.evaluation.baselines --original` to reproduce the earlier
matched-sample and full-training results without PCA.

The preprocessor and PCA fit on training only. Each silhouette uses up to
5,000 fixed rows per split. Common-space silhouette uses the same original
standardized and one-hot encoded coordinates for both representations.
Model-space silhouette uses the coordinates the model saw. The CSVs under
`outputs/clustering/booking_pca_report` record both scores, cluster profiles,
negative silhouettes, PCA dimensions and GMM covariance diagnostics.

On the matched training sample, PCA reduced 24 features to eight
components and kept 91.7% of the training variance. On the common test
coordinates, full-covariance GMM went from 0.0313 to 0.0395 silhouette,
Ward went from 0.1771 to 0.1524, and the spherical GMM control went
from 0.0979 to 0.1153. Ward without PCA had the fewest negative test
silhouettes among these runs (6.64%). Full-covariance GMM without PCA
placed 64.9% of test bookings in one group, and 805 of 888 sampled
bookings in another group had negative silhouette. PCA balanced the
full-covariance GMM group sizes, but their common-space separation
remained weak. These are historical comparisons on the existing 2017
test cohort. The selected live models retain their existing settings.

## Baseline hyperparameter checks

Run `python -m clustering.evaluation.baseline_checks` to test the baseline settings.
The GMM screen fits on arrivals before July 2016 and scores July–December
2016 using the shared booking preprocessing. It changes one setting at a
time, testing component count, covariance, regularization, restarts and
iteration limit. A second seed is reported as a sensitivity check.
Development candidates need to converge and leave at least 5% of evaluation
bookings in every group. We rank them by silhouette, with Davies–Bouldin as
the tie-breaker.

The weekly screen tests group count, linkage and season weight on pre-2017
development weeks. It ranks configurations by 30-day forecast MAE, requiring
at least four historical weeks per group and at least two groups to receive
three or more development forecasts each. The screen checks single, average
and complete linkage with the same seasonal booking-curve representation
and cutoff-based assignment used for Ward.

After selecting the development leaders, the command compares them with
the baselines on the 2017 cohort. The results are saved under
`outputs/clustering/baseline_checks`. The shared baseline and live models
retain their existing settings. The 2017 cohort has appeared in previous
experiments, so the final scores are a historical comparison.

With the same five components and booking inputs, spherical covariance
improved the 2017 GMM silhouette from 0.0404 to 0.1367 and increased the
smallest group from 3.3% to 10.2%. It was selected on pre-2017 development
data. The full-covariance setting remains the original benchmark.
For weekly forecasting, the three-group Ward variants with season weights
1.00 and 0.95 achieved development MAEs of 34.45 and 33.88, respectively.
Both had a 2017 MAE of 30.87. Single and complete linkage had lower
development MAE (31.62) but each had at least one forecast date with
only one viable group and failed the group-coverage checks.

## Weekly booking pace with Agglomerative clustering

### Two-group Ward with a separate validation checkpoint

Run `python -m clustering.evaluation.ward_validation` to reproduce this
forecast comparison. The search ranked 90 combinations of curve inputs,
cluster counts, season weights, and pickup estimates on 22 rolling
forecasts from May to September 2016. Five shortlisted configurations and
the current model were then evaluated on 11 October–December 2016 weeks.
Candidates needed at least four historical weeks per group and meaningful
use of at least two groups in development and validation together.

The validation winner used two Ward groups, a season weight of 1.25, and
only the 90-, 60-, and 30-day inputs for clustering and matching. It
estimated pickup from the ten closest historical weeks in the assigned
group. The settings were fixed before calculating the 34 forecasts on the
previously used 2017 cohort.

| Model | Validation MAE (11 weeks) | 2017 MAE (34 weeks) | 2017 group assignments |
| --- | ---: | ---: | --- |
| Current three-group Ward, group median | 31.09 | 30.87 | 0, 9, 25 |
| Two-group cutoff-only Ward, ten closest weeks | 25.00 | 27.68 | 10, 24 |

The candidate improved 21 test forecasts, tied one, and worsened twelve.
Its average miss was 31.26 in January–April and 24.09 in May–August,
compared with 30.18 and 31.56 for the current model. The strongest gain
came in the second period. This experiment evaluates the 30-day forecast.
The live three-group demo still provides the existing subgroup follow-up.
Tables are saved under `outputs/clustering/ward_validation_redo`.

### Two groups with the original full booking curves

Use `python main.py ward --groups 2` to cut the same historical Ward tree
into two main groups. This uses the same six historical snapshots, season
weight of 0.95, 30-day matching, group median pickup, and 14-day subgroup
follow-up as the three-group version. The flag works with a booking-pace
row or `--csv`.

| Main groups | 2016 validation MAE (11 weeks) | 2017 MAE (34 weeks) |
| --- | ---: | ---: |
| Two | 33.05 | 30.74 |
| Three | 31.09 | 30.87 |

Each number is the average absolute miss in completed bookings per week.
The three-group version remains the command default.

### Live weekly prediction and decision tree

**Final Agglomerative workflow.** The Optuna-tuned three-group seasonal Ward
model (season weight 0.95) provides the 30-day forecast. The original model
(season weight 1.00) is the comparison baseline. Use `python main.py compare`
to reproduce the 30-day comparison, and `python main.py ward` to run the
tuned model for a single week.

| Weekly Ward model | Development 30-day MAE (22 weeks) | Late-2016 validation 30-day MAE (11 weeks) | 2017 test 30-day MAE (34 weeks) |
| --- | ---: | ---: | ---: |
| Baseline, season weight 1.00 | 36.14 | 31.09 | 30.87 |
| Tuned, season weight 0.95 | 35.27 | 31.09 | 30.87 |

Both models use three groups and the same historical curve preprocessing.
On the 2017 replay, both assigned zero weeks to the quiet branch, nine to
the builds-up group, and 25 to busy early. The quiet branch represents
four historical weeks and has no 2017 forecast error to report.

The closest usable subgroup supplies a
14-day pace comparison and follow-up estimate. This gives the hotel a
specific historical reference for deciding whether to wait or investigate
weak demand. The 30-day forecast was backtested. The subgroup follow-up is
an operational aid, and its forecast accuracy and the effect of any discount
would need separate evaluation.

Enter the arrival Monday and active booking counts at 90, 60 and 30 days out.
If the 14-day count is already available, add it as the fifth value. A hotel
target is optional and enables a target comparison at 14 days.

```powershell
# One row entered by the hotel
python main.py --model agglomerative --predict-week "2017-05-08,192,288,333,362" --booking-target 400

# Actual April counts from the local CSV, with the final result shown for comparison
python main.py --model agglomerative --replay-week 2017-04-17 --booking-target 400

# Enter the row interactively
python main.py --model agglomerative
```

The 30-day forecast uses the tuned seasonal Ward model with three groups.
The same hierarchy supplies the two children inside the matched parent group
when each child has at least four historical weeks. The program chooses the
closest child using the season and the three early counts. If a safe split is
unavailable, the pace check uses the parent group. The optional 14-day check
compares actual net booking growth with the matched subgroup's median growth,
then adds typical remaining pickup to the current count. This is a follow-up
estimate. The historical forecast evaluation scored the parent model at 30
days. Discount language is a prompt for the hotel to review the shortfall.

A small decision tree predicts the **parent group** from the same inputs
available at 30 days. It learns from past rolling Ward assignments. Agreement
and macro F1 are measured on the last 20% of those decisions, and the final
tree is refit on the available historical decisions. The run reports the
tree's group, whether it agrees with Ward, the actual rule path and the number
and share of weeks in the leaf. The forecast uses Ward's group. Pass
`--ward-tree-rules path.txt` to save all of the explanation tree's rules.

The unit is one City Hotel arrival week. We reconstructed active booking
counts at 90, 60, 30, 14, 7 and 0 days before the Monday of each week.
Lead time and arrival date supply inferred booking dates. Recorded
cancellation dates remove bookings only after their cancellation. The
target is the number of bookings in that arrival week eventually marked
Check-Out. These are booking counts, which do not directly measure room
inventory. Moves and amendments are not fully recoverable from the
available snapshot.

The cleaned source has 53,273 bookings and yields 112 complete weeks.
We selected settings over 35 weeks from May to December 2016, then
evaluated 34 later weeks from January to August 2017. Each weekly
forecast used only historical weeks with completed outcomes available
by the forecast date. A new week was compared with the visible part of
historical booking curves at the same point in time. Forecasts used
the historical median of the difference between today's active bookings
and eventual completed bookings.

| Method selected on development | Development mean absolute error | Later mean absolute error |
|---|---:|---:|
| K-Means | 24.87 | 23.57 |
| GMM | 25.68 | 20.52 |
| Nearest historical booking curves | 26.19 | 21.26 |
| Agglomerative, flat three-group cut | 26.29 | 22.31 |
| Agglomerative, two branches then five subgroups | 26.80 | 36.72 |
| Seasonal pickup | 34.32 | 23.31 |
| Seasonal median | 138.95 | 42.95 |

Errors are in completed bookings per forecast, averaged across the
30-, 14-, and 7-day cutoffs. At 30 days in the later period, nearest
historical curves had a mean absolute error of 30.16, compared with
30.76 for GMM and 35.07 for flat Agglomerative. GMM had the lowest
later average, with a small margin over the nearest-curve baseline.
The hierarchical route had weaker results across all three horizons.

The Ward tree is useful for describing past weeks. For example, two
subgroups within one broad branch had typical active booking counts
of 250 and 318 at 30 days and 342 and 369 at the start of the week.
The backtest did not show that routing new weeks through broad
branches improved forecasts. In the volume-and-shape tree, one of
the broad branches also contained only four weeks in the pre-2017
snapshot. A week may be hard to route early, when its later pickup
pattern is still unobserved. Use nearest historical curves as a
practical starting point for month-ahead planning. Use the tree
for exploration if the project needs a hierarchical view. The
experiment did not estimate the effect of discounts.

[Backtest scores](../outputs/clustering/booking_pace_agglomerative/configuration_scores.csv),
[horizon scores](../outputs/clustering/booking_pace_agglomerative/selected_scores_by_horizon.csv),
[tree profiles](../outputs/clustering/booking_pace_agglomerative/tree_shape_and_volume.csv), and
[reproduction script](../outputs/clustering/booking_pace_agglomerative/reproduce.py).

```powershell
python -B -m outputs.clustering.booking_pace_agglomerative.reproduce --output-dir outputs/clustering/booking_pace_agglomerative_rerun
```

### Adding one feature at the 30-day cutoff

We kept the three-group Ward configuration and compared the six
historical snapshots with three individual additions. Season was
encoded as a circular position in the year. New bookings and
cancellations counted events in the 14 days immediately before the
30-day forecast cutoff. An added feature was visible during both
historical grouping and matching a new week to a group. Each feature
weight was chosen by error across the 35 development weeks and then
evaluated on the same 34 later weeks.

| Inputs | Development MAE | Later MAE | Later average signed error |
|---|---:|---:|---:|
| Six snapshots | 35.60 | 35.07 | +7.96 |
| Add season | 35.57 | 30.72 | +13.04 |
| Add recent new bookings | 34.66 | 33.90 | +6.87 |
| Add recent cancellations | 33.24 | 34.41 | +6.35 |

Season had the largest reduction in later average error. It improved
seven weeks, worsened ten, and tied the baseline in 17. Its approximate
95% paired interval for the change in MAE was −11.31 to +0.56 bookings
using four-week blocks. The simpler nearest-curve comparison scored
30.16 at the same horizon. The six-snapshot predictions were checked
against the archived backtest and reproduced exactly.

[Later scores by feature and weight](../outputs/clustering/booking_pace_agglomerative/feature_tests/later_paired_scores.csv) ·
[Week-level forecasts](../outputs/clustering/booking_pace_agglomerative/feature_tests/forecasts.csv).

```powershell
python -B -m outputs.clustering.booking_pace_agglomerative.feature_tests
```

### Combining season, new bookings and cancellations

We tested 27 combinations of feature weights (0.25, 0.5 and 1.0 for
each addition), using the same three-group Ward model and 30-day
information cutoff. The 35 development weeks selected weights of
0.25 for season, 1.0 for new bookings and 1.0 for cancellations.
The combined model's development MAE was 33.10. On the same 34
later weeks it rose to 34.47, versus 30.72 for season alone and
30.16 for nearest booking curves. The smallest later MAE across the
entire combined grid was 30.76. That number is a retrospective
check of the grid.

For the silhouette diagnostic, each tree was frozen before the
first later forecast. We assigned the 34 later weeks to groups
using only their 30-day information and scored all trees in the
same standardized 90-, 60- and 30-day space. Silhouette was
0.6466 for the six snapshots, 0.6466 for season alone and 0.5197
for the combined model. Two of the three groups received later
assignments for each frozen tree. The nearest-curve comparison
does not assign cluster labels, so it has no silhouette score.
Forecast errors use expanding histories as in the earlier
backtest. Season remains the stronger Agglomerative variant for
the 30-day forecast, with the nearest-curve comparison slightly
ahead on these later weeks.

[Forecast scores](../outputs/clustering/booking_pace_agglomerative/combined_feature_tests/scores.csv) ·
[Silhouette](../outputs/clustering/booking_pace_agglomerative/combined_feature_tests/later_silhouette.csv) ·
[Feature-weight trials](../outputs/clustering/booking_pace_agglomerative/combined_feature_tests/weight_trials.csv).

```powershell
python -B -m outputs.clustering.booking_pace_agglomerative.combined_feature_tests
```

### Staged feature, preprocessing and Optuna search

The 30-day backtest used the same 35 development weeks and 34 later
weeks. The feature screen compared 16 sets, including 7-, 14- and
30-day counts of new bookings and cancellations, the share of active
bookings arriving Friday through Sunday, and season. Each activity
window ends before the 30-day checkpoint. The new feature counts
use reconstructed booking and cancellation dates.

The six shortlisted feature sets crossed four booking-curve
representations, three scalers, and three PCA choices for 216
preprocessing pipelines. We used no PCA, enough components to
retain 90% of variance, and exactly two components. The 18
shortlisted pipelines went into 90 Optuna trials over group count,
linkage, distance where applicable, minimum historical group size,
and extra-feature weight. We used development forecast error to
choose the finalists. The same later weeks were scored after
selection.

| Model | Development MAE | Later MAE | Later silhouette |
|---|---:|---:|---:|
| Season baseline without PCA | 35.57 | 30.72 | 0.6466 |
| Tuned no PCA | 29.01 | 35.40 | 0.4840 |
| Tuned two-component PCA | 29.96 | 38.43 | 0.3412 |
| Nearest historical booking curves | 35.30 | 30.16 | — |

The no-PCA finalist used recent new bookings, robust scaling and
three Ward groups. The PCA finalist used season and recent new
bookings, robust scaling, two PCA components, and five Ward groups.
Keeping all other settings fixed, adding two-component PCA to the
no-PCA finalist increased later error from 35.40 to 35.88.
Switching the PCA finalist to 90% variance retention lowered its
later error to 34.56. All alternatives scored above the season
baseline's 30.72. Retain the three-group season model without PCA
for the hotel forecast comparison. Silhouette uses a frozen
pre-evaluation tree and the same three standardized 30-day prefix
counts for all models.

[Feature screen](../outputs/clustering/booking_pace_agglomerative/staged_optuna/feature_screen.csv) ·
[Preprocessing screen](../outputs/clustering/booking_pace_agglomerative/staged_optuna/preprocessing_screen.csv) ·
[Optuna trials](../outputs/clustering/booking_pace_agglomerative/staged_optuna/optuna_trials.csv) ·
[Forecast scores](../outputs/clustering/booking_pace_agglomerative/staged_optuna/scores.csv) ·
[Paired PCA checks](../outputs/clustering/booking_pace_agglomerative/staged_optuna/paired_pca.csv).

```powershell
python -B -m outputs.clustering.booking_pace_agglomerative.staged_optuna
python -B -m outputs.clustering.booking_pace_agglomerative.staged_pca_check
```

### Dedicated tuning of the season-only recipe

The broad search evaluated the exact season-only recipe twice. A
dedicated follow-up kept the six booking snapshots, season, curve
representation, standard scaling and absence of PCA fixed. It ran
72 Optuna trials over 2–7 groups, linkage, distance where applicable,
season weight and the minimum number of historical weeks per group.
Selection used the 35 development weeks, with final comparisons on
the same 34 later weeks.

The lowest development MAE was 31.09 for two groups with average
linkage and a season weight of 1.534. In the first later fit it
split the historical weeks into groups of 70 and one. The small
group could not supply a forecast under the three-week minimum.
Later MAE was 40.79. The three-group complete-linkage challenger
from the broad search also scored 40.79 later. The best Ward trial
reproduced the original season configuration, with three groups,
Euclidean distance, a minimum of four weeks, and season weight 1.0.
Its later MAE remained 30.72 and its silhouette remained 0.6466.

[Trials](../outputs/clustering/booking_pace_agglomerative/staged_optuna/season_only_tuning/trials.csv) ·
[Final scores](../outputs/clustering/booking_pace_agglomerative/staged_optuna/season_only_tuning/scores.csv).

```powershell
python -B -m outputs.clustering.booking_pace_agglomerative.tune_season_only
```

### Expanded search for a better 30-day Agglomerative forecast

We screened 12,240 configurations across the same 35 development
weeks. The search used trees fitted to complete historical curves,
trees fitted only to the 30-day prefix, and prefix trees with extra
snapshots at 120, 75, 45 and 37 days ahead. It varied representation,
scaling, season weighting, recent booking activity, linkage and
tree depth. Forecasts used the closest cluster, a weighted average
across clusters, or nearby historical weeks within the closest
cluster. Pickup estimates used means, medians, recency weighting
or a stabilized ratio. Additive and ratio pickup ideas are discussed
in [Weatherford and Kimes](https://ecommons.cornell.edu/entities/publication/046131d9-289a-4ee2-8249-23c59a5362f0).

Five distinct finalists were selected before running the separate
34-week 2017 evaluation. Selection kept leaders by development
error, performance rank across development blocks, curve family
and routing method. A sequential selection check over 20 development
weeks gave 30.48 MAE while only selecting from forecasts whose
outcomes were known at the decision date. In the separate 2017
window, the original season tree remained the best Agglomerative
configuration among the retained candidates.

| Model or selection route | Development MAE | Later MAE |
|---|---:|---:|
| Existing seasonal Ward tree | 35.57 | 30.72 |
| Existing nearest-curve baseline | 35.30 | 30.16 |
| Best lookup restricted to a tree cluster | 26.75 | 32.51 |
| Best hard assignment to a tree cluster | 25.16 | 37.51 |
| Best conventional 30-day prefix tree | 24.84 | 38.90 |
| Best development result, dense prefix with soft routing | 24.62 | 39.32 |
| Best complete-curve tree in the expanded search | 25.71 | 40.97 |

A second check added a rolling bias correction and tried blending
the seasonal Ward forecast with the nearest-curve forecast. Its
development-selected pure-tree correction scored 31.36 later.
The development-selected 80% tree blend scored 31.23 later.
The later weeks have been used in earlier project experiments,
so the evaluation does not provide a new untouched test set.

[Search grid](../outputs/clustering/booking_pace_agglomerative/extended_search/development_search.csv) ·
[Finalist backtest](../outputs/clustering/booking_pace_agglomerative/extended_search/selected_results.csv) ·
[Sequential selection](../outputs/clustering/booking_pace_agglomerative/extended_search/sequential_development.csv) ·
[Blend check](../outputs/clustering/booking_pace_agglomerative/extended_search/blend_selected.csv).

```powershell
python -B -m outputs.clustering.booking_pace_agglomerative.extended_search
python -B -m outputs.clustering.booking_pace_agglomerative.blend_check
```

### Optuna tuning with minimum group quality

This 200-trial search kept the season-only preprocessing fixed and
varied linkage, distance where applicable, group count and season
weight. To pass on the 35 development weeks, a model needed at least
four historical weeks per group, no historical group above 85% of
the data, and at least three forecast assignments in each of at
least two group ranks. The median gap between the highest and lowest
group pickup estimates had to be at least 20 completed bookings,
and mean historical silhouette had to reach 0.10 in the shared
three-snapshot space. The last threshold is a screening choice for
this experiment.

Sixty-two trials passed. Trial 84 used three Ward groups with a
season weight of 0.9331. It reduced development MAE from 35.57 to
35.03. The existing model narrowly missed the development historical
silhouette requirement (0.0972 versus 0.10). On the 34 later weeks
both produced the same predictions, with MAE 30.72 and frozen-tree
silhouette 0.6466. Both passed the group checks later. The restrictions
screen out collapsed solutions on the evaluated weeks. Forecast
accuracy remains a separate test.

[Constraints and trial scores](../outputs/clustering/booking_pace_agglomerative/staged_optuna/constrained_season/trials.csv) ·
[Final scores](../outputs/clustering/booking_pace_agglomerative/staged_optuna/constrained_season/scores.csv).

```powershell
python -B -m outputs.clustering.booking_pace_agglomerative.tune_constrained
```

### Chronological screening and constrained Optuna retest

This experiment forecasts completed bookings 30 days before each arrival week
using the same 112 reconstructed City Hotel weeks. Each forecast refits on
weeks with outcomes already available at the cutoff. The tree can use all six
snapshots for those historical weeks. Assignment uses the upcoming week's
90-, 60- and 30-day counts and its calendar season.

The screen crossed six representations (standardized curve shape and volume,
robust-scaled shape and volume, PCA retaining 90% of variance, standardized log
counts, standardized raw counts, and standardized changes), cuts of two to five
groups, three Euclidean linkages and two levels of within-group pickup
adjustment. Seven of 144 configurations passed the initial checks. The seasonal
shape and log-count recipes advanced to 80 seeded Optuna trials each. Optuna
tuned the seasonal weight from 0.50 to 1.50 and the adjustment from zero to
full strength, along with linkage and group count. Of 135 distinct settings,
51 passed the search checks.

The first 24 development weeks (May 2–Oct 10, 2016) formed three consecutive
eight-week blocks. Each training tree needed at least four weeks per group and
no group could contain more than 85% of the history. The median spread between
group pickup estimates needed to reach 20 bookings. The initial historical
silhouette floor was 0.05 in the shared three-snapshot space, and each block
could lose at most seven bookings of MAE versus Ward. The selection objective
penalized the worst block by half its excess MAE, when positive. A pilot had no
eligible recipe when requiring two frequently used groups in this narrow part
of the year. The wider coverage check was moved to the 35-week development
period before opening later results. The final development gate required an
improvement in the tuning score, no loss on the 11-week checkpoint (Oct 17–Dec
26), a historical silhouette of at least 0.10 across development, and at least
three forecast weeks each for two or more group ranks. These limits constrain
the search. The later weeks have appeared in earlier experiments, so the
comparison remains a historical retest.

The development winner was log counts with standard scaling, five groups,
average linkage, Euclidean distance, season weight 1.20 and no PCA. It starts
with median pickup in the selected group and adjusts that estimate using how
far the current 30-day count is from the group's typical count. A shared slope
estimated from historical within-group variation is shrunk, and the adjustment
is capped at 30 bookings in either direction. The underlying group assignments
stay the same when this adjustment is turned off.

| Forecast | Development MAE (35 weeks) | Checkpoint MAE (11 of 35) | Later MAE (34 weeks) | Later bias | Later frozen-tree silhouette |
| --- | ---: | ---: | ---: | ---: | ---: |
| Original three-group seasonal Ward | 35.57 | 36.64 | **30.72** | +13.04 | **0.647** |
| Tuned three-group Ward, season weight 0.95 | 35.03 | 36.64 | **30.72** | +13.04 | **0.647** |
| Fixed-screen log counts, three-group Ward | 34.17 | 36.01 | 30.94 | +6.65 | **0.647** |
| Optuna log counts, five-group average linkage | **28.59** | **33.36** | 32.31 | +0.82 | 0.392 |
| Same five-group tree with median pickup only | 39.67 | 44.64 | 32.99 | +10.34 | 0.392 |
| Similar past weeks | 35.30 | 38.91 | 30.16 | −0.10 | — |

MAE is mean absolute error in completed bookings. Positive bias means average
overprediction. The later test spans Jan 2–Aug 21, 2017. Its silhouette uses
a tree frozen before the later period and distances in the common standardized
90/60/30-day count space. The five-group model's frozen tree matched those
weeks to only three of its groups, with 8, 25 and 1 assignments. The baseline
matched them to two groups, with 9 and 25 assignments.

The tuned five-group model won 16 later weeks and lost 18 against Ward. Its
MAE was 38.88 over the first 17 later weeks and 25.74 over the last 17, versus
30.09 and 31.35 for Ward. A paired four-week block bootstrap gives an
approximate 95% interval of −8.67 to +12.64 bookings for the five-group
model's later MAE minus Ward's. The pickup adjustment helped the five-group
tree but the full tuned recipe offered no reliable improvement. Keep the
three-group seasonal Ward baseline for the Agglomerative model. The two tuned
Ward settings (0.95 and prior Trial 84 at 0.9331) reproduced all 34 baseline
forecasts in the later period. The similar-weeks method stays a non-clustering
forecast benchmark.

[Screen](../outputs/clustering/booking_pace_agglomerative/staged_optuna/robust_tuning/screen.csv) ·
[Optuna trials](../outputs/clustering/booking_pace_agglomerative/staged_optuna/robust_tuning/trials.csv) ·
[Selection before later scoring](../outputs/clustering/booking_pace_agglomerative/staged_optuna/robust_tuning/selection_before_later.csv) ·
[Scores](../outputs/clustering/booking_pace_agglomerative/staged_optuna/robust_tuning/scores.csv) ·
[Weekly predictions](../outputs/clustering/booking_pace_agglomerative/staged_optuna/robust_tuning/forecasts.csv) ·
[Group profiles](../outputs/clustering/booking_pace_agglomerative/staged_optuna/robust_tuning/frozen_group_profiles.csv).

```powershell
python -B -m outputs.clustering.booking_pace_agglomerative.robust_tuning
```

### Final feature-set and preprocessing comparison

This follow-up retains the same 30-day City Hotel forecasting target and
chronological cutoffs. The screen crosses 13 feature sets, seven preprocessing
recipes and four tree cuts (2–5 groups) with Ward linkage. The feature sets
include dropping season, keeping only the 30-day backlog or 60/30-day counts,
clustering only on snapshots available at the cutoff, and adding early
snapshots at 120, 75, 45 and 37 days. Other sets add newly created bookings,
the share canceled among bookings exposed to cancellation, net booking flow,
or the share of active bookings arriving on weekends. The 7- and 30-day
activity windows end at the forecast cutoff.

The screen uses standardized or robust-scaled curve shape, standardized log
counts, min–max-scaled raw counts, standardized changes between snapshots, and
two recipes with PCA retaining 90% of variance. Calendar and activity inputs
are scaled on historical weeks. Every upcoming-week assignment uses inputs
available by its 30-day cutoff. When a tree uses the full historical path,
later snapshots describe only historical weeks already known at the cutoff.

Optuna retunes linkage, group count and applicable season and activity weights
on the screened recipes. Pickup is held at the group median throughout the
new search so the comparison isolates the feature representation and tree.
The preceding chronological search limits still apply. A candidate needs at
least four historical weeks per group, no historical group above 85%, a
20-booking median spread between group pickups, and acceptable historical
separation. The objective penalizes high error in any of the three early time
blocks. The 11-week checkpoint and full-development group-coverage check are
completed before scoring the 34 later weeks. This later period has already
been used in prior experiments.

Fifty-seven of 364 screened setups passed the early checks. Four pipelines
advanced to 65 Optuna trials each, yielding 199 distinct per-pipeline settings,
of which 63 passed the early checks. Two finalists passed both the checkpoint
and full-development group checks.

The locked development winner uses all seven snapshots available by the
cutoff (120/90/75/60/45/37/30 days), season, log-transformed new bookings for
the upcoming arrival week and its cancellation share over the prior 30 days. The cancellation
share divides 30-day cancellations by active bookings at the cutoff plus
30-day cancellations. Historical training also uses the 14/7/0-day snapshots.
The booking counts use min–max scaling with no PCA. The winner uses two Ward
groups, season weight 1.25 and a booking/cancellation context weight of 0.875.
Its untuned counterpart uses the same feature representation, three Ward
groups, season weight 1.00 and context weight 0.50.

| Model | Development MAE (35 weeks) | Checkpoint MAE (11 of 35) | Later MAE (34 weeks) | Later frozen-tree silhouette |
| --- | ---: | ---: | ---: | ---: |
| Original three-group seasonal Ward | 35.57 | 36.64 | **30.72** | **0.647** |
| Dense pace and booking flows, untuned | 30.04 | 26.59 | 36.32 | 0.279 |
| Dense pace and booking flows, locked Optuna winner | **28.47** | **25.45** | 37.50 | 0.601 |
| Cutoff-only log/robust/PCA, untuned | 34.97 | 29.36 | 35.94 | 0.169 |
| Cutoff-only log/robust/PCA, other checkpoint-qualified finalist | 31.96 | 30.36 | 35.91 | 0.169 |
| Previous three-group Optuna Ward, season weight 0.95 | 35.03 | 36.64 | **30.72** | **0.647** |
| Previous five-group Optuna winner | 28.59 | 33.36 | 32.31 | 0.392 |

Relative to its own baseline, tuning the dense pipeline cut development MAE
by 1.57 bookings and increased later MAE by 1.18. Its later silhouette
increased from 0.279 to 0.601. Its average signed error was −0.15 bookings
on the later weeks, while its average absolute miss was 37.50. Its frozen
historical groups had 48 and 23 weeks. Their median 30-day booking counts
were 103 and 282, and their median completed counts were 290 and 387.
The later MAE difference versus original Ward was +6.78 bookings, with an
approximate paired four-week block bootstrap interval of −2.72 to +18.21.
This feature-set experiment favored the original seasonal Ward baseline.
The earlier tuned Ward version tied it on the later weeks and is the version
selected for the live demo.

#### Final pair for the tutor

Report the original seasonal Ward model and its Optuna-tuned counterpart as
the two final comparison models. The tuned counterpart is the live model.
Both use the same six historical snapshots,
standardized curve shape and volume, calendar season, three Ward groups,
Euclidean distance, no PCA and median group pickup. The original uses a season
weight of 1.00. The tuned counterpart uses 0.95, selected in the preceding
constrained search. Their development MAEs were 35.57 and 35.03 bookings,
respectively. The tuned model changed one development prediction and produced
exactly the same predictions as the original on all 34 later weeks. Both
scored 30.72 later MAE and 0.647 later silhouette. The feature-set trials above
document the alternatives explored and the reason for retaining the Ward pair.

[Feature and preprocessing screen](../outputs/clustering/booking_pace_agglomerative/staged_optuna/feature_pipeline_search/screen.csv) ·
[Optuna trials](../outputs/clustering/booking_pace_agglomerative/staged_optuna/feature_pipeline_search/trials.csv) ·
[Selection before later scoring](../outputs/clustering/booking_pace_agglomerative/staged_optuna/feature_pipeline_search/selection_before_later.csv) ·
[Scores](../outputs/clustering/booking_pace_agglomerative/staged_optuna/feature_pipeline_search/scores.csv) ·
[Weekly predictions](../outputs/clustering/booking_pace_agglomerative/staged_optuna/feature_pipeline_search/forecasts.csv) ·
[Historical group profiles](../outputs/clustering/booking_pace_agglomerative/staged_optuna/feature_pipeline_search/frozen_group_profiles.csv).

```powershell
python -B -m outputs.clustering.booking_pace_agglomerative.feature_pipeline_search
```

### Descriptive booking-pace tree

A separate report fits one Ward tree to 76 historical weeks using
standardized active booking counts. It shows a two-branch cut and the
five subgroups nested within it. The later 34 weeks are assigned to the
nearest historical subgroup using their complete booking curves after
arrival. These matches describe the later weeks retrospectively.

In the lower-volume branch, subgroup B had a median of 109 active
bookings at 30 days and 255 at the start of the arrival week. Subgroup C
started higher at 189 and reached 298. Their later matches had medians
of 103 to 203 and 175 to 312, respectively. The ordering held, but the
amount of late pickup varied. Four subgroups received later matches.
The quietest historical subgroup received none.

[Booking-pace chart](../outputs/clustering/booking_pace_agglomerative/booking_pace_tree.png) ·
[Subgroup profiles](../outputs/clustering/booking_pace_agglomerative/descriptive_profiles.csv) ·
[Week assignments](../outputs/clustering/booking_pace_agglomerative/descriptive_week_assignments.csv).

```powershell
python -B -m outputs.clustering.booking_pace_agglomerative.descriptive_report
```

## Tune the final booking GMM with Optuna

From the repository root, install the dependencies and run the experiment.

```powershell
python -m pip install -r requirements.txt
python main.py --model gmm --gmm-experiment optuna --optuna-trials 48
```

Optuna starts with the final five-component spherical GMM and searches
component count, covariance, regularization, and the four booking-feature
weights. It maximizes mean mixed-space silhouette across three chronological
development windows. A candidate must converge and assign 5% to 55% of the
bookings to each component in every development window.

The workflow rechecks up to five Optuna candidates and the existing model
on all development bookings. It reruns the highest-scoring eligible model
and prints its settings and its January–April and May–August 2017 metrics
alongside the existing model. May–August is used only for the final
comparison and was evaluated in earlier experiments.

The trial history, finalist scores, comparison, and booking profiles are
saved under `outputs/clustering/gmm_optuna`.

## Earlier clustering work

The milestone report below records the earlier K-Means work.

**Project:** CSE382 — City Hotel Booking Demand (H2)  
**Task:** Group bookings with similar booking characteristics using unsupervised learning.  
**Current configured dataset:** `data/cleaned/H2_cleaned3.csv` — deduplicated version.  
**Current selected candidate:** K-Means with **K=8**; **K=3** remains the simple baseline.  
**Status:** K-Means and GMM use the shared clustering modules for training,
evaluation, and profiling. GMM also has recorded tuning workflows and plots.
The DBSCAN interfaces are placeholders.

## 1. Overview

We developed a clustering workflow to discover groups of hotel bookings with similar lead times, stay lengths, party composition, and booking categories. These groups can help the team describe booking patterns and investigate possible customer segments.

Unlike classification, clustering does not use `IsCanceled` as a target. We do not train the model to predict cancellation, and cluster numbers do not represent cancellation risk. A cluster label is an arbitrary group identifier; a business name must be justified using its original booking values and category distributions.

This report follows the structure of the classification progress report supplied as a reference. Its implementation details come from the clustering source files, and its numerical experiment results come from [TESTING_NOTES.md](TESTING_NOTES.md). Those recorded experiments were not rerun while preparing this document.

## 2. Data and cleaning decisions

The shared cleaning work lives in [`../clean_data.py`](../clean_data.py), outside the clustering package. Its code fills missing `Children` values with the dataset median, fills missing `Country` with `Unknown`, removes zero-guest bookings, parses reservation-status dates, removes ADR=5400, and normalizes `Agent`/`Company` placeholders. It creates a duplicate-retaining version and a separate version with exact duplicate rows removed.

| Dataset | Role in clustering | Available evidence |
|---|---|---|
| `data/precleaned/H2.csv` | Original City Hotel source | Present in this checkout. |
| `data/cleaned/H2_cleaned2.csv` | Earlier experiments with duplicates retained | Testing notes record 79,162 bookings. |
| `data/cleaned/H2_cleaned3.csv` | Current input selected by `main.py`; exact duplicates removed | Experiments and profiles are recorded in the testing notes. |

Duplicate removal changes how frequently booking patterns occur and therefore changes the clustering problem. Identical rows are not necessarily proof of the same real booking. We treat deduplication as an experimental choice, and do not compare scores across the two datasets as if only K changed.

**Path limitation:** The current shared cleaning script resolves paths relative to the repository's parent and uses `data/H2.csv`, rather than this checkout's `data/precleaned/H2.csv`. Its paths need review before using it to regenerate the expected cleaned files. The clustering workflow does not call this script automatically.

## 3. Files, functions, and why we created them

```text
clustering/
|-- __init__.py
|-- features.py
|-- preprocessing.py
|-- models/
|-- evaluation/
|-- tuning.py
|-- visualization.py
|-- GMM_EXPERIMENTS.md
|-- TESTING_NOTES.md
`-- README.md
```

| File | What it does and why it exists | Current status / output |
|---|---|---|
| `__init__.py` | Marks the folder as a Python package so other scripts can import `clustering.*`. | Empty package marker; no analysis output. |
| `features.py` | Selects booking columns and derives experiment features. | K-Means inputs, GMM stay length and party size, and GMM feature subsets. |
| `preprocessing.py` | Prepares model inputs and provides artifact save/load helpers. | K-Means scaling and encoding, plus GMM temporal splits, scaling, clipping, transformations, encoding, and PCA. |
| `models/` | Creates and fits estimators. | K-Means and GMM, including GMM membership probabilities and timed fits. |
| `evaluation/` | Calculates quality metrics, cluster sizes, and stability. | Shared silhouette and Davies–Bouldin calculations, K-Means inertia, and GMM density and stability metrics. |
| `evaluation/profiles.py` | Summarizes clusters using original booking values. | K-Means profiles and descriptions, plus GMM feature statistics and component profiles. |
| `tuning.py` | Defines experiment configurations and runs recorded comparisons. | GMM searches and ranking. |
| `visualization.py` | Produces plots for the recorded GMM experiments. | Input, assignment, PCA, and metric comparison plots. |
| `GMM_EXPERIMENTS.md` | Records GMM methodology, results, and commands. | Includes links to the archived tables and figures. |
| `TESTING_NOTES.md` | Records datasets, K comparisons, profile observations, and reasons for keeping or rejecting candidates. | Contains historical experiment results and a template for future runs. |
| `README.md` | Explains the workflow, decisions, results, and limitations for readers and team members. | This progress report. |

### Main functions

| Function | Behavior and returned output |
|---|---|
| `features.get_feature_config()` | Returns copies of the three feature lists. |
| `features.select_clustering_features(df)` | Selects the 11 inputs in a consistent order and returns a copy. |
| `preprocessing.build_preprocessor()` | Creates an unfitted `ColumnTransformer`: numeric scaling, binary passthrough, and categorical one-hot encoding. |
| `preprocessing.fit_transform_features(df)` | Fits preprocessing and returns `(preprocessor, X_processed)`; processed columns have generated feature names and retain the input row index. |
| `preprocessing.save_clustering_artifacts(artifacts, artifact_dir)` | Saves each supplied dictionary value as `<name>.joblib`. It runs only when explicitly called. |
| `models.make_kmeans(config)` | Creates an unfitted K-Means estimator from the supplied settings. |
| `models.fit_kmeans(X_processed, config)` | Fits K-Means and returns the fitted estimator and one label per input row. |
| `evaluation.compute_cluster_metrics(X, labels, algorithm)` | Returns silhouette, Davies-Bouldin, and fitted K-Means inertia; rejects fewer than two clusters or as many clusters as rows. |
| `evaluation.summarize_cluster_sizes(labels)` | Returns `cluster`, `count`, and `percentage`, sorted by cluster label. |
| `evaluation.compare_models(results)` | Converts run dictionaries into one DataFrame, placing `model` first when supplied. It does not rank or choose a winner. |
| `profiling.attach_cluster_labels(df, labels)` | Copies original data and assigns labels by row position; checks that row and label counts match. |
| `profiling.build_cluster_profiles(labeled_df)` | Returns cluster sizes, numeric medians, repeated-guest percentages, and within-cluster distributions for all four categorical features. |
| `profiling.describe_cluster_differences(profiles)` | Returns short descriptions containing cluster size, lead time, stay summary, adults, and children. Business names remain human-chosen. |

The GMM baseline uses `tuning.run_validation_baseline()`, which calls
`models.fit_gmm()` and evaluates predictions on the temporal validation split.
The experiment selector in `main.py` runs the chosen workflow and saves its
figures and tables.

### Supporting files outside this folder

| File / directory | Connection to clustering |
|---|---|
| `../main.py` | Runs the default K-Means workflow or the selected GMM experiment. Also exposes a K-Means comparison function. |
| `../clean_data.py` | Shared upstream cleaning; review its paths before running. |
| `../config.yaml` | Placeholder configuration. The current pipeline does **not** read this file. |
| `../requirements.txt` | Lists runtime dependencies: NumPy, pandas, scikit-learn, Matplotlib, PyYAML, and joblib. Pytest is not listed here. |
| `../tests/test_clustering.py` | Tests shared metrics and GMM behavior. Also contains three K-Means placeholders. |
| `../outputs/clustering/` | Default destination for GMM tables and figures. |
| `../artifacts/clustering/` | Intended location for fitted objects; currently contains only `.gitkeep`. |

## 4. Our 11 selected features

| Feature | Type | Why we included it |
|---|---|---|
| `LeadTime` | Numeric | Distinguishes last-minute bookings from advance planners. |
| `StaysInWeekendNights` | Numeric | Represents the weekend component of stay duration. |
| `StaysInWeekNights` | Numeric | Represents the weekday component and helps distinguish short and long stays. |
| `Adults` | Numeric | Captures adult party size, such as solo, couple, and larger-party bookings. |
| `Children` | Numeric | Helps identify family booking patterns. |
| `Babies` | Numeric | Captures a rare but potentially meaningful party-composition pattern. |
| `IsRepeatedGuest` | Binary | Distinguishes repeated-guest bookings from first-time bookings. |
| `Meal` | Categorical | Represents booked meal-package preferences. |
| `ReservedRoomType` | Categorical | Captures the originally reserved room category. |
| `MarketSegment` | Categorical | Represents the commercial segment through which a booking is made. |
| `DistributionChannel` | Categorical | Represents how a booking reaches the hotel. |

The feature selector uses an explicit allowlist. Fields such as `IsCanceled`, `ReservationStatus`, `ReservationStatusDate`, `AssignedRoomType`, and `BookingChanges` do not enter the clustering matrix. This keeps groups focused on the selected booking characteristics rather than final reservation outcomes.

These choices express our intended booking-time interpretation; the code does not prove that every stored value was available at booking creation. In particular, the timing of repeated-guest information and potentially updated categories still needs source-semantic review. We have not implemented a clustering leakage audit.

## 5. Preprocessing and data flow

| Input kind | Processing | Reason |
|---|---|---|
| Six numeric features | `StandardScaler` | Reduces domination by features with larger numerical scales, such as lead time. |
| One binary feature | Passthrough | Keeps `IsRepeatedGuest` as 0/1. |
| Four categorical features | `OneHotEncoder(handle_unknown="ignore")` | Creates numerical category indicators without imposing an artificial order; unseen categories can be transformed. |
| Other source columns | Dropped by the transformer | Keeps the distance calculation restricted to the approved feature set. |

There is no imputer, log transform, or category-text normalization in the clustering preprocessor. It relies on suitable upstream data; missing numeric values can prevent K-Means fitting. One-hot encoding expands the 11 source fields into a larger numerical matrix. `fit_transform_features()` converts sparse output to a dense DataFrame, which can increase memory use.

```text
Prepared H2_cleaned3.csv
    -> features.py: select the booking inputs
    -> preprocessing.py: fit scaling and encoding
    -> models/: fit K-Means and assign labels
         |-> evaluation/: metrics and cluster sizes
         `-> evaluation/profiles.py: labels + original rows -> readable summaries
    -> main.py: print selected results
```

The current exploratory workflow fits preprocessing and K-Means on the full configured dataset. There is no train/test split, cross-validation, or held-out generalization measurement. Internal metrics describe structure in the fitted data. New-booking support would use the saved preprocessor followed by the fitted model, but that inference workflow is not wired into `main.py`.

## 6. K-Means settings and evaluation

The common experiment settings are `init="k-means++"`, `n_init=10`, `max_iter=300`, and `random_state=42`. Multiple starts reduce sensitivity to initialization; the fixed seed supports repeatability for a fixed dataset, environment, and configuration.

**Configuration detail:** `main.py` overrides the cluster count with `SELECTED_K=8`. The dictionary named `BASELINE_KMEANS_CONFIG` currently contains `n_clusters=7`, while `make_kmeans()` falls back to 3 if that setting is missing. `config.yaml` also says 3 but is unused. Some baseline comments/docstrings are stale: running `main.py` currently trains **K=8**.

| Metric / check | Meaning and interpretation |
|---|---|
| Silhouette | Compares within-cluster closeness with separation from other clusters. Higher is better; values near zero indicate overlapping structure. The current function samples up to 5,000 rows with seed 42. |
| Davies-Bouldin | Measures cluster similarity using compactness and separation. Lower is better; calculated on the full processed matrix. |
| Inertia | Sum of squared distances to assigned K-Means centers. Lower is useful within a consistent setup, but it generally decreases as K increases and cannot choose K alone. |
| Cluster sizes | Shows whether a result has a dominant group or tiny groups requiring investigation. Balance alone does not establish quality. |
| Original-value profiles | Helps determine whether groups describe useful and distinct booking patterns. |

The current metric function requires a fitted model with `inertia_`. It is not a general DBSCAN/GMM evaluator, and DBSCAN noise handling has not been implemented.

## 7. Recorded experiments and observations

The full K tables are in [TESTING_NOTES.md](TESTING_NOTES.md). The following results summarize that record; they are not newly generated outputs.

### 7.1 Earlier duplicate-retaining data: `H2_cleaned2.csv`

| K | Silhouette | Davies-Bouldin | Inertia | Smallest cluster | Largest cluster |
|---:|---:|---:|---:|---:|---:|
| 3 | 0.1413 | 1.9945 | 474,212.04 | 6.45% | 49.40% |
| 4 | 0.2074 | 1.2971 | 413,210.80 | 0.47% | 73.61% |
| 8 | 0.2034 | 1.3147 | 280,176.25 | 0.47% | 27.65% |
| 9 | 0.2026 | 1.1814 | 260,265.66 | 0.003% (2 bookings) | 25.30% |

K=4 had the highest recorded silhouette but left most bookings in one cluster. K=8 was retained as a more balanced candidate. Several larger K values produced two-booking groups, raising concerns about outlier isolation or excessive segmentation.

### 7.2 Current configured data: `H2_cleaned3.csv`

| K | Silhouette | Davies-Bouldin | Inertia | Smallest cluster | Largest cluster |
|---:|---:|---:|---:|---:|---:|
| 3 | 0.1534 | 1.9447 | 316,779.58 | 9.20% | 47.33% |
| 5 | 0.1811 | 1.5062 | 249,918.91 | 0.69% | 50.19% |
| 7 | 0.1731 | 1.4315 | 210,999.79 | 0.69% | 29.69% |
| 8 | 0.1800 | 1.4102 | 200,461.25 | 0.69% | 27.69% |
| 9 | 0.1800 | 1.2609 | 186,912.35 | 0.004% (2 bookings) | 27.69% |
| 14 | 0.1867 | 1.3490 | 149,015.23 | 0.004% (2 bookings) | 16.92% |

We keep K=3 as the simple reference and K=8 as the current candidate. K=8 improves Davies-Bouldin over K=3 and spreads the larger groups more evenly than K=5, while retaining a similar silhouette to K=5. Its silhouette of 0.1800 still suggests substantial overlap; this is not evidence of perfectly separated customer types. Higher K can improve some metrics while creating very small groups, so a numerical maximum is not enough to select the final model.

### 7.3 What the profiles suggest

| K | Recorded profile observations |
|---:|---|
| 3 | Family group (9.20%, median one child), short-stay group (47.33%), and earlier long-stay group (43.47%). |
| 5 | Advance planners (22.84%, median lead time 170 days), short-stay one-adult bookings (17.59%), a general group (50.19%), baby bookings (0.69%), and families (8.69%). |
| 8 | More detailed patterns: short-stay one-adult/repeated guests, advance planners, general bookings, baby bookings, two-child families, short-stay couples, three-adult bookings, and long stays. |

The notes identify a persistent 369-booking group with median one baby at K=5 and K=8. That supports investigating a rare booking segment, but does not prove the group is stable or useful. Standardizing rare count features can make them influential in Euclidean distance. Full category distributions, outlier sensitivity, and repeated-seed stability still need review before final naming or selection.

## 8. Understanding the outputs

`run_clustering_baseline()` in `main.py` returns the following dictionary, despite currently using the selected K=8 candidate:

| Key | Output and how to read it |
|---|---|
| `preprocessor` | Fitted scaling/encoding rules needed to transform future bookings consistently. |
| `model` | Fitted K-Means estimator containing cluster centers and inertia. |
| `labels` | One cluster number per booking, in input row order. Numbers are identifiers, not rankings. |
| `metrics` | Dictionary containing `silhouette`, `davies_bouldin`, and `inertia`. |
| `cluster_sizes` | Counts and percentages for each label; percentages describe shares of the fitted dataset. |
| `profiles` | Dictionary of seven tables: `cluster_sizes`, `numeric_medians`, `repeated_guest_percentage`, `Meal_percentages`, `ReservedRoomType_percentages`, `MarketSegment_percentages`, and `DistributionChannel_percentages`. |
| `descriptions` | Text summaries keyed by cluster identifier. |

The command-line entry point prints metrics, cluster sizes, numeric medians, repeated-guest percentages, and descriptions. It calculates categorical profile tables but does not print them. The description's “median stay” currently adds the separate weekday and weekend medians; this is not necessarily the median of each booking's total nights.

`run_clustering_comparison()` returns a DataFrame with `model`, `K`, the three metrics, and smallest/largest cluster percentages. Its default range is K=7 through K=8 inclusive. It is not called by `main()` and does not automatically reproduce the full historical search.

The K-Means CLI prints results. GMM commands save experiment tables and
figures under `outputs/clustering/`. Call the joblib helpers explicitly to save
fitted estimators or preprocessing artifacts.

## 9. Running the workflow and tests

Run from the repository root in PowerShell. The project `.venv` has pytest installed from the recent test setup; install the runtime dependencies before executing the clustering workflow:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

After placing the prepared data at `data/cleaned/H2_cleaned3.csv`:

```powershell
.\.venv\Scripts\python.exe main.py
```

To run the clustering tests:

```powershell
.\.venv\Scripts\python.exe -m pytest tests/test_clustering.py -v
```

The automated suite checks GMM features, validation splits, metrics, profiles,
and search utilities, plus shared geometry calculations. The feature-matrix,
label-alignment, and reproducibility placeholders contain only `pass`.

## 10. Next implementation steps

1. Confirm the team's dataset and duplicate policy, fix shared cleaning paths, and preserve the exact data/version used for comparisons.
2. Consolidate K settings and remove stale baseline comments so the documented configuration matches execution.
3. Replace placeholder tests with checks for feature exclusion/order, finite processed values, label alignment, artifact round trips, and repeatability.
4. Save run settings, metrics, cluster-size tables, full profiles, fitted preprocessing, and the fitted model. Record dependency versions and runtime.
5. Complete the tuning functions and check multiple seeds, tiny-group behavior, feature weighting, and outlier sensitivity before choosing a final K.
6. Implement DBSCAN with noise coverage in its evaluation.
7. Implement K-Means PCA visualization and comparison plots.
8. Review complete profile tables with the team and justify provisional segment names before making business recommendations.
