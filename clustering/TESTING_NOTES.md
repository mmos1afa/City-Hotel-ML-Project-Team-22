# Clustering testing notes

## Reproduce the final results

```powershell
python -m pytest tests -q
python main.py report
```

The first command checks the code. The second reruns the models on
`data/cleaned/H2_cleaned3.csv` and writes
[project_results.zip](../outputs/clustering/project_comparison/project_results.zip).
The ZIP contains the evaluation tables, three test-result charts, the
selected model figures, and the [function-by-function walkthrough](WORKFLOW_GUIDE.md).
The CSV tables remain in `outputs/clustering/project_comparison/`.
[RESULTS.md](../outputs/clustering/project_comparison/RESULTS.md) brings the
baseline scores, GMM profiles, Ward subgroup distributions, misses and
tree comparisons into one readable file.

## Data split and checks

| Workflow | Training and evaluation |
| --- | --- |
| Shared booking baselines | Fit the same 5,000 pre-2017 bookings with seed 42. Score the same 5,000-booking sample from the 20,064 2017 arrivals. |
| Tuned GMM | Fit once on 33,209 pre-2017 bookings. Evaluate separately on 8,762 January–April and 11,302 May–August arrivals using the original scoring features. A separate result uses the baseline distance space and sample. |
| Weekly Ward | Train each replay from pre-2017 weeks with completed outcomes available at its 30-day cutoff. Evaluate on the same 34 January–August 2017 arrival weeks with both season weights. The 14-day count updates the estimate while the matched group stays fixed. |

The automated tests cover feature construction, membership probabilities,
training-only fitting, PCA, clustering scores, snapshot reconstruction, invalid
inputs, and the separation of the 30-day forecast from the 14-day count. The
earlier experiment scripts also have regression tests.

For a live demonstration, run the single GMM example from the README,
enter a Ward row through day 14, and replay a reservation CSV. Use a
weekly counts CSV with a blank 14-day entry to check the 30-day-only case.
The GMM tree should display its group and rule path independently of the GMM
membership scores. The Ward CSV should return one row per arrival Monday.
The batch and live 30-day forecasts should agree for the same weekly input.
The tuned evaluation also compares each model's assigned group with its
explanation tree on the held-out rows. Forecast errors still use Ward's
group and its pickup estimates.
On the 2017 test, the GMM tree agreed on 19,818 of 20,064 bookings (98.77%),
and the Ward tree agreed on 32 of 34 weeks (94.12%). The Ward group-level
agreement and forecast errors are separate measurements.

## Booking baselines

These silhouettes use the **same shared feature space** for all four rows.
Negative silhouette is the share of sampled bookings closer on average to a
different group than to their assigned group in that space.

| Baseline | Fit preprocessing | Train silhouette | Test silhouette | Negative test silhouette |
| --- | --- | ---: | ---: | ---: |
| Ward | Shared inputs | 0.1568 | 0.1771 | 6.64% |
| Ward | Shared inputs + PCA | 0.1447 | 0.1524 | 9.94% |
| Spherical GMM | Shared inputs | 0.1238 | 0.0979 | 24.14% |
| Spherical GMM | Shared inputs + PCA | 0.1228 | 0.1153 | 20.12% |

PCA retains at least 90% of the training variance for these baseline
variants. Figures use a separate 2D PCA display. The full score table
keeps the common-space and model-space scores in separate columns.

## Tuned GMM

| Evaluation period | Scoring features | Silhouette | Davies–Bouldin |
| --- | --- | ---: | ---: |
| January–April 2017 | Original mixed GMM features | 0.3276 | 1.0722 |
| May–August 2017 | Original mixed GMM features | 0.2843 | 1.1516 |
| January–August 2017 | Shared baseline space, same 5,000-booking sample | 0.1415 | 1.8640 |

The two original-space scores show that the five-group model separates
less clearly in the later period. The third row gives the direct score
comparison with the booking baselines. The separate full-data GMM plot in
the ZIP describes the fit on all 53,273 cleaned reservations.
`booking_test_results.png` shows the shared-space comparison, test group
percentages, and observed cancellations within each test group.

## Weekly Ward

Errors are mean absolute misses in completed bookings per week.

| Model | Season weight | 30-day development MAE (22 weeks) | 30-day test MAE (34 weeks) | 14-day test MAE (34 weeks) |
| --- | ---: | ---: | ---: | ---: |
| Original weekly Ward | 1.00 | 36.14 | 30.87 | 15.72 |
| Tuned weekly Ward | 0.95 | 35.27 | 30.87 | 15.85 |

On the same 11 late-2016 validation weeks, both models missed by 31.09
bookings on average at 30 days. The tuned 14-day update missed by 26.82
versus 27.09 for the original. We selected the tuned settings using the
earlier development results. The 2017 retest shows a tie at 30 days, with
a small advantage for the original at 14 days.

| Tuned Ward test horizon | Within 20 bookings | Missed by over 40 | Forecast high / low / exact |
| --- | ---: | ---: | ---: |
| 30 days | 12 of 34 (35.3%) | 12 of 34 (35.3%) | 21 / 13 / 0 |
| 14 days | 25 of 34 (73.5%) | 3 of 34 (8.8%) | 22 / 11 / 1 |

Both models assigned **zero** 2017 weeks to the **very quiet** group,
**nine** to **builds up from a low count**, and **25** to **busy early**.
The quiet branch describes four historical weeks from July 2015. Its
forecast error is unmeasured on the 2017 test because it had no assignments.
Keep that distinction when showing the dendrogram.
`ward_test_results.png` shows the average misses and assignment percentages.
`tuned_ward_test_forecasts.png` compares each week's actual outcome with both
tuned forecasts.

The later preprocessing search checked 180 combinations. The best challenger
preserved the historical groups and reduced the 2017 14-day miss to 14.81,
while its late-2016 miss rose to 32.64. The live workflow keeps the selected
season weight and original curve preprocessing. Earlier experiments are
documented in the [clustering guide](README.md) and [GMM log](GMM_EXPERIMENTS.md).

## Earlier K-Means experiments

<details>
<summary>Open the original K-Means score tables and profiling notes</summary>

This file records K-Means experiments. Compare runs only when they use the same
dataset, selected features, preprocessing, and random seed.

## Common setup

- Selected inputs: 11 booking-time features from `clustering/features.py`.
- Preprocessing: numeric features use `StandardScaler`; `IsRepeatedGuest` stays
  as 0 or 1; categorical columns use one-hot encoding.
- K-Means settings: `init="k-means++"`, `n_init=10`, `max_iter=300`, and
  `random_state=42`.
- Metrics: higher silhouette is better; lower Davies-Bouldin is better.
- Inertia is recorded but is not used alone to choose K, because it always
  falls when more clusters are added.

## Test set A: `data/cleaned/H2_cleaned2.csv`

This file contained 79,162 bookings in the clustering run.

| K | Silhouette | Davies-Bouldin | Inertia | Smallest cluster | Largest cluster |
|---:|---:|---:|---:|---:|---:|
| 3 | 0.1413 | 1.9945 | 474,212.04 | 6.45% | 49.40% |
| 4 | 0.2074 | 1.2971 | 413,210.80 | 0.47% | 73.61% |
| 5 | 0.1978 | 1.3129 | 361,076.50 | 0.47% | 56.85% |
| 6 | 0.2006 | 1.3897 | 322,415.97 | 0.47% | 38.07% |
| 7 | 0.2000 | 1.3473 | 296,196.77 | 0.47% | 30.36% |
| 8 | 0.2034 | 1.3147 | 280,176.25 | 0.47% | 27.65% |
| 9 | 0.2026 | 1.1814 | 260,265.66 | 0.003% (2 bookings) | 25.30% |
| 10 | 0.1892 | 1.3254 | 259,274.38 | 0.47% | 19.47% |
| 11 | 0.1897 | 1.1870 | 239,034.76 | 0.003% (2 bookings) | 20.63% |
| 12 | 0.1819 | 1.3104 | 231,147.43 | 0.003% (2 bookings) | 17.63% |
| 13 | 0.1855 | 1.4453 | 223,695.21 | 0.003% (2 bookings) | 16.05% |
| 14 | 0.1698 | 1.4816 | 214,924.22 | 0.003% (2 bookings) | 17.68% |

### Notes

- K=3 is the required simple baseline.
- K=4 had the highest silhouette, but one cluster contained 73.61% of bookings.
- K=8 was the most balanced candidate in this dataset version.
- K=9 and above created a two-booking cluster, which is likely over-segmentation.

## Test set B: `data/cleaned/H2_cleaned3.csv`

This is the current input file used by `main.py`.

| K | Silhouette | Davies-Bouldin | Inertia | Smallest cluster | Largest cluster |
|---:|---:|---:|---:|---:|---:|
| 2 | 0.1418 | 2.4151 | 361,169.17 | 45.35% | 54.65% |
| 3 | 0.1534 | 1.9447 | 316,779.58 | 9.20% | 47.33% |
| 4 | 0.1627 | 1.5449 | 278,249.75 | 0.69% | 46.96% |
| 5 | 0.1811 | 1.5062 | 249,918.91 | 0.69% | 50.19% |
| 6 | 0.1552 | 1.6491 | 248,713.08 | 0.69% | 30.70% |
| 7 | 0.1731 | 1.4315 | 210,999.79 | 0.69% | 29.69% |
| 8 | 0.1800 | 1.4102 | 200,461.25 | 0.69% | 27.69% |
| 9 | 0.1800 | 1.2609 | 186,912.35 | 0.004% (2 bookings) | 27.69% |
| 10 | 0.1787 | 1.3244 | 177,691.46 | 0.004% (2 bookings) | 26.24% |
| 11 | 0.1765 | 1.2575 | 170,704.90 | 0.004% (2 bookings) | 20.91% |
| 12 | 0.1688 | 1.3303 | 166,312.84 | 0.004% (2 bookings) | 17.99% |
| 13 | 0.1841 | 1.3020 | 159,002.67 | 0.004% (2 bookings) | 21.54% |
| 14 | 0.1867 | 1.3490 | 149,015.23 | 0.004% (2 bookings) | 16.92% |

### Current decision

- Keep K=3 as the baseline for the report.
- Treat K=8 as the current tuned candidate: its silhouette is close to the
  best practical result, Davies-Bouldin is much better than K=3, and its large
  clusters are more balanced than K=5.
- Do not select K=9 through K=14 yet. Each produces a two-booking cluster.
- The 0.69% cluster that appears at K=4 through K=8 needs profiling before a
  final choice. It may be a meaningful rare segment or an outlier group.

## Profiling check: K=3, K=5, and K=8 on `H2_cleaned3.csv`

The same data and preprocessing were used. K=3 is the baseline, K=5 has the
strongest silhouette before two-booking clusters appear, and K=8 is the
balanced candidate.

| K | Key finding from profiles |
|---:|---|
| 3 | Separates a family group (9.20%, median 1 child), short-stay bookings (47.33%), and earlier long-stay bookings (43.47%). |
| 5 | Separates advance planners (22.84%, 170-day median lead time), short-stay one-adult bookings (17.59%), a large general group (50.19%), a baby group (0.69%), and a family group (8.69%). |
| 8 | Splits the patterns into clearer segments: short-stay one-adult/repeated guests, advance planners, general bookings, baby bookings, two-child families, short-stay couples, three-adult bookings, and long-stay bookings. |

### Result

- K=8 has interpretable patterns that justify examining it further.
- The 369-booking cluster persists at K=5 and K=8. It has a median of one
  baby, so it is a plausible rare booking segment rather than a random split.
- Cluster names remain provisional until the full category-distribution tables
  are reviewed by the team.

</details>

## Future test template

Add a section for every new experiment:

```text
### Test: [short name]

- Date:
- Dataset file:
- What changed:
- What stayed the same:
- K value(s):
- Silhouette:
- Davies-Bouldin:
- Inertia:
- Smallest/largest cluster share:
- Decision and reason:
```

Do not compare scores across `H2_cleaned2.csv` and `H2_cleaned3.csv` as though
they came from the same data, because their row sets differ.
