# City Hotel clustering

This project answers two questions. **GMM** groups individual reservations into
booking profiles. **Agglomerative Ward** groups historical arrival weeks so the
hotel can compare an upcoming week's booking pace with similar weeks.

## Start here

From the repository root, use Python 3.10 or newer and the cleaned dataset at
`data/cleaned/H2_cleaned3.csv`.

```powershell
python -m pip install -r requirements.txt
python main.py report
```

`report` saves the scores, profiles, weekly forecasts, test-result charts,
model plots, guides, and two fitted model snapshots in
[project_results.zip](../outputs/clustering/project_comparison/project_results.zip).
It also writes the CSVs and PNGs separately. Allow time for the shared booking
baselines to fit on their 5,000-row training sample.

Open [RESULTS.md](../outputs/clustering/project_comparison/RESULTS.md) for the
matched baseline comparison, GMM cancellation rates, Ward group and subgroup
tables, and all 34 weekly forecasts with the tree's agreement.
[final_workflow_files.zip](../outputs/clustering/project_comparison/final_workflow_files.zip)
contains the eight workflow files, `visualization.py`, and `RESULTS.md`.
To run those files after extracting them, use a Python environment with the
project dependencies and place the cleaned CSV under `data/cleaned/`.

| Command | What it runs |
| --- | --- |
| `python main.py compare` | Spherical GMM and Ward booking baselines with and without PCA, plus the original and tuned weekly Ward forecasts. |
| `python main.py evaluate` | Tuned GMM booking scores and profiles, plus the tuned Ward weekly forecast results. |
| `python main.py gmm "210,3,2,DEU"` | One booking through the tuned GMM and its explanation tree. |
| `python main.py ward "2017-04-17,182,267,306,307" --target 400` | One arrival week through tuned Ward, including its 14-day pace check and explanation tree. |
| `python -m clustering.visualization --view gmm` | The selected five-group GMM picture, including borderline rings. |
| `python -m clustering.visualization --view ward` | Tuned Ward groups and the dendrogram. |
| `python -m clustering.visualization --view tuned` | Both tuned model views. |
| `python -m clustering.visualization --view baselines` | Two booking-baseline cluster plots with the shared preprocessing. |
| `python -m clustering.visualization --view comparison` | A held-out, no-PCA score comparison between the two matched booking baselines. |
| `python -m clustering.visualization` | Both baseline cluster views and both tuned views. |

## GitHub and the private handoff

Commit the code, visualization script, docs, requirements, and tests. The
generated `outputs/` and `artifacts/` files are ignored by Git. Share
`project_results.zip` privately. It contains the plots, analysis, CSVs, and
`models/tuned_gmm.joblib` and `models/tuned_ward.joblib`.

The live commands fit on the cleaned CSV. For Python use, the GMM snapshot
includes its fitted preprocessing and explanation tree. Pass validated
booking rows through `transform_saved_gmm_inputs` before calling its
estimator. The Ward snapshot includes the three-group fitted tree and
the aggregate historical weeks. Pass that history to `predict_week` to
apply the appropriate cutoff for a new week. Load joblib files only from
a trusted source and use the recorded scikit-learn version.

## Models and what they tell the hotel

| Workflow | Unit | Inputs and result |
| --- | --- | --- |
| Booking baselines | One reservation | Both use lead time, nights, guests, special requests, weekend and family flags, market segment, meal, and room type. Numeric fields are standardized, the binary flags stay 0 or 1, and categories are one-hot encoded. Each baseline has five groups. |
| Tuned GMM | One reservation | Uses lead time, nights, guests, and country. The model caps and transforms the timing features using historical values, standardizes the numeric fields, and weights the features. A spherical five-component GMM returns a group and membership scores. |
| Weekly Ward baseline and tuned Ward | One arrival week | Both use three groups. Ward learns from complete historical booking curves at 90, 60, 30, 14, 7, and 0 days before arrival Monday, plus season. The original season weight is 1.00 and the tuned weight is 0.95. |

**GMM in the demo.** The tutor enters four values and sees the best-matching
group and runner-up. Membership tells you how strongly the booking fits the
groups. Historical cancellation rates describe how often bookings in a group
canceled. The explanation tree shows an approximate rule for the group.

**Ward in the demo.** A single-week entry asks for all four counts through
14 days out. The model uses the 90-, 60-, and 30-day counts and season to
choose its group and make the 30-day forecast. At 14 days, it opens that
group's subgroups, compares observed booking growth with the matched
subgroup's usual growth, and updates the forecast. The 14-day count leaves
the group choice fixed. A hotel target is optional. Without a target the
decision uses the pace comparison alone. The tree supplies a second cluster
label for comparison. Ward supplies both forecasts.

The three historical patterns are **very quiet**, **builds up from a low
count**, and **busy early**. The builds-up branch contains a late-filling
subgroup and a steadily growing subgroup. The quiet branch contains four
historical weeks. No 2017 test week matched it.

## Test a CSV

```powershell
python main.py baselines --csv bookings.csv --output baseline_predictions.csv
python main.py gmm --csv bookings.csv --output gmm_predictions.csv
python main.py ward --csv reservations.csv --target 400 --output ward_predictions.csv
```

- **Booking baselines** accept raw booking rows or these nine named columns:
  `LeadTime,TotalNights,TotalGuests,TotalOfSpecialRequests,HasWeekend,HasFamily,MarketSegment,Meal,ReservedRoomType`.
- **Tuned GMM** accepts raw booking rows or `LeadTime,TotalNights,TotalGuests,Country`.
- **Tuned Ward** accepts either `week,active_90,active_60,active_30,active_14`
  or the raw reservation columns
  `ArrivalDateYear,ArrivalDateMonth,ArrivalDateDayOfMonth,LeadTime,IsCanceled,ReservationStatus,ReservationStatusDate`.
  For a fair replay, include all reservation rows for each week, including
  cancellations. `week` is an arrival Monday. The 14-day count can be left blank
  in a weekly CSV for a 30-day-only forecast.

The models fit on historical data. CSVs with an arrival year are scored from
2017 onward. Without `--output`, batch results go into
`outputs/clustering/project_comparison/predictions/`.

## The eight workflow files

| File | Role |
| --- | --- |
| [main.py](../main.py) | Reads commands, runs the requested workflow, and saves results. |
| [features.py](features.py) | Derives inputs and reconstructs weekly booking counts. |
| [preprocessing.py](preprocessing.py) | Fits scaling, encoding, and transformations on historical rows. |
| [tuning.py](tuning.py) | Stores the selected settings and baseline settings. |
| [models/__init__.py](models/__init__.py) | Shares model fitting and explanation-tree helpers. |
| [models/gmm.py](models/gmm.py) | Fits and assigns the five booking groups. |
| [models/ward.py](models/ward.py) | Matches weeks to the historical tree and forecasts booking pickup. |
| [evaluation/__init__.py](evaluation/__init__.py) | Calculates scores and profiles and replays historical forecasts. |

[Function-by-function walkthrough](WORKFLOW_GUIDE.md) follows
the code in execution order for `gmm`, `ward`, and `report`.
[visualization.py](visualization.py) is the companion plotting
file. Its 2D PCA views display the groups assigned by the fitted model.
The baseline Ward plot shows individual bookings. The tuned Ward plot
and dendrogram show arrival weeks.

## Testing and experiment records

```powershell
python -m pip install pytest
python -m pytest tests -q
```

[Testing notes](TESTING_NOTES.md) document the split, the
reported metrics, the live checks, and the limits of the quiet group.
The [clustering experiment guide](README.md) and
[GMM experiment log](GMM_EXPERIMENTS.md) retain the earlier searches.
