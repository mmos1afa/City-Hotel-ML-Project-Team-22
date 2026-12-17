# City Hotel ADR regression submission audit

The final benchmark completed on December 17, 2026. It uses the corrected dataset and the revised 10-trial budgets. The recommended model is the **Residual Hybrid Baseline**, selected by validation MAE before the final holdout was scored.

## Scope and data checks

The target is recorded average daily rate (ADR) for qualifying bookings in the published City Hotel (`H2`) data. The source defines ADR using lodging transactions and stay length. Its features come from a historical property-management snapshot, and the authors used the day before arrival for values recoverable from booking change logs. That makes this a retrospective estimate with pre-arrival snapshot features. [Original dataset paper](https://www.sciencedirect.com/science/article/pii/S2352340918315191)

The regenerated `data/cleaned/H2_regression_without_duplicates.csv` has 50,534 bookings and SHA-256 `59ea9d17c08f0d2875538e5184ddf5653f19971bb1b2b78b3602d672bc2cfcf9`. Its row order matches the previous CSV. The random 80/20 split uses seed 42 and assigns 40,427 rows to training and 10,107 to the holdout. The five shuffled validation folds use training rows only and are identical across the comparable models. The residual outer folds match these folds exactly.

The canonical CSV has zero exact duplicate rows. Four rows match other records on the reduced set of model inputs and ADR after `DepositType` is excluded. Zero of those exact matches cross the final train/holdout boundary. There are 185 holdout rows with matching inputs in training when ADR is excluded from the match. Within CV, the counts of validation rows with identical input and ADR values in fold training are 1, 1, 1, 1 and 2. Booking identifiers are unavailable, and 2,404 of 10,107 holdout records share a proxy booking group with a training record (23.8%). The random split can therefore overstate performance on unrelated bookings or future periods. The repository's group and chronological strategies are useful for interpreting the limitation, and the final benchmark uses the requested random strategy.

## Corrections before the run

| Finding | Effect | Correction |
| --- | --- | --- |
| The canonical CSV inherited four `Children` values imputed before splitting. The dataset builder also omitted `Country` and produced the wrong schema when rerun. | The old imputations included information outside the fold. A clean regeneration could produce a CSV the loader rejected. | Regenerate the same booking rows from the versioned cleaner and select the canonical columns in order. Three missing `Children` values now fall in training and one in the holdout, with imputation handled by the fitted pipeline. |
| `DepositType` is calculated using payments against the cost of the stay. | It is price-derived and can encode information unavailable when estimating ADR. | Retain the field in the source CSV for tracing and exclude it from the model matrix. All 12 models use the same 20 inputs. [Dataset variable definitions](https://repositorio.iscte-iul.pt/server/api/core/bitstreams/88f580a0-b8a6-4e35-9910-cba3968e3351/content#page=3) |
| Blending independently refitted the three tuned components for its saved ensemble. | Refits can give different predictions from the tuned standalone artifacts even when their hyperparameters match. | Load the three fitted tuned pipelines, verify their schema and parameters, and combine their predictions with the existing 2:1:1 weights. |
| The CV loop treated the preprocessor's default `n_jobs=None` as an active multithreading setting. | It scheduled models documented as single-threaded to run folds serially. | Detect only effective parallel job settings and use independent workers for single-threaded folds. Folds and model settings are identical across execution modes. |
| The README described an outdated trial count and older artifacts reflected previous configurations. | A submission run could appear current while using outdated settings or incomplete metrics. | Document CSV regeneration and the current trial counts. Run in a fresh staging directory and publish the new artifacts and results together after verification. |

## Architecture and evaluation

The shared loader provides 20 inputs and `ADR`. `DaysSinceDay0` uses a fixed origin. `DayofBooking` is `DaysSinceDay0 - LeadTime`. Numeric preprocessing uses median imputation and `StandardScaler`. Categorical preprocessing uses most-frequent imputation and `OneHotEncoder` with unknown categories ignored. The validation loop clones and fits the entire pipeline on each fold's training rows. Final standalone models fit the full training partition.

The standalone search uses Optuna TPE with seed 42 and minimizes mean validation MAE. Linear Regression evaluates both intercept settings once. The three tree models use 10 trials each. The tuned standalone Random Forest searches depths 4, 6, 8 and 10. Its first trial uses the baseline settings at depth 10, and the unrestricted forest remains the separate baseline. Gradient Boosting and XGBoost begin with their effective baseline settings. XGBoost tunes L1 and L2 regularization. The configured search ranges and residual Random Forest space stay separate. Baseline and tuned model code use their configured iteration limits and normal estimator convergence settings, with early stopping disabled.

The three blend members predict ADR directly. Their fixed weights are 0.50 for Random Forest and 0.25 each for Gradient Boosting and XGBoost. Inference uses the saved tuned pipelines. For the benchmark, the blend's validation uses the cached predictions from the winning tuning trials on the same fold rows. The weights are fixed before the final holdout run.

For each residual outer fold, inner CV on its training rows generates XGBoost out-of-fold predictions. Observed ADR minus the corresponding out-of-fold prediction is the residual target for Random Forest. The outer XGBoost and residual forest only fit outer training rows. Their two predictions are added on the outer validation rows. Residual Optuna selects its forest by mean combined-prediction MAE over 10 trials. Both hybrids share the tuned XGBoost configuration. The baseline residual forest uses the baseline settings, and the tuned residual forest uses its own selected settings.

The evaluation entry points have separate roles. `test_baseline` loads the five baseline models. `test_tuned` loads the four tuned standalone models and the blend. `test_residual` fits both hybrids on training only, saves the shared fitted XGBoost and two fitted residual forests, and evaluates only the hybrids. The final selection uses validation MAE, with RMSE and R² as supporting metrics, before these holdout commands run.

## Reproduction commands

Run from the project root using the default random strategy and the default full trial budgets.

The benchmark environment used Python 3.13.5, NumPy 2.5.2, pandas 3.0.6, scikit-learn 1.9.1, XGBoost 3.4.1, Optuna 5.1.0 and joblib 1.6.0. `requirements.txt` lists the required packages.

```powershell
python clean_data.py
python -m regression.preprocessing
python -m regression.train_baseline
python -m regression.tuning
python -m regression.blending
python -m regression.residual_learning_baseline
python -m regression.residual_tunning
```

Freeze the selection using validation scores, then run the holdout evaluations.

```powershell
python -m regression.test_baseline
python -m regression.test_tuned
python -m regression.test_residual
```

## Limitations

- Strict availability at initial reservation is unverified for fields such as country, parking requests and special requests. The benchmark should be presented as a pre-arrival snapshot estimate on the historical data.
- The minimum ADR filter limits the benchmark to records with ADR above 10 and at least one adult. Extending the claim to all booking records would require a separate evaluation.
- The validation scores for tuned models and the blend use folds involved in standalone model selection. Residual outer CV is also conditional on XGBoost settings selected on those training folds. Residual forest selection uses the outer hybrid scores. These validation scores can be optimistic.
- The holdout stays outside fitting, preprocessing and model selection in this run. Earlier project iterations evaluated the same historical holdout, which limits its status as a fresh independent check.

## Execution and verification notes

- All regression modules imported, `pytest -q -p no:cacheprovider tests regression` passed four tests, all five numerical imputers matched the respective fold-training medians, and a training-only smoke check confirmed the exact weighted inference from saved blend members.
- The cleaning preflight compared the versioned source after a CSV round trip so the raw datetime column and its serialized date strings were compared in the same representation.
- Windows blocked the first canonical CSV write while another process held the file open. After the file was closed, regeneration succeeded and the canonical CSV matched the benchmark copy byte for byte.
- The baseline MLP reached the configured 500-iteration limit on its folds and final fit. Its warning is part of the run record and its configured limit was used for the reported model.
- The requested trial budget was reduced from 30 to 10 per standalone tree model and from 20 to 10 for the residual forest while tuning was running. For comparability, the benchmark uses the first 10 completed trials of each tree study. The revised budget was set before final holdout evaluation.
- The standalone forest was then rerun on the same folds with a shallower depth range, at the user's request. Its previous search and blend were superseded before holdout scoring. The residual search uses XGBoost and its own forest settings, so it can continue independently.
- The superseded runners exited after their workers were stopped or the pre-holdout gate blocked the older forest comparison. Their final test commands were skipped. The benchmark used saved predictions from the selected XGBoost on the exact training folds to construct the final residual targets, with the saved XGBoost pipeline supplying the direct ADR predictions.

## Comparison

Training metrics score the models fitted on all 40,427 training bookings against those same bookings. Validation metrics are arithmetic means across the five validation folds. Test metrics use the 10,107-booking holdout. Each metric is calculated within its designated partition. In particular, validation RMSE is the mean of the five fold RMSE values. The full-precision table is in `outputs/regression/all_models_train_validation_test.csv`.

| Model | Train MAE | Train RMSE | Train R2 | Validation MAE | Validation RMSE | Validation R2 | Test MAE | Test RMSE | Test R2 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Linear Regression Baseline | 17.3550 | 23.4458 | 0.6450 | 17.6622 | 23.8149 | 0.6334 | 17.6455 | 23.5161 | 0.6546 |
| Random Forest Baseline | 2.9569 | 5.6279 | 0.9795 | 8.1867 | 14.9759 | 0.8547 | 7.7233 | 14.1295 | 0.8753 |
| Gradient Boosting Baseline | 12.7927 | 18.3034 | 0.7836 | 12.9680 | 18.6016 | 0.7761 | 12.8845 | 18.2897 | 0.7910 |
| XGBoost Baseline | 8.4401 | 12.8104 | 0.8940 | 9.5094 | 15.1201 | 0.8520 | 9.1979 | 14.5339 | 0.8681 |
| MLP Baseline | 10.2389 | 14.9750 | 0.8552 | 13.5326 | 19.5687 | 0.7520 | 12.7506 | 18.5730 | 0.7845 |
| Linear Regression Tuned | 17.3550 | 23.4458 | 0.6450 | 17.6620 | 23.8142 | 0.6334 | 17.6457 | 23.5163 | 0.6546 |
| Random Forest Tuned | 11.2299 | 16.2990 | 0.8284 | 12.1164 | 18.1948 | 0.7857 | 12.0767 | 18.1180 | 0.7950 |
| Gradient Boosting Tuned | 8.3541 | 12.5816 | 0.8978 | 9.2627 | 14.7272 | 0.8596 | 9.0603 | 14.1727 | 0.8745 |
| XGBoost Tuned | 8.6686 | 13.3649 | 0.8846 | 9.4087 | 14.9199 | 0.8558 | 9.2924 | 14.5009 | 0.8687 |
| Three-model Blend | 9.2528 | 13.7117 | 0.8786 | 10.0735 | 15.6175 | 0.8421 | 9.9857 | 15.3554 | 0.8527 |
| **Residual Hybrid Baseline** | 4.0256 | 6.0447 | 0.9764 | **7.8408** | 13.7876 | 0.8769 | **7.5107** | 12.9041 | 0.8960 |
| Residual Hybrid Tuned | 4.1765 | 6.4148 | 0.9734 | 7.8934 | 13.7787 | 0.8771 | 7.5563 | 12.8901 | 0.8962 |

## Selected settings

| Study | Winning trial (zero-based) | Parameters |
|---|---:|---|
| Linear Regression | 1 | `fit_intercept=False` |
| Random Forest | 0 | `n_estimators=100, max_depth=10, min_samples_split=2, min_samples_leaf=1, max_features=1.0` |
| Gradient Boosting | 1 | `n_estimators=300, learning_rate=0.17254716573280354, max_depth=5, min_samples_split=10, min_samples_leaf=2, subsample=0.662397808134481` |
| XGBoost | 1 | `n_estimators=200, learning_rate=0.2536999076681772, max_depth=5, min_child_weight=6, subsample=0.6624074561769746, colsample_bytree=0.662397808134481, reg_alpha=0.2904180608409973, reg_lambda=5.3994844097874335` |
| Residual Random Forest | 2 | `n_estimators=100, max_depth=None, min_samples_split=3, min_samples_leaf=1, max_features=0.5` |

The recommended baseline hybrid uses the selected XGBoost settings above and the baseline residual forest with 100 trees, unrestricted depth, `min_samples_split=2`, `min_samples_leaf=1`, and `max_features=1.0`.

## Generalization and model choice

The MAE gap below is validation MAE minus full-training MAE. It measures the difference between in-sample fit and fold performance. Fold models see less data, so the gap alone is an incomplete overfitting diagnostic.

| Model | MAE gap | Interpretation |
|---|---:|---|
| Linear Regression Baseline | 0.31 | Training and validation errors are both high, consistent with underfitting. |
| Random Forest Baseline | 5.23 | The large gap indicates substantial optimism in its training score. It still has the lowest validation MAE among standalone models. |
| Gradient Boosting Baseline | 0.18 | Training and validation errors are both high relative to the tuned tree models, consistent with underfitting. |
| XGBoost Baseline | 1.07 | The gap is moderate, and its validation MAE is competitive among the standalone models. |
| MLP Baseline | 3.29 | Training performance is considerably better than validation performance. The optimizer also reached the iteration limit, so the gap alone cannot distinguish model capacity from optimization effects. |
| Linear Regression Tuned | 0.31 | Changing the intercept setting gave a negligible validation change. The same high-error pattern remains. |
| Random Forest Tuned | 0.89 | The depth cap narrowed the gap and raised validation MAE from 8.1867 to 12.1164. The capped candidates gave up useful fit on this dataset. |
| Gradient Boosting Tuned | 0.91 | Tuning improved validation MAE by 3.7053. The larger gap accompanies a much lower absolute validation error. |
| XGBoost Tuned | 0.74 | Tuning improved validation MAE by 0.1007. The holdout MAE was slightly higher than for baseline XGBoost. |
| Three-model Blend | 0.82 | It improved on its capped forest member, with validation MAE of 10.0735 versus 12.1164. Both tuned boosting members achieved lower validation MAE than the blend. |
| Residual Hybrid Baseline | 3.82 | Its training score is optimistic, and it has the lowest validation MAE of all 12 models. Residual correction reduced tuned XGBoost's validation MAE by 1.5679. |
| Residual Hybrid Tuned | 3.72 | Residual tuning yielded slightly lower validation RMSE and higher R². The baseline residual forest gave lower validation MAE by 0.0527. |

The **Residual Hybrid Baseline** was selected with validation MAE **7.8408**, RMSE **13.7876**, and R² **0.8769**. After selection, its holdout MAE was **7.5107**, RMSE **12.9041**, and R² **0.8960**. The tuned hybrid's modest RMSE and R² advantages support it as a close alternative under different priorities. MAE was the agreed primary criterion.

For inference, apply the project's feature order to the booking snapshot and add predictions from `artifacts/regression/residual_learning/residual_xgb_model.joblib` and `artifacts/regression/residual_learning/residual_rf_baseline.joblib`.

## Submission readiness

The regression component is ready for a TA discussion and submission as a reproducible historical City Hotel ADR benchmark. Present the snapshot timing, random-split group overlap, and prior exposure to the historical holdout when explaining how far the results generalize.
