# Clustering Testing Notes

These notes record the full chronological history of K-Means, DBSCAN, GMM, and Agglomerative experiments on the City Hotel dataset.

**History policy:** keep every trial run in this file. Superseded features, preprocessing, or conclusions are preserved chronologically; new runs are appended without deleting earlier results.

## Most Important Previous Runs (Milestone Index)

| Milestone | Stage / Features | Key Experiment & Winning Config | Headline Metrics / Outcome | Where in This File |
|---|---|---|---|---|
| **1. Early `H2_cleaned2` / `H2_cleaned3` & `HasFamily`** | 11-feature -> 10-feature `Quantile` sweeps | Replaced `HasChildren`/`HasBabies` with `HasFamily`; identified `K=9+` micro-cluster collapse | `Quantile + PCA=3 (K=5)`: `Sil 0.5676, DB 0.7123` (metric trap noted later) | Top Sections (`L19–L593`) |
| **2. Midrank & Early DBSCAN Sweeps** | `standard` / `log1p` / `MidrankQuantileTransformer` | Tested 80/20 splits and tie-aware normal/uniform transforms; rejected `core_5_peak` (`MidrankUniform`) | `MidrankUniform` forced ~50% clusters onto boundary boxes | `L631–L1235` |
| **3. 7-Preprocessor 42-Run Optuna Benchmark** | `behavioral_num_5` (5 pure booking features) | Swept 7 scalers × 2 models + Depth-6/10 surrogate trees (`42` runs) | **`clip_yeo_johnson` won**: KM `K=7` `Sil 0.382` (PCA=2) + DB `PCA=3` `0.96%` noise, `99.4%` D6 tree | `§6–§9` (`L1452–L1704`) |
| **4. `PCA=3` vs `PCA=4`, VIF & `WeekendRatio` Audit** | `behavioral_num_5 + clip_yeo_johnson` | Locked **`K=7` (`PCA=3`)**; proved zero collinearity (`VIF 1.004–1.051`) & kept `WeekendRatio` for DB balance | **`Sil=0.3601, DB=0.8922`**, sizes `9.78%–18.72%`, `32.2 pp` cancel, `EUR 446` rev spread | `§10–§12` (`L1705–L1855`) |
| **5. `2015–2016 -> 2017` K-Means Stability Audit** | Locked Tuned K-Means (`K=7, PCA=3`) | Hungarian persona alignment + 10-seed & 5× 80%-subsample ARI validation | **`2017 Sil=0.3467`**, `Cancel rho=0.893`, `Rev rho=0.964`, **`10-seed ARI=0.9953`** | `§13` (`L1856–L1896`) |
| **6. Separated DBSCAN Anomaly Target (8D -> 7D)** | Unclipped `StandardScaler`, No PCA | Tuned DBSCAN strictly for `-1` operational outliers (1%–6% queue) vs. manual `eps=1.30, min=50` | Moved from 8D (`eps=1.5214`) to **7D Zero-ADR** (`§18.1`: `eps=1.5393, min=98`, `Sil=0.3989`, `2.32%`) | `§14` (`L1897`) & `§18.1` |
| **7. Shared 25D Baseline (`No-PCA` vs. `PCA=5`)** | 4 num + 2 bin + 19 one-hot (`25D`) | Compared K-Means, DBSCAN, GMM & Agglomerative at `PCA=5` (`80.45%` scree elbow) | `PCA=5` keeps `99.14%` num vs `37.7%` cat; exposes DBSCAN $\sqrt{2}$ cliff | `§15–§16` (`L1935–L2039`) & `§18.2` |
| **8. Final `5%–40%` Optuna & All-6 Temporal Split** | All 6 Baseline + Tuned Models | Relaxed KM bounds (`5%–40%`) + zero-leakage `2015–2016 -> 2017` evaluation across all 6 models | Tuned KM & 7D DBSCAN hold strongest generalization (`2017 D6=92.59% / 98.86%`) | `§17` (`L2040`) & `§18.3` |

## Earlier K-Means setup (before the HasFamily revision)

- Dataset: `data/cleaned/H2_cleaned3.csv` (53,273 bookings).
- Numeric features: `LeadTime`, `StaysInWeekendNights`,
  `StaysInWeekNights`, and derived `TotalGuests`.
- Binary features: derived `HasChildren`, derived `HasBabies`, and
  `IsRepeatedGuest`.
- Categorical features: `Meal`, `ReservedRoomType`, `MarketSegment`, and
  `DistributionChannel`.
- Categorical weighting: none; one-hot columns retain their normal weight.
- Numeric preprocessing: historical scikit-learn
  `QuantileTransformer(n_quantiles=100, output_distribution="normal",
  random_state=42)` (superseded by the tie-aware current transformation).
- K-Means: `init="k-means++"`, `n_init=50`, `max_iter=500`,
  `random_state=42`.
- Metrics: higher silhouette is better; lower Davies-Bouldin is better.
- Inertia is reported but is not used alone to choose K because it decreases as
  more clusters are added.

`TotalGuests` is `Adults + Children + Babies`. The two presence indicators
separate party size from party composition and avoid giving three heavily
zero-inflated count columns independent influence.

The current source instead uses `HasFamily` and `IsRepeatedGuest` as its two
binary features. Results below this heading are historical and cannot be
reproduced from the current feature definition without reconstructing the
older feature set.

## Final experiment: feature and preprocessing comparison

Every combination below was tested for K=4 through K=10 on the same dataset.
Cluster balance and interpretability were considered alongside the metrics.

| Features | Preprocessing | K | Silhouette | Davies-Bouldin | Smallest % | Largest % | Notes |
|---|---|---:|---:|---:|---:|---:|---|
| Adults, Children, Babies | log1p + RobustScaler | 4 | 0.2047 | 1.7592 | 17.11 | 39.53 | Balanced but weak separation. |
| Adults, Children, Babies | log1p + RobustScaler | 5 | 0.2150 | 1.6732 | 10.86 | 35.24 | Better balance, still weak metrics. |
| Adults, Children, Babies | log1p + RobustScaler | 6 | 0.2129 | 1.5929 | 10.71 | 22.41 | Compact sizes, weak separation. |
| Adults, Children, Babies | log1p + RobustScaler | 7 | 0.2381 | 1.5096 | 4.51 | 25.65 | Improved metrics, not competitive. |
| Adults, Children, Babies | log1p + RobustScaler | 8 | 0.2451 | 1.5043 | 4.48 | 25.59 | Best balance before K=10. |
| Adults, Children, Babies | log1p + RobustScaler | 9 | 0.2383 | 1.4560 | 4.47 | 20.79 | Lower DB, lower silhouette than K=10. |
| Adults, Children, Babies | log1p + RobustScaler | 10 | 0.2478 | 1.4179 | 3.41 | 18.37 | Best log/Robust result. |
| Adults, Children, Babies | QuantileTransformer | 4 | 0.5160 | 0.7835 | 6.32 | 45.01 | Strong separation, broad group. |
| Adults, Children, Babies | QuantileTransformer | 5 | 0.5213 | 0.8069 | 4.12 | 44.14 | Strong and reasonably balanced. |
| Adults, Children, Babies | QuantileTransformer | 6 | 0.5394 | 0.8016 | 3.85 | 44.14 | Strongest raw-count balanced result. |
| Adults, Children, Babies | QuantileTransformer | 7 | 0.5452 | 0.7887 | 0.69 | 43.89 | Best raw metrics, but tiny cluster. |
| Adults, Children, Babies | QuantileTransformer | 8 | 0.5398 | 0.8127 | 0.69 | 43.85 | Tiny cluster; not selected. |
| Adults, Children, Babies | QuantileTransformer | 9 | 0.2304 | 1.3455 | 0.69 | 26.29 | Metric drop after K=8. |
| Adults, Children, Babies | QuantileTransformer | 10 | 0.2360 | 1.3262 | 0.69 | 26.56 | Metric drop after K=8. |
| TotalGuests, HasChildren, HasBabies | log1p + RobustScaler | 4 | 0.2023 | 1.7734 | 17.11 | 39.51 | Balanced but weak separation. |
| TotalGuests, HasChildren, HasBabies | log1p + RobustScaler | 5 | 0.2123 | 1.6856 | 10.83 | 35.26 | Better balance, still weak metrics. |
| TotalGuests, HasChildren, HasBabies | log1p + RobustScaler | 6 | 0.2108 | 1.6100 | 10.43 | 22.54 | Compact sizes, weak separation. |
| TotalGuests, HasChildren, HasBabies | log1p + RobustScaler | 7 | 0.2234 | 1.4866 | 4.58 | 21.56 | Improved DB, weaker silhouette. |
| TotalGuests, HasChildren, HasBabies | log1p + RobustScaler | 8 | 0.2309 | 1.4873 | 4.47 | 21.52 | Reasonably balanced, weak separation. |
| TotalGuests, HasChildren, HasBabies | log1p + RobustScaler | 9 | 0.2391 | 1.4973 | 4.49 | 20.99 | Slightly better silhouette. |
| TotalGuests, HasChildren, HasBabies | log1p + RobustScaler | 10 | 0.2443 | 1.4485 | 4.46 | 18.82 | Best log/Robust result. |
| TotalGuests, HasChildren, HasBabies | QuantileTransformer | 4 | 0.5040 | 0.8664 | 8.79 | 47.74 | Strong metrics, broad group. |
| TotalGuests, HasChildren, HasBabies | QuantileTransformer | 5 | 0.5302 | 0.8158 | 6.71 | 43.19 | Strong, balanced, and simpler. |
| TotalGuests, HasChildren, HasBabies | QuantileTransformer | 6 | 0.5392 | 0.8605 | 3.80 | 42.89 | Recommended interpretable balance. |
| TotalGuests, HasChildren, HasBabies | QuantileTransformer | 7 | 0.5499 | 0.7576 | 2.03 | 42.58 | Best scores, but small clusters. |
| TotalGuests, HasChildren, HasBabies | QuantileTransformer | 8 | 0.5503 | 0.8066 | 1.63 | 42.58 | Highest silhouette, small cluster. |
| TotalGuests, HasChildren, HasBabies | QuantileTransformer | 9 | 0.3770 | 1.0882 | 1.37 | 31.02 | Metric drop after K=8. |
| TotalGuests, HasChildren, HasBabies | QuantileTransformer | 10 | 0.3837 | 1.0510 | 1.18 | 31.02 | Metric drop after K=8. |

## Final decision

Selected configuration:

```text
Features: TotalGuests + HasChildren + HasBabies
Preprocessing: QuantileTransformer(output_distribution="normal")
K: 6
```

Final validation results:

| Metric | Result |
|---|---:|
| Silhouette | 0.5392 |
| Davies-Bouldin | 0.8605 |
| Inertia | 247,743.14 |
| Smallest cluster | 3.80% |
| Largest cluster | 42.89% |

K=6 was selected instead of K=7 or K=8 because it avoids clusters near 1-2%
while retaining strong separation. It is also easier to explain operationally.
The raw-count K=6 design had a marginally higher silhouette (0.5394), but
`TotalGuests` plus explicit composition indicators is more interpretable and
does not treat adult, child, and baby counts as three independent party-size
dimensions.

## Stability check

The selected feature representation was rerun with random seeds 0, 7, 21, 42,
and 99. The mean adjusted Rand index against the seed-0 labels was
approximately 0.991, indicating that the grouping is not dependent on one
K-Means initialization.

## Numeric-only PCA comparison

PCA was also tested inside the K-Means preprocessing, but only on the four
quantile-transformed numeric features. The three binary and four categorical
features were not PCA inputs.

The numeric-only PCA sweep tested 2, 3, and 4 components, plus 90% and 95%
retained variance, for K=4 through K=10.

| Numeric PCA variant | K | Silhouette | Davies-Bouldin | Smallest % | Largest % | Result |
|---|---:|---:|---:|---:|---:|---|
| No PCA | 6 | 0.5392 | 0.8605 | 3.80 | 42.89 | Existing baseline. |
| 2 components | 4 | 0.6332 | 0.5351 | 8.80 | 47.73 | Strong metrics, but broad largest cluster. |
| 3 components | 5 | 0.5676 | 0.7123 | 5.53 | 42.66 | Strong balance and stability. |
| 3 components | 6 | 0.5685 | 0.6862 | 2.39 | 42.65 | Better DB, but smaller cluster concern. |
| 90% variance | 5 | 0.5676 | 0.7123 | 5.53 | 42.66 | Same result as 3 components. |
| 95% variance | 5 | 0.5302 | 0.8158 | 6.71 | 43.19 | Same result as no-PCA K=5. |
| 4 components | 5 | 0.5302 | 0.8158 | 6.71 | 43.19 | PCA retained all numeric variance. |

The 3-component numeric PCA retained 91.12% of numeric variance:

```text
component 1: 48.13%
component 2: 28.36%
component 3: 14.62%
```

For K=5, it was consistent across random seeds 0, 7, 21, 42, and 99:

| Seed | Silhouette | Davies-Bouldin | Smallest % | Largest % | ARI vs seed 42 |
|---:|---:|---:|---:|---:|---:|
| 0 | 0.56761 | 0.71230 | 5.53 | 42.66 | 1.0000 |
| 7 | 0.56761 | 0.71230 | 5.53 | 42.66 | 1.0000 |
| 21 | 0.56761 | 0.71230 | 5.53 | 42.66 | 1.0000 |
| 42 | 0.56761 | 0.71230 | 5.53 | 42.66 | 1.0000 |
| 99 | 0.56761 | 0.71230 | 5.53 | 42.66 | 1.0000 |

The seed-42 profile divided the data into groups of 33.01%, 42.66%, 10.32%,
5.53%, and 8.47%. Their median lead times were 50, 74, 12, 14, and 26 days;
this suggests a plausible distinction between short- and longer-planning
bookings. Category modes were mostly identical for the five groups, so category
profiles alone do not explain the PCA separation.

## Numeric nonlinear-transform comparison

After the quantile and PCA experiments, the following numeric transformations
were tested with and without PCA for K=4 through K=10:

- `QuantileTransformer`
- `PowerTransformer(method="yeo-johnson")`
- `log1p`, followed by Yeo-Johnson
- Box-Cox with `x + 1` as a positive-value preparation step
- `log1p`, followed by `QuantileTransformer`

No PCA test was limited to the 31-column matrix. PCA was only applied to the
four quantile-transformed or power-transformed numeric features in the numeric
PCA experiments.

| Numeric preprocessing | PCA | K | Silhouette | Davies-Bouldin | Smallest % | Largest % |
|---|---:|---:|---:|---:|---:|---:|
| QuantileTransformer | 3 components | 5 | 0.567608 | 0.712303 | 5.53 | 42.66 |
| QuantileTransformer | None | 6 | 0.539181 | 0.860497 | 3.80 | 42.89 |
| Yeo-Johnson | None | 6 | 0.167316 | 1.727230 | 10.49 | 27.72 |
| Yeo-Johnson | 2 components | 10 | 0.224539 | 1.474750 | 5.96 | 16.01 |
| Yeo-Johnson | 3 components | 4 | 0.188475 | 1.662150 | 19.66 | 30.28 |
| log1p + Yeo-Johnson | None | 4 | 0.174340 | 1.819743 | 18.90 | 32.81 |
| log1p + Yeo-Johnson | 2 components | 10 | 0.225316 | 1.467618 | 6.02 | 15.93 |
| log1p + Yeo-Johnson | 3 components | 5 | 0.187189 | 1.577639 | 14.05 | 28.79 |
| log1p + QuantileTransformer | 3 components | 5 | 0.567496 | 0.712343 | 5.53 | 42.66 |
| log1p + QuantileTransformer | None | 6 | 0.539033 | 0.862552 | 3.85 | 42.85 |

## Feature-ablation test

Feature ablation was tested with K=4 through K=10, no PCA and 3-component
numeric PCA, and `n_init=50`, `max_iter=500`, seed 42.

| Feature group | PCA | K | Silhouette | Davies-Bouldin | Smallest % | Largest % |
|---|---:|---:|---:|---:|---:|---:|
| Numeric only | 3 components | 5 | 0.698989 | 0.487227 | 5.53 | 42.66 |
| Numeric + binary | 3 components | 5 | 0.688240 | 0.503067 | 5.53 | 42.66 |
| Numeric + categorical | 3 components | 5 | 0.573603 | 0.702077 | 5.53 | 42.66 |
| Without repeated guest | 3 components | 5 | 0.568856 | 0.706961 | 5.53 | 42.66 |
| All selected features | 3 components | 5 | 0.567608 | 0.712303 | 5.53 | 42.66 |
| Numeric only | None | 5 | 0.631904 | 0.656311 | 6.71 | 43.19 |
| Numeric + binary | None | 5 | 0.623645 | 0.664786 | 6.71 | 43.19 |
| Numeric + categorical | None | 5 | 0.535247 | 0.807527 | 6.71 | 43.19 |
| All selected features | None | 5 | 0.530183 | 0.815778 | 6.71 | 43.19 |

The numeric-only and numeric-binary candidates scored substantially better
because removing categorical columns reduces the dimensionality and changes
the complete Euclidean distance space. Their improved metrics do not by
itself prove better booking segments.

The profiles for numeric-only, numeric-binary, and all-feature candidates
were almost identical. For each, seed-42 medians separated lead times around
12, 14, 26, 50, and 74 days, with the main stay and party-size differences
remaining similar. Categorical modes were the same dominant values in all
groups, including Meal=BB, Room=A, Online TA, and TA/TO.

All three top candidates were perfectly stable across seeds 0, 7, 21, 42, and
99, with ARI=1.0000. However, stability does not distinguish a mathematically
smaller feature space from a more useful segmentation.

### Feature-ablation decision

Keep the all-selected-feature representation as the preferred baseline.
It includes the categorical and binary context and has nearly the same cluster
membership as numeric-only and numeric-binary candidates. Removing those
features would improve internal metrics while losing interpretive coverage.

Do not select numeric-only or numeric-binary solely from silhouette and
Davies-Bouldin. More evidence is required from repeated-guest and categorical
profiles, and from a business comparison of the final segments.

## Numeric-only PCA versus all-feature PCA

This direct head-to-head used the same 3 numeric PCA components and K=5.
All five tested seeds were used for stability.

| PCA representation | Dimensions | Silhouette | Silhouette std | Davies-Bouldin | Smallest % | Largest % |
|---|---:|---:|---:|---:|---:|---:|
| Numeric-only | 3 | 0.699789 | 0.000667 | 0.487227 | 5.53 | 42.66 |
| All 11 features | 30 | 0.566284 | 0.001420 | 0.712303 | 5.53 | 42.66 |

The numeric PCA retained 91.12% of numeric variance in both cases:

```text
component 1: 48.13%
component 2: 28.36%
component 3: 14.62%
```

Despite the large difference in silhouette and Davies-Bouldin, both
representations assigned exactly the same labels. Adjusted Rand index between
the seed-42 solutions was 1.000.

## All 31 processed-column analysis

A variance and cluster-separation plot was generated at
`clustering/processed_feature_analysis.png`. It compared every numeric,
binary, and one-hot categorical column after the QuantileTransformer and
one-hot preprocessing.

Eta-squared is shown as the share of a column's variance explained by the
current all-feature K=5 cluster assignment. It is not causal evidence, but it
reveals which dimensions move together with the discovered groups.

| Processed column | Variance | Eta-squared |
|---|---:|---:|
| StaysInWeekendNights | 8.557848 | 0.978931 |
| TotalGuests | 5.046235 | 0.919075 |
| StaysInWeekNights | 2.481788 | 0.530462 |
| DistributionChannel_Corporate | 0.046271 | 0.128404 |
| LeadTime | 2.161554 | 0.123808 |
| MarketSegment_Corporate | 0.039901 | 0.113904 |
| MarketSegment_Online TA | 0.225770 | 0.072982 |
| DistributionChannel_TA/TO | 0.138302 | 0.070938 |
| IsRepeatedGuest | 0.030136 | 0.070931 |
| HasChildren | 0.084085 | 0.023691 |
| HasBabies | 0.006879 | 0.001813 |

The strongest visual pattern is that the three stay/party numeric dimensions
dominate cluster separation. Lead time is useful but weaker than stay length
and total party size. Corporate distribution/market segments and repeated
guest show small-to-moderate separation; rare room, meal, and market categories
show almost no separation.

The lowest eta-squared columns included:

- `Meal_FB`
- `Meal_HB`
- `ReservedRoomType_E/F/G/B/C`
- `MarketSegment_Direct/Offline TA/TO/Complementary`
- `DistributionChannel_Direct/GDS/Undefined`
- `HasBabies`

Several of these are rare categories or binary values. Low eta-squared means
they do not help explain the current cluster assignment; it does not prove
that they are irrelevant for a future business segment.

## Leave-one-out feature test

K=5 was retested after removing one source feature or one categorical block.
The no-PCA and 3-numeric-PCA variants are shown below.

| Removed feature/block | No-PCA silhouette | No-PCA DB | PCA silhouette | PCA DB |
|---|---:|---:|---:|---:|
| None | 0.530183 | 0.815778 | 0.567608 | 0.712303 |
| LeadTime | 0.600325 | 0.665736 | 0.600325 | 0.665736 |
| StaysInWeekNights | 0.596344 | 0.741941 | 0.596344 | 0.741941 |
| TotalGuests | 0.568217 | 0.772875 | 0.568217 | 0.772875 |
| HasChildren | 0.533959 | 0.811522 | 0.571937 | 0.707822 |
| HasBabies | 0.530526 | 0.815424 | 0.568003 | 0.711907 |
| IsRepeatedGuest | 0.531112 | 0.812143 | 0.568856 | 0.706961 |
| Meal | 0.550434 | 0.783915 | 0.592827 | 0.672258 |
| ReservedRoomType | 0.554175 | 0.784103 | 0.596739 | 0.675081 |
| MarketSegment | 0.554035 | 0.767830 | 0.597922 | 0.647750 |
| DistributionChannel | 0.539683 | 0.789297 | 0.579384 | 0.676129 |

Removing weekend nights was harmful: the largest cluster rose to 73.45% and
the smallest fell to 2.19%. Removing LeadTime or week nights improved internal
scores, but this is dimensionality-sensitive and may be caused by fewer
conflicting dimensions rather than removal of a truly useless feature.

Removing categorical blocks generally improved PCA and no-PCA metrics, which
agrees with the earlier feature-ablation result: adding the categories did not
change the main K=5 cluster assignment. Rare one-hot categories are the
weakest evidence of separate groups.

### Selected 11-feature conclusion

The final 11 source/derived features are not all equally useful:

- High-value: `StaysInWeekendNights`, `StaysInWeekNights`, `TotalGuests`.
- Useful with caution: `LeadTime`, `IsRepeatedGuest`, Corporate
  distribution/market segments.
- Weak: `HasChildren`, `HasBabies`, rare categorical levels, and common
  category columns with low eta-squared.

LeadTime should not be removed casually based on silhouette alone: it produces
different booking profiles and remains interpretable. Weekend-night stays
should be retained because their removal creates severe cluster imbalance.

### Candidate conclusions

**Numeric-only PCA, K=5**

- Pros: best internal separation, lowest Davies-Bouldin in the tested
  candidates, only 3 dimensions, and maximum seed stability.
- Cons: ignores repeated guest, child/baby indicators, and four categorical
  booking dimensions; its improved metrics may partly come from lower
  dimensionality; it provides less business context.

**All-feature PCA, K=5**

- Pros: retains all selected booking context, nearly identical cluster
  assignment to numeric-only PCA, strong seed stability, and direct profiles
  for binary and categorical features.
- Cons: weaker silhouette and Davies-Bouldin because binary and one-hot
  categorical dimensions remain in the distance matrix.

**No-PCA all-feature K=6**

- Pros: simplest interpretation, uses the original 31-column processed
  feature space, balanced cluster sizes, and no PCA component abstraction.
- Cons: weakest of the three practical candidates by silhouette and
  Davies-Bouldin; no-PCA K=5 is less clearly separated than the PCA K=5
  alternatives.

The evidence supports numeric-only PCA as the strongest mathematical
candidate and all-feature PCA as the preferred interpretable candidate.
The no-PCA K=6 solution remains a useful baseline and is easier to explain
than either PCA result.

## HasFamily feature test

The binary feature set was revised to:

```text
HasFamily = (Children > 0) OR (Babies > 0)
IsRepeatedGuest
```

The separate `HasChildren` and `HasBabies` indicators were replaced. The tested
source design was:

```text
LeadTime
StaysInWeekendNights
StaysInWeekNights
TotalGuests
HasFamily
IsRepeatedGuest
Meal
ReservedRoomType
MarketSegment
DistributionChannel
```

Quantile-transformed numeric data was tested for K=4 through K=12 in four
main views:

- Full feature set without PCA
- Full feature set with 1-4 numeric PCA components
- Numeric-only without PCA
- Numeric-only with 1-4 numeric PCA components

### Strong HasFamily candidate results

| View | PCA | K | Silhouette | Davies-Bouldin | Smallest % | Largest % |
|---|---:|---:|---:|---:|---:|---:|
| Full feature set | None | 6 | 0.539207 | 0.849879 | 3.576 | 43.116 |
| Full feature set | 3 numeric | 5 | 0.567718 | 0.712213 | 5.532 | 42.663 |
| Full feature set | 1 numeric | 5 | 0.299625 | 1.629143 | 8.807 | 34.667 |
| Numeric-only | None | 5 | 0.631904 | 0.656311 | 6.705 | 43.185 |
| Numeric-only | 1 numeric | 5 | 0.768172 | 0.301811 | 5.738 | 31.493 |
| Numeric-only | 2 numeric | 5 | 0.658762 | 0.486509 | 8.791 | 36.606 |
| Numeric-only | 3 numeric | 5 | 0.698989 | 0.487227 | 5.532 | 42.663 |
| Numeric-only | 4 numeric | 5 | 0.631904 | 0.656311 | 6.705 | 43.185 |

The full-feature 3-component PCA result is nearly unchanged by replacing
separate child/baby indicators with `HasFamily`; the silhouette changed only
from 0.567608 to 0.567718 and Davies-Bouldin from 0.712303 to 0.712213.

The numeric-only 1-component PCA result had the strongest raw metrics:

- Silhouette 0.768172
- Davies-Bouldin 0.301811
- 5.738% smallest cluster
- 31.493% largest cluster

However, it split the data differently from the 3-component numeric-only
solution. Adjusted Rand Index was 0.63631. It is not an incremental improvement
of the 3-component grouping; it is a substantially different K=5 result.

### Stability

The following candidates were rerun with seeds 0, 7, 21, 42, and 99:

| Candidate | Silhouette range | DB range | ARI vs seed 42 |
|---|---:|---:|---:|
| Numeric-only, 1 PCA, K=5 | 0.76817 all seeds | 0.30181 all seeds | 1.000 |
| Numeric-only, 3 PCA, K=5 | 0.69899 all seeds | 0.48723 all seeds | 1.000 |
| Full 3 PCA, K=5 | 0.56772 all seeds | 0.71221 all seeds | 1.000 |
| Full no PCA, K=6 | 0.53921-0.53928 | 0.84988-0.86039 | 0.995-1.000 |

All candidates were stable across the tested seeds. Stability is necessary,
but it does not make the 1-component solution automatically preferable: it
removes numeric dimensionality from 4 numeric features into 1 component and
produces a different segmentation.

### HasFamily conclusion

Replacing `HasChildren` and `HasBabies` with `HasFamily` did not materially
change the practical full-feature PCA or no-PCA results. It simplifies the
feature representation and is preferred if family presence is the intended
business concept.

## Top 10 historical candidates

The following numeric-only candidates were ranked using seed 42. Their
original-value cluster summaries showed stable lead-time, stay, and party-size
patterns.

| Rank | PCA | K | Silhouette | Davies-Bouldin | Smallest % | Largest % |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 1 component | 4 | 0.725529 | 0.375873 | 11.982 | 31.493 |
| 2 | 1 component | 5 | 0.768172 | 0.301811 | 5.738 | 31.493 |
| 3 | 2 components | 5 | 0.658762 | 0.486509 | 8.791 | 36.606 |
| 4 | 2 components | 8 | 0.622890 | 0.505000 | 4.225 | 26.107 |
| 5 | 2 components | 6 | 0.584811 | 0.541813 | 7.054 | 36.549 |
| 6 | 3 components | 5 | 0.698989 | 0.487227 | 5.532 | 42.663 |
| 7 | 2 components | 7 | 0.602226 | 0.568422 | 4.272 | 33.529 |
| 8 | 2 components | 4 | 0.813485 | 0.251634 | 8.791 | 47.735 |
| 9 | None | 5 | 0.631904 | 0.656311 | 6.705 | 43.185 |
| 10 | 4 components | 5 | 0.631904 | 0.656311 | 6.705 | 43.185 |

### Cluster-summary observations

- Immediate/short-lead-time bookings consistently formed a separate low-lead-time
  group, often around 7-17 days.
- Weekend-heavy, longer-stay bookings formed groups with 74-99-day lead time
  and 4-5 median nights.
- No-weekend/weekday-only stays separated from mixed or weekend-heavy stays.
- One-person-party groups appeared in short-stay and low-lead-time clusters.
- Two-person parties dominated the largest clusters; three-person parties
  appeared mainly in larger-K or 2-component solutions.
- K=7 and K=8 mainly subdivided existing lead-time, party-size, or stay-length
  concepts rather than identifying a completely new profile.
- The PCA-1, K=5 result was well balanced and stable, but it is a compressed
  single-component numeric interpretation and differs from PCA-3, K=5.
- K=4 often merged too much information into broad groups; PCA-2, K=4 left
  a 47.74% cluster.

The most interpretable candidates should balance profile clarity and cluster
size:

1. Numeric-only, PCA 1, K=5 — strongest practical cluster metrics and five
   clear numeric lead-time/stay profiles.
2. Numeric-only, PCA 3, K=5 — easier to retain three numeric PCA directions
   and a more interpretable 42.66% largest cluster.
3. All-feature, PCA 3, K=5 — retains family and categorical context.
4. No-PCA, K=6 — simplest baseline if PCA interpretation is undesirable.

### Research-comparison policy

These runs are retained as research comparisons rather than discarded as
failed experiments. The project does not need one artificially perfect result.

- All-feature PCA, K=5 is the recommended practical candidate.
- Numeric-only PCA, K=5 is the strongest mathematical candidate.
- No-PCA all-feature K=6 remains the interpretable baseline.
- Quantile, Yeo-Johnson, Box-Cox, `log1p`, feature-ablation, and DBSCAN tests
  remain in this record as evidence about what did and did not improve the
  clustering problem.

Future model comparison should continue to report:

- Exact selected features.
- Exact preprocessing.
- K value and K-Means parameters.
- Silhouette and Davies-Bouldin.
- Cluster balance.
- Random-seed stability.
- Interpretability and practical usefulness.

Box-Cox was tested after adding 1 to all numeric values. It produced
effectively the same scores as Yeo-Johnson because the added shift left both
methods solving similar positive-input transformations. Yeo-Johnson is still
the more relevant option in principle because it can handle the original
zero-containing numeric values directly.

### Scaling and transformation explanations

#### StandardScaler

`StandardScaler` subtracts the mean and divides by the standard deviation.
It compares feature spread, but assumes that the mean and standard deviation
are useful for the original distribution. It does not remove skew or outliers
and therefore performed poorly on the heavily right-skewed booking counts.

#### RobustScaler

`RobustScaler` subtracts the median and divides by the interquartile range.
It is less sensitive to extreme values than `StandardScaler`, but it does not
change the shape of the distribution. Its skewed count behavior was not strong
enough to compete with quantile transformation.

#### log1p

`log1p(x) = log(1 + x)` compresses large positive values. It works with zero,
unlike `log(x)`, and is useful for right-skewed counts. It was tested because
the booking data has zero-heavy variables and long tails.

It did not improve K-Means when added to QuantileTransformer. Quantile
transformation already changes value rank and tail spacing, so an additional
logarithmic transformation is redundant.

#### QuantileTransformer

`QuantileTransformer` maps values according to their percentile rank and can
output approximately normal-distribution values. It reduces the effect of
outliers and skew because equal-width percentile groups receive comparable
numerical distances.

It was the strongest general-purpose nonlinear numeric preprocessing method
for this project. The 3-component PCA plus K=5 result was the best practical
candidate; the no-PCA K=6 result remains the controlled uncompressed baseline.

#### Yeo-Johnson

Yeo-Johnson is a learned power transformation that estimates parameters that
make each numeric feature more Gaussian-like. It supports negative and
zero-containing values. It performed substantially worse than quantile
transformation on the booking data.

#### Box-Cox

Box-Cox is also a parameterized power transformation, but it requires strictly
positive values. The test shifted data with `x + 1`. It has no practical
advantage here because Yeo-Johnson handles zeros directly and both methods
produced almost identical results.

### Power-transform conclusion

Yeo-Johnson and Box-Cox did not improve K-Means separation. Yeo-Johnson
without PCA scored around 0.167 silhouette and 1.727 Davies-Bouldin, far below
the quantile setup. Adding `log1p` before Yeo-Johnson did not help.

`log1p + QuantileTransformer` was nearly identical to QuantileTransformer
alone:

- Quantile, 3 PCA components, K=5: 0.567608 silhouette, 0.712303 DB.
- log1p + quantile, 3 PCA components, K=5: 0.567496 silhouette, 0.712343 DB.

The extra log step is therefore not kept in the final preprocessing design.

## Earlier experiments

Earlier runs used the original feature set (`Adults`, `Children`, and `Babies`
as numeric columns), `StandardScaler`, one-hot encoding, and
`n_init=10`, `max_iter=300`.

On `H2_cleaned3.csv`, the old setup produced:

| K | Silhouette | Davies-Bouldin | Smallest cluster | Largest cluster |
|---:|---:|---:|---:|---:|
| 3 | 0.1534 | 1.9447 | 9.20% | 47.33% |
| 5 | 0.1811 | 1.5062 | 0.69% | 50.19% |
| 8 | 0.1800 | 1.4102 | 0.69% | 27.69% |
| 14 | 0.1867 | 1.3490 | 0.004% | 16.92% |

The old pipeline was affected by skewed and zero-inflated count variables and
created very small clusters as K increased. These results are retained for
historical comparison only and must not be compared to the final results
without considering the changed feature representation and preprocessing.

## Dataset note

`H2_cleaned2.csv` contains a different row set from `H2_cleaned3.csv`.
Historical scores from those files are not directly comparable. Duplicate
removal changes the frequency of booking patterns and therefore changes the
clustering problem.

## Testing limitations

- Metrics are internal fitted-data metrics; there is no held-out
  generalization measurement.
- Silhouette uses at most 5,000 sampled rows with seed 42.
- Cluster balance does not prove business usefulness.
- Cluster labels are identifiers, not rankings.
- Representative bookings and cluster sizes should be reviewed before
  assigning business names.

## Earlier DBSCAN implementation test

The results in this section were recorded before the final `HasFamily` feature
set and current DBSCAN experiment runner were in place. Treat them as
historical; the current-feature rerun follows this section.

`make_dbscan()` and `fit_dbscan()` are implemented in
`clustering/models.py`. The earlier test used a 53,273-row matrix with
quantile-transformed numeric features, passthrough binary features, and
one-hot categorical features.

No separate DBSCAN preprocessing was created. DBSCAN first used the shared
final feature matrix so the initial comparison is based on the same booking
representation.

The preprocessing module now exposes separate builders:
`build_kmeans_preprocessor()` and `build_dbscan_preprocessor()`. The DBSCAN
builder defaults to the same baseline representation and accepts
`pca_components` for controlled dimensionality-reduction experiments. These
separate entry points do not change the historical DBSCAN scores above.

| eps | min_samples | Clusters | Noise | Largest cluster | Silhouette excluding noise | Davies-Bouldin excluding noise |
|---:|---:|---:|---:|---:|---:|---:|
| 1.5 | 10 | 23 | 0.61% | 42.41% | 0.5085 | 0.8461 |
| 1.5 | 30 | 17 | 1.43% | 42.29% | 0.5348 | 0.8190 |
| 2.0 | 10 | 20 | 0.10% | 42.47% | 0.5151 | 0.7665 |
| 2.0 | 30 | 15 | 0.34% | 42.47% | 0.5419 | 0.6358 |

The eps=2.0, `min_samples=30` result had the strongest DBSCAN metrics, but it
produced 15 clusters and several clusters below 1% of the dataset. The largest
two clusters were 42.47% and 30.82%, while the smallest real clusters contained
only a few dozen to a few hundred bookings.

The eps=1.5, `min_samples=30` result was more conservative and produced 17
clusters with 1.43% noise. However, it also created multiple sub-percent
clusters.

### DBSCAN decision

DBSCAN is implemented and tested, but it is not yet a replacement for the
selected K-Means result. K-Means remains preferable in the current setup
because it produces a fixed, interpretable six-cluster solution with 3.80%-
42.89% cluster sizes. DBSCAN is currently over-fragmented and would require
careful eps tuning and cluster-merge or interpretation rules.

Metric scores were calculated after excluding the `-1` noise label. Including
noise as an ordinary cluster would not be appropriate for density-cluster
evaluation.

## Current-feature DBSCAN baseline rerun

The previous four settings were rerun on the current 10-feature configuration:
`LeadTime`, weekend and weekday nights, `TotalGuests`, `HasFamily`,
`IsRepeatedGuest`, `Meal`, `ReservedRoomType`, `MarketSegment`, and
`DistributionChannel`. Preprocessing used the QuantileTransformer for numeric
features, passthrough binary values, and one-hot categorical values (30
processed dimensions). Silhouette used a reproducible 2,000-row sample;
Davies-Bouldin used all non-noise rows. Both separation scores exclude noise.

| eps | min_samples | Clusters | Noise | Silhouette excluding noise | Davies-Bouldin excluding noise | Smallest real cluster | Largest real cluster |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1.5 | 10 | 25 | 0.55% | 0.52821 | 0.87690 | 0.015% (8 rows) | 42.42% |
| 1.5 | 30 | 17 | 1.37% | 0.54212 | 0.81900 | 0.056% (30 rows) | 42.32% |
| 2.0 | 10 | 20 | 0.09% | 0.51888 | 0.77177 | 0.028% (15 rows) | 42.47% |
| 2.0 | 30 | 15 | 0.34% | 0.54593 | 0.63571 | 0.081% (43 rows) | 42.47% |

`eps=2.0, min_samples=30` again has the strongest silhouette/DB pair and low
noise, but the result still fragments bookings into 15 clusters, several
smaller than 1%, while two groups contain about 73% of all rows combined. Good
separation scores do not eliminate the balance and interpretability concerns.

## Comprehensive DBSCAN screening sweep

The current 10-feature source was tested across 268 configurations:

- The four historical `eps`/`min_samples` settings on the uncompressed
  all-feature quantile representation.
- All nine numeric transformations (`quantile`, `standard`, `robust`,
  `log1p_robust`, Yeo-Johnson, `log1p` + Yeo-Johnson, Box-Cox,
  `log1p` + Box-Cox, and `log1p` + QuantileTransformer) on all features and
  numeric-only features.
- Six feature groups, no PCA, numeric PCA (1-4 components and 90% retained
  variance), and full encoded-space PCA (component counts and 80/90/95%
  retained variance).
- Selected transform/PCA interactions on all-feature and numeric-only data.

For the broad screen, `min_samples` was 10 or 30, and each representation used
the 75th percentile of sampled min-sample-th-neighbor distances as its
data-derived `eps`. Each estimate used up to 1,000 sampled rows. Silhouette
used a fixed 1,000-row sample; Davies-Bouldin used all assigned (non-noise)
rows. The original four settings above used a separate 2,000-row silhouette
sample and are recorded separately. DBSCAN itself is deterministic here;
random seed 42 controls sampling for epsilon estimation and silhouette.

The broad screen's highest raw metrics came from one-component numeric PCA,
but these runs had about 23% noise and 88-102 clusters. For example:

| Feature group | PCA | min_samples | Clusters | Noise | Silhouette (non-noise) | Davies-Bouldin (non-noise) | Smallest | Largest |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Without repeated guest | Numeric 1 | 30 | 96 | 22.93% | 0.80839 | 0.23000 | 0.026% | 6.88% |
| Numeric + categorical | Numeric 1 | 30 | 88 | 23.54% | 0.79151 | 0.24821 | 0.026% | 8.11% |
| Without family | Numeric 1 | 30 | 94 | 22.96% | 0.78885 | 0.24415 | 0.038% | 8.10% |
| All features | Numeric 1 | 30 | 102 | 21.45% | 0.77356 | 0.22139 | 0.039% | 6.88% |

These impressive separation scores do not make those candidates practical:
they produce many tiny groups, and the scores exclude a large fraction of
noise. Under the screening rule of at most 10% noise and at least 1% in every
real cluster, **none of the 268 initial runs qualified**. The highest
minimum-cluster share in that screen was only 0.081%.

The complete run-level table and its ranked view are saved as
`../outputs/clustering/dbscan_experiment_results.csv` and
`../outputs/clustering/dbscan_experiment_ranked.csv`.

### Epsilon refinement and numeric-PCA variance follow-up

The initial 268-run screen was extended with 81 epsilon-refinement runs.
These varied the estimated epsilon quantiles (0.85, 0.90, and 0.95) and
`min_samples` (10, 30, and 50) across selected feature groups and PCA
representations. A further 24 runs completed the numeric-PCA retained-variance
coverage: 80% and 95% targets, across all six feature groups and
`min_samples` 10 and 30. The 80% target selected three components and retained
91.12% of the numeric variance; the 95% target selected all four components
and retained 100%.

The combined tables contain **373 runs**. No run met both screening conditions
(noise at most 10% and smallest real cluster at least 1%). The best
minimum-cluster share was 0.210%: all features, quantile-transformed numeric
inputs, two-component numeric PCA, `eps=1.414214`, and `min_samples=50`.
It produced 7 clusters, 2.18% noise, silhouette 0.43878, Davies-Bouldin
1.11692, and a largest cluster of 42.68%. Better separation scores occurred
with many small clusters and/or more noise. The 24 added variance runs had
minimum-cluster shares no greater than 0.058% and noise of at least 19.66%.

For representative selection, `eps=2.0, min_samples=30` was refit on the
all-feature, no-PCA quantile representation. It remains an exploratory choice,
not a threshold-qualified winner: 15 clusters, 0.3379% noise, silhouette
0.54594, Davies-Bouldin 0.63571, smallest cluster 0.0807% (43 bookings), and
largest cluster 42.47%. Two actual bookings per real cluster were exported
(30 rows); noise was excluded. The export includes outcome-coverage/diversity
selection reasons and a core-sample flag. Some outcome-coverage selections
are border points rather than core points.

The local CSV outputs are generated under `../outputs/clustering/`; that
directory is ignored by Git. Re-run the sweep to regenerate the complete
tables and representative export.

## Country and reserved-room feature comparison

The requested feature set was tested against the existing ten-feature
configuration on `H2_cleaned3.csv` (53,273 bookings):

```text
Requested: LeadTime, StaysInWeekendNights, StaysInWeekNights, TotalGuests,
           HasFamily, Country, ReservedRoomType
Baseline:  LeadTime, StaysInWeekendNights, StaysInWeekNights, TotalGuests,
           HasFamily, IsRepeatedGuest, Meal, ReservedRoomType,
           MarketSegment, DistributionChannel
```

`Country` was retained as requested and one-hot encoded (167 observed
countries); `ReservedRoomType` was one-hot encoded as well. Numeric fields use
the selected QuantileTransformer, `HasFamily` and the baseline binary fields
pass through, and there is no PCA or alternative scaler in this comparison.
The requested representation is 179 dimensions versus 30 for the baseline.

### K-Means

K-Means was run for K=4 through K=12 using k-means++ initialization,
`n_init=50`, `max_iter=500`, and `random_state=42`. Silhouette uses a
reproducible sample of up to 5,000 bookings; Davies-Bouldin and cluster sizes
use all bookings. This is a fixed-seed comparison, not a multi-seed stability
test.

| K | Requested silhouette | Requested DB | Requested min % | Requested max % | Baseline silhouette | Baseline DB | Baseline min % | Baseline max % |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 4 | 0.5091 | 0.8291 | 8.79 | 47.74 | 0.5041 | 0.8663 | 8.79 | 47.74 |
| 5 | 0.5358 | 0.7795 | 6.71 | 43.19 | 0.5303 | 0.8157 | 6.71 | 43.19 |
| 6 | 0.5459 | 0.8103 | 3.51 | 43.19 | 0.5392 | 0.8499 | 3.58 | 43.12 |
| 7 | 0.5533 | 0.7318 | 2.03 | 43.19 | 0.5500 | 0.7575 | 2.03 | 42.58 |
| 8 | 0.3822 | 1.1267 | 2.03 | 31.02 | 0.5504 | 0.8064 | 1.63 | 42.58 |
| 9 | 0.3822 | 1.0235 | 1.63 | 31.02 | 0.3767 | 1.1262 | 1.63 | 31.02 |
| 10 | 0.2570 | 1.2730 | 1.63 | 22.02 | 0.3841 | 1.0494 | 1.18 | 31.02 |
| 11 | 0.2632 | 1.2209 | 1.18 | 23.18 | 0.2591 | 1.3159 | 1.18 | 26.02 |
| 12 | 0.2555 | 1.2753 | 1.18 | 18.29 | 0.2467 | 1.3492 | 1.18 | 18.12 |

For the requested features, K=7 had the strongest silhouette and lowest
Davies-Bouldin in this grid (0.5533 and 0.7318), with a 2.03%-43.19% size
range. The ten-feature baseline's highest silhouette was at K=8 (0.5504);
its lowest Davies-Bouldin was at K=7 (0.7575). At K=5, the two runs had
identical smallest/largest cluster shares (6.71% and 43.19%) and similar
scores. Metrics are affected by the distance representation: the requested
one-hot Country feature increases input width from 30 to 179, so a modest
score increase does not by itself establish more useful segments.

The full run-level tables are in
`../outputs/clustering/kmeans_country_roomtype_results.csv` and
`../outputs/clustering/kmeans_country_roomtype_ranked.csv`.

### DBSCAN

DBSCAN uses the same feature sets and final preprocessing above, without PCA.
The parameter comparison includes the four historical fixed settings
(`eps=1.5` or `2.0`; `min_samples=10` or `30`) and sampled k-distance
epsilon candidates at quantiles 0.50, 0.70, 0.85, and 0.95 for
`min_samples` 10, 30, and 50. Epsilon estimation samples up to 1,000 rows;
silhouette uses a fixed sample of up to 1,000 non-noise bookings. Noise is
excluded from silhouette and Davies-Bouldin and reported separately. Results
cover 36 runs (18 per feature set).

| Feature set / candidate | eps | min_samples | Clusters | Noise % | Silhouette (non-noise) | Davies-Bouldin (non-noise) | Smallest % | Largest % |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Requested 7: best silhouette | 1.42606 | 50 | 13 | 4.20 | 0.56617 | 0.52661 | 0.143 | 40.87 |
| Baseline 10: best silhouette | 2.00000 | 50 | 13 | 0.59 | 0.55355 | 0.63719 | 0.111 | 42.47 |
| Requested 7: fixed-setting comparison | 2.00000 | 30 | 17 | 0.14 | 0.55310 | 0.53861 | 0.064 | 42.48 |
| Baseline 10: fixed-setting comparison | 2.00000 | 30 | 15 | 0.34 | 0.55240 | 0.63571 | 0.081 | 42.47 |

No run met the screening requirements of noise at most 10% and minimum real
cluster size at least 1%. The best minimum cluster share was 0.143% for the
requested set, and 0.111% for the baseline. Although the requested feature
set improves silhouette and Davies-Bouldin in the matched `eps=2`,
`min_samples=30` comparison, it also yields more clusters and a smaller
minimum group. The raw best-silhouette row is also not a qualified result.

The DBSCAN output tables are in
`../outputs/clustering/dbscan_country_roomtype_results.csv` and
`../outputs/clustering/dbscan_country_roomtype_ranked.csv`. These are internal
metrics on fitted data; compare them cautiously because the feature spaces
differ substantially (179 versus 30 dimensions).

## Compact booking and room feature comparison

The next comparison removes `Country` and keeps only:

```text
LeadTime
StaysInWeekendNights
StaysInWeekNights
TotalGuests
HasFamily
ReservedRoomType
```

“RoomType” here means `ReservedRoomType`. The same 53,273 bookings,
QuantileTransformer numeric preprocessing, binary passthrough, and one-hot
categorical encoding were used. No PCA or alternative scaler was used. This
produces 12 processed dimensions (four numeric, one binary, and seven
reserved-room categories), compared with 30 for the standard ten-feature set.
The existing ten-feature results above were reused because they use the same
data, preprocessing, model settings, and evaluation sampling.

### K-Means

The same fixed-seed K-Means settings were used for K=4 through K=12:
k-means++, `n_init=50`, `max_iter=500`, and seed 42. Silhouette uses at most
5,000 sampled bookings; Davies-Bouldin and size shares use all bookings.

| K | Compact silhouette | Compact DB | Compact min % | Compact max % | Baseline silhouette | Baseline DB | Baseline min % | Baseline max % |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 4 | 0.5605 | 0.7403 | 8.79 | 47.74 | 0.5041 | 0.8663 | 8.79 | 47.74 |
| 5 | 0.5933 | 0.6963 | 6.71 | 43.19 | 0.5303 | 0.8157 | 6.71 | 43.19 |
| 6 | 0.6076 | 0.7363 | 3.51 | 43.19 | 0.5392 | 0.8499 | 3.58 | 43.12 |
| 7 | 0.6174 | 0.6370 | 2.03 | 43.19 | 0.5500 | 0.7575 | 2.03 | 42.58 |
| 8 | 0.4428 | 0.9505 | 2.03 | 31.02 | 0.5504 | 0.8064 | 1.63 | 42.58 |
| 9 | 0.4557 | 0.9061 | 1.63 | 31.02 | 0.3767 | 1.1262 | 1.63 | 31.02 |
| 10 | 0.4615 | 0.8558 | 1.18 | 31.02 | 0.3841 | 1.0494 | 1.18 | 31.02 |
| 11 | 0.3376 | 1.0240 | 1.18 | 26.52 | 0.2591 | 1.3159 | 1.18 | 26.02 |
| 12 | 0.3247 | 1.0326 | 1.18 | 18.06 | 0.2467 | 1.3492 | 1.18 | 18.12 |

K=7 was the strongest compact-feature candidate in this K range by both
silhouette and Davies-Bouldin (0.6174 and 0.6370). Its cluster-size range
was 2.03%-43.19%. The baseline's strongest silhouette was 0.5504 at K=8;
its best Davies-Bouldin was 0.7575 at K=7. The score gain is notable, but
these are internal metrics measured in different feature spaces, and this
single-seed run does not establish stability or business usefulness.

### DBSCAN

The same 18-run-per-feature-set grid was reused: fixed `eps` values of 1.5
and 2.0 plus k-distance quantiles 0.50, 0.70, 0.85, and 0.95 for
`min_samples` 10, 30, and 50. Epsilon estimation sampled up to 1,000 rows;
silhouette used up to 1,000 non-noise bookings. The ten-feature results were
reused as the matched baseline.

| Feature set / candidate | eps | min_samples | Clusters | Noise % | Silhouette (non-noise) | Davies-Bouldin (non-noise) | Smallest % | Largest % |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Compact: best silhouette | 2.000 | 50 | 14 | 0.338 | 0.63371 | 0.42626 | 0.133 | 42.48 |
| Baseline: best silhouette | 2.000 | 50 | 13 | 0.589 | 0.55355 | 0.63719 | 0.111 | 42.47 |
| Compact: matched setting | 2.000 | 30 | 18 | 0.036 | 0.60693 | 0.42657 | 0.064 | 42.48 |
| Baseline: matched setting | 2.000 | 30 | 15 | 0.338 | 0.55240 | 0.63571 | 0.081 | 42.47 |

None of the tested DBSCAN candidates met the 1% minimum-cluster-size
screening condition. The compact representation improved separation scores
in these runs and reduced noise at matched settings, but still produced
sub-percent clusters. The dimensions fell from 30 to 12, changing the
distance geometry; the score improvement alone is not proof of better
segments.

Run-level comparisons are in
`../outputs/clustering/kmeans_core_roomtype_results.csv`,
`../outputs/clustering/kmeans_core_roomtype_ranked.csv`,
`../outputs/clustering/dbscan_core_roomtype_results.csv`, and
`../outputs/clustering/dbscan_core_roomtype_ranked.csv`.

## PCA comparison across feature sets

PCA was tested on the Country + room set (`country_room_7`), the compact
booking + room set (`core_room_6`), and the standard ten-feature baseline
(`baseline_10`), using the same 53,273 bookings and final preprocessing:
QuantileTransformer for numeric features, binary passthrough, and one-hot
encoding for categorical features.

For K-Means, PCA was applied only to the four numeric columns; binary and
one-hot columns remained appended. The sweep tested 1-4 components and
90%/95% numeric-variance targets, K=4-12, `n_init=50`, `max_iter=500`, and
seed 42. For DBSCAN, PCA was tested on either numeric columns or the complete
encoded matrix, using 1-4 components and 90%/95% numeric-variance targets
(plus 80%/90%/95% for full-space PCA). Each DBSCAN representation tested
`min_samples` 10/30/50 and sampled k-distance epsilon quantiles 0.85/0.95.
K-Means silhouette uses a reproducible sample of up to 5,000 bookings;
Davies-Bouldin and size shares use all bookings. DBSCAN epsilon estimation
sampled up to 1,000 rows; silhouette used up to 1,000 non-noise rows, and
noise is excluded from both reported quality scores. The DBSCAN sweep added
234 PCA runs to 54 previously recorded no-PCA runs. All PCA runs used seed
42; neither sweep is a multi-seed stability test.

### K-Means results

The strongest PCA result for each feature set used two numeric components,
retaining 76.50% of numeric variance, and K=4:

| Feature set | PCA K | PCA silhouette | PCA DB | PCA smallest-largest % | Best no-PCA K | No-PCA silhouette | No-PCA DB |
|---|---:|---:|---:|---:|---:|---:|---:|
| Country + room | 4 | 0.6439 | 0.4856 | 8.79-47.74 | 7 | 0.5533 | 0.7318 |
| Compact booking + room | 4 | 0.7439 | 0.3363 | 8.79-47.74 | 7 | 0.6174 | 0.6370 |
| Baseline ten features | 4 | 0.6333 | 0.5350 | 8.80-47.73 | 8 | 0.5504 | 0.8064 |

PCA improves the measured separation scores in all three sets, but each best
PCA result has a largest cluster of about 48% of all bookings. The two
component solutions also have almost identical size distributions across
feature sets, so their better scores should not be read as evidence of
balanced or distinct business segments. The PCA and no-PCA figures are
internal metrics from different representations.

### DBSCAN results

The table gives the best no-PCA silhouette candidate and the highest-raw-
silhouette numeric-PCA candidate for each set. The Country set also includes
its strongest PCA candidate that passes the screening limits of at most 10%
noise and at least 1% in every real cluster.

| Feature set | Representation and settings | Clusters | Noise % | Silhouette (non-noise) | DB (non-noise) | Smallest-largest % |
|---|---|---:|---:|---:|---:|---:|
| Country + room, no PCA | Best no-PCA silhouette | 13 | 4.20 | 0.5662 | 0.5266 | 0.143-40.87 |
| Country + room, PCA raw leader | Numeric PCA 1; k-distance q85; `min_samples=10` | 416 | 11.45 | 0.7430 | 0.2177 | 0.013-5.28 |
| Country + room, PCA screened | Numeric PCA 1; k-distance q95; `min_samples=30` | 2 | 0.97 | 0.7000 | 0.4448 | 43.20-55.83 |
| Compact booking + room, no PCA | Best no-PCA silhouette | 14 | 0.34 | 0.6337 | 0.4263 | 0.133-42.48 |
| Compact booking + room, PCA raw leader | Numeric PCA 1; k-distance q95; `min_samples=50` | 38 | 3.58 | 0.7485 | 0.2062 | 0.094-19.41 |
| Baseline ten features, no PCA | Best no-PCA silhouette | 13 | 0.59 | 0.5535 | 0.6372 | 0.111-42.47 |
| Baseline ten features, PCA raw leader | Numeric PCA 1; k-distance q85; `min_samples=30` | 114 | 11.84 | 0.8091 | 0.1770 | 0.056-6.97 |

The raw-scoring leaders for the compact and baseline sets improve their
scores but produce sub-1% clusters and, in the baseline case, more than 10%
noise. The Country numeric-one-component q95/`min_samples=30` candidate is
the only one across these PCA grids to pass both screening limits; it forms
two fairly balanced groups. The best full-encoded PCA candidates also had
sub-1% smallest clusters: Country + room had 19 clusters, 4.00% noise, 0.6804
silhouette, and 0.2888 DB; compact booking + room had 774 clusters, 12.38%
noise, 0.4297 silhouette, and 0.2843 DB; baseline had 14 clusters, 4.07%
noise, 0.6934 silhouette, and 0.2458 DB. A higher raw score is not
automatically preferable when it comes with heavy noise or fragmentation.

These are exploratory, fixed-seed comparisons. DBSCAN scores exclude noise,
and PCA changes the distance geometry and epsilon scale. The best-scoring
candidate is not necessarily the most useful segmentation; cluster counts,
noise, minimum size, and interpretability should be considered together.

The complete run-level results and rankings are in
`../outputs/clustering/kmeans_pca_feature_sets_results.csv`,
`../outputs/clustering/kmeans_pca_feature_sets_ranked.csv`,
`../outputs/clustering/dbscan_pca_feature_sets_results.csv`, and
`../outputs/clustering/dbscan_pca_feature_sets_ranked.csv`.

## Historical 80/20 train/holdout comparison on the normal dataset

This experiment uses `data/cleaned/H2_cleaned3.csv` (53,273 rows), not
`new_data_test.csv`. A fixed random 80/20 split (seed 42) produced 42,618
training rows and 10,655 holdout rows. Derived `TotalGuests` and `HasFamily`
were calculated with the existing feature selector. Each preprocessor,
including scikit-learn QuantileTransformer, one-hot encoding, and PCA where
applicable, was fit on training rows only, then applied to holdout rows. These
results predate the preprocessing correction below.

The five highest-silhouette distinct configurations from the earlier sweeps
were selected in each group. This removes duplicate component-count versus
variance-target rows, but configuration selection used earlier scores
computed on the full dataset. Therefore the holdout rows were not used to fit
the models or preprocessing, but they did influence the shortlist through
those earlier scores. Treat this as a transfer check, not an unbiased final
generalization estimate. A strict final test would require selecting/ranking
configurations on the training partition only, then evaluating a frozen
choice once on an untouched holdout.

K-Means was fit separately for seeds 7, 21, 42, 84, and 123, with
`n_init=50` and `max_iter=500`. Training and holdout silhouette scores use
samples of up to 5,000 rows; Davies-Bouldin and cluster sizes use all rows.
For DBSCAN, training `eps` was fixed for fixed-epsilon candidates and
re-estimated from training rows for k-distance-quantile candidates for each
seed. DBSCAN has no native prediction operation: each holdout row was
assigned to the label of its nearest training core point if its distance was
at most `eps`, or to noise (`-1`) otherwise. DBSCAN silhouette and
Davies-Bouldin exclude noise; noise percentages and cluster shares use all
rows. Five seeds vary k-distance sampling and metric sampling; fixed-epsilon
DBSCAN cluster assignments themselves are deterministic.

### K-Means: five no-PCA candidates

| Configuration | Train silhouette | Holdout silhouette | Holdout DB | Holdout K | Holdout smallest-largest % |
|---|---:|---:|---:|---:|---:|
| Compact features, K=7 | 0.6199 +/- 0.0019 | **0.6146 +/- 0.0014** | 0.6425 | 7 | 2.04-42.06 |
| Compact features, K=6 | 0.6102 +/- 0.0025 | 0.6051 +/- 0.0014 | 0.7388 | 6 | 3.98-42.06 |
| Compact features, K=5 | 0.5965 +/- 0.0026 | 0.5888 +/- 0.0016 | 0.7076 | 5 | 6.76-42.06 |
| Compact features, K=4 | 0.5672 +/- 0.0032 | 0.5595 +/- 0.0019 | 0.7489 | 4 | 8.93-46.62 |
| Country + room features, K=7 | 0.5555 +/- 0.0017 | 0.5512 +/- 0.0014 | 0.7367 | 7 | 2.04-42.06 |

### K-Means: five PCA candidates

| Configuration | Train silhouette | Holdout silhouette | Holdout DB | Holdout K | Holdout smallest-largest % |
|---|---:|---:|---:|---:|---:|
| Compact features, 2 numeric PCs, K=4 | 0.7465 +/- 0.0028 | **0.7421 +/- 0.0007** | **0.3443** | 4 | 8.93-46.62 |
| Compact features, 1 numeric PC, K=12 | 0.6933 +/- 0.0034 | 0.6748 +/- 0.0036 | 0.9452 | 12 | 2.19-20.73 |
| Compact features, 1 numeric PC, K=11 | 0.6699 +/- 0.0077 | 0.6544 +/- 0.0029 | 0.9722 | 11 | 2.34-21.11 |
| Compact features, 3 numeric PCs, K=6 | 0.6570 +/- 0.0026 | 0.6517 +/- 0.0011 | 0.5030 | 6 | 2.41-41.45 |
| Compact features, 3 numeric PCs, K=5 | 0.6495 +/- 0.0019 | 0.6447 +/- 0.0026 | 0.5527 | 5 | 5.69-41.45 |

The two-PC/K=4 result transfers closely from train to holdout and has the
best K-Means separation scores in this shortlist. The largest holdout cluster
is nevertheless 46.62%, so the solution is not evenly balanced.

### DBSCAN: five no-PCA candidates

| Configuration | Train silhouette | Holdout silhouette | Holdout DB | Holdout clusters | Holdout noise % | Smallest-largest % |
|---|---:|---:|---:|---:|---:|---:|
| Compact, `eps=1.5`, `min_samples=50` | 0.6249 +/- 0.0034 | **0.6242 +/- 0.0030** | 0.4200 | 13 | 0.59 | 0.18-41.29 |
| Compact, `eps=1.5`, `min_samples=30` | 0.6253 +/- 0.0019 | 0.6230 +/- 0.0026 | **0.4033** | 16 | 0.22 | 0.06-41.30 |
| Compact, `eps=2.0`, `min_samples=50` | 0.6260 +/- 0.0013 | 0.6226 +/- 0.0028 | 0.4280 | 14 | 0.26 | 0.14-41.31 |
| Compact, `eps=1.5`, `min_samples=10` | 0.6214 +/- 0.0037 | 0.6224 +/- 0.0044 | 0.4077 | 16 | 0.18 | 0.07-41.30 |
| Compact, `eps=2.0`, `min_samples=10` | 0.6232 +/- 0.0038 | 0.6199 +/- 0.0015 | 0.4118 | 16 | 0.08 | 0.07-41.31 |

### DBSCAN: five PCA candidates

| Configuration | Train silhouette | Holdout silhouette | Holdout DB | Holdout clusters | Holdout noise % | Smallest-largest % |
|---|---:|---:|---:|---:|---:|---:|
| Baseline, 1 numeric PC, q85, `min_samples=30` | 0.7963 +/- 0.0171 | **0.7950 +/- 0.0136** | **0.2005** | 101 | 13.67 | 0.04-7.64 |
| Compact, 1 numeric PC, q95, `min_samples=50` | 0.7741 +/- 0.0180 | 0.7738 +/- 0.0149 | 0.2592 | 35 | 3.98 | 0.09-19.44 |
| Country + room, 1 numeric PC, q85, `min_samples=10` | 0.7546 +/- 0.0064 | 0.7509 +/- 0.0052 | 0.2350 | 352 | 13.13 | 0.01-5.37 |
| Baseline, 1 numeric PC, q85, `min_samples=10` | 0.7341 +/- 0.0282 | 0.7388 +/- 0.0265 | 0.2141 | 212 | 14.26 | 0.01-6.79 |
| Compact, 1 numeric PC, q85, `min_samples=50` | 0.6940 +/- 0.0061 | 0.6918 +/- 0.0023 | 0.2616 | 26 | 13.90 | 0.06-19.30 |

The DBSCAN PCA scores transfer numerically, but these candidates are highly
fragmented: they produce 26-352 holdout clusters, noise from 3.98% to 14.26%,
and minimum clusters no larger than 0.09%. In particular, the highest
silhouette result is not a practical segmentation as tested. The no-PCA
DBSCAN results are more moderate in cluster count, but also have a dominant
cluster around 41% and very small groups.

Full results for all 100 seed/configuration runs and the 20-row aggregate
summary are in
`../outputs/clustering/normal_data_80_20_seed_results.csv` and
`../outputs/clustering/normal_data_80_20_summary.csv`.

## Current preprocessing correction: tie-aware normal scores

The old scikit-learn normal-output `QuantileTransformer` applied the same
clipped lower-tail score (about -5.199) to common tied minima. In the training
data, this affected 43.5% of `StaysInWeekendNights=0`, 6.9% of
`StaysInWeekNights=0`, and 19% of `TotalGuests=1`. This gave frequent values
artificially extreme distances. On the compact feature set, numeric features
contributed 97.1% of mean squared distance, versus 0.5% binary and 2.5%
categorical.

The code now uses `MidrankQuantileTransformer`. For a value with cumulative
count `count` and `count_at_value` tied observations, it uses the midpoint of
that tie group's empirical probability interval:
`(count - count_at_value / 2) / row_count`. The probability is converted to a
normal score. Ties share one score; unseen test values are linearly
interpolated between fitted values and values outside the fitted range use the
nearest endpoint score. This implementation is shared by K-Means numeric
preprocessing and DBSCAN's `"quantile"` option.

The mid-rank diagnostic reduced numeric distance contribution to 85.4%, with
binary at 2.5% and categorical at 12.1%. This more balanced contribution is
not itself proof that the clusters are more useful, but it confirms that the
extreme tied-minimum effect was removed.

Five-seed exploratory comparisons were run on the 80/20 train/holdout
partition. Each transform was fitted on training rows only. These rows use
previously selected configurations, so they are not a fresh unbiased model
selection exercise; K and DBSCAN epsilon need retuning under the corrected
geometry.

| Model/configuration | Old-transform holdout silhouette / DB | Mid-rank holdout silhouette / DB | Mid-rank holdout balance / other |
|---|---:|---:|---|
| K-Means, compact, no PCA, K=7 | 0.6215 / 0.6384 | 0.1884 / 1.4210 | 7 clusters; smallest 12.0%, largest 18.1% |
| K-Means, compact, numeric PCA-2, K=4 | 0.7499 / 0.3354 | 0.2480 / 1.2613 | 4 clusters; smallest 19.0%, largest 29.7% |
| DBSCAN, compact, no PCA, q95, min_samples=50 | 0.2741 / 1.1930 | 0.1264 / 1.7716 | 15.4 clusters average; 2.1% noise |
| DBSCAN, compact, numeric PCA-1, q95, min_samples=50 | 0.7732 / 0.2146 | 0.2175 / 1.1242 | 7.6 clusters average; 4.2% noise |

The substantially lower internal scores after the correction show that the
old score levels depended heavily on the previous distance geometry. That is
not evidence that the earlier transform was preferable: its extreme tail
scores for frequent tied minima were an artifact. Conversely, mid-rank scores
alone do not establish that it is the best transformation. Standard, robust,
uniform-quantile, and clipped-normal alternatives were also tested and did
not provide a clear replacement. Retune K, PCA, and DBSCAN `eps`, then judge
candidate segments on size, stability, and booking profiles in addition to
silhouette and Davies-Bouldin.

The diagnostic and experiment outputs are
`../outputs/clustering/preprocessing_quantile_edge_summary.csv`,
`../outputs/clustering/preprocessing_midranks_summary.csv`,
and `../outputs/clustering/preprocessing_numeric_transform_summary.csv`.

## Mid-rank preprocessing: model and PCA grid

The corrected preprocessing was tested on `H2_cleaned3.csv` using a fixed
80/20 train/holdout split (seed 42). Every preprocessor, including PCA, was
fit on the training partition only. Two feature sets were compared:

- `all_10`: the configured four numeric, two binary, and four categorical
  features.
- `compact_6`: the four numeric features, `HasFamily`, and
  `ReservedRoomType`.

K-Means covered K=2-14, no PCA and numeric PCA with 1-4 components,
`n_init=20`, and seed 42. Five finalists were then rerun over seeds 7, 21, 42,
84, and 123. PCA retained 40.1%, 61.3%, 81.2%, and 100.0% of numeric variance
for one through four components. Silhouette was computed on a fixed sample of
up to 3,000 rows; Davies-Bouldin and cluster sizes used all rows.

| K-Means feature set | Numeric PCA | K | Holdout silhouette, 5-seed mean +/- SD | Holdout DB, 5-seed mean +/- SD | Holdout smallest-largest |
|---|---:|---:|---:|---:|---:|
| Compact | 1 component (40.1%) | 14 | **0.4658 +/- 0.0046** | **0.9280 +/- 0.0018** | 2.23%-16.01% |
| Compact | 1 component (40.1%) | 9 | 0.4280 +/- 0.0018 | 0.9395 +/- 0.0675 | 4.63%-20.31% |
| Compact | 1 component (40.1%) | 8 | 0.4283 +/- 0.0071 | 0.9946 +/- 0.0545 | 5.02%-23.28% |
| Compact | 2 components (61.3%) | 6 | 0.2770 +/- 0.0001 | 1.1365 +/- 0.0005 | 10.95%-24.60% |
| All 10 | 1 component (40.1%) | 14 | 0.3547 +/- 0.0026 | 1.0368 +/- 0.0066 | 2.91%-14.27% |

Across the single-seed grid, the strongest K-Means scores came from one
numeric principal component. K=14 had the best separation in the five-seed
check, but its smallest cluster was about 2.2%, below the 3% screening
preference. Compact K=8 had a larger minimum cluster than K=9, while K=9 had
a lower Davies-Bouldin mean and slightly smaller largest cluster; its
Davies-Bouldin varied more across seeds. The two-component K=6 option was
markedly less separated, but had larger, more even groups. These are
trade-offs, not a final model choice.

DBSCAN covered no PCA and numeric PCA with 1-3 components, `min_samples` 10,
30, and 50, and training-only k-distance epsilon quantiles 0.85 and 0.95
(5,000 sampled training rows, seed 42). Holdout labels were assigned from
nearest training core points within `eps`, or marked noise otherwise.
Silhouette and Davies-Bouldin exclude noise; cluster shares use all rows.

| DBSCAN feature set | Numeric PCA | `min_samples`, q | Holdout clusters | Holdout noise | Holdout silhouette / DB | Smallest-largest |
|---|---:|---:|---:|---:|---:|---:|
| All 10 | 1 component (40.1%) | 50, 0.85 | 24 | 13.28% | 0.305 / 0.990 | 0.066%-22.08% |
| All 10 | 1 component (40.1%) | 50, 0.95 | 32 | 3.55% | 0.298 / 1.165 | 0.103%-25.35% |
| Compact | 1 component (40.1%) | 50, 0.95 | 8 | 4.37% | 0.233 / 1.109 | 0.056%-66.43% |

None of the 48 DBSCAN configurations met both training screening targets of
at most 10% noise and at least 1% in every real cluster. The high-silhouette
cases either had too much noise or tiny clusters; the lower-noise compact
case had one dominant holdout cluster. DBSCAN therefore has no practical
winner in this grid.

This is an exploratory grid, not a final unbiased test: many configurations
were compared and the holdout results are visible. Use training-only results to select a smaller set, then evaluate a frozen
choice once on a new untouched holdout before making a final claim. The run-level
tables are `../outputs/clustering/midrank_kmeans_pca_grid_80_20.csv`,
`../outputs/clustering/midrank_kmeans_top_stability_80_20.csv`, and
`../outputs/clustering/midrank_dbscan_pca_grid_80_20.csv`.

## Primary Model (`behavioral_num_5`) vs. Rejected `core_5_peak` Ablation

### Why `core_5_peak` (`MidrankUniformTransformer`) Was Rejected

Although `core_5_peak` (`LeadTime`, `ADR`, `HasWeekend`, `IsOnlineTA`, `IsPeakSeason` with `[0, 1]` uniform rank scaling) produced high internal scores (Silhouette `0.5670` No-PCA / `0.8786` PCA-3, DB `0.7600` / `0.1805`, `0.0%` DBSCAN noise), it suffered from a structural scale imbalance:

- `Var(Uniform[0, 1]) = 1/12 ≈ 0.0833`, while `Var(Binary {0, 1}) ≈ 0.25`.
- Empirically, the 3 binary columns carried **81.04%** of total variance (`81.8%` theoretical), snapping K-Means `K=8` and DBSCAN to the 8 corners of a binary cube.
- Adjusted Rand Index against a trivial 1-line `df.groupby(["HasWeekend", "IsOnlineTA", "IsPeakSeason"])` was **1.0000**.

`core_5_peak` is therefore retained strictly as a **rejected metric-gaming ablation** (`../outputs/clustering/behavioral_vs_core5_comparison.csv`).

### Primary Pipeline: `behavioral_num_5` + `Winsorizer(0.99)` + `Yeo-Johnson`

1. **5 Purely Continuous Behavioral Inputs**: `LeadTime`, `TotalNights`, `WeekendRatio`, `TotalGuests`, `TotalOfSpecialRequests` (`0%` binary variance; `ARI = 0.2282` vs. the 3-flag binary lookup).
2. **Preprocessing**: `Winsorizer(upper_quantile=0.99)` + `PowerTransformer(method="yeo-johnson", standardize=True)` (`clip_yeo_johnson`), which outperformed `clip_log1p_standard` on both separation and cluster balance (`../outputs/clustering/behavioral_kmeans_k2_to_10.csv`).
3. **Full-Space PCA (`pca_scope="all"`)**: applied to all 5 standardized continuous features together (`PCA-2`: 53.96% var, `PCA-3`: 72.52% var, `PCA-4`: 87.93% var).
4. **K-Means & Optuna Results (`H2_cleaned3.csv`, 53,273 rows)**:
   - **Best with PCA**: `PCA-2`, `K=7` -> Silhouette **0.3824**, DB **0.7971**, sizes **9.82%–19.66%** (5-seed ARI **0.9913**, 80/20 holdout Sil **0.3832** / DB **0.8018**).
   - **Best without PCA**: `K=8` -> Silhouette **0.2659**, DB **1.2945**, sizes **6.69%–22.75%** (5-seed ARI **0.9545**, 80/20 holdout Sil **0.2645** / DB **1.2981**).
   - **Optuna DBSCAN**: No-PCA (`eps=1.0097, min_samples=334`) gave 12 clusters, `6.91%` noise, Sil **0.2267**, DB **1.5647**, `1.54%–19.86%`; PCA-3 (`eps=0.8993, min_samples=206`) chained into 2 clusters (`6.81%–93.18%`), confirming K-Means is better suited to continuous overlapping hotel data.
5. **Held-Out Unscaled Commercial Validation (`K=8`)**: Without seeing `IsCanceled`, `ADR`, `TotalRevenue`, `MarketSegment`, or `ArrivalDateMonth`, clusters separate cancellation rates from **15.95%** (Cluster 6: solo corporate/repeat) to **50.45%** (Cluster 5: long-lead weekday, 0 requests) and mean total revenue from **€141.90** to **€506.55** (`../outputs/clustering/behavioral_cluster_profiles.csv`).

## Archived trial runs from earlier notes

The following appendix restores the earlier recorded K-Means runs and their
conclusions. These results use a previous feature/preprocessing setup and are
preserved as historical evidence, not as the current pipeline's results.

### Common setup recorded at the time

- Selected inputs: 11 booking-time features from `clustering/features.py`.
- Preprocessing: numeric features use `StandardScaler`; `IsRepeatedGuest` stays
  as 0 or 1; categorical columns use one-hot encoding.
- K-Means settings: `init="k-means++"`, `n_init=10`, `max_iter=300`, and
  `random_state=42`.
- Metrics: higher silhouette is better; lower Davies-Bouldin is better.
- Inertia is recorded but is not used alone to choose K, because it always
  falls when more clusters are added.

### Test set A: `data/cleaned/H2_cleaned2.csv`

This file contained 79,162 bookings in the recorded clustering run.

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

Recorded observations:

- K=3 was the required simple baseline.
- K=4 had the highest silhouette, but one cluster contained 73.61% of bookings.
- K=8 was considered the most balanced candidate for this dataset version.
- K=9 and above created a two-booking cluster, considered likely
  over-segmentation.

### Test set B: `data/cleaned/H2_cleaned3.csv`

This was recorded as the input file used by `main.py` at the time.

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

The earlier decision was to keep K=3 as the baseline and treat K=8 as a tuned
candidate. K=9 through K=14 each produced a two-booking cluster. The 0.69%
cluster present at K=4 through K=8 was flagged for profiling to decide whether
it represented a rare segment or outliers.

### Profile observations recorded for `H2_cleaned3.csv`

| K | Recorded profile observations |
|---:|---|
| 3 | Family group (9.20%, median one child), short-stay bookings (47.33%), and earlier long-stay bookings (43.47%). |
| 5 | Advance planners (22.84%, median lead time 170 days), short-stay one-adult bookings (17.59%), a general group (50.19%), baby bookings (0.69%), and families (8.69%). |
| 8 | More detailed patterns: short-stay one-adult/repeated guests, advance planners, general bookings, baby bookings, two-child families, short-stay couples, three-adult bookings, and long stays. |

The 369-booking group persisted at K=5 and K=8 and had a median of one baby.
The earlier notes considered it a plausible rare booking segment, but said
cluster names were provisional until full category distributions were
reviewed. These profile descriptions are preserved as interpretations from
that run, not validated business labels.

### Historical run-entry template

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

The original notes cautioned against comparing `H2_cleaned2.csv` and
`H2_cleaned3.csv` scores as if they came from the same data, because their row
sets differ.

## Current `main.py` Pipeline, Pre-Preprocessing Profiling, and Surrogate Decision Tree

### 1. Current `main.py` Pipeline Run (`H2_cleaned3.csv`, 53,273 bookings)

- **Configuration:** `behavioral_num_5` (`LeadTime`, `TotalNights`, `WeekendRatio`, `TotalGuests`, `TotalOfSpecialRequests`) -> `StandardScaler` -> `PCA(n_components=2, random_state=42)` -> `KMeans(n_clusters=7, n_init=20, max_iter=300, random_state=42)`.
- **Metrics:** Silhouette (5,000-row sample) = `0.3576`, Davies-Bouldin = `0.8541`, Inertia = `26,768.26`, cluster sizes = `8.21%` (4,374) to `21.42%` (11,413).

### 2. Unscaled Pre-Preprocessing Profiling (`clustering/profiling.py`)

Computed strictly on raw unscaled data before `StandardScaler` / `PCA` (saved to `../outputs/clustering/cluster_profiles_mean_median.csv`):

| Cluster | Count | Share % | LeadTime (Mean / Med) | TotalNights (Mean / Med) | WeekendRatio (Mean / Med) | TotalGuests (Mean / Med) | SpecReq (Mean / Med) | Cancel % (Held-out) | ADR Mean / Med (Held-out) | Revenue Mean / Med (Held-out) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 4,374 | 8.21% | 145.53 / 143.0 | 4.40 / 4.0 | 0.30 / 0.29 | 2.92 / 3.0 | 1.65 / 2.0 | 31.1% | 141.20 / 134.10 | 612.30 / 550.80 |
| 1 | 11,413 | 21.42% | 88.78 / 76.0 | 3.51 / 3.0 | 0.33 / 0.33 | 1.82 / 2.0 | 0.05 / 0.0 | 39.5% | 99.09 / 95.00 | 348.83 / 318.60 |
| 2 | 5,718 | 10.73% | 43.29 / 29.0 | 2.39 / 2.0 | 0.14 / 0.00 | 2.57 / 2.0 | 1.96 / 2.0 | 18.1% | 135.15 / 130.00 | 318.32 / 299.20 |
| 3 | 10,263 | 19.26% | 24.70 / 15.0 | 1.75 / 2.0 | 0.09 / 0.00 | 1.83 / 2.0 | 0.68 / 1.0 | 23.3% | 106.43 / 104.00 | 189.52 / 160.00 |
| 4 | 4,887 | 9.17% | 206.27 / 197.0 | 6.00 / 5.0 | 0.32 / 0.29 | 2.10 / 2.0 | 0.36 / 0.0 | 51.3% | 105.95 / 99.75 | 646.89 / 529.55 |
| 5 | 10,613 | 19.92% | 81.76 / 68.0 | 3.44 / 3.0 | 0.36 / 0.33 | 2.23 / 2.0 | 0.92 / 1.0 | 29.4% | 116.27 / 110.08 | 394.52 / 364.80 |
| 6 | 6,005 | 11.27% | 19.61 / 7.0 | 1.76 / 2.0 | 0.34 / 0.00 | 1.10 / 1.0 | 0.07 / 0.0 | 18.7% | 92.76 / 90.00 | 164.31 / 133.00 |

### 3. Surrogate Decision Tree (`clustering/decision_tree.py`)

Trained on raw unscaled `behavioral_num_5` features (`min_samples_leaf=25`, stratified 80/20 split) to predict cluster labels via `if/else` rules without running `StandardScaler`, `PCA`, or `KMeans`:

| `max_depth` | Actual Depth | Leaves | Train Fidelity | Test Fidelity | Test Macro-F1 |
|---:|---:|---:|---:|---:|---:|
| 3 | 3 | 8 | 0.6278 | 0.6192 | 0.5479 |
| 4 | 4 | 16 | 0.7003 | 0.6958 | 0.6375 |
| 5 | 5 | 32 | 0.7891 | 0.7842 | 0.7618 |
| **6** *(default)* | **6** | **62** | **0.8314** | **0.8203** | **0.8139** |
| 7 | 7 | 110 | 0.8823 | 0.8816 | 0.8773 |
| 8 | 8 | 171 | 0.9112 | 0.9063 | 0.9034 |
| 10 | 10 | 275 | 0.9568 | 0.9527 | 0.9464 |

- **Feature importances (`max_depth=6`):** `TotalGuests` (`0.2821`), `LeadTime` (`0.2330`), `TotalOfSpecialRequests` (`0.2169`), `TotalNights` (`0.1693`), `WeekendRatio` (`0.0987`).
- **Transfer agreement on `data/generated data/new_data_test.csv` (10,000 rows):** `76.84%` agreement between rule-only predictions and the full `StandardScaler + PCA + K-Means` pipeline.
- Outputs saved to `../outputs/clustering/surrogate_tree_depth_comparison.csv` and `../outputs/clustering/surrogate_tree_rules.csv`.

### 4. Post-Feature-Selection Deduplication Experiment (`drop_duplicates=True`)

Selecting the 5 discrete/integer-heavy behavioral columns (`LeadTime`, `TotalNights`, `WeekendRatio`, `TotalGuests`, `TotalOfSpecialRequests`) on `H2_cleaned3.csv` (53,273 rows) produces **32,976 identical 5-feature rows (`61.90%`)**, leaving **20,297** unique feature vectors. To test whether these post-selection duplicates should be removed before clustering, `select_clustering_features(..., drop_duplicates=True)` was added to `clustering/features.py` (default remains `False`) and the Top 10 K-Means runs (`+ main.py`) and Top 10 DBSCAN runs were re-evaluated on the 20,297 deduplicated rows (`../outputs/clustering/dedup_top10_kmeans_comparison.csv` and `../outputs/clustering/dedup_top10_dbscan_comparison.csv`).

#### Top 10 K-Means (+ `main.py`): Full (53,273) vs. Post-Selection Deduplicated (20,297)

| Rank | Transform | PCA | K | Full Sil | Dedup Sil | $\Delta$ Sil | Full DB | Dedup DB | $\Delta$ DB | Full Min–Max % | Dedup Min–Max % |
|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---|---|
| 1 | `clip_yeo_johnson` | `all:2` | 7 | 0.3824 | 0.3638 | -0.0186 | 0.7971 | 0.8930 | +0.0959 | 9.82–19.66% | 9.17–18.07% |
| 2 | `clip_yeo_johnson` | `all:2` | 6 | 0.3744 | 0.3604 | -0.0140 | 0.8112 | 0.9171 | +0.1059 | 11.13–22.95% | 9.21–28.12% |
| 3 | `clip_yeo_johnson` | `all:2` | 8 | 0.3682 | 0.3479 | -0.0203 | 0.8082 | 0.9051 | +0.0970 | 9.61–17.45% | 9.08–19.05% |
| 4 | `clip_yeo_johnson` | `all:2` | 9 | 0.3663 | 0.3628 | -0.0034 | 0.8243 | 0.8617 | +0.0374 | 7.31–16.26% | 8.62–13.75% |
| 5 | `clip_yeo_johnson` | `all:2` | 10 | 0.3658 | 0.3598 | -0.0059 | 0.8407 | 0.8711 | +0.0303 | 7.22–15.44% | 5.99–13.62% |
| 6 | `clip_yeo_johnson` | `all:2` | 4 | 0.3680 | 0.4170 | +0.0490 | 0.8700 | 0.8144 | -0.0556 | 20.10–31.25% | 16.53–34.09% |
| 7 | `clip_yeo_johnson` | `all:3` | 8 | 0.3663 | 0.2824 | -0.0838 | 0.8836 | 1.0481 | +0.1644 | 9.09–18.72% | 5.73–22.26% |
| 8 | `clip_log1p_standard` | `all:2` | 3 | 0.3688 | 0.3779 | +0.0091 | 0.9099 | 0.8704 | -0.0396 | 26.12–45.66% | 18.82–42.06% |
| 9 | `clip_yeo_johnson` | `all:3` | 6 | 0.3669 | 0.2720 | -0.0949 | 0.9075 | 1.1028 | +0.1953 | 12.34–24.65% | 13.34–22.80% |
| 10 | `clip_yeo_johnson` | `all:2` | 5 | 0.3641 | 0.3708 | +0.0067 | 0.8850 | 0.8713 | -0.0137 | 12.36–28.44% | 16.03–28.57% |
| `main.py` | `standard` | `all:2` | 7 | 0.3576 | 0.3227 | -0.0349 | 0.8541 | 0.8813 | +0.0272 | 8.21–21.42% | 8.53–23.59% |

- **Centroid shift check (`main.py` fit on 20,297 dedup rows, then assigned to all 53,273 bookings):** Silhouette drops (`0.3576 -> 0.3207`), Davies-Bouldin worsens (`0.8541 -> 0.8854`), largest cluster swells to `32.38%`, and `ARI = 0.2455` vs. fitting on all 53,273 rows.

#### Top 10 DBSCAN: Full (53,273) vs. Post-Selection Deduplicated (20,297)

| Run | Mode | PCA | `eps` | `min_samples` (Full -> Dedup) | Full Clusters / Noise | Dedup Clusters / Noise | Full Sil / DB | Dedup Sil / DB | Dedup Min–Max % |
|---:|---|---|---:|---:|---|---|---|---|---|
| 1 | `exact` / `scaled` | `none` | 1.0097 | 334 -> 334 / 127 | 12 / 6.91% | 5 / 34.52% \| 8 / 5.00% | 0.2267 / 1.5647 | 0.1042 / 1.7762 \| 0.1310 / 1.8713 | 3.56–29.55% \| 2.64–31.89% |
| 2 | `exact` / `scaled` | `none` | 0.9767 | 327 -> 327 / 125 | 12 / 7.61% | 7 / 38.21% \| 13 / 10.35% | 0.2227 / 1.5460 | 0.1995 / 1.7662 \| 0.1828 / 1.9151 | 2.93–20.02% \| 1.78–21.79% |
| 3 | `exact` / `scaled` | `none` | 0.9489 | 309 -> 309 / 118 | 12 / 8.03% | 7 / 39.60% \| 13 / 10.71% | 0.2221 / 1.5278 | 0.1983 / 1.7348 \| 0.1857 / 1.9092 | 2.74–19.87% \| 1.74–21.71% |
| 4 | `exact` / `scaled` | `none` | 0.9451 | 366 -> 366 / 139 | 11 / 10.31% | 5 / 50.96% \| 13 / 14.15% | 0.2220 / 1.5111 | 0.2527 / 1.4360 \| 0.1820 / 1.8573 | 4.38–19.34% \| 1.28–21.28% |
| 5 | `exact` / `scaled` | `none` | 0.9374 | 284 -> 284 / 108 | 19 / 8.84% | 7 / 38.50% \| 14 / 9.87% | 0.2615 / 1.2580 | 0.2019 / 1.7621 \| 0.1715 / 1.8869 | 2.99–19.87% \| 0.53–21.73% |
| 6–10 | `exact` & `scaled` | `all:3` | 0.7232–0.8993 | 128–302 -> 49–302 | 2–3 / 0.002–0.39% | **1 cluster** (0.47–6.18% noise) | 0.1308–0.2133 / 1.05–1.09 | **NaN / NaN** (collapsed to 1 cluster) | 93.82–99.53% |

#### Conclusion on Post-Selection Deduplication
- **Keep `drop_duplicates=False` (the default) for customer/booking segmentation.** Identical 5-feature vectors (`LeadTime`, `TotalNights`, `WeekendRatio`, `TotalGuests`, `TotalOfSpecialRequests`) in `H2_cleaned3.csv` are **not** duplicate records—they are distinct real bookings from different dates, countries, market segments, and ADRs. Removing 61.90% of rows destroys real customer volume/density weighting, degrades 8 of 11 K-Means configs (and shifts `main.py` centroids with `ARI = 0.2455`), explodes No-PCA DBSCAN noise to `34.5%–51.0%` (or lowers Silhouette to `0.13–0.19` with scaled `min_samples`), and collapses all 5 PCA-3 DBSCAN runs into a single cluster. `drop_duplicates=True` is retained as an opt-in ablation flag only.

### 5. Held-Out Profiling Audit Across Top 10 K-Means (`+ main.py`) and Top 10 DBSCAN

Every model below was audited using `clustering/profiling.py` on **held-out variables unseen during training** (`IsCanceled`, `ADR`, `TotalRevenue`, `HasFamily`, `IsRepeatedGuest`; DBSCAN noise `-1` excluded from real-cluster spread calculations):

#### Top 10 K-Means (+ `main.py`) Profiling Audit

| Run | Transform | PCA | K | Sil | Held-out Cancel Range (Spread) | Held-out ADR Spread | Held-out Revenue Spread | Max Family % | Max Repeat % |
|---|---|---|---:|---:|---|---:|---:|---:|---:|
| `#1` | `clip_yeo_johnson` | `all:2` | 7 | 0.382 | 18.0–44.4% (`26.4pp`) | €35.9 | €447 | 24.8% | 14.7% |
| `#2` | `clip_yeo_johnson` | `all:2` | 6 | 0.374 | 17.5–44.6% (`27.1pp`) | €30.5 | €424 | 21.7% | 14.3% |
| `#3` | `clip_yeo_johnson` | `all:2` | 8 | 0.368 | 16.0–44.2% (`28.2pp`) | €37.5 | €530 | 26.2% | 15.8% |
| `#4` | `clip_yeo_johnson` | `all:2` | 9 | 0.366 | 15.3–49.3% (`34.0pp`) | €37.2 | €524 | 26.1% | 16.6% |
| `#5` | `clip_yeo_johnson` | `all:2` | 10 | 0.366 | 15.0–48.5% (`33.5pp`) | €46.9 | €519 | 39.6% | 16.4% |
| `#6` | `clip_yeo_johnson` | `all:2` | 4 | 0.368 | 21.1–40.7% (`19.6pp`) | €28.4 | €369 | 19.8% | 11.8% |
| `#7` | `clip_yeo_johnson` | `all:3` | 8 | 0.366 | 16.0–47.7% (`31.7pp`) | €32.4 | €444 | 22.7% | 14.1% |
| `#8` | `clip_log1p_standard` | `all:2` | 3 | 0.369 | 18.3–38.4% (`20.1pp`) | €31.0 | €276 | 26.4% | 10.4% |
| `#9` | `clip_yeo_johnson` | `all:3` | 6 | 0.367 | 15.3–47.6% (`32.3pp`) | €27.6 | €364 | 17.7% | 14.2% |
| `#10` | `clip_yeo_johnson` | `all:2` | 5 | 0.364 | 16.4–43.6% (`27.2pp`) | €31.7 | €396 | 18.8% | 14.9% |
| **`main.py`** | **`standard`** | **`all:2`** | **7** | **0.358** | **18.1–51.3% (`33.2pp`)** | **€48.4** | **€483** | **42.0%** | **11.7%** |

#### Top 10 DBSCAN Profiling Audit

| Run | PCA | `eps` | `min_samples` | Clusters | Noise % | Held-out Cancel Range (Spread) | Held-out ADR Spread | Held-out Revenue Spread | Max Family % | Max Repeat % |
|---|---|---:|---:|---:|---:|---|---:|---:|---:|---:|
| `#1` | `none` | 1.0097 | 334 | 12 | 6.91% | 14.1–59.2% (`45.1pp`) | €60.4 | €464 | 44.2% | 24.3% |
| `#2` | `none` | 0.9767 | 327 | 12 | 7.61% | 13.8–59.5% (`45.8pp`) | €60.4 | €462 | 43.5% | 24.6% |
| `#3` | `none` | 0.9489 | 309 | 12 | 8.03% | 13.6–60.0% (`46.4pp`) | €59.5 | €463 | 42.5% | 24.9% |
| `#4` | `none` | 0.9451 | 366 | 11 | 10.31% | 13.1–60.8% (`47.7pp`) | €58.5 | €453 | 41.0% | 25.4% |
| `#5` | `none` | 0.9374 | 284 | 19 | 8.84% | 11.6–60.3% (`48.7pp`) | €59.9 | €526 | 41.5% | 29.8% |
| `#6` | `all:3` | 0.8993 | 206 | 2 | 0.00% | 21.3–30.7% (`9.4pp`) | €24.5 | €216 | 10.5% | 10.6% |
| `#7` | `all:3` | 0.7232 | 135 | 3 | 0.39% | 21.5–31.0% (`9.4pp`) | €24.8 | €217 | 11.2% | 10.0% |
| `#8` | `all:3` | 0.7622 | 302 | 3 | 0.17% | 21.3–30.9% (`9.6pp`) | €26.0 | €219 | 11.2% | 10.6% |
| `#9` | `all:3` | 0.7384 | 128 | 3 | 0.12% | 21.4–30.9% (`9.5pp`) | €25.2 | €217 | 11.2% | 10.0% |
| `#10` | `all:3` | 0.7661 | 217 | 3 | 0.07% | 21.3–30.9% (`9.6pp`) | €25.9 | €218 | 11.2% | 10.6% |

- **Takeaway:** K-Means (`main.py` and `clip_yeo_johnson`) is validated by strong held-out business differentiation despite modest continuous-cloud Silhouette (`0.358–0.382`), whereas PCA-3 DBSCAN fails via single-blob density chaining (`87–93%` in one cluster) and No-PCA DBSCAN fragments into `11–19` micro-niches with `7–10%` dropped bookings.

### 6. Standalone Optuna 4-Way Tuning, Profiling Audit, and DBSCAN Improvement Analysis

#### 6.1 Experimental Setup (`clustering/optuna_tuning.py`)

- **Dataset & Features:** `data/cleaned/H2_cleaned3.csv` (`53,273` bookings), `behavioral_num_5` (`LeadTime`, `TotalNights`, `WeekendRatio`, `TotalGuests`, `TotalOfSpecialRequests`) -> `StandardScaler` -> optional full-feature `PCA` (`[2, 3, 4]`).
- **Balance-Aware Objective (`score_clustering`):**
  - Rejects runs with `n_clusters < 2`, `n_clusters > 12`, `NaN` metrics, or `noise_percentage > 40.0%` (`score = -1.0`).
  - Maximizes `silhouette - 0.15 * max(0.0, davies_bouldin - 1.0)` minus smooth penalties when `noise_percentage > 15.0%` (`0.02` per pp), `largest_cluster_percentage > 60.0%` (`0.02` per pp), or `smallest_cluster_percentage < 2.0%` (`0.05` per pp).
- **DBSCAN Search & Full-Dataset Verification:** Estimates `(eps_low, eps_high)` automatically from the 5th and 98th percentiles of `k=20` nearest-neighbor distances on a 15,000-row sample (`n_jobs=1`), runs TPE Optuna trials on that 15k sample, and re-evaluates the top 3 candidates on all `53,273` rows with proportionally scaled `min_samples` (`round(min_samples_sample * 53273 / 15000)`).

#### 6.2 Optuna 4-Way Results (`outputs/clustering/optuna_summary.csv`)

| Experiment | Model | PCA | Best Params | Clusters | Noise % | Silhouette | Davies-Bouldin | Smallest % | Largest % | Objective Score | Elapsed |
|---|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `kmeans_no_pca` | KMeans | None | `n_clusters=6` | 6 | 0.00% | 0.2518 | 1.2234 | 10.65% | 34.62% | 0.2183 | 15.95s |
| `kmeans_with_pca` | KMeans | 2 | `pca=2, n_clusters=9` | 9 | 0.00% | **0.3707** | **0.8286** | 3.75% | **17.78%** | **0.3707** | 36.35s |
| `dbscan_no_pca` | DBSCAN | None | `eps=1.216, min_samples=117` (`33` on 15k) | 7 | 2.19% | 0.1513 | 1.8426 | 0.64% | 59.23% | -0.0431 | 71.26s |
| `dbscan_with_pca` | DBSCAN | 3 | `pca=3, eps=0.417, min_samples=327` (`92` on 15k) | 12 | 12.60% | **0.2972** | 1.2865 | 1.22% | **16.66%** | **0.2154** | 24.49s |

#### 6.3 Unscaled Profiling Audit of the 4 Optuna Winners (`clustering/profiling.py`)

Each Optuna winner was refit and profiled on raw, unscaled booking attributes and held-out outcome columns (`IsCanceled`, `ADR`, `TotalRevenue`, `HasFamily`, `IsRepeatedGuest`, `MarketSegment`; non-noise clusters compared):

| Experiment | Held-out Cancel Range (Spread) | Held-out ADR Range (Spread) | Held-out Revenue Range (Spread) | Family % Spread | Repeat % Spread | Structural Assessment |
|---|---|---|---|---:|---:|---|
| `kmeans_no_pca` (`K=6`) | `19.0% – 44.9%` (`25.9 pp`) | `€100.5 – €160.9` (`€60.4`) | `€235 – €744` (`€509`) | 55.0 pp | 5.4 pp | **Cleanest business personas** (6 orthogonal archetypes) |
| `kmeans_with_pca` (`PCA=2, K=9`) | `18.2% – 56.0%` (**`37.8 pp`**) | `€91.0 – €151.6` (`€60.6`) | `€156 – €860` (**`€704`**) | 53.8 pp | 13.0 pp | **Strongest risk & revenue stratification** |
| `dbscan_no_pca` | `17.8% – 37.5%` (`19.7 pp`) | `€92.5 – €194.1` (`€101.6`) | `€112 – €580` (`€468`) | 98.5 pp* | 15.8 pp | **Trivial integer slicing** (`TotalGuests` + `WeekendRatio==1`) + `59.2%` blob |
| `dbscan_with_pca` (`PCA=3`) | `16.2% – 38.7%` (`22.5 pp`) | `€89.1 – €148.5` (`€59.4`) | `€107 – €514` (`€407`) | 47.6 pp | 14.9 pp | Balanced (`1.2%–16.7%`), but 12 `WeekendRatio` bands + `12.6%` high-value noise |

*\*`dbscan_no_pca` ADR/Family extremes reflect isolating the `2.9%` of `TotalGuests == 4` bookings (`98.5%` families) rather than multi-feature personas.*

- **`kmeans_no_pca` (`K=6`) profiles:** Produces 6 textbook customer personas — Extended-Stay (`6.91` nights, `€744` rev, `37.1%` cancel), Weekend Getaways (`WeekendRatio=0.72`, `2.41` nights, `26.4%` cancel), Short Weekday Standard (`WeekendRatio=0.07`, `2.30` nights, `5.7%` repeat), Families/Groups (`3.33` guests, `55.6%` family, `€160.9` ADR), Far-Advance Planners (`227.8d` lead, `44.9%` cancel), and High-Request Engaged Guests (`2.26` requests, lowest `19.0%` cancel).
- **`kmeans_with_pca` (`PCA=2, K=9`) profiles:** Achieves both the best geometry (`0.3707` Sil / `0.8286` DB) and the widest held-out business spreads (`37.8 pp` cancel, `€704` revenue). Notable extremes include Cluster 5 (`3.8%`: `230.8d` lead, `7.79` nights, `€860` rev, **`56.0%` cancel**), Cluster 7 (`9.0%`: `18.6d` lead, `1.00` guest, `13.0%` repeat, `18.2%` cancel, `€91.0` ADR), and Cluster 3 (`4.9%`: `3.18` guests, `53.8%` family, `2.21` requests, `€151.6` ADR, `21.1%` cancel). Tradeoff vs. `main.py` (`K=7`): splits mid-market clusters slightly finer (`0, 2, 8`).
- **`dbscan_no_pca` diagnosis:** Cluster means reveal `TotalGuests = 1.00` (`16.6%`), `2.00` (`59.2%`), `3.00` (`12.9%`), `4.00` (`2.9%`), plus three `WeekendRatio == 1.00` sub-clusters (`6.2%` combined). Standard-scaled integer spacing > `1.216` causes DBSCAN to slice `TotalGuests` integers instead of joint behavior.
- **`dbscan_with_pca` diagnosis:** Optuna's balance penalty eliminates the 93% mega-cluster (largest drops to `16.66%`) and isolates niches like Corporate solo travelers (Clusters 0 & 10: `11.6%–15.1%` repeat, `~19%` cancel) and high-request families (Cluster 9: `47.6%` families, `16.2%` cancel, `€148.5` ADR). However, it fragments into 12 bands largely ordered by `WeekendRatio` (`0.00 / ~0.40 / 1.00`) and classifies `12.6%` of bookings as `-1` noise despite those noise rows having **high commercial value** (`147.7d` lead, `4.33` nights, `€535` revenue, `30.3%` families).

#### 6.4 4-Point Meaningfulness Checklist (Beyond Silhouette Alone)

1. **Held-out business separation:** Clusters must strongly separate unseen outcome columns (`IsCanceled`, `ADR`, `TotalRevenue`, `HasFamily`, `IsRepeatedGuest`).
2. **Multi-feature personas (not single-column slicing):** Groups must combine horizon, stay duration, weekend mix, party size, and requests rather than recreating `groupby(TotalGuests)` or binary corners.
3. **Actionable coverage & balance:** Avoid both mega-clusters (`> 50%`) that blur distinct customers and high noise rates that discard valuable bookings.
4. **Operational policy clarity:** Each segment should map to a concrete hotel strategy (deposit policy, loyalty perks, upsells, or family packages).

#### 6.5 Why K-Means Profiles Well Despite Modest Scores vs. Why DBSCAN Struggles — and How to Improve DBSCAN

- **Why K-Means works well despite `0.25–0.37` Silhouette:** Hotel bookings form a **continuous behavioral cloud** rather than density islands separated by empty valleys. K-Means partitions that continuum into clean Voronoi personas (short weekday vs. weekend vs. long-stay vs. advance vs. family vs. high-request) that yield strong commercial differentiation even though adjacent partitions touch at boundaries (keeping Silhouette modest).
- **Why DBSCAN struggles on this feature space:** (1) `TotalGuests`, `WeekendRatio`, and `TotalOfSpecialRequests` create discrete "sheets" under `StandardScaler`, while (2) density varies sharply between dense 2-guest short stays and sparse long-stay/advance/family bookings, trapping any single global `eps` between chaining the dense core and dropping sparse high-revenue bookings into `-1` noise.
- **Concrete ways to improve DBSCAN if exploring further:**
  1. **Transform skewed tails first (`log1p` or `Yeo-Johnson`)** on `LeadTime` and `TotalNights` before scaling so sparse advance/long-stay tails become denser and stop dropping into noise.
  2. **Test `metric="cosine"`** after centering so clusters reflect behavioral profile direction/ratios rather than raw distance from the origin.
  3. **Tighten Optuna structural bounds** (e.g., `3–8` clusters, `< 8%` noise, `< 45%` largest cluster, `>= 3%` smallest) to prevent 12-band fragmentation.
  4. **Smooth discrete gaps or test continuous pricing signals** (when task framing allows `ADR` / `TotalRevenue`).
  5. **Use `sklearn.cluster.HDBSCAN`** (multi-density hierarchical DBSCAN) so sparse family/long-lead clusters can exist alongside dense couple/short-stay clusters without one global `eps`.
  6. **Handle `-1` noise intentionally:** either frame `-1` as an explicit "High-Value Edge-Case / Custom Pricing" segment (`€535` mean revenue) or assign `-1` rows to nearest dense centroids (`kNN` post-assignment) when 100% coverage is required.

### 7. 7-Preprocessor Optuna Benchmark & Top-3 Unscaled Profiling (`42` Runs)

#### 7.1 Experimental Setup (`clustering/optuna_preprocessing_benchmark.py`)

- **Dataset & Features:** `data/cleaned/H2_cleaned3.csv` (`53,273` bookings), `behavioral_num_5` (`LeadTime`, `TotalNights`, `WeekendRatio`, `TotalGuests`, `TotalOfSpecialRequests`).
- **Preprocessors Tested (7 total):**
  - `standard`: `StandardScaler()`
  - `standard_log`: `log1p(clip >= 0)` -> `StandardScaler()`
  - `robust`: `RobustScaler()`
  - `robust_log`: `log1p(clip >= 0)` -> `RobustScaler()`
  - `quantile`: `QuantileTransformer(n_quantiles=1000, output_distribution="normal", random_state=42)`
  - `midrank`: `MidrankQuantileTransformer` (`norm.ppf((cum - count/2) / n)` clipped to `[1e-6, 1-1e-6]`)
  - `clip_yeo_johnson`: `99%` upper-quantile winsorization -> `PowerTransformer(method="yeo-johnson", standardize=True)`
- **Search & Profiling:** Optuna TPE (`seed=42`) searched `pca_components` in `[None, 2, 3, 4]` for both K-Means (`32` trials, `K` in `2..10`) and DBSCAN (`28` trials on a `10,000`-row sample with outlier-safe log-uniform `eps` bounds and `n_jobs=1`, then top `6` distinct candidates re-evaluated on all `53,273` rows with proportionally scaled `min_samples`). The **Top 3** configurations per preprocessor × model (`21` K-Means + `21` DBSCAN = `42` runs) were then profiled on unscaled data via `clustering/profiling.py`. Runtime: `4m 55s` (`295s`).

#### 7.2 Complete 21-Row K-Means Top-3 Summary & Unscaled Profiling (`outputs/clustering/optuna_preproc_kmeans_top3_summary.csv`)

| Preprocessor | Rank | PCA | K | Obj Score | Sil | DB | Smallest–Largest % | Cancel Range (Spread) | ADR Range (Spread) | Rev Range (Spread) | Max Family % | Max Repeat % |
|---|---:|---:|---:|---:|---:|---:|---|---|---|---|---:|---:|
| `standard` | 1 | 2 | 3 | 0.3671 | 0.3671 | 0.9218 | 20.53–49.02% | 22.3–42.4% (`20.1pp`) | €102.5–€136.1 (`€33.6`) | €234–€502 (`€268`) | 31.4% | 5.5% |
| `standard` | 2 | 2 | 8 | 0.3625 | 0.3625 | 0.8617 | 3.66–19.82% | 18.0–55.6% (**`37.6pp`**) | €91.0–€141.4 (`€50.4`) | €156–€869 (`€713`) | 41.2% | 13.1% |
| `standard` | 3 | 2 | 6 | 0.3572 | 0.3572 | 0.8566 | 7.71–22.85% | 17.8–51.8% (`34.0pp`) | €96.5–€149.0 (`€52.6`) | €170–€700 (`€530`) | **49.2%** | 10.3% |
| `standard_log` | 1 | 2 | 7 | 0.3604 | 0.3604 | 0.8225 | 9.39–18.76% | 15.1–44.2% (`29.0pp`) | €93.3–€128.9 (`€35.5`) | €121–€580 (`€460`) | 23.8% | 16.5% |
| `standard_log` | 2 | 2 | 8 | 0.3593 | 0.3593 | 0.8453 | 7.51–17.74% | 14.6–44.0% (`29.4pp`) | €92.7–€136.5 (`€43.8`) | €119–€619 (`€500`) | 35.9% | **16.6%** |
| `standard_log` | 3 | 2 | 6 | 0.3548 | 0.3548 | 0.8200 | 10.65–22.87% | 14.2–44.5% (`30.2pp`) | €95.2–€126.0 (`€30.8`) | €122–€554 (`€432`) | 21.8% | 15.5% |
| `robust` | 1 | 2 | 3 | 0.3733 | 0.3733 | 0.9520 | 17.79–48.80% | 21.8–42.2% (`20.3pp`) | €104.0–€121.4 (`€17.4`) | €229–€674 (`€445`) | 16.6% | 5.0% |
| `robust` | 2 | 2 | 4 | 0.3626 | 0.3626 | 0.9087 | 7.35–40.54% | 20.4–45.0% (`24.5pp`) | €103.8–€129.7 (`€25.8`) | €165–€896 (`€731`) | 24.3% | 7.4% |
| `robust` | 3 | 2 | 8 | 0.3432 | 0.4126 | 0.7725 | **0.61**–23.37% | 17.5–70.9% (`53.3pp`)* | €99.4–€129.4 (`€30.0`) | €151–€1776 (`€1625`)* | 23.4% | 8.5% |
| `robust_log` | 1 | 2 | 3 | 0.4312 | 0.4312 | 0.8275 | 28.45–37.68% | 20.1–44.6% (`24.4pp`) | €107.4–€117.3 (**`€9.8`**) | €150–€443 (`€293`) | 12.5% | 9.2% |
| `robust_log` | 2 | 2 | 4 | 0.4274 | 0.4274 | 0.8353 | 18.37–33.49% | 18.6–44.8% (`26.2pp`) | €102.5–€118.8 (`€16.3`) | €140–€492 (`€353`) | 12.4% | 9.8% |
| `robust_log` | 3 | 2 | 5 | 0.4235 | 0.4235 | 0.7828 | 13.44–28.97% | 17.9–48.0% (`30.1pp`) | €101.3–€118.2 (`€17.0`) | €125–€674 (`€549`) | 12.4% | 11.0% |
| `quantile` | 1 | 2 | 6 | **0.8144** | **0.8144** | **0.2849** | 3.13–25.99% | 18.7–42.2% (`23.5pp`) | €103.4–€116.4 (`€13.0`) | €133–€492 (`€359`) | 12.3% | 6.8% |
| `quantile` | 2 | 2 | 7 | 0.8074 | 0.8074 | 0.2726 | 3.13–25.99% | 18.7–42.4% (`23.7pp`) | €88.3–€116.4 (`€28.1`) | €133–€492 (`€359`) | 12.3% | 10.6% |
| `quantile` | 3 | 2 | 5 | 0.7937 | 0.7937 | 0.2904 | 3.45–29.12% | 20.4–42.2% (`21.8pp`) | €103.4–€116.1 (`€12.7`) | €133–€460 (`€327`) | 12.1% | 6.8% |
| `midrank` | 1 | 2 | 8 | 0.3431 | 0.3431 | 0.8177 | 7.59–18.22% | 13.9–41.7% (`27.8pp`) | €95.0–€135.7 (`€40.7`) | €117–€648 (`€531`) | 33.2% | 16.0% |
| `midrank` | 2 | 2 | 7 | 0.3421 | 0.3421 | 0.8409 | 11.03–19.15% | 14.1–40.9% (`26.8pp`) | €95.0–€132.5 (`€37.4`) | €123–€622 (`€499`) | 29.6% | 15.7% |
| `midrank` | 3 | 2 | 9 | 0.3418 | 0.3418 | 0.8368 | 6.77–16.31% | 13.4–43.2% (`29.8pp`) | €94.0–€138.0 (`€44.0`) | €115–€668 (`€553`) | 34.1% | 16.5% |
| `clip_yeo_johnson` | 1 | 2 | 7 | **0.3824** | **0.3824** | **0.7971** | **9.82–19.66%** | 18.0–44.4% (`26.4pp`) | €93.7–€129.6 (`€35.9`) | €125–€572 (`€447`) | 24.8% | 14.7% |
| `clip_yeo_johnson` | 2 | 2 | 6 | 0.3744 | 0.3744 | 0.8112 | 11.13–22.95% | 17.5–44.6% (`27.1pp`) | €95.6–€126.1 (`€30.5`) | €126–€550 (`€424`) | 21.7% | 14.3% |
| `clip_yeo_johnson` | 3 | 2 | 8 | 0.3682 | 0.3682 | 0.8082 | 9.61–17.45% | 16.0–44.2% (`28.2pp`) | €93.0–€130.4 (`€37.5`) | €116–€646 (`€530`) | 26.2% | 15.8% |

*\*`robust` `#3` achieves high spread only via a `0.61%` extreme outlier cluster (`70.9%` cancel, `€1,776` revenue).*

#### 7.3 Complete 21-Row DBSCAN Top-3 Summary & Unscaled Profiling (`outputs/clustering/optuna_preproc_dbscan_top3_summary.csv`)

| Preprocessor | Rank | PCA | `eps` | `min_samples` (`full / 10k`) | Clusters | Noise % | Obj Score | Sil | DB | Smallest–Largest % | Cancel Spread | ADR Spread | Rev Spread | Noise Avg Rev |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|---:|---:|
| `standard` | 1 | 3 | 0.4231 | 501 / 94 | 12 | 17.98% | 0.1814 | 0.3038 | 1.1564 | 1.21–16.36% | 23.8pp | €60.9 | €390 | €507 |
| `standard` | 2 | 3 | 0.4471 | 469 / 88 | 11 | 15.66% | 0.1521 | 0.2230 | 1.1255 | 1.22–27.41% | 22.7pp | €60.2 | €395 | €515 |
| `standard` | 3 | 3 | 0.4458 | 559 / 105 | 11 | 19.78% | 0.1517 | 0.3119 | 1.1624 | 1.20–16.30% | 19.7pp | €41.8 | €389 | €490 |
| `standard_log` | 1 | 3 | 0.4224 | 133 / 25 | 5 | 2.72% | 0.2004 | 0.2393 | 1.2594 | 5.75–48.97% | 16.8pp | €32.5 | €292 | €451 |
| `standard_log` | 2 | 3 | 0.4455 | 85 / 16 | 5 | 1.47% | 0.1946 | 0.2342 | 1.2641 | 5.76–49.85% | 16.8pp | €32.8 | €293 | €461 |
| `standard_log` | 3 | 3 | 0.4231 | 69 / 13 | 5 | 1.42% | 0.1922 | 0.2318 | 1.2646 | 5.76–49.91% | 16.8pp | €32.8 | €293 | €462 |
| `robust` | 1 | 2 | 0.1941 | 522 / 98 | 4 | 17.70% | -0.2504 | 0.1018 | 0.6818 | 0.97–72.34% | 21.5pp | €33.6 | €273 | €612 |
| `robust` | 2 | 3 | 0.4376 | 613 / 115 | 2 | 21.42% | -0.3056 | 0.1494 | 1.0497 | 2.62–75.95% | 7.4pp | €6.2 | €236 | €567 |
| `robust` | 3 | 3 | 0.3672 | 634 / 119 | 5 | 32.19% | -0.3579 | 0.0601 | 0.8727 | 1.23–61.80% | 17.5pp | €24.3 | €289 | €495 |
| `robust_log` | 1 | 2 | 0.1772 | 543 / 102 | 2 | 8.89% | 0.3134 | 0.3593 | 1.3065 | 42.79–48.32% | 15.6pp | **€9.0** | **€53** | €474 |
| `robust_log` | 2 | 2 | 0.1732 | 501 / 94 | 2 | 8.50% | 0.3118 | 0.3577 | 1.3058 | 43.15–48.35% | 15.6pp | €9.1 | €52 | €479 |
| `robust_log` | 3 | 2 | 0.1715 | 506 / 95 | 2 | 8.86% | 0.3092 | 0.3553 | 1.3074 | 42.81–48.32% | 15.6pp | €9.1 | €52 | €475 |
| `quantile` | 1 | 2 | 0.0400 | 144 / 27 | 39 | 35.22% | -1.0000 | 0.5171 | 0.5744 | 0.27–8.23% | 53.8pp | €59.8 | €519 | €441 |
| `quantile` | 2 | 2 | 0.0312 | 623 / 117 | 3 | **95.27%** | -1.0000 | 0.7685 | 0.3747 | 1.40–1.94% | 30.1pp | €10.7 | €216 | €360 |
| `quantile` | 3 | None | 0.1283 | 362 / 68 | 2 | **98.34%** | -1.0000 | 1.0000 | 0.0000 | 0.78–0.87% | 4.7pp | €12.8 | €13 | €356 |
| `midrank` | 1 | 3 | 0.4456 | 559 / 105 | 2 | 24.17% | -0.1151 | 0.3233 | 0.6955 | 3.08–72.75% | 16.9pp | €18.0 | €265 | €369 |
| `midrank` | 2 | 3 | 0.3928 | 581 / 109 | 5 | 35.35% | -0.2998 | 0.1866 | 1.5292 | 2.81–29.15% | 25.5pp | €24.3 | €332 | €356 |
| `midrank` | 3 | 4 | 0.6246 | 618 / 116 | 6 | 35.64% | -0.3166 | 0.1731 | 1.3530 | 1.52–26.11% | 20.3pp | €19.8 | €401 | €366 |
| `clip_yeo_johnson` | 1 | 3 | 0.4308 | 75 / 14 | **9** | **0.96%** | 0.1147 | 0.1704 | 1.3715 | **3.20–38.43%** | **24.5pp** | **€45.5** | **€436** | €279 |
| `clip_yeo_johnson` | 2 | 3 | 0.4263 | 96 / 18 | 9 | 1.21% | 0.1074 | 0.1631 | 1.3709 | 3.19–38.40% | 24.5pp | €45.2 | €434 | €352 |
| `clip_yeo_johnson` | 3 | 3 | 0.4241 | 53 / 10 | 10 | 0.66% | 0.0123 | 0.1493 | 1.2822 | 0.11–38.45% | 42.6pp | €134.3 | €527 | €281 |

#### 7.4 Key Findings From the 42 Optuna + Profiling Runs

- **`quantile` (`0.8144` Sil) caught as a synthetic grid trap:** Cluster profiles show `quantile` (`PCA=2, K=6`) merely builds a `3 (WeekendRatio = 0.0 / 0.4 / 1.0) × 2 (Requests = 0 vs >0)` table caused by tied zeros jumping to `-5.199` normal quantiles, yielding weak ADR (`€13.0`) and family (`12.3%`) separation for K-Means and `35%–98%` noise collapse on DBSCAN (`obj = -1.0000`).
- **`robust` and `robust_log` distort `TotalGuests`:** Because median=`2` and IQR=`0` on `TotalGuests`, `RobustScaler` leaves `scale=1.0`, letting skewed `TotalNights` (`robust` `#3`: `0.61%` outlier cluster) or `Requests=0` vs `>0` (`robust_log` DBSCAN: `2` clusters, `€9.0` ADR spread) dominate.
- **`clip_yeo_johnson` breakthrough for DBSCAN:** Compressing skewed `LeadTime` and `TotalNights` tails drops DBSCAN noise from `18.0%` (`standard`, `€507` lost high-revenue bookings) down to **`0.96%`**, forms **9 well-balanced clusters (`3.20%–38.43%`)** with no 72–93% single-blob chaining, and achieves `24.5pp` cancel spread (`19.8%–44.3%`) and `€45.5` ADR spread (`€88.6–€134.1`).
- **Best genuine K-Means preprocessors:** **`clip_yeo_johnson` (`PCA=2, K=7`)** achieves the cleanest balanced geometry (`0.3824` Sil, `0.7971` DB, `9.82%–19.66%` sizes); **`standard` (`PCA=2, K=8` / `K=6`)** and **`midrank` (`PCA=2, K=8`)** yield the sharpest held-out business spreads (`34–38pp` cancel, `€41–€53` ADR, `33%–49%` family peaks).

---

### 8. Surrogate Decision Tree Comparison Across All `42` Runs (`clustering/decision_tree_benchmark.py`)

#### 8.1 Setup & Purpose

Every one of the `42` Top-3 runs (`21` K-Means + `21` DBSCAN) was evaluated with `evaluate_surrogate_tree` (`min_samples_leaf=25`, stratified 80/20 split) on raw unscaled `behavioral_num_5` inputs at `max_depth=6` and `max_depth=10` (`48.9s` total runtime). This tests (1) whether surrogate rules generalize without overfitting, (2) whether clusters depend on all features or degenerate onto 1–2 columns, and (3) whether a Decision Tree can supply fast `.predict()` inference for DBSCAN.

#### 8.2 Complete 21-Row K-Means Surrogate Tree Results (`outputs/clustering/decision_tree_kmeans_top3_eval.csv`)

| Preprocessor | Rank | K | D6 Leaves | D6 Test Acc | D6 Macro-F1 | D6 Gap | D10 Leaves | D10 Test Acc | D10 Macro-F1 | D10 Gap | Top-1 Feature (Imp) | Top-2 Feature (Imp) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|
| `standard` | 1 | 3 | 52 | 0.9287 | 0.9270 | -0.0012 | 185 | 0.9789 | 0.9761 | +0.0017 | `LeadTime` (`0.3149`) | `TotalOfSpecialRequests` (`0.2989`) |
| `standard` | 2 | 8 | 61 | 0.7915 | 0.7723 | +0.0042 | 310 | 0.9435 | 0.9305 | +0.0054 | `TotalGuests` (`0.2864`) | `LeadTime` (`0.2131`) |
| `standard` | 3 | 6 | 58 | 0.8346 | 0.8201 | +0.0023 | 257 | 0.9481 | 0.9425 | +0.0053 | `TotalOfSpecialRequests` (`0.2993`) | `TotalGuests` (`0.2362`) |
| `standard_log` | 1 | 7 | 64 | 0.8609 | 0.8662 | +0.0037 | 296 | 0.9542 | 0.9551 | +0.0035 | `TotalOfSpecialRequests` (`0.2657`) | `LeadTime` (`0.2543`) |
| `standard_log` | 2 | 8 | 64 | 0.8497 | 0.8521 | +0.0031 | 313 | 0.9550 | 0.9554 | +0.0053 | `TotalGuests` (`0.2728`) | `TotalOfSpecialRequests` (`0.2620`) |
| `standard_log` | 3 | 6 | 64 | 0.8629 | 0.8686 | +0.0059 | 264 | 0.9613 | 0.9620 | +0.0027 | `TotalOfSpecialRequests` (`0.2827`) | `LeadTime` (`0.2470`) |
| `robust` | 1 | 3 | 45 | 0.9771 | 0.9739 | +0.0004 | 96 | 0.9911 | 0.9891 | +0.0006 | `TotalOfSpecialRequests` (`0.4288`) | `TotalNights` (`0.3961`) |
| `robust` | 2 | 4 | 44 | 0.9559 | 0.9539 | +0.0024 | 114 | 0.9886 | 0.9849 | +0.0011 | `TotalNights` (`0.5127`) | `TotalOfSpecialRequests` (`0.3519`) |
| `robust` | 3 | 8 | 58 | 0.9569 | 0.9536 | -0.0003 | 160 | 0.9843 | 0.9767 | +0.0005 | `TotalNights` (`0.4829`) | `TotalOfSpecialRequests` (`0.3613`) |
| `robust_log` | 1 | 3 | 44 | 0.9844 | 0.9837 | +0.0014 | 79 | 0.9922 | 0.9920 | +0.0014 | `TotalNights` (`0.4497`) | `TotalOfSpecialRequests` (`0.4121`) |
| `robust_log` | 2 | 4 | 45 | 0.9836 | 0.9823 | -0.0002 | 94 | 0.9920 | 0.9913 | +0.0008 | `TotalNights` (`0.4416`) | `TotalOfSpecialRequests` (`0.3658`) |
| `robust_log` | 3 | 5 | 53 | 0.9630 | 0.9608 | +0.0026 | 150 | 0.9882 | 0.9877 | +0.0028 | `TotalNights` (`0.4869`) | `TotalOfSpecialRequests` (`0.2934`) |
| `quantile` | 1 | 6 | **6** | **1.0000** | **1.0000** | 0.0000 | 6 | 1.0000 | 1.0000 | 0.0000 | `WeekendRatio` (`0.7155`) | `TotalOfSpecialRequests` (`0.2845`) |
| `quantile` | 2 | 7 | **7** | **1.0000** | **1.0000** | 0.0000 | 7 | 1.0000 | 1.0000 | 0.0000 | `WeekendRatio` (`0.6318`) | `TotalOfSpecialRequests` (`0.2507`) |
| `quantile` | 3 | 5 | **5** | **1.0000** | **1.0000** | 0.0000 | 5 | 1.0000 | 1.0000 | 0.0000 | `WeekendRatio` (`0.6887`) | `TotalOfSpecialRequests` (`0.3113`) |
| `midrank` | 1 | 8 | 63 | 0.7387 | 0.7404 | +0.0020 | 375 | 0.9184 | 0.9197 | +0.0077 | `LeadTime` (`0.3206`) | `TotalNights` (`0.2052`) |
| `midrank` | 2 | 7 | 63 | 0.7764 | 0.7766 | +0.0050 | 364 | 0.9388 | 0.9401 | +0.0059 | `LeadTime` (`0.3166`) | `TotalNights` (`0.2106`) |
| `midrank` | 3 | 9 | 63 | 0.7224 | 0.7286 | +0.0051 | 390 | 0.9148 | 0.9157 | +0.0097 | `LeadTime` (`0.3002`) | `TotalGuests` (`0.2017`) |
| `clip_yeo_johnson` | 1 | 7 | 63 | 0.8829 | 0.8819 | +0.0006 | 271 | 0.9626 | 0.9635 | +0.0056 | `LeadTime` (`0.2634`) | `TotalOfSpecialRequests` (`0.2468`) |
| `clip_yeo_johnson` | 2 | 6 | 63 | 0.8985 | 0.9001 | +0.0003 | 249 | 0.9716 | 0.9727 | +0.0027 | `TotalOfSpecialRequests` (`0.2754`) | `LeadTime` (`0.2329`) |
| `clip_yeo_johnson` | 3 | 8 | 64 | 0.8466 | 0.8514 | +0.0019 | 280 | 0.9506 | 0.9525 | +0.0050 | `TotalGuests` (`0.2360`) | `TotalOfSpecialRequests` (`0.2304`) |

#### 8.3 Complete 21-Row DBSCAN Surrogate Tree Results (`outputs/clustering/decision_tree_dbscan_top3_eval.csv`)

| Preprocessor | Rank | Clusters | Noise % | D6 Leaves | D6 Test Acc | D6 Macro-F1 | D6 Gap | D10 Leaves | D10 Test Acc | D10 Macro-F1 | D10 Gap | Top-1 Feature (Imp) | Top-2 Feature (Imp) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|
| `standard` | 1 | 12 | 17.98% | 57 | 0.9230 | 0.8987 | +0.0029 | 197 | 0.9758 | 0.9708 | +0.0030 | `TotalGuests` (`0.4500`) | `TotalOfSpecialRequests` (`0.2486`) |
| `standard` | 2 | 11 | 15.66% | 58 | 0.9391 | 0.9203 | +0.0027 | 179 | 0.9763 | 0.9675 | +0.0023 | `TotalGuests` (`0.4418`) | `WeekendRatio` (`0.2872`) |
| `standard` | 3 | 11 | 19.78% | 53 | 0.9295 | 0.9112 | +0.0010 | 176 | 0.9776 | 0.9762 | +0.0018 | `TotalGuests` (`0.4615`) | `TotalOfSpecialRequests` (`0.2514`) |
| `standard_log` | 1 | 5 | 2.72% | 43 | 0.9815 | 0.9308 | +0.0011 | 103 | 0.9889 | 0.9583 | +0.0002 | `WeekendRatio` (`0.4206`) | `TotalGuests` (`0.2969`) |
| `standard_log` | 2 | 5 | 1.47% | 37 | 0.9920 | 0.9366 | 0.0000 | 79 | 0.9926 | 0.9459 | +0.0002 | `WeekendRatio` (`0.4298`) | `TotalGuests` (`0.2992`) |
| `standard_log` | 3 | 5 | 1.42% | 39 | 0.9915 | 0.9351 | +0.0004 | 82 | 0.9918 | 0.9424 | +0.0008 | `WeekendRatio` (`0.4314`) | `TotalGuests` (`0.2994`) |
| `robust` | 1 | 4 | 17.70% | 29 | 0.9480 | 0.7237 | +0.0016 | 93 | 0.9935 | 0.9883 | -0.0008 | `TotalOfSpecialRequests` (`0.5060`) | `TotalNights` (`0.3890`) |
| `robust` | 2 | 2 | 21.42% | 33 | 0.9733 | 0.9695 | +0.0034 | 89 | 0.9857 | 0.9845 | +0.0036 | `TotalNights` (`0.4972`) | `LeadTime` (`0.2459`) |
| `robust` | 3 | 5 | 32.19% | 40 | 0.9522 | 0.8943 | -0.0016 | 125 | 0.9897 | 0.9846 | -0.0002 | `TotalNights` (`0.4003`) | `TotalOfSpecialRequests` (`0.3031`) |
| `robust_log` | 1 | 2 | 8.89% | 36 | 0.9847 | 0.9630 | -0.0023 | 66 | 0.9944 | 0.9873 | +0.0004 | **`TotalOfSpecialRequests` (`0.8604`)** | `TotalNights` (`0.1264`) |
| `robust_log` | 2 | 2 | 8.50% | 36 | 0.9855 | 0.9642 | -0.0008 | 67 | 0.9942 | 0.9864 | -0.0002 | **`TotalOfSpecialRequests` (`0.8612`)** | `TotalNights` (`0.1190`) |
| `robust_log` | 3 | 2 | 8.86% | 37 | 0.9846 | 0.9629 | -0.0021 | 68 | 0.9943 | 0.9870 | +0.0003 | **`TotalOfSpecialRequests` (`0.8623`)** | `TotalNights` (`0.1252`) |
| `quantile` | 1 | 39 | 35.22% | 40 | 0.7288 | 0.4496 | +0.0016 | 174 | 0.9696 | 0.9343 | +0.0035 | `TotalGuests` (`0.3487`) | `TotalOfSpecialRequests` (`0.2827`) |
| `quantile` | 2 | 3 | 95.27% | 10 | 0.9706 | 0.6569 | +0.0011 | 25 | 0.9998 | 0.9988 | -0.0002 | `LeadTime` (`0.4819`) | `TotalNights` (`0.2627`) |
| `quantile` | 3 | 2 | 98.34% | 8 | 0.9982 | 0.9659 | +0.0005 | 9 | 0.9992 | 0.9847 | +0.0003 | `TotalGuests` (`0.2573`) | `LeadTime` (`0.2427`) |
| `midrank` | 1 | 2 | 24.17% | 42 | 0.9455 | 0.9469 | +0.0012 | 111 | 0.9740 | 0.9752 | +0.0026 | `TotalGuests` (`0.3592`) | `TotalOfSpecialRequests` (`0.3577`) |
| `midrank` | 2 | 5 | 35.35% | 44 | 0.9231 | 0.9332 | -0.0031 | 160 | 0.9702 | 0.9818 | +0.0008 | `TotalGuests` (`0.4015`) | `TotalOfSpecialRequests` (`0.2190`) |
| `midrank` | 3 | 6 | 35.64% | 47 | 0.9042 | 0.9035 | +0.0006 | 167 | 0.9672 | 0.9686 | +0.0019 | `WeekendRatio` (`0.3009`) | `TotalNights` (`0.2767`) |
| `clip_yeo_johnson` | 1 | **9** | **0.96%** | **45** | **0.9944** | **0.9613** | +0.0008 | 75 | 0.9942 | 0.9625 | +0.0010 | `TotalOfSpecialRequests` (`0.3587`) | `TotalGuests` (`0.3436`) |
| `clip_yeo_johnson` | 2 | 9 | 1.21% | 47 | 0.9940 | 0.9649 | -0.0002 | 91 | 0.9940 | 0.9668 | +0.0001 | `TotalOfSpecialRequests` (`0.3563`) | `TotalGuests` (`0.3453`) |
| `clip_yeo_johnson` | 3 | 10 | 0.66% | 44 | 0.9959 | 0.9517 | +0.0002 | 67 | 0.9961 | 0.9618 | +0.0002 | `TotalOfSpecialRequests` (`0.3581`) | `TotalGuests` (`0.3449`) |

#### 8.4 Preprocessor Mean Fidelity & Diagnostic Conclusions

| Preprocessor | K-Means Avg D6 Acc / F1 | K-Means Avg D10 Acc / F1 | DBSCAN Avg D6 Acc / F1 | DBSCAN Avg D10 Acc / F1 |
|---|---:|---:|---:|---:|
| `standard` | 0.8516 / 0.8398 | 0.9568 / 0.9497 | 0.9305 / 0.9101 | 0.9766 / 0.9715 |
| `standard_log` | 0.8578 / 0.8623 | 0.9568 / 0.9575 | 0.9883 / 0.9342 | 0.9911 / 0.9489 |
| `robust` | 0.9633 / 0.9605 | 0.9880 / 0.9836 | 0.9578 / 0.8625 | 0.9896 / 0.9858 |
| `robust_log` | 0.9770 / 0.9756 | 0.9908 / 0.9903 | 0.9849 / 0.9634 | 0.9943 / 0.9869 |
| `quantile` | 1.0000 / 1.0000 | 1.0000 / 1.0000 | 0.8992 / 0.6908 | 0.9895 / 0.9726 |
| `midrank` | 0.7458 / 0.7485 | 0.9240 / 0.9252 | 0.9243 / 0.9279 | 0.9705 / 0.9752 |
| `clip_yeo_johnson` | 0.8760 / 0.8778 | 0.9616 / 0.9629 | **0.9948** / 0.9593 | 0.9948 / 0.9637 |

- **Zero overfitting across all 42 trees:** With `min_samples_leaf=25`, `train - test` accuracy gaps stayed between `-0.0031` and `+0.0059` at depth `6` and `<= +0.0097` at depth `10`.
- **Surrogate trees serve as a structural diagnostic:** Requiring only `6`, `7`, and `5` leaves (`1` per cluster) to achieve `100.00%` holdout accuracy proves `quantile` K-Means only learned an axis-aligned 2-feature grid (`WeekendRatio` + `TotalOfSpecialRequests`); likewise `86.0%–86.2%` `TotalOfSpecialRequests` importance confirms `robust_log` DBSCAN only splits `Requests == 0` vs `> 0`.
- **Genuine diagonal PCA clustering requires depth 8–10:** Multi-feature runs (`standard`, `standard_log`, `clip_yeo_johnson`, `midrank`) balance feature importances across `LeadTime`, `TotalGuests`, `TotalOfSpecialRequests`, `TotalNights`, and `WeekendRatio`, reaching `85%–90%` at depth `6` (`72%–78%` for curved `midrank`) and `91.5%–97.3%` at depth `10`.
- **Fast `.predict()` for DBSCAN:** On the winning `clip_yeo_johnson` DBSCAN (`PCA=3`, 9 clusters, `0.96%` noise), a shallow **depth-6 surrogate tree (`45` leaves)** replicates DBSCAN labels on unseen data at **`99.44%` accuracy (`0.9613` macro-F1)** with almost zero overfitting (`+0.0008`).

### 9. Multi-Feature-Set Optuna Benchmark (`no_requests_4` & `with_adr_5`, `84` Additional Runs)

#### 9.1 `no_requests_4` (`LeadTime`, `TotalNights`, `WeekendRatio`, `TotalGuests`, PCA `[None, 2, 3]`)

Run via `python -m clustering.optuna_featureset_benchmark --feature-set no_requests_4` (`5m 8s`, saved to `../outputs/clustering/optuna_no_requests_4_*_top3_*.csv`). Top-1 per preprocessor:

| Preprocessor | KM `#1` `(PCA, K)` | KM Sil / DB | KM Cancel / ADR / Rev Spread | KM Tree (`D6`/`D10`) | DB `#1` `(PCA, eps, min)` | DB `K` / Noise % | DB Sil / Cancel / ADR Spread | DB Tree (`D6`) |
|---|---|---|---|---|---|---|---|---|
| `standard` | **`(2, 8)`** | `0.4369` / `0.7736` | **`30.2pp`** / `€29.2` / **`€696`** | `86.6%` / `97.0%` | `(2, 0.1796, 474)` | `6` / `15.01%` | `0.2919` / `18.4pp` / `€18.3` | `94.7%` |
| `standard_log` | `(2, 4)` | `0.4647` / `0.7265` | `19.7pp` / `€17.7` / `€370` | `96.3%` / `99.3%` | `(2, 0.1999, 437)` | `3` / `18.51%` | `0.4170` / `26.8pp` / `€27.5` | `96.2%` |
| `robust` | `(2, 3)` | `0.4204` / `0.9019` | `15.6pp` / `€7.8` / `€487` | `97.6%` / `99.3%` | `(3, 0.4164, 357)` | `9` / `14.30%` | `0.2271` / `16.6pp` / `€54.8` | `98.4%` |
| `robust_log` | `(2, 5)` | `0.3760` / `0.8205` | `27.3pp` / `€11.3` / `€611` | `99.3%` / `99.5%` | `(2, 0.1725, 469)` | `6` / `16.78%` | `0.2059` / `30.7pp` / `€13.2` | `99.3%` |
| `quantile` | `(2, 6)` | `0.8392` / `0.2056` | `15.5pp` / `€27.2` / `€374` | **`100.0%` (`6` leaves)** | `(2, 0.0888, 378)` | `11` / `25.75%` | `0.6440` / `27.7pp` / `€61.8` | `96.0%` |
| `midrank` | `(2, 4)` | `0.4263` / `0.7829` | `20.2pp` / `€12.3` / `€381` | `96.6%` / `98.8%` | `(2, 0.1769, 410)` | `9` / `15.48%` | `0.1118` / `27.0pp` / `€30.6` | `94.0%` |
| `clip_yeo_johnson` | `(2, 4)` | `0.4537` / `0.7287` | `19.6pp` / `€19.1` / `€368` | `97.5%` / `99.4%` | `(2, 0.2062, 463)` | `4` / `22.58%` | `0.4290` / `21.2pp` / `€19.3` | `95.5%` |

- **Findings:** Removing `TotalOfSpecialRequests` raises K-Means Silhouette (`standard PCA=2, K=8` reaches `0.4369` with `30.2pp` cancel and `€696` revenue spread), yet `quantile` still collapses to a `6`-leaf (`100.0%` tree acc) `WeekendRatio × TotalGuests` grid (`15.5pp` cancel). Every DBSCAN run degrades severely without `TotalOfSpecialRequests` (`12.01%–26.63%` noise across all 21 runs; `clip_yeo_johnson` worsens from `0.96%` to `22.58%` noise).

#### 9.2 `with_adr_5` (`LeadTime`, `TotalNights`, `WeekendRatio`, `TotalGuests`, `ADR`, PCA `[None, 2, 3, 4]`)

Run via `python -m clustering.optuna_featureset_benchmark --feature-set with_adr_5` (`9m 11s`, saved to `../outputs/clustering/optuna_with_adr_5_*_top3_*.csv`). Here `ADR` is a clustering input while `IsCanceled`, `HasFamily`, `IsRepeatedGuest`, and `TotalOfSpecialRequests` are held-out. Top-1 per preprocessor:

| Preprocessor | KM `#1` `(PCA, K)` | KM Sil / DB | KM Cancel / ADR / Rev Spread | KM Tree (`D6`/`D10`) | DB `#1` `(PCA, eps, min)` | DB `K` / Noise % | DB Sil / Cancel / ADR Spread | DB Tree (`D6`) |
|---|---|---|---|---|---|---|---|---|
| `standard` | `(2, 3)` *(K=6 `#3`)* | `0.3884` / `0.8876` | `14.6pp` / `€70.2` / `€294` *(K=6: `29.1pp` / `69.0%` fam)* | `95.0%` / `97.8%` | `(3, 0.5298, 501)` | `3` / `14.41%` | `0.3165` / `8.7pp` / `€6.2` | `95.3%` |
| `standard_log` | `(2, 3)` *(K=6 `#2`)* | `0.3918` / `0.9086` | `19.5pp` / `€41.9` / `€330` *(K=6: `30.9pp`)* | `95.6%` / `97.7%` | `(4, 0.6586, 538)` | `6` / `13.22%` | `0.2879` / `16.5pp` / `€51.9` | `97.9%` |
| `robust` | `(2, 3)` | `0.3798` / `0.8952` | `11.2pp` / `€72.5` / `€383` | `97.2%` / `98.2%` | `(None, 0.8100, 218)` | `6` / `6.09%` | `0.1241` / `17.8pp` / `€105.1` | `98.2%` |
| `robust_log` | `(2, 4)` | `0.3573` / `0.7751` | `26.6pp` / `€147.9`* / `€543` | `96.4%` / `97.8%` | `(3, 0.4080, 581)` | `2` / `16.08%` | `0.3757` / `11.0pp` / `€6.1` | `96.2%` |
| `quantile` | `(2, 6)` | `0.8185` / `0.2320` | `15.5pp` / `€28.7` / `€374` | **`100.0%` (`8` leaves)** | `(3, 0.4467, 362)` | `9` / `10.58%` | `0.5910` / `31.7pp` / `€46.8` | `98.3%` |
| `midrank` | `(2, 3)` | `0.3518` / `0.9317` | `17.5pp` / `€65.1` / `€344` | `92.8%` / `96.1%` | `(None, 1.0096, 517)` | `3` / `11.02%` | `0.1511` / `17.7pp` / `€58.7` | `96.3%` |
| `clip_yeo_johnson` | `(2, 3)` *(K=8 `#3`)* | `0.3816` / `0.9127` | `15.9pp` / `€69.1` / `€363` *(K=8: `31.1pp` / `53.8%` fam)* | `93.6%` / `97.4%` | `(4, 0.7618, 485)` | `3` / `12.67%` | `0.2920` / `15.5pp` / `€6.7` | `95.3%` |

*\*`953` bookings have `ADR = 0.0` in `H2_cleaned3.csv`; `log1p` scalers (`standard_log` `#2/#3`, `robust_log` `#1–#3`) isolate those `~1.9%` zero-ADR complimentary stays (`ADR mean €0.4–€8.2`, `30%–32%` repeat).*

- **Findings:** `with_adr_5` strengthens family/corporate price tiers (`standard K=6` reaches `69.0%` family; `clip_yeo_johnson K=8` hits `53.8%` family and `22.5%` repeat), though `quantile` ignores `ADR` (`<0.003` importance, `8` leaves, `100.0%` acc) and continuous `ADR` weakens DBSCAN (`standard` & `clip_yeo_johnson` revert to 3 `WeekendRatio` clusters with `€6–€7` ADR spreads; best `with_adr_5` DBSCANs are `quantile PCA=3` at `10.58%` noise and `standard_log PCA=4` at `13.22%` noise).

#### 9.3 Overall Feature-Set & Scaler Rankings (Across All `126` Optuna Runs)

- **Best for K-Means only:** `#1 behavioral_num_5 + standard` (`PCA=2, K=7/8` — strongest real held-out separation), `#2 behavioral_num_5 + clip_yeo_johnson` (`PCA=2, K=7` — cleanest geometry & balance), `#3 no_requests_4 + standard` (`PCA=2, K=8` — `Sil 0.4369`).
- **Best for DBSCAN only:** `#1 behavioral_num_5 + clip_yeo_johnson` (`PCA=3`, `9` clusters, `0.96%` noise), `#2 behavioral_num_5 + standard_log` (`PCA=3`, `5` clusters, `2.72%` noise), `#3 with_adr_5 + quantile` / `standard_log` (`10.6%–13.2%` noise).
- **Best Shared Pipeline (K-Means + DBSCAN together):** **`#1 behavioral_num_5 + clip_yeo_johnson`**, `#2 behavioral_num_5 + standard_log`, `#3 behavioral_num_5 + standard`.

---

### 10. PCA Variance Retention, `PCA=3` vs `PCA=4` vs `No PCA`, and Visual Diagnostics (`clustering/plot_pca3_clusters.py`)

#### 10.1 Why `PCA=2` Retains `47.5% – 54.0%` on `behavioral_num_5`

Measured correlation among the 5 `clip_yeo_johnson` behavioral inputs is intentionally low (`max |r| = 0.342` between `LeadTime` and `TotalNights`; `TotalNights` vs `WeekendRatio` = `0.258`; `TotalOfSpecialRequests` vs others = `0.009–0.173`). Because each feature adds non-redundant variance, `PCA=2` captures `47.5%` (`standard`) or `54.0%` (`clip_yeo_johnson` / `+6.5pp` from tail compression), rising to **`72.52%` at `PCA=3`** and **`87.92%` at `PCA=4`**.

#### 10.2 `PCA=2` vs `PCA=3` vs `PCA=4` vs `No PCA` Head-to-Head (`behavioral_num_5`)

| Config | PCA (Var %) | Params | Clusters / Noise | Sil | DB | Min–Max % | Cancel Spread | ADR Spread | Rev Spread | Max Family / Repeat | Tree (`D6`/`D10`) |
|---|---:|---|---:|---:|---:|---|---:|---:|---:|---|---|
| `standard` KM (`main.py`) | `2` (`47.5%`) | `K=7` | `7` / `0%` | 0.3576 | 0.8541 | 8.2–21.4% | 33.2pp | €48.4 | €483 | 42.0% / 11.7% | 82.0% / 95.3% |
| `standard` KM | `None` (`100%`) | `K=6` | `6` / `0%` | 0.2518 | 1.2234 | 10.6–34.6% | 25.8pp | €60.5 | €508 | 55.6% / 5.7% | — |
| `clip_yeo_johnson` KM | `2` (`54.0%`) | `K=7` | `7` / `0%` | **0.3824** | **0.7971** | 9.8–19.7% | 26.4pp | €35.9 | €447 | 24.8% / 14.7% | 88.3% / 96.3% |
| `clip_yeo_johnson` KM | `3` (`72.5%`) | `K=6` / `K=7` | `6–7` / `0%` | `0.3669` / `0.3601` | `0.9075` / `0.8922` | **9.8–18.7%** (`K=7`) | `32.3pp` / `32.2pp` | €27.6 / €27.8 | €364 / €446 | 22.7% / 14.3% | 94.3% / 98.1% (`K=6`) |
| `clip_yeo_johnson` DBSCAN | `3` (`72.5%`) | `eps=0.4308, min=75` | `9` / **`0.96%`** | 0.1704 | 1.3715 | 3.2–38.4% | 24.5pp | €45.5 | €436 | 28.1% / 13.5% | **99.4% / 99.4%** |
| `clip_yeo_johnson` KM | `4` (`87.9%`) | `K=7` / `K=10` | `7`–`10` / `0%` | `0.3218` / `0.3246` | `1.1067` / `1.0412` | 5.3–16.8% (`K=10`) | **36.6pp** (`K=10`) | **€75.3** (`K=10`) | **€514** (`K=10`) | **59.9% / 17.7%** | 94.6% / 98.2% |
| `clip_yeo_johnson` DBSCAN | `4` (`87.9%`) | `eps=1.05, min=100` | `6` / `0.02%` | 0.2320 | 1.7923 | 6.5–33.7% | 37.0pp | €68.2 | €295 | 53.1% / 17.8% | **99.98%*** |
| `clip_yeo_johnson` KM | `None` (`100%`) | `K=7` | `7` / `0%` | 0.2612 | 1.2912 | 8.2–23.0% | 35.4pp | €26.8 | €376 | 15.4% / 14.8% | — |

*\*4D DBSCAN (`eps=1.05, min=100`) achieves high spreads only by collapsing into a `3 × 2` grid of `PartySize (1 / 2 / 3+) × SpecialRequests (0 vs >=1)` (constant `LeadTime ~83–90d`, `TotalNights ~3.2–3.4`, `Wknd ~0.25–0.27`), whereas `PCA=3` DBSCAN (`eps=0.4308, min=75`) preserves stay/weekend/horizon distinctions.*

- **Conclusion:** Keeping `No PCA` is worse overall (DBSCAN chains/slices on raw integers, K-Means Silhouette drops without improving business balance). **`PCA=3` (`72.52%`)** is the best shared dimensionality for K-Means (`K=6/7`) and DBSCAN together; **`PCA=4` (`87.92%`)** with `K=10` is strongest for K-Means family/risk resolution (`59.9%` family share) when fitted in 4D and projected onto 3D PCA views for plotting.

#### 10.3 Exact Per-Feature Variance Kept: `PCA=3` vs `PCA=4` (`clip_yeo_johnson`)

Saved to `../outputs/clustering/pca3_clip_yeo_johnson_feature_variance.csv` and `../outputs/clustering/pca4_clip_yeo_johnson_feature_variance.csv`:

| Feature | `PC1` Var | `PC2` Var | `PC3` Var | `PCA=3` Total Kept (`Lost`) | `PC4` Var | `PCA=4` Total Kept (`Lost`) | Loadings (`PC1`, `PC2`, `PC3`, `PC4`) |
|---|---:|---:|---:|---:|---:|---:|---|
| `WeekendRatio` | 19.78% | 27.40% | 40.95% | **88.13%** (`11.87%`) | 3.62% | 91.74% (`8.26%`) | `+0.350, -0.502, +0.664, +0.217` |
| `TotalOfSpecialRequests` | 8.04% | 50.36% | 24.74% | **83.14%** (`16.86%`) | 16.65% | 99.79% (`0.21%`) | `+0.223, +0.681, +0.516, -0.465` |
| `LeadTime` | 45.99% | 0.18% | 26.02% | **72.19%** (`27.81%`) | 7.79% | 79.99% (`20.01%`) | `+0.534, -0.041, -0.529, -0.318` |
| `TotalNights` | 56.55% | 7.54% | 0.10% | **64.19%** (`35.81%`) | 4.09% | 68.28% (`31.72%`) | `+0.592, -0.264, -0.033, -0.230` |
| `TotalGuests` | 30.90% | 23.05% | 1.02% | **54.96%** (**`45.04%`**) | **44.90%** | **99.86%** (`0.14%`) | `+0.438, +0.461, -0.105, +0.763` |

- **Root-cause insight:** `PCA=3` loses **`45.04%`** of `TotalGuests` variance (`54.96%` kept), capping family concentration at `22.7%`, whereas `PC4` (`+0.763` loading) recovers `TotalGuests` to **`99.86%`**, unlocking the `59.9%` family / `€165.2` ADR / `52.4%` cancel cluster at `PCA=4, K=10`.

#### 10.4 Visual Diagnostics (`clustering/plot_pca3_clusters.py`)

Five publication-ready charts under `../outputs/clustering/` address geometric diagnosis and presentation:
- `pca3_clip_yeo_johnson_kmeans_clusters.png` & `pca4_fit_on_pca3_plot_kmeans_clusters.png`: K-Means Voronoi partitions across `PC1/PC2/PC3` + 3D view (`K=7` in 3D, and `K=10` fitted in 4D PCA and projected onto top-3 PCs).
- `pca3_clip_yeo_johnson_dbscan_clusters.png`: Shows the parallel discrete "ribbons" (`PC1 vs PC3` / `PC2 vs PC3`) that explain why DBSCAN has `Sil=0.1704` despite `0.96%` noise, with `Noise (-1)` plotted last as high-contrast black `×` markers along outer sparse edges.
- `pca3_clip_yeo_johnson_dbscan_profile_summary.png`: Companion held-out outcome chart (`Cancel%` `19.8%–44.3%`, `ADR` `€88.6–€134.1`, `Revenue` `€91–€527`, `Family%`, `Repeat%`, top segments) proving those density ribbons reflect real commercial tiers.
- `pca3_clip_yeo_johnson_feature_variance.png`: Aligned top-to-bottom per-feature variance stacked bar chart (`WeekendRatio` down to `TotalGuests`) paired with the annotated `5 × 3` PCA loadings heatmap.

---

### 11. Empirical Verification of K-Means 5D No-PCA (`K=6–8`), Tighter DBSCAN `eps`, and Cross-Model Framing

#### 11.1 K-Means 5D No-PCA vs. `PCA=3` / `PCA=4` (`clip_yeo_johnson` vs. `standard`)

To test dropping PCA and capping `K` at `6–8` vs. `PCA=3/4`:

| Scaler | PCA | K | Sil | DB | Min–Max % | Cancel Spread | ADR Spread | Rev Spread | Max Family % | Max Repeat % | Tree `D6` |
|---|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|
| `clip_yeo_johnson` | `None` | 6 | 0.2550 | 1.3445 | 11.4–24.6% | 33.6pp | €25.5 | €364 | 14.8% | 14.5% | 95.48% |
| `clip_yeo_johnson` | `None` | 7 | 0.2612 | 1.2912 | 8.2–23.0% | 35.4pp | €26.8 | €376 | 15.4% | 14.8% | 96.51% |
| `clip_yeo_johnson` | `None` | 8 | 0.2659 | 1.2945 | 6.7–22.8% | 34.5pp | €29.7 | €365 | 14.2% | 17.4% | 96.74% |
| `clip_yeo_johnson` | `3` | 6 | **0.3669** | 0.9075 | 12.3–24.6% | 32.3pp | €27.6 | €364 | 17.7% | 14.2% | 94.32% |
| `clip_yeo_johnson` | `3` | 7 | 0.3601 | **0.8922** | **9.8–18.7%** | 32.2pp | €27.8 | €446 | 22.7% | 14.3% | 92.46% |
| `clip_yeo_johnson` | `3` | 8 | 0.3663 | 0.8836 | 9.1–18.7% | 31.7pp | €32.4 | €444 | 22.7% | 14.1% | 91.74% |
| `clip_yeo_johnson` | `4` | 6 | 0.3128 | 1.1566 | 12.0–24.7% | 33.0pp | €25.8 | €363 | 14.9% | 14.4% | 94.94% |
| `clip_yeo_johnson` | `4` | 7 | 0.3218 | 1.1067 | 8.1–22.9% | 34.5pp | €27.8 | €376 | 15.4% | 15.1% | 95.36% |
| `clip_yeo_johnson` | `4` | 8 | 0.3125 | 1.1227 | 9.0–18.6% | 33.5pp | €31.6 | €404 | 14.2% | 17.1% | 95.78% |
| `standard` | `None` | 6 | 0.2518 | 1.2234 | 10.6–34.6% | 25.8pp | €60.5 | €508 | 55.6% | 5.7% | 96.28% |
| **`standard`** | **`None`** | **7** | **0.2356** | **1.2399** | **6.0–27.1%** | **26.4pp** | **€60.3** | **€774** | **55.2%** | **6.9%** | **97.00%** |
| `standard` | `None` | 8 | 0.2286 | 1.2110 | 5.8–22.3% | 27.3pp | €69.7 | €783 | 55.9% | 14.4% | 93.41% |
| `standard` | `3` | 6 | 0.3088 | 1.0757 | 9.9–24.7% | 27.5pp | €42.7 | €384 | 35.3% | 8.0% | 88.13% |
| `standard` | `3` | 7 | 0.3205 | 1.0472 | 8.4–24.6% | 27.4pp | €43.3 | €562 | 35.0% | 9.4% | 85.83% |
| `standard` | `3` | 8 | 0.3323 | 1.0152 | 7.0–18.0% | 30.5pp | €54.0 | €567 | 50.0% | 9.5% | 86.89% |

- **Empirical reference:** `clip_yeo_johnson` 5D No-PCA (`K=6/7`) does **not** match `clip_yeo_johnson + PCA=3` on geometry (`Sil=0.255–0.261, DB=1.29–1.34` vs. `Sil=0.360–0.367, DB=0.89–0.91`), nor does it raise family capture (`14.8%–15.4%` vs. `22.7%` at `PCA=3`). Historical `standard` 5D No-PCA (`K=7`) shows higher raw-space family/ADR spread (`55.2%` family, `€60.3` ADR, `97.00%` D6 tree), but we stay unified on `clip_yeo_johnson + PCA=3` for clean geometry, balanced segments, and direct apples-to-apples K-Means vs. DBSCAN comparison.

#### 11.2 DBSCAN `eps` Refinement Sweep (`0.34–0.4308`) & Reframing `-1` Noise

| Preprocessor | `eps` | `min_samples` | Clusters | Noise (`-1`) % | Sil | DB | Min–Max % | Cancel Spread | ADR Spread | Max Family % | `-1` Family % | `-1` Repeat % |
|---|---:|---:|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|
| `clip_yeo_johnson` (`PCA=3`) | 0.3400 | 75 | 17 | 2.62% | 0.1416 | 1.8013 | 0.19–17.42% | 48.8pp | €70.6 | 61.2% | 46.3% | 13.5% |
| `clip_yeo_johnson` (`PCA=3`) | 0.3600 | 75 | 15 | 2.04% | 0.1571 | 1.7810 | 0.21–20.84% | 45.8pp | €71.4 | 62.4% | 47.6% | 15.8% |
| `clip_yeo_johnson` (`PCA=3`) | 0.3800 | 75 | 12 | 1.49% | 0.1814 | 1.9489 | 2.25–20.92% | 27.0pp | €72.6 | **63.7%** | 46.9% | 19.8% |
| **`clip_yeo_johnson` (`PCA=3`)** | **0.4000** | **75** | **10** | **1.17%** | **0.1946** | **1.4967** | **3.20–20.97%** | **24.5pp** | **€45.5** | **27.9%** | **46.8%** | **22.5%** |
| `clip_yeo_johnson` (`PCA=3`) | 0.4200 | 75 | 9 | 1.01% | 0.1659 | 1.3714 | 3.20–38.43% | 24.5pp | €45.5 | 28.0% | 43.9% | 25.1% |
| `clip_yeo_johnson` (`PCA=3`) | 0.4308 | 75 | 9 | 0.96% | 0.1704 | 1.3715 | 3.20–38.43% | 24.5pp | €45.5 | 28.1% | 43.7% | 26.1% |
| `standard_log` (`PCA=3`) | 0.4224 | 133 | 5 | 2.72% | 0.2393 | 1.2594 | 5.75–48.97% | 16.8pp | €32.5 | 15.5% | 37.7% | 14.8% |

- **Why `eps=0.4000, min=75` wins:** Tightening `eps` from `0.4308 -> 0.4000` cleanly splits the `38.43%` Cluster 4 catch-all blob into **Cluster 4 (`20.97%`, `Req=0.85`, `29.5%` cancel, `€114.8` ADR)** and **Cluster 6 (`17.44%`, `Req=0.00`, `40.6%` cancel, `€100.3` ADR)** — uncovering an **`11.1pp` risk difference** previously merged inside one cluster. Silhouette improves (`0.1704 -> 0.1946`), every real cluster stays balanced (`3.20%–20.97%`), and `-1` (`1.17%`) is reframed as **`Rare Family/Repeat (-1)` (`46.8%` families, `22.5%` repeat guests, `€348` avg rev; ADR `€99.4` is below the `€111.2` average so "VIP" labeling is avoided)**.
- **Alternative if prioritizing family isolation:** `eps=0.3800, min=75` (`12` clusters, `1.49%` noise) recovers a **`63.7%` family cluster**, at the cost of a higher `DB` (`1.9489`).

#### 11.3 Honest Cross-Model Geometric Framing & Unified Primary Benchmark

- **Unified primary space (`behavioral_num_5` + `clip_yeo_johnson` + `PCA=3`, `72.52%` variance):**
  - **Primary K-Means (`K=7`):** `Sil=0.3601, DB=0.8922`, `9.78%–18.72%` balanced sizes, `15.4%–47.6%` (`32.2pp`) cancel risk, `€96.1–€124.0` ADR, `€133–€579` (`€446`) revenue, paired with companion chart `../outputs/clustering/pca3_clip_yeo_johnson_kmeans_profile_summary.png`. Partitions continuous stay-duration and lead-time behavior into balanced personas.
  - **Primary DBSCAN (`eps=0.4000, min=75`):** `10` clusters (`3.20%–20.97%`), `1.17%` `Rare Family/Repeat (-1)`, `Sil=0.1946, DB=1.4967`, `19.8%–44.3%` (`24.5pp`) cancel risk, `€88.6–€134.1` ADR, paired with companion chart `../outputs/clustering/pca3_clip_yeo_johnson_dbscan_profile_summary.png`. Traces exact discrete booking planes (`Wknd=0`, `Req=0`, `1-night solo/couple`, producing `.00` averages and `99.4%` depth-6 tree fidelity) plus sparse family/repeat outliers (`Rare Family/Repeat (-1)`).

---

### 12. Feature Collinearity Audit (VIF, Correlations, Cramér's V), `WeekendRatio` Ablation, and Final Lock-In

#### 12.1 Core 5 Collinearity & Variance Inflation Factor (VIF)

On `data/cleaned/H2_cleaned3.csv` (`53,273` bookings), the five behavioral inputs show virtually zero multicollinearity:

| Feature | VIF | Strongest Pairwise Correlation | Interpretation |
|---|---:|---|---|
| `LeadTime` | `1.042` | `TotalNights` (Spearman `+0.329`, Pearson `+0.175`) | Moderate horizon–length tendency; non-redundant |
| `TotalNights` | `1.045` | `LeadTime` (`+0.329`), `WeekendRatio` (`+0.229`) | Unique stay-duration axis |
| `WeekendRatio` | `1.004` | `TotalNights` (Spearman `+0.229`, Pearson `+0.060`) | Nearly orthogonal trip-shape axis |
| `TotalGuests` | `1.051` | `LeadTime` (`+0.206`), `TotalOfSpecialRequests` (`+0.183`) | Unique party-size axis |
| `TotalOfSpecialRequests` | `1.030` | `TotalGuests` (Spearman `+0.183`, Pearson `+0.168`) | Unique guest-engagement axis |

- **Takeaway:** All VIFs lie in **`1.004–1.051`** (`<< 5`), mathematically proving why `PCA=2` retains `47.5%–54.0%` and `PCA=3` retains `72.52%`: there is no artificial collinearity for PCA to collapse.

#### 12.2 Core 5 Correlations with Held-Out Business Outcomes

| Core Feature | `IsCanceled` (Spearman / Pearson) | `ADR` (Spearman / Pearson) | `TotalRevenue` (Spearman / Pearson) | Commercial Role |
|---|---:|---:|---:|---|
| `LeadTime` | **`+0.216 / +0.191`** | `+0.020 / -0.031` | `+0.291 / +0.131` | #1 cancellation-risk driver |
| `TotalNights` | `+0.097 / +0.117` | `+0.030 / +0.033` | **`+0.853 / +0.829`** | #1 total-revenue driver |
| `WeekendRatio` | `+0.007 / -0.006` | `+0.003 / 0.000` | `+0.192 / +0.047` | Orthogonal trip-shape & channel separator (weekday Corp/Direct vs weekend OTA) |
| `TotalGuests` | `+0.087 / +0.082` | **`+0.422 / +0.488`** | `+0.362 / +0.318` | #1 nightly-rate (`ADR`) driver |
| `TotalOfSpecialRequests` | **`-0.176 / -0.165`** | `+0.166 / +0.137` | `+0.135 / +0.093` | #2 cancellation-risk driver (commitment signal) |

#### 12.3 Full-Dataset Redundancy & Artifact Audit (`H2_cleaned3.csv`)

- **`MarketSegment ↔ DistributionChannel` (`Cramér's V = 0.752`):** Redundant channel pair; retained `MarketSegment` and removed `DistributionChannel` from `CATEGORICAL_PROFILE_COLUMNS` in `clustering/profiling.py`.
- **`ReservedRoomType ↔ AssignedRoomType` (`Cramér's V = 0.725`):** Redundant and `AssignedRoomType` leaks post-checkin operational reassignments; excluded from clustering.
- **`IsRepeatedGuest ↔ PreviousBookingsNotCanceled` (`Spearman r = 0.869`):** Near-duplicate loyalty metrics (`PreviousCancellations` correlates `r = 0.33–0.50`); excluded from clustering (`IsRepeatedGuest` kept for profiling only).
- **Raw vs. engineered stay/party columns:** `StaysInWeekNights` (`r = 0.906` with `TotalNights`), `StaysInWeekendNights` (`r = 0.868` with `WeekendRatio`), and `Adults`/`Children` (`r = 0.854` / `0.620` with `TotalGuests`) are already collapsed into `behavioral_num_5`.
- **Dataset collection-window artifact (`ArrivalDateYear ↔ ArrivalDateWeekNumber`, `r = -0.512`):** Partial-year coverage from mid-2015 (high week numbers) through mid-2017 (low week numbers) creates a spurious negative year–week correlation.

#### 12.4 `WeekendRatio` Ablation Sanity Check (`clip_yeo_johnson + PCA=3`)

To test whether dropping `WeekendRatio` (`r ≈ 0.00` with `ADR` & `IsCanceled`, `88.13%` PCA-3 share) improves `TotalGuests` recovery without hurting DBSCAN, we ran the 4-feature ablation (`LeadTime`, `TotalNights`, `TotalGuests`, `TotalOfSpecialRequests`) on `clip_yeo_johnson + PCA=3` (`83.66%` total variance: `LeadTime 65.36%`, `TotalNights 71.16%`, `TotalGuests 98.69%`, `TotalOfSpecialRequests 99.42%`):

| Model | Config | Clusters / Noise | Sil | DB | Min–Max % | Cancel Spread | ADR Spread | Rev Spread | Max Family / Repeat | Tree `D6` |
|---|---|---:|---:|---:|---|---:|---:|---:|---|---|
| K-Means (4-feat) | `K=6` | `6` / `0%` | 0.3683 | 0.9855 | 8.6–26.2% | 35.9pp | €32.0 | €351 | 14.3% / 20.0% | 98.66% |
| K-Means (4-feat) | `K=7` | `7` / `0%` | **0.3852** | 0.9385 | 8.0–23.8% | 35.8pp | **€60.4** | €433 | **52.1% / 20.1%** | 97.80% |
| DBSCAN (4-feat) | `eps=0.25, min=75` | `15` / `4.55%` | 0.1734 | 1.7219 | **0.2**–29.6% | 48.5pp | €111.3 | — | 99.1% / — | — |
| DBSCAN (4-feat) | `eps=0.35, min=75` | `13` / `1.70%` | 0.2545 | 1.8104 | **0.2**–29.6% | 44.0pp | €106.3 | — | 99.1% / — | — |
| DBSCAN (4-feat) | `eps=0.40, min=75` | `12` / `1.03%` | 0.2548 | **1.9903** | **0.4**–29.7% | 37.6pp | €106.4 | — | 99.1% / — | — |
| DBSCAN (4-feat) | `eps=0.45, min=75` | `12` / `0.64%` | 0.2550 | **2.0655** | **0.7**–29.7% | 38.5pp | €106.2 | — | 99.1% / — | — |

- **Lock-in decision:** Although dropping `WeekendRatio` helps 4-feature K-Means (`Sil=0.3852`, `52.1%` family), it **breaks DBSCAN balance across every `eps`** (`smallest_cluster_percentage` collapses to `0.1%–0.7%`, `DB` jumps from `1.4967` to `1.99–2.18`), and loses the weekday Corporate vs. weekend OTA trip-shape distinction (`OTA% 43.3%–83.2%`). All **5 features (`behavioral_num_5`) remain locked in**; tuning is complete.

#### 12.5 Final Locked-In Entry Point & Live Defense Bundle (`main.py`)

`main.py` now runs the finalized **`behavioral_num_5 -> clip_yeo_johnson (UpperWinsorizer(0.99) + PowerTransformer(yeo-johnson)) -> PCA(n_components=3)`** pipeline for **both** K-Means (`K=7`) and DBSCAN (`eps=0.4000, min_samples=75`), and exports a self-contained artifact bundle to `../artifacts/clustering/clustering_defense_bundle.joblib` (gitignored, excluded from ZIP submission) containing the fitted preprocessor, both clustering models, and both depth-6 surrogate Decision Trees (`kmeans_surrogate_tree` & `dbscan_surrogate_tree`).

---

### 13. Chronological Generalization (`2015–2016 -> 2017`) & Multi-Seed / Subsample Stability Audit (`clustering/validate_stability.py`)

#### 13.1 Chronological Train (`2015–2016`) -> Unseen Test (`2017`) Setup & Summary

To test strict out-of-time generalization with zero preprocessing/PCA/clustering leakage on the locked **`behavioral_num_5` + `clip_yeo_johnson` + `PCA=3` + `KMeans(K=7)`** pipeline (`../outputs/clustering/temporal_validation_2015_2016_vs_2017.csv`, `../outputs/clustering/stability_and_temporal_validation.png`):
- **Train (`2015–2016`, `33,209` bookings):** Fitted `UpperWinsorizer(0.99)`, `PowerTransformer(yeo-johnson)`, `PCA(3)`, `KMeans(K=7, seed=42)`, and Depth-6 / Depth-10 surrogate trees strictly on Train.
  - Train metrics: Silhouette = `0.3506`, Davies-Bouldin = `0.8969`, Inertia = `29,255.48`.
- **Canonical Cluster ID Alignment (Hungarian Matching):** Because independent K-Means fits assign arbitrary `0..6` integers (and `2015–2016` PCA can flip component signs vs. full-dataset PCA), Train-fitted cluster labels were matched to the canonical full-dataset Seed-42 clusters via Hungarian assignment (`scipy.optimize.linear_sum_assignment`) on the shared `33,209` Train row overlap matrix (`{0: 1, 1: 6, 2: 2, 3: 3, 4: 0, 5: 5, 6: 4}`, **`93.49%` Train-vs-Full agreement**). Every `C0–C6` ID below matches the exact same canonical persona in `main.py` and `clustering/live_predict.py`.
- **Unseen Test (`2017 Jan–Aug`, `20,064` bookings):** Applied `.transform()` and `.predict()` only (zero refitting).
  - Unseen 2017 metrics: Silhouette = **`0.3467`**, Davies-Bouldin = **`0.9167`** (`-0.0039` Sil change).
  - **Share drift & seasonal explanation:** `max_abs_drift = 7.04 pp`, Total Variation Distance = `8.07%`. Six of the seven clusters stay within `0.07–3.40 pp`; the single `+7.04 pp` jump in `C2 (Extended Families)`—along with the systematic `+€7.27 to +€20.14` ADR lift and higher cancellation rate in 2017—is directly explained by the dataset's partial-year window (noted in Section 12.3): **2017 only covers January through August** (heavy spring/summer family vacation season, omitting off-peak September–December).
  - **Rank-order consistency (Train vs. 2017 Spearman across all 7 clusters):**
    - `Cancel%` Spearman $\rho = \mathbf{0.8929}$ ($p = 0.0068$)
    - `ADR` Spearman $\rho = \mathbf{0.8929}$ ($p = 0.0068$)
    - `TotalRevenue` Spearman $\rho = \mathbf{0.9643}$ ($p = 0.00045$)
  - **Train-fitted Surrogate Tree on unseen 2017 bookings:** Depth-6 = **`92.59%`** accuracy (`Macro-F1 = 0.9215`), Depth-10 = **`96.39%`** (`Macro-F1 = 0.9630`).

| Cluster | Canonical Persona | Train % (`2015–16`) | Test % (`2017`) | Drift (`pp`) | Train Cancel % | 2017 Cancel % | Train ADR | 2017 ADR | Train Rev | 2017 Rev | Train Family % | 2017 Family % | Train Repeat % | 2017 Repeat % |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | Weekend OTA | 13.16% | 11.53% | -1.63 | 17.65% | 23.78% | €114.01 | €128.85 | €348.53 | €375.73 | 11.90% | 9.81% | 0.98% | 1.12% |
| 1 | Weekday High-ADR | 17.00% | 17.56% | +0.57 | 20.16% | 27.38% | €118.75 | €135.92 | €263.54 | €308.03 | 19.60% | 15.69% | 1.35% | 1.59% |
| 2 | Extended Families | 15.53% | 22.57% | +7.04 | 28.19% | 37.56% | €115.20 | €133.77 | €548.27 | €629.87 | 21.64% | 22.68% | 0.06% | 0.07% |
| 3 | Short Weekend Solo | 9.83% | 6.78% | -3.05 | 20.56% | 22.04% | €97.16 | €104.42 | €244.65 | €252.32 | 0.58% | 0.59% | 8.46% | 9.70% |
| 4 | High-Risk Mixed | 17.94% | 18.33% | +0.39 | **42.67%** | **46.36%** | €94.17 | €111.96 | €414.41 | €477.06 | 2.75% | 2.20% | 0.37% | 0.08% |
| 5 | High-Risk Weekday | 13.25% | 13.32% | +0.07 | **44.08%** | **50.45%** | €96.48 | €116.62 | €246.74 | €310.65 | 3.59% | 6.21% | 1.07% | 0.26% |
| 6 | Last-Min Loyalists | 13.31% | 9.90% | -3.40 | **15.55%** | **13.24%** | €91.42 | €103.31 | €125.35 | €141.03 | 1.45% | 1.26% | **13.78%** | **17.82%** |

#### 13.2 Multi-Seed (`10` Seeds) & `80%`-Subsample (`5` Full Refits) Stability (`../outputs/clustering/multiseed_subsample_stability.csv`)

- **10-Seed K-Means (`K=7`, seeds `[0, 7, 13, 21, 42, 77, 99, 123, 2024, 2025]`):**
  - All `45` pairwise Adjusted Rand Index (ARI) scores: **`mean = 0.9953`**, `std = 0.0030`, **`min = 0.9902`**, `max = 1.0000`.
  - Silhouette across seeds: `0.3601 – 0.3603`; Davies-Bouldin: `0.8920 – 0.8924`; sizes: `9.73%–9.79%` min to `18.71%–18.75%` max.
  - Inertia: `mean = 46,083.99`, `std = 0.2673`, `min = 46,083.72`, `max = 46,084.40`, **`CV = 0.000580%`**.
- **5 × `80%`-Subsample Full-Pipeline Refits (seeds `[101, 202, 303, 404, 505]`):**
  - Each fit re-estimated 99% winsorization, Yeo-Johnson, PCA(3), and KMeans(K=7) on 80% of rows and predicted all `53,273` bookings.
  - ARI vs. Full-Dataset Seed-42: **`mean = 0.9900`** (`min = 0.9879`, `max = 0.9940`); across `10` subsample pairs: **`mean = 0.9907`** (`min = 0.9853`, `max = 0.9959`).
- **Conclusion:** The locked `behavioral_num_5 + clip_yeo_johnson + PCA=3 + KMeans(K=7)` segmentation is neither a random-seed artifact (`ARI = 0.9953`, `inertia CV = 0.00058%`) nor fragile to sampling (`ARI = 0.9900`) or year-to-year temporal drift (`2017 Sil = 0.3467`, `Cancel/ADR rho = 0.893`, `Revenue rho = 0.964`, `2017 Tree D6 = 92.59%`).


---

### 14. Separated Tuned Models: Constrained Optuna (K-Means + Unclipped DBSCAN Outliers), Manual-vs-Optuna Preservation & Presentation Visuals

*(Added chronologically on top of Sections 1–13 without removing historical records.)*

#### 14.1 Architectural Separation (`Tuned K-Means` vs. `Tuned DBSCAN`)

Following TA alignment on distinct Step 2 tuned models with tailored features and preprocessing:
- **Tuned Model 1 — K-Means (`main.py`, `K=7`):** Uses `behavioral_num_5` -> `clip_yeo_johnson (99% winsorize + Yeo-Johnson)` -> `PCA(3)` (`72.52%` var) for balanced everyday guest personas & CRM policies (`Sil=0.3601`, `DB=0.8922`, `9.78%–18.72%`, `32.2 pp` cancel spread, `€446` revenue spread).
- **Tuned Model 2 — DBSCAN (`clustering/dbscan_anomaly_screening.py`, `eps=1.5214, min_samples=71`):** Uses `8` unclipped anomaly-prone features (`LeadTime`, `TotalNights`, `TotalGuests`, `Babies`, `BookingChanges`, `DaysInWaitingList`, `PreviousCancellations`, `ADR`) -> `StandardScaler` ONLY (**no 99% winsorization, no PCA** so extremes are preserved) for suspicious & irregular booking screening (`-1` outlier queue = **`3.02%` / `1,610` bookings**, `4` dense normal clusters with `94.89%` main bulk). Old behavioral DBSCAN (`eps=0.4000`) was removed from `main.py`, `plot_pca3_clusters.py`, `live_predict.py`, and `outputs/clustering/`; dead legacy modules (`tuning.py`, `visualization.py`, `experiments/`) were removed.

#### 14.2 Leak-Free Constrained Optuna Results (`clustering/optuna_constrained_tuned.py`)

Both studies optimize **100% unsupervised objectives + a priori hotel constraints** (zero held-out outcome leakage), then select the winner from the Top 3 candidates by profiling untouched outcomes (`../outputs/clustering/optuna_constrained_kmeans_top3_profile.csv`, `../outputs/clustering/optuna_constrained_dbscan_anomaly_top3_profile.csv`):
- **Study A — K-Means Constraints (`5 <= K <= 8`, `6% <= cluster <= 25%`, `PCA var >= 70%`):**
  - Top 3 were all `PCA=3`: `#1 K=6` (`Sil=0.3669, DB=0.9075, 12.34–24.65%, Cancel 32.32pp, Rev €363.8, Fam 17.74%, D6 Tree 94.32%`), `#2 K=8` (`Sil=0.3663, DB=0.8836, 9.09–18.72%, Cancel 31.69pp, Rev €444.3, Fam 22.67%, D6 Tree 91.74%`), **`#3 K=7`** (`Sil=0.3601, DB=0.8922, 9.78–18.72%, Cancel 32.19pp, Rev €446.3 (€133–€579), Fam 22.67%, Repeat 14.30%, D6 Tree 92.46%` — selected on held-out balance + peak family/revenue/loyalty capture).
- **Study B — DBSCAN Outlier Constraints (`1% <= noise% <= 6%`, `normal_clusters <= 25`, `largest >= 40%`, `12k` Optuna -> `53,273` refits):**
  - `#1 (eps=1.5279, min=49)`: `3` normal (`95.44%`), `1,324` (`2.49%`) outliers, `4.81x` z-ratio, `+2.75pp` cancel, `195.5x` waitlist, `46.8x` prev cancels, `78.91%` ultra-long cancel (`n=128`).
  - **`#2 (eps=1.5214, min=71)` (Selected):** `4` normal (`94.89%`), **`1,610` (`3.02%`) outliers**, `4.52x` z-ratio, **`+5.98pp` cancel (`35.90%` vs `29.92%`)**, **`€582.23` vs `€344.97` revenue**, **`299.50x` waitlist**, **`40.60x` prev cancels**, **`27.53x` babies**, **`6.94x` booking changes**, **`4.23x` ADR=0**, and **`77.90%` cancel rate** across `181` ultra-long stays (`>= 14` nights).
  - `#3 (eps=1.5393, min=98)`: `3` normal (`94.77%`), `1,840` (`3.45%`) outliers, `4.44x` z-ratio, `+5.58pp` cancel, `611.64x` waitlist, `59.71x` babies, `77.39%` ultra-long cancel (`n=199`).

#### 14.3 Best Manual vs. Constrained-Optuna Comparison (`../outputs/clustering/manual_vs_optuna_best_runs.csv`)

| Run Label | Model | Preprocessing | Hyperparameters | Structure | Signal / Quality | Held-Out Business Insight |
|---|---|---|---|---|---|---|
| **Manual Best K-Means** | K-Means | `clip_yeo_johnson + PCA=3` | `K=7, n_init=20` | `7` clusters (`9.78%–18.72%`) | `Sil=0.3601, DB=0.8922` | `Cancel 15.4%–47.6%`, `Rev €133–€579`, `Fam 22.7%, Rep 14.3%` |
| **Optuna Tuned K-Means** | K-Means | `clip_yeo_johnson + PCA=3` | `K=7, n_init=20` | `7` clusters (`9.78%–18.72%`) | `Sil=0.3601, DB=0.8922` | Identical winner; validated (`10-seed ARI=0.9953, 2017 Sil=0.3467`) |
| **Manual Best DBSCAN (Outliers)** | DBSCAN | `StandardScaler` (unclipped, No PCA) | `eps=1.3000, min=50` | `18` normal (`max 53.9%`) + `2,199` `-1` (`4.13%`) | `Wait 280.2x, PrevC 39.8x, Babies 25.7x` | `Cancel 37.65% vs 29.77%`, `Rev €542 vs €344`, `Ultra-Long 77.39%` |
| **Optuna Tuned DBSCAN (Outliers)** | DBSCAN | `StandardScaler` (unclipped, No PCA) | `eps=1.5214, min=71` | `4` normal (`max 94.89%`) + `1,610` `-1` (`3.02%`) | **`Wait 299.5x, PrevC 40.6x, Babies 27.5x`** | **`Cancel 35.90% vs 29.92%`, `Rev €582 vs €345`, `Ultra-Long 77.90%`** |

#### 14.4 Presentation Visuals (`clustering/plot_presentation_visuals.py` & `clustering/dbscan_anomaly_screening.py`)

- `../outputs/clustering/tuned_models_presentation_dashboard.png`: Executive 2-row dashboard pairing both finalized model summary cards with the **K-Means Value-vs-Risk Persona Map** (`C0–C6`) and **DBSCAN Concrete Audit Triggers by Cancellation Risk**.
- `../outputs/clustering/dbscan_anomaly_clusters_visual.png`: 3-panel scatter visualization of Normal Bulk (`96.98%`) vs. Flagged `-1` Outliers (`3.02%`) across 2D PCA display (`8D` space) and real unclipped features (`LeadTime vs TotalNights`, `BookingChanges vs DaysInWaitingList`).
- `../outputs/clustering/dbscan_anomaly_screening_summary.png`: Log-scale anomaly signal multiplier lift (`299.5x` waitlist, `40.6x` prev cancels, `27.5x` babies) + trigger counts (`../outputs/clustering/dbscan_anomaly_reason_breakdown.csv`, `../outputs/clustering/dbscan_anomaly_top_cases.csv`, `../outputs/clustering/dbscan_anomaly_vs_kmeans_crosstab.csv`).


---

### 15. Shared 25D Mixed-Type Baseline: `No-PCA` vs. `PCA=5` (`clustering/baseline_mixed_25d.py`)

#### 15.1 Exact Feature Set & Mixed-Type Variance Breakdown (`H2_cleaned3.csv`, 53,273 rows)

To test all algorithms fairly on one shared **25-dimensional mixed-type** representation (`StandardScaler` on numeric features, passthrough binary, one-hot categorical, **zero leakage**):
- **4 Scaled Numeric (`StandardScaler`):** `LeadTime`, `TotalNights`, `TotalGuests`, `TotalOfSpecialRequests` -> `4` dims (**`70.26%`** of 25D variance).
- **2 Passthrough Binary:** `HasWeekend`, `HasFamily` -> `2` dims (**`5.87%`** of 25D variance).
- **3 One-Hot Categorical (`19` dims):** `MarketSegment` (`8`), `Meal` (`4`), `ReservedRoomType` (`7`) -> `19` dims (**`23.87%`** of 25D variance).

Applying **`PCA(n_components=5, random_state=42)`** retains **`80.45%`** of total 25D variance, **but drops feature types unequally**:
- `Numeric (4 scaled)`: **`99.14%` kept** (`0.86%` lost) — dominates top 5 PCs.
- `Categorical (19 one-hot)`: **`37.69%` kept** (**`62.31%` lost**).
- `Binary (2 passthrough)`: **`30.74%` kept** (**`69.26%` lost**).

#### 15.2 Baseline K-Means (`K=5`) & Baseline DBSCAN (`min_samples=30`): `No-PCA (25D)` vs. `PCA=5` (`80.45%` var)

Saved to `../outputs/clustering/baseline_mixed_25d_summary.csv`, `../outputs/clustering/baseline_mixed_25d_kmeans_profiles.csv`, and `../outputs/clustering/baseline_mixed_25d_comparison.png`:

| Run ID | Model | Space | Params | Sil (non-noise) | DB (non-noise) | Clusters / Noise % | Min–Max Real % | Cancel Spread | ADR Spread | Rev Spread | Max Fam % |
|---|---|---|---|---:|---:|---|---:|---:|---:|---:|---:|
| `km_nopca_25d` | K-Means | `No-PCA (25D)` | `K=5, n_init=10` | `0.1591` | `1.6695` | `5` / `0.00%` | `9.60%–32.32%` | `20.1%–44.5%` (`24.4pp`) | `€96.4–€156.6` | `€233–€795` | `54.17%` |
| `km_pca5` | K-Means | `PCA=5 (80.45%)` | `K=5, n_init=10` | `0.2247` | `1.3471` | `5` / `0.00%` | `10.12%–33.05%` | `20.5%–44.3%` (`23.8pp`) | `€96.8–€157.3` | `€226–€776` | `53.60%` |
| `db_nopca_eps1.00` | DBSCAN | `No-PCA (25D)` | `eps=1.00, min=30` | `0.1647` | `1.4668` | `93` / `15.63%` | `0.05%–8.37%` | `0.0%–72.7%` | `€2.4–€197.4` | `€5–€771` | `100.00%` |
| **`db_nopca_eps1.25`** | **DBSCAN** | **`No-PCA (25D)`** | **`eps=1.25, min=30`** | **`0.0828`** | **`1.7122`** | **`55` / `7.85%`** | **`0.06%–18.41%`** | `7.3%–68.5%` | `€2.7–€227.6` | `€4–€876` | `100.00%` |
| `db_nopca_eps1.50` | DBSCAN | `No-PCA (25D)` | `eps=1.50, min=30` | `NaN` *(1 cluster)* | `NaN` | **`1` / `1.24%`** | **`98.76%`** *(collapsed)* | `30.0%–30.0%` | `€110.8` | `€342` | `9.35%` |
| `db_pca5_eps0.50` | DBSCAN | `PCA=5 (80.45%)` | `eps=0.50, min=30` | `0.1591` | `1.4188` | `19` / `7.83%` | `0.06%–29.16%` | `5.0%–53.7%` | `€84.2–€196.1` | `€117–€625` | `98.86%` |
| **`db_pca5_eps0.75`** | **DBSCAN** | **`PCA=5 (80.45%)`** | **`eps=0.75, min=30`** | **`0.1726`** | **`1.7540`** | **`16` / `2.98%`** | **`0.06%–29.52%`** | `11.8%–54.1%` | `€83.7–€194.9` | `€168–€1779` | `99.07%` |
| `db_pca5_eps1.00` | DBSCAN | `PCA=5 (80.45%)` | `eps=1.00, min=30` | `0.2354` | `0.7635` | `4` / `1.42%` | `0.09%–98.20%` | `11.4%–30.0%` | `€89.1–€178.2` | `€206–€484` | `98.08%` |

#### 15.3 Pros, Cons & Why Both Tuned Models Outperform the Mixed 25D Baseline

1. **Effect on Baseline K-Means (`No-PCA` -> `PCA=5`):**
   - **Agreement `ARI = 0.9192`:** Both produce almost the exact same 5 numeric-driven personas (`Online TA` high-req `20.1%` cancel vs `Lead=225d` `44.5%` cancel vs `Guests=3.25` family/high-ADR `€156.6` vs `Long=7.2n` `€795` rev vs `Short low-req` `28.6%`).
   - **Why PCA-5 raises Silhouette (`0.1591 -> 0.2247`):** Because PCA keeps `99.1%` of scaled numeric variance while pruning `62–69%` of sparse categorical/binary dimensions, Euclidean distances become cleaner — yet `PCA-5` still lags our Tuned `clip_yeo_johnson + PCA=3, K=7` model (`Sil=0.3601, DB=0.8922, 9.78%–18.72%`, `32.2 pp` cancel spread vs `23.8 pp`).
2. **Effect on Baseline DBSCAN (The $\sqrt{2} = 1.414$ One-Hot Cliff):**
   - In `No-PCA (25D)`, differing on any single one-hot column jumps Euclidean distance by $\sqrt{2} = 1.414$. Below `1.414` (`eps=1.25`), DBSCAN shatters into **`55` micro-shards** (`0.06%–18.41%`, `Sil=0.0828`, `7.85%` noise). Crossing `1.414` (`eps=1.50`) merges differing categories overnight into **`1` giant blob (`98.76%`)**.
   - `PCA=5` softens the discrete cliff (`eps=0.75`: `16` clusters, `2.98%` noise, `Sil=0.1726`), yet tiny `0.06%` category shards and `29.5%` blobs still persist until we move to Tuned DBSCAN's purpose-built unclipped 8D outlier space (`eps=1.5214, min=71`: `4` normal clusters `94.89%` bulk + `3.02%` actionable anomalies).


#### 15.4 Full-Dataset GUI Live Prediction & Depth-6 Surrogate Tree Comparison (`clustering/live_predict.py`)

To power the future GUI without any train/test split, `fit_full_gui_bundle()` fits **all 6 Baseline + Tuned models and their Depth-6 surrogate Decision Trees on 100% of `H2_cleaned3.csv` (`53,273` rows)** and saves `../artifacts/clustering/gui_full_models_bundle.joblib` (`5.93 MB`, build time `37.48s`), while `predict_point_all_models(booking_dict)` compares **Direct Model Prediction** (`KMeans.predict` or nearest DBSCAN core sample within `eps`) against **Depth-6 Surrogate Decision Tree Prediction** on any newly entered booking in **`16.8–24.8 ms`**:

- **80/20 Holdout D6 Surrogate Fidelity (`H2_cleaned3.csv`):** `baseline_kmeans_nopca = 95.49%`, `baseline_kmeans_pca5 = 94.78%`, `baseline_dbscan_nopca = 88.77%`, `baseline_dbscan_pca5 = 98.59%`, `tuned_kmeans = 92.46%`, `tuned_dbscan_outliers = 98.84%`.
- **Showcase Verification (`python -m clustering.live_predict --build-gui-bundle --demo-all`):**
  - Core bookings (*Last-Minute Corporate Repeater*, *High-Risk Far-Ahead Weekday Couple*) match **6/6** between Direct Predict and Depth-6 Tree (`19.06–24.80 ms`).
  - *Premium Extended-Stay Family* (`Lead=135d, Nights=5, Wknd=0.40, Guests=4, Req=2, Room D`): Baseline DBSCAN (`No-PCA` & `PCA=5`) shows Direct-vs-Tree boundary mismatch (`-1 vs C21` and `C11 vs -1`), whereas **Tuned K-Means** (`Cluster 2`, `99.2%` purity) and **Tuned DBSCAN** (`NORMAL Cluster 0`, `99.6%` purity) agree cleanly.
  - *Suspicious Extreme Outlier* (`Lead=400d, Nights=20, Babies=2, Changes=5, Wait=90d, PrevC=4, ADR=0.0`): Tuned K-Means places it in `Cluster 2`, demonstrating why **Tuned DBSCAN Outliers** is essential — flagging `FLAGGED ANOMALY (-1)` on both direct KD-Tree (`z=26.31`) and D6 Tree (`100.0%` purity, firing 7 audit triggers).


---

### 16. Master Report Synthesis: 4-Model Mixed Baseline (`No-PCA` vs. `PCA=5`), Algorithm Pros & Cons, and Finalized Tuned Targets

*(Added chronologically as a master reference for report writing without removing Sections 1–15.)*

#### 16.1 Shared 4-Model 25D Mixed-Type Baseline (`No-PCA 25D` vs. `PCA=5` at `80.45%` Variance)

Evaluated on the identical **25-dimensional mixed representation** (`4` `StandardScaler` numeric + `2` passthrough binary + `19` one-hot categorical `MarketSegment`/`Meal`/`ReservedRoomType` on `H2_cleaned3.csv`, `53,273` rows; `../outputs/clustering/baseline_4model_nopca_vs_pca_summary.csv`, `../outputs/clustering/baseline_4model_nopca_vs_pca_comparison.png`).

| Space | Model | Rows Fit | Time (s) | Sil (non-noise) | DB (non-noise) | Clusters / Noise % | Min–Max % | Cancel Spread | ADR Spread | Rev Spread | Max Fam % / Rep % | GMM Borderline % |
|---|---|---:|---:|---:|---:|---|---:|---:|---:|---:|---|---|
| **No PCA (25D)** | **K-Means (`K=5`)** | 53,273 | `0.72` | `0.1608` | `1.6695` | `5` / `0.00%` | `9.60%–32.32%` | `20.1%–44.5%` (`24.42pp`) | `€96.4–€156.6` (`€60.2`) | `€233–€795` (`€562.6`) | `54.17% / 6.75%` | — |
| **No PCA (25D)** | **GMM (`K=5`)** | 53,273 | `6.69` | `0.0691` | `3.3592` | `5` / `0.00%` | `7.89%–42.83%` | `22.3%–34.1%` (`11.87pp`) | `€88.4–€160.3` (`€71.9`) | `€234–€541` (`€306.9`) | `49.19% / 11.54%` | `0.01%` *(spiky)* |
| **No PCA (25D)** | **Agglomerative (`8k, K=5`)** | 8,000 | `1.48` | `0.1104` | `1.9469` | `5` / `0.00%` | `8.40%–36.79%` | `26.0%–44.6%` (`18.56pp`) | `€98.3–€167.2` (`€68.8`) | `€261–€828` (`€566.8`) | `53.68% / 6.98%` | — |
| **No PCA (25D)** | **DBSCAN (`min=50`)** | 53,273 | `63.96` | `0.1139` | `1.6450` | **`41`** / **`12.32%`** | `0.09%–18.36%` | `8.3%–51.2%` (`42.90pp`) | `€2.6–€194.7` (`€192.1`) | `€4–€639` (`€635.5`) | `99.81% / 52.00%` | — |
| **PCA(5) (80.45%)** | **K-Means (`K=5`)** | 53,273 | `0.32` | **`0.2279`** | **`1.3471`** | `5` / `0.00%` | **`10.12%–33.05%`** | `20.5%–44.3%` (`23.87pp`) | `€96.8–€157.3` (`€60.5`) | `€226–€776` (`€550.5`) | `53.60% / 6.80%` | — |
| **PCA(5) (80.45%)** | **GMM (`K=5`)** | 53,273 | `4.00` | `0.0848` | `2.2059` | `5` / `0.00%` | `4.72%–35.02%` | **`12.1%–48.1%` (`35.94pp`)** | `€102.9–€135.4` (`€32.6`) | `€183–€666` (`€483.0`) | `27.13% / 13.86%` | **`8.98%`** |
| **PCA(5) (80.45%)** | **Agglomerative (`8k, K=5`)** | 8,000 | `1.80` | `0.1950` | `1.4186` | `5` / `0.00%` | `4.14%–51.38%` | `18.7%–47.7%` (`29.06pp`) | `€101.2–€159.3` (`€58.1`) | `€279–€917` (`€637.5`) | `53.18% / 5.16%` | — |
| **PCA(5) (80.45%)** | **DBSCAN (`min=50`)** | 53,273 | `7.42` | `0.1162` | `1.8387` | **`12`** / `2.78%` | `0.16%–34.58%` | `11.9%–52.7%` (`40.79pp`) | `€82.0–€195.2` (`€113.2`) | `€143–€571` (`€427.9`) | `99.06% / 45.24%` | — |

*(Note: For DBSCAN `min=30` $\sqrt{2}$ cliff analysis — `No-PCA eps=1.25`: `55` clusters / `7.85%` noise collapsing to `1` cluster / `98.76%` at `eps=1.50`; `PCA-5 eps=0.75`: `16` clusters / `2.98%` noise — see Section 15.2 and `../outputs/clustering/baseline_mixed_25d_comparison.png`.)*

#### 16.2 Effect of `PCA=5` (`80.45%` Variance) Across Feature Types & Models

Because the 4 `StandardScaler` numerics carry `70.26%` of total 25D variance while `19` one-hot categoricals carry `23.87%` and `2` binary flags carry `5.87%`, `PCA=5` filters feature types asymmetrically — keeping **`99.14%` of numeric variance**, while discarding **`62.31%` of categorical** and **`69.26%` of binary** variance:

1. **K-Means:** Prunes sparse categorical/binary dimensions, boosting geometry (`Sil 0.1608 -> 0.2279`, `DB 1.6695 -> 1.3471`, runtime halved `0.72s -> 0.32s`) while preserving the exact same 5 numeric-led personas (`ARI = 0.9192` vs. 25D; Cancel `~24pp` spread, Family `~54%`).
2. **GMM:** In 25D, sparse binary/one-hot columns force full covariances into degenerate spiky assignments (`0.01%` borderline, `DB=3.3592`, weak `11.87pp` cancel spread). Projecting onto 5 continuous PCs fixes the covariance degeneracy (`8.98%` borderline probability, `DB 3.36 -> 2.21`, Cancel spread jumps `11.87pp -> 35.94pp`), at the cost of losing `49.19% -> 27.13%` family concentration because `HasFamily` binary variance is mostly dropped.
3. **Agglomerative (Ward, 8k sample):** Cleaner Euclidean geometry lifts Silhouette (`0.1104 -> 0.1950`, `DB 1.9469 -> 1.4186`) and widens Cancel spread (`18.56pp -> 29.06pp`), **but** chaining on compressed distances worsens size imbalance (`max cluster 36.79% -> 51.38%`) — plus `O(n²)` RAM restricts it to an 8,000-row sample.
4. **DBSCAN:** Eliminates the 25D discrete $\sqrt{2} = 1.414$ one-hot cliff, cuts fragmentation (`41 -> 12` clusters at `min=50`; `55 -> 16` at `min=30`), cuts noise (`12.32% -> 2.78%`), and speeds up `~8.6x` (`63.96s -> 7.42s`). However, it still produces tiny `0.16%` sub-percent shards alongside a `34.58%` bulk because mixed discrete density still breaks global `eps`.

#### 16.3 Algorithm Pros & Cons on Hotel Booking Data

| Algorithm | Key Strengths (Pros) | Key Weaknesses (Cons) | Best Hotel Use Case |
|---|---|---|---|
| **K-Means** | Fast `O(n·k·d)` on all `53,273` rows; crisp, balanced, easy-to-name centroids; handles large datasets natively. | Sensitive to raw scale & mixed one-hot dimensions; assumes spherical clusters; forces extreme outliers into normal buckets. | **Everyday Guest Personas & Policy Buckets** *(requires continuous `clip_yeo_johnson + PCA=3`, no noisy categoricals)*. |
| **DBSCAN** | Built-in **`-1` Noise / Outlier bin**; discovers dense cores without guessing `K`; catches irregular/extreme anomalies. | Breaks on one-hot $\sqrt{2}$ cliffs & mixed discrete densities; single global `eps` either fragments or chains; slow neighbor queries at large `eps`. | **Outlier & Suspicious-Booking Screening** *(requires unclipped anomaly features + `StandardScaler`, No PCA)*. |
| **GMM** | Soft membership probabilities (`borderline%`); flexible full covariance handles elliptical/tilted clusters natively. | Covariance overfits sparse binary/one-hot inputs (`25D` collapse: `Sil=0.069, DB=3.36, 0.01%` borderline); slower EM convergence. | **Borderline Risk/Confidence Layer** *(requires continuous space + tuned regularization)*. |
| **Agglomerative** | Deterministic dendrogram hierarchy (macro-to-micro zoom); no random seed variance or `eps` sensitivity. | **`O(n²)` memory fails on full `53k` rows** (capped at `8k` subsample); tends toward mega-clusters (`51.4%` under `PCA-5`); cannot predict new rows natively. | **Offline Macro-to-Micro Taxonomy** *(on a stratified subsample or cluster centroids)*. |

#### 16.4 Finalized Tuned Targets & Live Defense Readiness

Moving from one-size-fits-all 25D mixed features to **task-matched features, tailored preprocessing, and leak-free Constrained Optuna** resolved every baseline flaw:

| Tuned Target | Inputs & Preprocessing | Constrained Optuna Winner | Structure & Quality | Validated Business Insight | Live / GUI API |
|---|---|---|---|---|---|
| **Tuned K-Means (`Everyday Guest Personas`)** | `behavioral_num_5` (`LeadTime`, `TotalNights`, `WeekendRatio`, `TotalGuests`, `TotalOfSpecialRequests`) -> `clip_yeo_johnson` -> `PCA(3)` (`72.52%` var) | **`K=7`** (`n_init=20`, from `5<=K<=8`, `6–25%` size rule) | **`Sil=0.3601`**, **`DB=0.8922`**, balanced **`9.78%–18.72%`** (`10-seed ARI=0.995`, `2017 Sil=0.347`) | 7 actionable personas: Cancel **`15.4%–47.6%` (`32.2pp`)**, Rev **`€133–€579` (`€446`)**, Repeat `14.3%`, `Corp+Dir 37.5%` | `main.py` + `live_predict.py` (**`92.46%` D6 Tree**) |
| **Tuned DBSCAN (`Outlier & Suspicious Screening`)** | `8` unclipped anomaly features (`LeadTime`, `TotalNights`, `TotalGuests`, `Babies`, `BookingChanges`, `DaysInWaitingList`, `PreviousCancellations`, `ADR`) -> `StandardScaler` (**No clip, No PCA**) | **`eps=1.5214, min=71`** (from `1%–6%` audit-queue rule; preserves `eps=1.30, min=50` manual reference) | `4` dense normal clusters (**`94.89%`** main bulk) + **`1,610` `-1` anomalies (`3.02%`)** | **`299.5x`** waitlist, **`40.6x`** prev cancels, **`27.5x`** babies, **`6.9x`** changes, `+5.98pp` cancel, **`77.9%`** cancel on `>=14n` stays | `dbscan_anomaly_screening.py` + `live_predict.py` (**`98.84%` D6 Tree**) |

All 6 Baseline (`No-PCA` & `PCA=5`) + Tuned (`K-Means` & `DBSCAN Outliers`) full-dataset models and their Depth-6 surrogate trees are pre-saved in `../artifacts/clustering/gui_full_models_bundle.joblib` (`5.93 MB`, 100% full `53,273` rows) for instant **`16.8–24.8 ms`** live defense predictions via `clustering.live_predict.predict_point_all_models`.


---

## 17. Clean 6-File Refactor, Upgraded `5%–40%` K-Means Constrained Optuna & Defense Justifications

### 17.1 Clean 6-File Package Architecture & Single Unified Bundle
All 13 overlapping legacy modules and both duplicate `.joblib` bundles were consolidated into a clean **6-module package** under `clustering/` plus one top-level orchestrator (`main.py`) and one unified full-dataset (`53,273` rows) bundle (`artifacts/clustering/models_bundle.joblib`, `5.93 MB`):
- `main.py`: Single end-to-end orchestrator running **Step 1 (Shared 25D Baseline)** -> **Step 2A (Tuned K-Means)** -> **Step 2B (Tuned DBSCAN Outliers)** -> **Bundle Export** (`artifacts/clustering/models_bundle.joblib`).
- `clustering/Mostafa/utils.py`: Shared evaluation (`evaluate_clustering`), raw unscaled profiling (`profile_clusters`, `derive_readable_columns`, `channel_ranges`), and Depth-6 surrogate Decision Tree helpers (`fit_surrogate_tree`, `evaluate_surrogate_tree`, `explain_tree_row`).
- `clustering/Mostafa/baseline.py`: Step 1 Shared 25D Mixed-Type Baseline (`4` `StandardScaler` numeric + `2` passthrough binary + `19` one-hot categorical; `No-PCA 25D` vs. `PCA=5` at `80.45%` variance; K-Means `K=5` + DBSCAN `min_samples=30` across the $\sqrt{2}$ one-hot cliff).
- `clustering/Mostafa/kmeans_tuned.py`: Step 2A Tuned K-Means (`behavioral_num_5 -> clip_yeo_johnson -> PCA=3 -> K=7`), canonical `KMEANS_PERSONAS`, embedded Constrained Optuna (`--tune`, upgraded `5%–40%` cluster-size guardrails), and leak-free `2015–2016 -> 2017` temporal + 10-seed/80%-subsample stability validation (`--validate`) with Hungarian persona alignment.
- `clustering/Mostafa/dbscan_tuned.py`: Step 2B Tuned DBSCAN Outlier Screening (`8` unclipped `StandardScaler` features, `eps=1.5214, min_samples=71`) + embedded Constrained Optuna (`--tune`, `1%–6%` audit queue) isolating extreme operational/fraud anomalies (`-1`).
- `clustering/Mostafa/predict.py`: Fast unified GUI-ready inference (`predict_point_all_models`, `--demo-all`) comparing Direct Model Assignment vs. Depth-6 Surrogate Decision Tree across all Baseline & Tuned models on 100% of `H2_cleaned3.csv` (`53,273` rows, `~20 ms` warm).
- `clustering/Mostafa/visuals.py`: Reproduces all presentation figures and CSV summaries in `outputs/clustering/`.

### 17.2 Upgraded K-Means Constrained Optuna (`5%–40%` Size Guardrail)
Relaxing K-Means Optuna's cluster-size guardrail from `6%–25%` to **`5%–40%`** removes the unfair penalty on valid `K=5` solutions (whose largest natural segment reaches `26.20%`, just `1.20 pp` above `25%`) while still blocking degenerate catch-all blobs (`> 40%`) and tiny noise scraps (`< 5%`). Running `python -m clustering.Mostafa.kmeans_tuned --tune --validate` (24 TPE trials, sampling 11 `(PCA, K)` configs) produced:

| PCA | Var Kept | K | Objective (`Sil - DB_pen`) | Silhouette | DB | Cluster Size Range | Meets `5%–40%`? |
|---|---:|---:|---:|---:|---:|---|---|
| `3` | `72.52%` | `6` | `0.3669` | `0.3669` | `0.9075` | `12.34%–24.65%` | `True` |
| `3` | `72.52%` | `8` | `0.3663` | `0.3663` | `0.8836` | `9.09%–18.72%` | `True` |
| **`3`** | **`72.52%`** | **`7`** | **`0.3601`** | **`0.3601`** | **`0.8922`** | **`9.78%–18.72%`** | **`True` (Selected Winner)** |
| `3` | `72.52%` | `5` | `0.3408` | `0.3408` | `0.9634` | `13.86%–24.89%` | `True` |
| `4` | `87.93%` | `7` | `0.3058` | `0.3218` | `1.1067` | `8.05%–22.88%` | `True` |
| `4` | `87.93%` | `8` | `0.2941` | `0.3125` | `1.1227` | `9.04%–18.60%` | `True` |
| `4` | `87.93%` | `6` | `0.2893` | `0.3128` | `1.1566` | `11.98%–24.68%` | `True` |
| `None` | `100.00%` | `8` | `0.2217` | `0.2659` | `1.2945` | `6.69%–22.75%` | `True` |
| `None` | `100.00%` | `7` | `0.2176` | `0.2612` | `1.2912` | `8.24%–23.03%` | `True` |
| `None` | `100.00%` | `6` | `0.2034` | `0.2550` | `1.3445` | `11.41%–24.62%` | `True` |
| `None` | `100.00%` | `5` | `0.1824` | `0.2394` | `1.3798` | `13.53%–26.20%` | `True` *(formerly rejected at 6–25%)* |

**Top-3 Held-Out Business Outcome Comparison (Zero-Leakage Tie-Breaker):**

| Rank | Config | Cancel Range (Spread) | ADR Range (Spread) | Revenue Range (Spread) | Max Family% | Max Repeat% | OTA Range | Corp+Dir Range | D6 Tree |
|---:|---|---|---|---|---:|---:|---|---|---:|
| `#1` | `PCA=3, K=6` | `15.3%–47.6% (32.32 pp)` | `EUR 96.5–124.1 (27.60)` | `EUR 133–497 (363.8)` | `17.74%` | `14.16%` | `43.8%–83.6%` | `7.4%–37.2%` | `94.32%` |
| `#2` | `PCA=3, K=8` | `16.0%–47.7% (31.69 pp)` | `EUR 93.7–126.1 (32.37)` | `EUR 134–578 (444.3)` | `22.67%` | `14.08%` | `37.3%–83.3%` | `7.2%–40.9%` | `91.74%` |
| **`#3`** | **`PCA=3, K=7`** | **`15.4%–47.6% (32.19 pp)`** | **`EUR 96.1–124.0 (27.85)`** | **`EUR 133–579 (446.3)`** | **`22.67%`** | **`14.30%`** | **`43.3%–83.2%`** | **`7.7%–37.5%`** | **`92.46%`** |

`PCA=3, K=7` stays the locked K-Means winner because changing the guardrail from `6%–25%` to `5%–40%` confirms `K=5` wasn't artificially blocked, while `K=7` beats `K=6` on held-out family capture (`22.67%` vs. `17.74%`) and peak booking revenue (`EUR 579` vs. `EUR 497`) without adding an 8th redundant cluster (`K=8` splits no further in revenue and drops D6 surrogate tree fidelity from `92.46%` to `91.74%`).

### 17.3 Full Defense Justification for Every Optuna Constraint

#### K-Means Persona Optuna (`clustering/Mostafa/kmeans_tuned.py`)
| Condition / Search Bound | Value | Why This Exact Choice (Statistical & Business Rationale) |
|---|---|---|
| PCA space | `n_components in {3, 4, None}` (`>= 70%` var) | Avoids extreme `PCA=2` compression while testing visualizable `3D` (`72.52%`), high-retention `4D` (`87.93%`), and full `5D` (`100%`). |
| Cluster count | `5 <= K <= 8` | Fewer than 5 merges distinct stay/guest tiers; more than 8 over-segments hotel playbooks into redundant rules. |
| Min cluster size | `min_pct >= 5.0%` (`~2,660+` bookings) | Prevents micro-clusters formed by tiny edge-case pockets instead of actionable marketing personas. |
| Max cluster size | `max_pct <= 40.0%` | Upgraded from `25%` so natural `K=5` partitions (`26.20%`) are evaluated fairly while blocking lazy catch-all mega-clusters (`> 40%`). |
| Composite objective | `Sil - 0.15 * max(0, DB - 1.0)` | Maximizes cluster cohesion/separation while softly penalizing overlapping clusters (`DB > 1.0`). |
| Tie-breaker | Held-out outcome spread + D6 tree | Uses zero-leakage outcomes (`Cancel%`, `ADR`, `TotalRevenue`, `Family%`, `Repeat%`) only after unsupervised tuning to pick `K=7`. |

#### DBSCAN Anomaly Optuna (`clustering/Mostafa/dbscan_tuned.py`)
| Condition / Search Bound | Value | Why This Exact Choice (Statistical & Business Rationale) |
|---|---|---|
| Feature scaling | Unclipped `StandardScaler` on 8 risk features | Preserves true extreme tail distances (`LeadTime`, `TotalNights`, `BookingChanges`, `DaysInWaitingList`, `PreviousCancellations`, `PreviousBookingsNotCanceled`, `Babies`, `ADR=0`) instead of erasing anomalies via Winsorization. |
| Epsilon & MinPts | `eps in [0.70, 1.55]`, `min_samples_sample in [10, 40]` (`~44–178` full) | Sweeps across the neighborhood density transition zone where routine bookings connect while multi-sigma anomalies remain isolated (`12,000`-row subsample scaled via $\sqrt{N_{full}/N_{sub}}$). |
| Noise audit rate | `1.0% <= noise_pct <= 6.0%` | `< 1%` misses extreme fraud/errors; `> 6%` (`> 3,200` bookings) overwhelms front-desk manual review queues. Tuned run hits `3.02%` (`1,610` bookings). |
| Cluster count cap | `2 <= n_clusters <= 25` | Prevents micro-sharding normal guests into dozens of fragmented density islands (`eps` too small). |
| Normal bulk intactness | `largest_cluster_pct >= 40.0%` | Guarantees normal routine bookings stay consolidated as coherent "normal" traffic (`94.89%` at `eps=1.5214`) rather than splintering. |
| Unsupervised objective | Mean outlier z-score separation (`outlier_z_ratio`) | Rewards settings where `-1` points sit maximally far from normal core centroids across the 8 standardized features—zero outcome leakage! |

---

## 18. Finalized 7D Zero-ADR DBSCAN Re-Tuning, Baseline `PCA=5` Scree Justification & All-6-Models Temporal Split

*(Final submission lock-in appended cleanly while preserving Sections 1–17 above.)*

### 18.1 Zero-Leakage 7D DBSCAN Re-Tuning (`ADR` Removed) & Profiling Cleanup (`clustering/Mostafa/dbscan_tuned.py`)

To keep pricing completely out of model training inputs across **all** models:
1. **`ADR` was removed from `DBSCAN_INPUT_FEATURES`**, leaving **7 unclipped operational risk inputs**: `LeadTime`, `TotalNights`, `TotalGuests`, `Babies`, `BookingChanges`, `DaysInWaitingList`, `PreviousCancellations` (`ADR` and `TotalRevenue` remain strictly held-out outcomes).
2. **`RequiredCarParkingSpaces` was removed from `HELDOUT_OUTCOME_FEATURES`**, leaving 7 held-out outcomes: `ADR`, `TotalRevenue`, `IsCanceled`, `HasFamily`, `IsRepeatedGuest`, `BookingChanges`, `DaysInWaitingList`.

Re-running Constrained Optuna (`1% <= noise% <= 6%`, `2 <= clusters <= 25`, `largest >= 40%`) on the 7D zero-ADR space locked **Rank #2 (`TUNED_DBSCAN_EPS = 1.5393, TUNED_DBSCAN_MIN_SAMPLES = 98`)** over the manual reference (`eps=1.3000, min=50`):

| Run | Space & Params | Structure | Sil / DB | Top Lifts (`Out / Norm`) | Key Business Insight (`D6 Tree`) |
|---|---|---|---|---|---|
| **Manual Best DBSCAN** | `7D`, `eps=1.3000, min=50` | `19` clusters (max `54.2%`) + `1,630` `-1` (`3.06%`) | — | `Wait 186.6x`, `PrevC 50.0x`, `Babies 22.8x` | Cancel `37.36% vs 29.87%`, Rev `EUR 531 vs 346`, Ultra-Long `76.71%` |
| **Optuna Tuned DBSCAN (Winner)** | **`7D`, `eps=1.5393, min=98`** | **`3` normal clusters (`95.49%` bulk) + `1,236` `-1` (`2.32%`)** | **`0.3989` / `0.9054`** | **`Wait 756.75x`, `PrevC 48.93x`, `Babies 15.40x`** | Cancel `35.19% vs 29.98%`, Rev `EUR 508 vs 348`, Ultra-Long **`76.15%`** (**`99.35%` D6 Tree**) |

**Full-Dataset 7D Normal (`n=52,037`) vs. Outlier (`n=1,236`) Profile & Audit Triggers (`dbscan_anomaly_normal_vs_outlier.csv`, `dbscan_anomaly_reason_breakdown.csv`):**
- **Enrichment lifts:** `DaysInWaitingList` `756.75x` (`41.65 vs 0.055`), `PreviousCancellations` `48.93x` (`0.828 vs 0.017`), `Babies` `15.40x` (`0.085 vs 0.006`), `BookingChanges` `6.57x` (`1.405 vs 0.214`), `IsRepeatedGuest` `6.31x` (`17.48% vs 2.77%`), `IsZeroADR` `3.03x` (`5.18% vs 1.71%`), `LeadTime` `1.81x` (`138.1d vs 76.4d`), `TotalNights` `1.63x` (`5.06 vs 3.10`), `HasFamily` `1.54x` (`14.97% vs 9.70%`), `TotalRevenue` `1.46x` (`EUR 508.37 vs EUR 348.43`), `IsCanceled` `1.17x` (`35.19% vs 29.98%`).
- **Concrete Audit Triggers (`1,236` flagged `-1` rows):** Waitlist Block `546` (`44.17%`), Serial Canceler `293` (`23.71%`), Chronic Modifier `257` (`20.79%`), Ultra-Long Stay `130` (`10.52%`, **`76.15%` cancel**, **`EUR 2,152.82`** rev), Baby/Extreme Party `87` (`7.04%`), Zero-Rate/Pricing Error `64` (`5.18%`), Extreme Advance Hold `42` (`3.40%`, `47.62%` cancel), Multi-Factor Rare Combination `23` (`1.86%`), Extreme High Rate `7` (`0.57%`).

---

### 18.2 Baseline 25D Scree Curve Justification (`PCA = 5`)

Inspecting the first 12 principal components of the scaled 25D baseline matrix (`X25`) explains why **`PCA = 5`** (and not `4`, `6`, or `7`) was selected alongside **`StandardScaler`** (chosen as the neutral textbook baseline because `RobustScaler` fails on `TotalGuests` `IQR=0`, `QuantileTransformer` distorts discrete gaps, and `MinMaxScaler` compresses normal traffic next to outliers):

| PC | Individual Var | Cumulative Var | Diagnostic Interpretation |
|---|---:|---:|---|
| `PC1` | `+24.79%` | `24.79%` | Dominant scaled numeric variance |
| `PC2` | `+19.14%` | `43.93%` | Dominant scaled numeric variance |
| `PC3` | `+15.14%` | `59.07%` | Core scaled numeric variance |
| `PC4` | `+14.81%` | `73.88%` | Below standard 80% cutoff |
| **`PC5`** | **`+6.57%`** | **`80.45%`** | **Exact first cut `>= 80%` (99.14% of numeric variance already kept)** |
| `PC6` | `+5.09%` | `85.55%` | Diminishing returns — mostly sparse one-hot/binary variance |
| `PC7` | `+3.35%` | `88.90%` | Sparse categorical/binary variance |
| `PC8` | `+3.14%` | `92.03%` | Sparse categorical/binary variance |

---

### 18.3 All-6-Models Pre-2017 (`2015–2016`) -> Post-2017 (`2017`) Temporal Split & Tuned-Only Profiling

Implemented in `clustering/Mostafa/visuals.py` (`evaluate_all_models_temporal_split` & `_plot_all_models_temporal_results`): all scalers, Winsorizer bounds, `PCA` transforms, K-Means centroids, DBSCAN `kd_tree` core-point lookups (`<= eps`, else `-1`), and Depth-6 surrogate trees were fit strictly on **Pre-2017 (`2015–2016`, `n=33,209`)** and evaluated on unseen **Post-2017 (`Jan–Aug 2017`, `n=20,064`)** bookings (`temporal_all_models_scores.csv`, `temporal_all_models_scores.png`):

| Model | Stage | Train Sil -> 2017 Sil | Train DB -> 2017 DB | Clusters (Tr -> 17) | Noise % (Tr -> 17) | Largest % (Tr -> 17) | Train D6 -> 2017 D6 Tree |
|---|---|---:|---:|---:|---:|---:|---:|
| Baseline K-Means (`No-PCA`) | Baseline | `0.1630 -> 0.1501` | `1.6366 -> 1.6853` | `5 -> 5` | `0.00% -> 0.00%` | `34.51% -> 28.96%` | `96.25% -> 94.64%` |
| Baseline DBSCAN (`No-PCA`) | Baseline | `0.1088 -> 0.0815` | `1.6971 -> 1.7324` | `41 -> 41` | `9.81% -> 16.77%` | `19.87% -> 17.55%` | `90.02% -> 87.81%` |
| Baseline K-Means (`PCA=5`) | Baseline | `0.2323 -> 0.2040` | `1.3214 -> 1.3924` | `5 -> 5` | `0.00% -> 0.00%` | `34.25% -> 28.85%` | `96.01% -> 94.71%` |
| Baseline DBSCAN (`PCA=5`) | Baseline | `0.1805 -> 0.1538` | `1.6786 -> 1.7733` | `15 -> 15` | `3.47% -> 7.92%` | `30.30% -> 27.88%` | `98.46% -> 95.28%` |
| **Tuned K-Means (`PCA=3, K=7`)** | **Tuned** | **`0.3506 -> 0.3467`** | **`0.8969 -> 0.9167`** | **`7 -> 7`** | `0.00% -> 0.00%` | `17.94% -> 22.57%` | `93.41% -> 92.59%` |
| **Tuned DBSCAN (`7D Outliers`)** | **Tuned** | **`0.3756 -> 0.3131`** | **`1.0359 -> 0.6179`** | **`3 -> 3`** | **`3.32% -> 2.36%`** | `94.02% -> 96.79%` | `99.24% -> 98.86%` |

**Tuned-Models-Only Train (`2015–2016`) vs. Post-2017 (`Jan–Aug 2017`) Profiling (`temporal_tuned_models_profiling.png`):**

1. **Tuned K-Means (`K=7`, Hungarian-aligned personas, `temporal_tuned_kmeans_profiling.csv`):**

| Aligned Cluster | Share % (`Tr -> 17`) | Drift (pp) | Cancel % (`Tr -> 17`) | ADR EUR (`Tr -> 17`) | Rev EUR (`Tr -> 17`) | Family % (`Tr -> 17`) | Repeat % (`Tr -> 17`) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `C0: Weekend OTA` | `13.16 -> 11.53` | `-1.63` | `17.65 -> 23.78` | `114.01 -> 128.85` | `348.53 -> 375.73` | `11.90 -> 9.81` | `0.98 -> 1.12` |
| `C1: Weekday High-ADR` | `17.00 -> 17.56` | `+0.57` | `20.16 -> 27.38` | `118.75 -> 135.92` | `263.54 -> 308.03` | `19.60 -> 15.69` | `1.35 -> 1.59` |
| `C2: Extended Families` | `15.53 -> 22.57` | `+7.04` | `28.19 -> 37.56` | `115.20 -> 133.77` | `548.27 -> 629.87` | `21.64 -> 22.68` | `0.06 -> 0.07` |
| `C3: Short Weekend Solo` | `9.83 -> 6.78` | `-3.05` | `20.56 -> 22.04` | `97.16 -> 104.42` | `244.65 -> 252.32` | `0.58 -> 0.59` | `8.46 -> 9.70` |
| `C4: High-Risk Mixed` | `17.94 -> 18.33` | `+0.39` | `42.67 -> 46.36` | `94.17 -> 111.96` | `414.41 -> 477.06` | `2.75 -> 2.20` | `0.37 -> 0.08` |
| `C5: High-Risk Weekday` | `13.25 -> 13.32` | `+0.07` | `44.08 -> 50.45` | `96.48 -> 116.62` | `246.74 -> 310.65` | `3.59 -> 6.21` | `1.07 -> 0.26` |
| `C6: Last-Min Loyalists` | `13.31 -> 9.90` | `-3.40` | `15.55 -> 13.24` | `91.42 -> 103.31` | `125.35 -> 141.03` | `1.45 -> 1.26` | `13.78 -> 17.82` |

2. **Tuned 7D DBSCAN Outliers (`1,103` / `3.32%` Train vs. `474` / `2.36%` `2017`, `temporal_tuned_dbscan_profiling.csv`):**

| Metric | Train Normal -> Outlier | Train Lift | 2017 Normal -> Outlier | 2017 Lift |
|---|---|---:|---|---:|
| `DaysInWaitingList (mean)` | `0.072 -> 42.045` | `584.12x` | `0.066 -> 9.224` | `140.72x` |
| `PreviousCancellations (mean)` | `0.023 -> 0.728` | `31.16x` | `0.006 -> 0.481` | `75.99x` |
| `Babies (mean)` | `0.004 -> 0.131` | `31.50x` | `0.002 -> 0.141` | `60.20x` |
| `BookingChanges (mean)` | `0.206 -> 1.252` | `6.08x` | `0.209 -> 1.639` | `7.83x` |
| `Zero-ADR Rate (%)` | `2.109 -> 4.805` | `2.28x` | `1.006 -> 5.485` | `5.45x` |
| `Repeat Guest Share (%)` | `2.853 -> 14.506` | `5.08x` | `2.624 -> 14.135` | `5.39x` |
| `Family Share (%)` | `9.135 -> 19.402` | `2.12x` | `10.026 -> 25.949` | `2.59x` |
| `TotalRevenue (EUR, mean)` | `318.019 -> 483.884` | `1.52x` | `393.090 -> 664.458` | `1.69x` |
| `Cancel Rate (%)` | `27.443 -> 35.449` | `1.29x` | `33.920 -> 39.451` | `1.16x` |

---

### 18.4 Tuned-Only Live Bundle (`0.68 MB`) & Self-Contained `clustering/Mostafa/main.py`

- **Tuned-Only Live Prediction & Surrogate Trees (`clustering/Mostafa/predict.py`):** Removed all 4 Baseline models from bundle export and live inference so `artifacts/clustering/models_bundle.joblib` strictly serves the **2 Tuned models** (`tuned_kmeans` + `tuned_dbscan_outliers`) and their Depth-6 surrogate trees (`0.68 MB`, `build=0.33s`, 80/20 holdout D6 fidelity: **`tuned_kmeans 92.46%`**, **`tuned_dbscan_outliers 99.35%`**). All 4 showcase demos (`--demo-all`) agree `YES / YES` between Direct Predict and Depth-6 Tree (`99.2%–100.0%` leaf purity) in **`5.36–6.58 ms`** warm.
- **Self-Contained Package Runner (`clustering/Mostafa/main.py`):** Added a standalone `main.py` inside `clustering/Mostafa/` (supporting both `python -m clustering.Mostafa.main` and `python clustering/Mostafa/main.py`) so root `main.py` edits do not disrupt this clustering module.


