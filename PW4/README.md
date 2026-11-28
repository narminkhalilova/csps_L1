# Practical Work 4: Machine Learning — Supervised and Unsupervised

## Session A: Concrete Compressive Strength (Supervised Learning)

### A1. Variables and Units
Dataset: UCI Concrete Compressive Strength (`id=165`, I-Cheng Yeh, 1998), 1030 laboratory tests (8 inputs + 1 target).

| Variable | Role | Type | Units |
| :--- | :--- | :--- | :--- |
| `cement` | Input | Continuous | $\text{kg/m}^3$ |
| `slag` (Blast Furnace Slag) | Input | Integer | $\text{kg/m}^3$ |
| `ash` (Fly Ash) | Input | Continuous | $\text{kg/m}^3$ |
| `water` | Input | Continuous | $\text{kg/m}^3$ |
| `superplastic` (Superplasticizer) | Input | Continuous | $\text{kg/m}^3$ |
| `coarse_agg` (Coarse Aggregate) | Input | Continuous | $\text{kg/m}^3$ |
| `fine_agg` (Fine Aggregate) | Input | Continuous | $\text{kg/m}^3$ |
| `age` | Input | Integer | $\text{days}$ |
| `strength` | Target | Continuous | $\text{MPa}$ |

Data download is separated into `fetch_concrete.py` (`data/concrete.csv`), while `sessionA.py` reads the local CSV so training and evaluation do not depend on network access.

### A2. Cleaning and Exploration
* **Duplicates & missing values:** 25 duplicate rows found (`1030 -> 1005` rows after `drop_duplicates().reset_index(drop=True)`), `0` missing values across all columns.
* **Why duplicates hurt train/test split:** If identical rows appear in both `X_train` and `X_test`, the model can effectively recognize an already-seen mix rather than generalizing to a genuinely new sample, giving an overly optimistic test score.
* **Numerical scales:** `coarse_agg` (mean `974.38`, max `1145.0`), `fine_agg` (mean `772.69`, max `992.6`), and `cement` (mean `278.63`, max `540.0`) have much larger numerical magnitudes and spreads than `superplastic` (mean `6.03`, max `32.2`). Distance-based models (`KNN`) and unscaled polynomial terms can be dominated by large-scale features without scaling.
* **Relationships (`results/A_strength_vs_cement_age.png`):** Higher `cement` generally associates with higher `strength`, though with substantial scatter at similar cement levels because other ingredients and curing time also matter. Against `age`, strength rises rapidly at early ages (first few weeks) and levels off / curves nonlinearly rather than growing along a single straight line across all days.

### A3. Train/Test Split
Cleaned data (`1005` rows) split with `test_size=0.2`, `random_state=42`: **804** training rows and **201** test rows.

### A4. Linear Regression
Fitted equation:

$$\widehat{\text{strength}} = -23.389 + 0.1167\,\text{cement} + 0.0981\,\text{slag} + 0.0846\,\text{ash} - 0.1314\,\text{water} + 0.3315\,\text{superplastic} + 0.0155\,\text{coarse\_agg} + 0.0206\,\text{fine\_agg} + 0.1106\,\text{age}$$

Units of coefficients: $\text{MPa}/(\text{kg/m}^3)$ for mix ingredients and $\text{MPa}/\text{day}$ for `age`.

| Model | Train RMSE (MPa) | Test RMSE (MPa) | Test MAE (MPa) | Train $R^2$ | Train Adj. $R^2$ | Test $R^2$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Linear Regression | 10.002 | 11.191 | 8.895 | 0.610 | 0.606 | 0.580 |

* **Residuals vs. $\log(\text{age})$ (`results/A_residuals_age.png`):** Residuals (`y_test - y_pred`) are not pure random white noise around zero across `age`: at very low ages (e.g., 1–3 days), the linear model tends to overpredict strength (negative residuals), whereas at intermediate/mature ages systematic curvature remains. A systematic pattern in residuals shows that a straight hyperplane misses nonlinear structure in the true relationship (here, nonlinear hydration/age dynamics and interactions between components).

### A5. Polynomial Regression
| Degree | $p$ | Train RMSE | Test RMSE | Train $R^2$ | Train Adj. $R^2$ | Test $R^2$ |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 1 | 8 | 10.002 | 11.191 | 0.610 | 0.606 | 0.580 |
| 2 | 44 | 6.989 | 8.308 | 0.809 | 0.798 | 0.769 |
| 3 | 164 | 4.396 | 5.952 | 0.925 | 0.905 | 0.881 |
| 4 | 494 | 2.334 | 39.410 | 0.979 | 0.945 | -4.206 |

* **Choice of degree:** **Degree 3** gives the best test performance (`Test RMSE = 5.952 MPa`, `Test R² = 0.881`), substantially improving over degree 1 and degree 2 without collapsing on unseen data.
* **What happens at degree 4:** With 8 base features, degree 4 expands to `p = 494` polynomial terms against `n = 804` training rows (nearly 0.61 features per training row). Train RMSE drops to `2.334` and Train $R^2$ reaches `0.979`, while Test RMSE explodes to `39.410` and Test $R^2$ drops to `-4.206` — classic high-variance overfitting.
* **Does adjusted $R^2$ alone protect against this?** No. Train adjusted $R^2$ is computed on the **training** set and still increases (`0.606 -> 0.798 -> 0.905 -> 0.945`) because the reduction in training residual sum of squares outweighs the penalty term $\frac{n-1}{n-p-1}$ when $n = 804$ and $p = 494$. Only held-out test evaluation exposes the severe generalization failure.

### A6. Classification: KNN and Decision Tree (`strength >= 40 MPa`)
Class proportions: `0` (`< 40 MPa`): `0.642`, `1` (`>= 40 MPa`): `0.358` (stratified split).

#### KNN Sweep (Scaled)
* `K=1`: train `0.9975`, test `0.8308`
* `K=3`: train `0.9341`, test `0.8010`
* `K=5`: train `0.9067`, test `0.8159`
* `K=7`: train `0.8930`, test `0.8358`
* `K=15`: train `0.8483`, test `0.8259`
* `K=25`: train `0.8408`, test `0.8060`
* `K=51`: train `0.8047`, test `0.7811`
* `K=101`: train `0.7575`, test `0.7363`

`K=7` achieves the highest single-split test accuracy (`0.8358`) with a moderate train-test gap (`0.8930` vs `0.8358`), whereas `K=1` overfits (`0.9975` train) and large `K` (`51`, `101`) underfits. At `K=5` (used in the baseline run), scaled test accuracy (`0.8159`) slightly exceeds unscaled (`0.8060`). Across 5 splits (`random_state = 0..4`) at `K=5`, test accuracies are `[0.8010, 0.8657, 0.8607, 0.8607, 0.8358]` (`mean = 0.8448`, `sd = 0.0271`). Because split-to-split standard deviation is `~0.027` (`2.7` percentage points), small differences around `0.01–0.02` on a single 201-row test set should be interpreted cautiously.

#### Decision Tree Sweep (`criterion="entropy"`)
* `max_depth=1` (2 leaves): train `0.7550`, test `0.7015`
* `max_depth=2` (4 leaves): train `0.7550`, test `0.7015`
* `max_depth=3` (8 leaves): train `0.8396`, test `0.7960`
* `max_depth=4` (16 leaves): train `0.8694`, test `0.8259`
* `max_depth=5` (26 leaves): train `0.8893`, test `0.8458`
* `max_depth=6` (38 leaves): train `0.9303`, test `0.8408`
* `max_depth=8` (61 leaves): train `0.9726`, test `0.8557`
* `max_depth=None` (80 leaves): train `0.9975`, test `0.8806`

As depth increases, the train-test gap widens (`0.7550` vs `0.7015` at depth 1–2 up to `0.9975` vs `0.8806` for unlimited depth with 80 leaves). Choosing `max_depth=4` (16 leaves, test accuracy `0.8259`) or `5` balances readability against accuracy: an unlimited tree (`80` leaves) gains test accuracy on this split (`0.8806`) at the cost of memorization and loss of human interpretability. The root split is `age <= 42.00`, which is physically sensible because concrete strength develops substantially over curing time.

### A7. Metrics and Thresholds (`results/A_metrics.csv`)
| Model | TP | FP | FN | TN | Accuracy | Precision | Recall | F1 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `knn K=5 scaled` | 53 | 18 | 19 | 111 | 0.816 | 0.746 | 0.736 | 0.741 |
| `tree depth=4` | 58 | 21 | 14 | 108 | 0.826 | 0.734 | 0.806 | 0.768 |

* **Dangerous error on a construction site:** **False Positive (FP)** — predicting that concrete reaches `>= 40 MPa` when it actually does not — is structurally hazardous because an under-strength batch could be accepted or loaded prematurely. **Precision** (`TP / (TP + FP)`) directly controls how often a positive (`>= 40 MPa`) prediction is actually true (and false negatives `FN` also matter if high-strength mixes are rejected unnecessarily).
* **Tree thresholds (`0.3, 0.5, 0.7, 0.9`):**
  * `0.3`: precision `0.656`, recall `0.875`
  * `0.5`: precision `0.732`, recall `0.833`
  * `0.7`: precision `0.848`, recall `0.389`
  * `0.9`: precision `0.897`, recall `0.361`
* Raising the threshold (e.g., to `0.7`) increases precision (`0.848`) and reduces false positives, at the cost of dropping recall sharply (`0.389`) — meaning many genuinely `>= 40 MPa` mixes are missed (more false negatives / rejected batches).

### A8. Feature Importance (`results/A_importances.csv`, `results/A_importances.png`)
| Feature | Raw Coef (Linear) | Std Coef (Linear) | Tree Importance | Perm Importance (KNN) |
| :--- | :---: | :---: | :---: | :---: |
| `cement` | 0.1167 | 12.1188 | 0.2895 | 0.1477 |
| `slag` | 0.0981 | 8.4373 | 0.0199 | 0.0635 |
| `ash` | 0.0846 | 5.4395 | 0.0000 | 0.0174 |
| `water` | -0.1314 | -2.8279 | 0.0371 | 0.0380 |
| `superplastic` | 0.3315 | 1.9708 | 0.1929 | 0.0362 |
| `coarse_agg` | 0.0155 | 1.1990 | 0.0080 | 0.0294 |
| `fine_agg` | 0.0206 | 1.6699 | 0.0861 | 0.0578 |
| `age` | 0.1106 | 6.8945 | 0.3666 | 0.1574 |

* **Raw vs. standardized coefficients:** Raw coefficients depend on feature units and scale (e.g., `superplastic` has the largest raw slope `+0.3315` because its range is narrow, up to `32.2`, whereas `cement` spans `102..540`). Standardized coefficients put every input on a 1-SD scale, revealing `cement` (`+12.12`), `slag` (`+8.44`), and `age` (`+6.89`) as strong positive drivers and `water` (`-2.83`) as a negative driver.
* **Agreement with domain knowledge & causality:** `age` and `cement` (alongside `water` / binders) align well with concrete curing and strength mechanics. However, feature importance measures predictive association in observational/experimental data, not guaranteed causal intervention effects (changing one ingredient in practice alters mix proportions, workability, and curing conditions).

### Bonus: Physics-Informed Features
Replacing `age` with `np.log(age)` and `water` with water-to-binder ratio $w/b = \text{water}/(\text{cement}+\text{slag}+\text{ash})$ (8 features total) gives **Test $R^2 = 0.8064$** with plain `LinearRegression` — jumping from `0.580` (8 raw features) using only 8 features, nearly matching degree-2 polynomial (`0.769`, 44 features) and approaching degree-3 (`0.881`, 164 features). Domain physics can capture nonlinear structure compactly without high-dimensional polynomial blow-up.

---

## Session B: Wine Chemistry (Unsupervised Learning)

### B1. Data and Scales
The `load_wine` dataset (`178` samples, `13` chemical measurements across `3` Italian cultivars; labels held out until B6). Largest ranges/standard deviations occur in `proline` (and `magnesium`), while variables like `nonflavanoid_phenols`, `hue`, and `ash` have small numerical scales.

### B2. PCA on Raw Data
* **PC1 explained variance ratio:** `0.9981` (`99.81%`).
* **PC1 loading:** `proline` has loading `1.000` (all other features near `0.000–0.018`).
* **Interpretation:** `proline` dominates raw PCA purely because its numerical values are in the hundreds/thousands, swamping variance in unscaled columns. This does **not** make it "the main chemical difference between the wines" as a whole — it is a scale artifact of unstandardized PCA.

### B3. Scaled PCA (`results/B_scree.png`, `results/B_pc_scatter_plain.png`)
* **Cumulative variance:** PC1 (`0.3620`), PC2 (`0.5541`), PC3 (`0.6653`), PC4 (`0.7360`), PC5 (`0.8016`), PC6 (`0.8510`), PC7 (`0.8934`), PC8 (`0.9202`), ..., PC13 (`1.0000`).
* **Components for >= 90% variance:** **8** components (`0.9202` at PC8; 7 components reach `0.8934`).
* **PC1 + PC2 variance:** `0.5541` (`55.41%`).
* **Loadings & chemical meaning:** On PC1, phenolic/color/flavanoid/proline measurements (`flavanoids` `+0.423`, `total_phenols` `+0.395`, `od280/od315_of_diluted_wines` `+0.376`, `proline` `+0.287`) contrast against `nonflavanoid_phenols` (`-0.299`), `malic_acid` (`-0.245`), and `alcalinity_of_ash` (`-0.239`). On PC2, `color_intensity` (`+0.530`), `alcohol` (`+0.484`), `proline` (`+0.365`), and `ash` (`+0.316`) have strong positive loadings while `hue` (`-0.279`) is negative.
* **Visual inspection:** The uncolored `PC1–PC2` scatter suggests roughly **3** groups/regions.

### B4. K-Means Clustering (`results/B_elbow.png`)
* **Different `random_state` values (`n_init=1`, `k=3`):** Inertia varies slightly (`1277.93` to `1282.46`) because different initializations can converge to slightly different local minima. `n_init=10` runs K-Means 10 times from different starts and keeps the lowest-inertia solution.
* **Elbow curve (`k=1..10`, `n_init=10`):** Inertia drops from `2314.00` (`k=1`) to `1659.01` (`k=2`) and `1277.93` (`k=3`), then flattens more gradually (`1180.74` at `k=4`, `1110.37` at `k=5`, ..., `864.58` at `k=10`). Choosing **`k=3`** matches the elbow bend and the structure of the data.
* **Why not just minimize inertia?** Inertia always decreases as `k` increases (reaching `0` when `k = n`, every point is its own cluster), so minimizing inertia alone would pick `k = n` instead of finding meaningful groupings.

### B5. Cluster Profiles (`k=3`, `results/B_pc_scatter_clusters.png`)
* **Cluster sizes:** `[65, 51, 62]` (total `178`).
* **Largest differences across cluster centres (in original units):** `proline` (range `590.06`, from `510.17` to `1100.23`), `magnesium` (`15.23`), `color_intensity` (`4.26`), `alcalinity_of_ash` (`3.78`), `flavanoids` (`2.18`).
* **Cluster chemistry summaries:**
  * Cluster 0 (`n=65`): lower alcohol (`12.25`), moderate `proline` (`510.17`), moderate `flavanoids` (`2.05`), and lower `color_intensity` (`2.97`).
  * Cluster 1 (`n=51`): higher `malic_acid` (`3.31`) and `alcalinity_of_ash` (`21.24`), lower `flavanoids` (`0.82`) and `od280/od315` (`1.70`), with high `color_intensity` (`7.23`).
  * Cluster 2 (`n=62`): highest `proline` (`1100.23`), highest `alcohol` (`13.68`), high `flavanoids` (`3.00`), and low `alcalinity_of_ash` (`17.46`).

### B6. Agreement with Cultivars (`results/B_agreement.csv`)
| Version (`k=3`) | Agreement |
| :--- | :---: |
| `scaled` | `0.9663` (`172 / 178`) |
| `raw` | `0.7022` (`125 / 178`) |
| `PC1-PC2 of scaled` | `0.9663` (`172 / 178`) |

* **Explanation:** Scaling makes all 13 chemical measurements contribute comparably to Euclidean distances, raising agreement from `0.7022` (raw, dominated by unscaled magnitudes) to `0.9663`. Keeping `PC1–PC2` of the scaled data retains the main separation structure (`0.9663` agreement) without labels, showing that the three grape cultivars have distinct chemical profiles reflected in their measurements.

### B7. Snakemake Workflow
* **Reproduce everything with one command (from `PW4/` with `cspc` active):** `snakemake --cores 1`
* **Dry run (`snakemake -n`):** Builds the DAG (`fetch`, `session_b`, `session_a`, `all`) and prints planned jobs without executing commands.
* **After deleting `data/` and `results/` and running `snakemake --cores 1`:** Missing outputs trigger execution of `session_b`, `fetch`, `session_a`, and `all` in dependency order.
* **Running `snakemake --cores 1` a second time:** Nothing runs (`Nothing to be done`), because all output files exist and are newer than their inputs.
* **Editing a hyperparameter in `sessionA.py` and rerunning:** `session_a` (and downstream `all`) reruns because `sessionA.py` is listed as an input to `session_a` and now has a newer timestamp than `results/A_metrics.csv`. `fetch` does **not** rerun because `data/concrete.csv` is already present and its inputs/code did not change.

### Bonus: Supervised vs. Unsupervised Comparison
On the stratified split (`test_size=0.25, random_state=42`), both `StandardScaler() + KNeighborsClassifier(5)` and `StandardScaler() + PCA(n_components=2) + KNeighborsClassifier(5)` achieve `0.9333` test accuracy (`42 / 45` test samples), compared with `0.9663` unsupervised cluster agreement on all `178` wines in B6. The comparison is **not completely fair** because the B6 agreement score is computed in-sample across all 178 points and takes the majority cultivar per cluster after fitting (`table.max(axis=0).sum() / len(cultivar)`), whereas the supervised accuracy is evaluated on a held-out 25% test set (`45` wines) with fixed class-to-label predictions.