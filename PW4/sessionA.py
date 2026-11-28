# pw4 session a: concrete compressive strength, supervised learning
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import (mean_squared_error, mean_absolute_error, r2_score,
                             accuracy_score, precision_score, recall_score,
                             f1_score, confusion_matrix)
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier, export_text
from sklearn.inspection import permutation_importance

os.makedirs("results", exist_ok=True)

# ---------- a2: clean and look ----------
df = pd.read_csv("data/concrete.csv")
print("raw shape:", df.shape)
print("duplicates:", df.duplicated().sum())
print("missing values per column:\n", df.isna().sum())
df = df.drop_duplicates().reset_index(drop=True)
print("clean shape:", df.shape)
print(df.describe().round(2).T)

features = [c for c in df.columns if c != "strength"]
X = df[features]
y = df["strength"]

fig, axes = plt.subplots(1, 2, figsize=(10, 4))
axes[0].scatter(df["cement"], y, s=10)
axes[0].set_xlabel("cement (kg/m3)")
axes[0].set_ylabel("strength (MPa)")
axes[1].scatter(df["age"], y, s=10)
axes[1].set_xlabel("age (days)")
axes[1].set_ylabel("strength (MPa)")
fig.tight_layout()
fig.savefig("results/A_strength_vs_cement_age.png", dpi=150)

# ---------- a3: split ----------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42)
print("\ntrain rows:", len(X_train), " test rows:", len(X_test))

# ---------- a4: linear regression ----------
def adj_r2(r2, n, p):
    return 1 - (1 - r2) * (n - 1) / (n - p - 1)

lin = LinearRegression(fit_intercept=True).fit(X_train, y_train)
print("\n=== a4: linear regression ===")
print("intercept:", round(lin.intercept_, 3))
for name, b in zip(features, lin.coef_):
    print(f"{name:14s} {b: .4f}")

p = X_train.shape[1]
def row(model_name, Xtr, ytr, Xte, yte, model):
    ptr = model.predict(Xtr)
    pte = model.predict(Xte)
    r2_tr = r2_score(ytr, ptr)
    return {
        "model": model_name,
        "train_rmse": np.sqrt(mean_squared_error(ytr, ptr)),
        "test_rmse": np.sqrt(mean_squared_error(yte, pte)),
        "test_mae": mean_absolute_error(yte, pte),
        "train_r2": r2_tr,
        "train_adj_r2": adj_r2(r2_tr, len(ytr), p),
        "test_r2": r2_score(yte, pte),
    }

lin_table = pd.DataFrame([row("linear", X_train, y_train, X_test, y_test, lin)])
print(lin_table.round(3).T)

# residuals on the test set against age, log x-axis
res = y_test - lin.predict(X_test)
fig, ax = plt.subplots(figsize=(7, 4))
ax.scatter(X_test["age"], res, s=12)
ax.set_xscale("log")
ax.axhline(0, color="black", linewidth=0.8)
ax.set_xlabel("age (days, log scale)")
ax.set_ylabel("residual (MPa)")
ax.set_title("linear model: test residuals vs age")
fig.tight_layout()
fig.savefig("results/A_residuals_age.png", dpi=150)

# ---------- a5: polynomial regression ----------
poly_rows = []
for d in [1, 2, 3, 4]:
    pm = make_pipeline(PolynomialFeatures(degree=d, include_bias=False),
                       StandardScaler(), LinearRegression())
    pm.fit(X_train, y_train)
    n_feat = pm[0].n_output_features_
    r = row(f"degree {d}", X_train, y_train, X_test, y_test, pm)
    r["p"] = n_feat
    # adjusted R2 uses the expanded number of features
    r["train_adj_r2"] = adj_r2(r["train_r2"], len(y_train), n_feat)
    poly_rows.append(r)
poly_table = pd.DataFrame(poly_rows)[["model", "p", "train_rmse", "test_rmse",
                                       "train_r2", "train_adj_r2", "test_r2"]]
print("\n=== a5: polynomial regression ===")
print(poly_table.round(3).to_string(index=False))

# ---------- a6: classification ----------
threshold = 40
y_class = (df["strength"] >= threshold).astype(int)   # 1 = reaches 40 MPa
Xc = X                                                 # strength is NOT an input
Xc_train, Xc_test, c_train, c_test = train_test_split(
    Xc, y_class, test_size=0.2, random_state=42, stratify=y_class)
print("\nclass proportions:\n", y_class.value_counts(normalize=True).round(3))

# knn sweep, scaled pipeline
ks = [1, 3, 5, 7, 15, 25, 51, 101]
knn_rows = []
for k in ks:
    m = make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=k))
    m.fit(Xc_train, c_train)
    knn_rows.append({"K": k, "train_acc": m.score(Xc_train, c_train),
                     "test_acc": m.score(Xc_test, c_test)})
knn_table = pd.DataFrame(knn_rows)
print("\n=== a6: knn sweep (scaled) ===")
print(knn_table.round(4).to_string(index=False))

fig, ax = plt.subplots(figsize=(6, 4))
ax.plot(knn_table["K"], knn_table["train_acc"], "o-", label="train")
ax.plot(knn_table["K"], knn_table["test_acc"], "o-", label="test")
ax.set_xscale("log")
ax.set_xlabel("K (log scale)")
ax.set_ylabel("accuracy")
ax.legend()
fig.tight_layout()
fig.savefig("results/A_knn_sweep.png", dpi=150)

# K is chosen by reading the sweep table above. Set it here after you read it.
K_CHOICE = 5
knn_scaled = make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=K_CHOICE))
knn_scaled.fit(Xc_train, c_train)
knn_raw = KNeighborsClassifier(n_neighbors=K_CHOICE).fit(Xc_train, c_train)
print(f"\nK={K_CHOICE}  test acc scaled={knn_scaled.score(Xc_test, c_test):.4f}  "
      f"unscaled={knn_raw.score(Xc_test, c_test):.4f}")

# five different splits, same K
split_accs = []
for rs in range(5):
    a, b, c, d = train_test_split(Xc, y_class, test_size=0.2,
                                  random_state=rs, stratify=y_class)
    m = make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=K_CHOICE))
    m.fit(a, c)
    split_accs.append(m.score(b, d))
print("test acc over splits 0..4:", np.round(split_accs, 4),
      " mean=%.4f sd=%.4f" % (np.mean(split_accs), np.std(split_accs, ddof=1)))

# decision tree depth sweep
depths = [1, 2, 3, 4, 5, 6, 8, None]
tree_rows = []
for md in depths:
    t = DecisionTreeClassifier(criterion="entropy", max_depth=md,
                               min_samples_leaf=1, random_state=0)
    t.fit(Xc_train, c_train)
    tree_rows.append({"max_depth": "None" if md is None else md,
                      "leaves": t.get_n_leaves(),
                      "train_acc": t.score(Xc_train, c_train),
                      "test_acc": t.score(Xc_test, c_test)})
tree_table = pd.DataFrame(tree_rows)
print("\n=== a6: tree depth sweep ===")
print(tree_table.round(4).to_string(index=False))

plot_depths = [d if d is not None else 12 for d in depths]
fig, ax = plt.subplots(figsize=(6, 4))
ax.plot(plot_depths, tree_table["train_acc"], "o-", label="train")
ax.plot(plot_depths, tree_table["test_acc"], "o-", label="test")
ax.set_xlabel("max depth (None plotted as 12)")
ax.set_ylabel("accuracy")
ax.legend()
fig.tight_layout()
fig.savefig("results/A_tree_depth.png", dpi=150)

# depth is chosen by reading the sweep. Set it here after you read it.
DEPTH_CHOICE = 4
tree = DecisionTreeClassifier(criterion="entropy", max_depth=DEPTH_CHOICE,
                              min_samples_leaf=1, random_state=0).fit(Xc_train, c_train)
print("\ntree depth:", tree.get_depth(), " leaves:", tree.get_n_leaves())
print(export_text(tree, feature_names=features, max_depth=2))

# ---------- a7: metrics that matter ----------
def metrics_row(name, model, Xte, yte):
    pred = model.predict(Xte)
    tn, fp, fn, tp = confusion_matrix(yte, pred).ravel()
    return {"model": name, "TP": tp, "FP": fp, "FN": fn, "TN": tn,
            "accuracy": accuracy_score(yte, pred),
            "precision": precision_score(yte, pred),
            "recall": recall_score(yte, pred),
            "f1": f1_score(yte, pred)}

metrics = pd.DataFrame([
    metrics_row(f"knn K={K_CHOICE} scaled", knn_scaled, Xc_test, c_test),
    metrics_row(f"tree depth={DEPTH_CHOICE}", tree, Xc_test, c_test),
])
print("\n=== a7: metrics ===")
print(metrics.round(3).T)
metrics.to_csv("results/A_metrics.csv", index=False)

# thresholds for one model (the tree)
proba = tree.predict_proba(Xc_test)[:, 1]
print("\n=== a7: tree at different thresholds ===")
for t in [0.3, 0.5, 0.7, 0.9]:
    pred = (proba >= t).astype(int)
    print(f"threshold {t}: precision={precision_score(c_test, pred, zero_division=0):.3f} "
          f"recall={recall_score(c_test, pred, zero_division=0):.3f}")

# ---------- a8: feature importance ----------
std_lin = make_pipeline(StandardScaler(), LinearRegression()).fit(X_train, y_train)
std_coef = std_lin[-1].coef_

perm_knn = permutation_importance(knn_scaled, Xc_test, c_test, scoring="f1",
                                  n_repeats=20, random_state=0)
imp = pd.DataFrame({
    "raw_coef_linear": lin.coef_,
    "std_coef_linear": std_coef,
    "tree_importance": tree.feature_importances_,
    "perm_importance_knn": perm_knn.importances_mean,
}, index=features)
print("\n=== a8: importances ===")
print(imp.round(4))
imp.to_csv("results/A_importances.csv")

fig, axes = plt.subplots(1, 3, figsize=(13, 4))
for ax, col in zip(axes, ["std_coef_linear", "tree_importance", "perm_importance_knn"]):
    imp[col].sort_values().plot.barh(ax=ax)
    ax.set_title(col)
fig.tight_layout()
fig.savefig("results/A_importances.png", dpi=150)

# ---------- bonus: physics-based features ----------
bon = df.copy()
bon["log_age"] = np.log(bon["age"])
bon["wb"] = bon["water"] / (bon["cement"] + bon["slag"] + bon["ash"])
Xb = bon[["cement", "slag", "ash", "wb", "superplastic",
          "coarse_agg", "fine_agg", "log_age"]]
Xb_tr, Xb_te, yb_tr, yb_te = train_test_split(Xb, y, test_size=0.2, random_state=42)
bl = LinearRegression().fit(Xb_tr, yb_tr)
print("\n=== bonus: physics features, linear ===")
print("features:", Xb.shape[1], " test r2:", round(r2_score(yb_te, bl.predict(Xb_te)), 4))
