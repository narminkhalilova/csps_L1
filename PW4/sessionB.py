# pw4 session b: wine chemistry, unsupervised learning
# labels (cultivar) are hidden until B6, and used only for checking
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.datasets import load_wine
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.neighbors import KNeighborsClassifier
from sklearn.model_selection import train_test_split

import os
os.makedirs("results", exist_ok=True)

# ---------- B1: load and hide the labels ----------
wine = load_wine(as_frame=True)
X = wine.data              # 178 rows x 13 measurements
cultivar = wine.target     # 0/1/2, set aside until B6
print("shape:", X.shape)
print(wine.DESCR[:1200])
print(X.describe().round(2).T)
print()

# ---------- B2: PCA on the raw data ----------
pca_raw = PCA()            # keep all components
pca_raw.fit(X)
print("=== B2: raw PCA ===")
print("explained variance ratio PC1:", round(pca_raw.explained_variance_ratio_[0], 4))
pc1_raw = pd.Series(pca_raw.components_[0], index=X.columns)
print("PC1 loadings, sorted:")
print(pc1_raw.sort_values(key=abs, ascending=False).round(3))
print()

# ---------- B3: scale, then PCA again ----------
scaler = StandardScaler()
Z = scaler.fit_transform(X)
print("column means after scaling (should be ~0):", np.round(Z.mean(axis=0)[:3], 6))
print("column stds after scaling  (should be 1):", np.round(Z.std(axis=0)[:3], 6))

pca = PCA()
scores = pca.fit_transform(Z)
ratios = pca.explained_variance_ratio_
cum = np.cumsum(ratios)
print("\n=== B3: scaled PCA ===")
for i, (r, c) in enumerate(zip(ratios, cum), start=1):
    print(f"PC{i:2d}  ratio={r:.4f}  cumulative={c:.4f}")
n90 = int(np.argmax(cum >= 0.9) + 1)
print("components to keep 90%:", n90)
print("PC1+PC2 keeps:", round(cum[1], 4))

# scree plot
fig, ax = plt.subplots(figsize=(7, 4.5))
idx = np.arange(1, len(ratios) + 1)
ax.bar(idx, ratios, label="explained ratio")
ax.plot(idx, cum, "o-", color="tab:orange", label="cumulative")
ax.axhline(0.9, color="red", linestyle="--", label="0.9")
ax.set_xlabel("principal component")
ax.set_ylabel("explained variance ratio")
ax.set_xticks(idx)
ax.legend()
ax.set_title("scree plot (scaled data)")
fig.tight_layout()
fig.savefig("results/B_scree.png", dpi=150)

load = pd.DataFrame(pca.components_[:2].T, index=X.columns, columns=["PC1", "PC2"])
print("\nloadings PC1 and PC2, sorted by PC1:")
print(load.sort_values("PC1").round(3))
print()

# scatter on PC1-PC2 in one colour: how many groups by eye?
fig, ax = plt.subplots(figsize=(6, 5))
ax.scatter(scores[:, 0], scores[:, 1], s=20)
ax.set_xlabel("PC1")
ax.set_ylabel("PC2")
ax.set_title("wines on PC1-PC2 (no colour)")
fig.tight_layout()
fig.savefig("results/B_pc_scatter_plain.png", dpi=150)

# ---------- B4: K-Means ----------
print("=== B4a: inertia for n_init=1, random_state 0..7, k=3 ===")
inertias_single = []
for rs in range(8):
    km1 = KMeans(n_clusters=3, init="k-means++", n_init=1, random_state=rs)
    km1.fit(Z)
    inertias_single.append(km1.inertia_)
    print(f"random_state={rs}  inertia={km1.inertia_:.2f}")

print("\n=== B4b: inertia for k=1..10, n_init=10 ===")
ks = list(range(1, 11))
inertias = []
for k in ks:
    km_k = KMeans(n_clusters=k, init="k-means++", n_init=10, random_state=0)
    km_k.fit(Z)
    inertias.append(km_k.inertia_)
    print(f"k={k:2d}  inertia={km_k.inertia_:.2f}")

fig, ax = plt.subplots(figsize=(6, 4))
ax.plot(ks, inertias, "o-")
ax.set_xlabel("k (number of clusters)")
ax.set_ylabel("inertia")
ax.set_title("elbow plot")
ax.set_xticks(ks)
fig.tight_layout()
fig.savefig("results/B_elbow.png", dpi=150)

# ---------- B5: what are the clusters? ----------
K = 3
km = KMeans(n_clusters=K, init="k-means++", n_init=10, max_iter=300, random_state=0)
km.fit(Z)
print("\n=== B5: clusters with k =", K, "===")
print("cluster sizes:", np.bincount(km.labels_))
centres = pd.DataFrame(scaler.inverse_transform(km.cluster_centers_), columns=X.columns)
print("centres in real units:")
print(centres.round(2).T)
spread = centres.max() - centres.min()
print("\nmeasurements that differ most between centres (range):")
print(spread.sort_values(ascending=False).head(5).round(2))

fig, ax = plt.subplots(figsize=(6, 5))
ax.scatter(scores[:, 0], scores[:, 1], c=km.labels_, cmap="viridis", s=20)
ax.set_xlabel("PC1")
ax.set_ylabel("PC2")
ax.set_title(f"K-Means clusters (k={K}) on PC1-PC2")
fig.tight_layout()
fig.savefig("results/B_pc_scatter_clusters.png", dpi=150)

# ---------- B6: the reveal ----------
def agreement(labels, truth):
    table = pd.crosstab(truth, labels)
    return table, table.max(axis=0).sum() / len(truth)

# (i) scaled data
km_scaled = KMeans(n_clusters=3, init="k-means++", n_init=10, random_state=0).fit(Z)
ct_s, ag_s = agreement(km_scaled.labels_, cultivar)
# (ii) raw data, no scaling
km_raw = KMeans(n_clusters=3, init="k-means++", n_init=10, random_state=0).fit(X.values)
ct_r, ag_r = agreement(km_raw.labels_, cultivar)
# (iii) first two principal components of the scaled data
km_pc = KMeans(n_clusters=3, init="k-means++", n_init=10, random_state=0).fit(scores[:, :2])
ct_p, ag_p = agreement(km_pc.labels_, cultivar)

print("\n=== B6: crosstabs and agreement ===")
print("(i) scaled:\n", ct_s)
print("(ii) raw:\n", ct_r)
print("(iii) PC1-PC2 of scaled:\n", ct_p)
agree = pd.DataFrame({
    "version": ["scaled", "raw", "PC1-PC2 of scaled"],
    "agreement": [round(ag_s, 4), round(ag_r, 4), round(ag_p, 4)],
})
print(agree)
agree.to_csv("results/B_agreement.csv", index=False)

# ---------- bonus: do labels buy accuracy? ----------
Xtr, Xte, ytr, yte = train_test_split(X, cultivar, test_size=0.25,
                                      random_state=42, stratify=cultivar)
m_plain = make_pipeline(StandardScaler(), KNeighborsClassifier(5)).fit(Xtr, ytr)
m_pca = make_pipeline(StandardScaler(), PCA(n_components=2),
                      KNeighborsClassifier(5)).fit(Xtr, ytr)
print("\n=== bonus: supervised test accuracy ===")
print("knn on scaled 13 features:", round(m_plain.score(Xte, yte), 4))
print("knn on scaled PCA 2 features:", round(m_pca.score(Xte, yte), 4))
