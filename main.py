from pathlib import Path
from shutil import copyfileobj
from urllib.request import urlretrieve
from zipfile import ZipFile

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import PercentFormatter
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA, TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import pairwise_distances, silhouette_score
from sklearn.preprocessing import MultiLabelBinarizer, StandardScaler

# Cache the download and extract only missing files.
folder = Path("data/ml-32m")
missing = [f for f in ("movies.csv", "ratings.csv", "tags.csv") if not (folder / f).is_file()]
if missing:
    folder.mkdir(parents=True, exist_ok=True)
    archive = folder.with_suffix(".zip")
    if not archive.is_file():
        tmp = archive.with_suffix(".part")
        urlretrieve("https://files.grouplens.org/datasets/movielens/ml-32m.zip", tmp)
        tmp.replace(archive)
    with ZipFile(archive) as z:
        for name in missing:
            target = folder / name
            tmp = target.with_suffix(".part")
            with z.open(f"{folder.name}/{name}") as src, tmp.open("wb") as dst:
                copyfileobj(src, dst)
            tmp.replace(target)

# Count and sum all ratings. MovieLens IDs are small enough to index directly.
movies = pd.read_csv(folder / "movies.csv").set_index("movieId")
ids = movies.index.to_numpy()
bins = int(ids.max()) + 1
sums, counts = np.zeros(bins), np.zeros(bins, dtype=np.int64)
types = {"movieId": "int32", "rating": "float32"}

for chunk in pd.read_csv(folder / "ratings.csv", usecols=list(types),
                         dtype=types, chunksize=2_000_000):
    i = chunk["movieId"].to_numpy()
    counts += np.bincount(i, minlength=bins)
    sums += np.bincount(i, weights=chunk["rating"].to_numpy(), minlength=bins)

n = counts[ids]
prior = sums.sum() / counts.sum()
year = pd.to_numeric(movies["title"].str.extract(r"\((\d{4})\)\s*$", expand=False))
numeric = np.column_stack((
    year.fillna(year.median()),
    (sums[ids] + 50 * prior) / (n + 50),
    np.log1p(n),
)).astype(np.float32)

mlb = MultiLabelBinarizer()
genres = mlb.fit_transform([
    s.split("|") if s and s != "(no genres listed)" else []
    for s in movies["genres"].fillna("")
]).astype(np.float32)

text = (pd.read_csv(folder / "tags.csv", usecols=["movieId", "tag"],
                    dtype={"movieId": "int32", "tag": str})
        .dropna(subset=["tag"]).groupby("movieId", sort=False)["tag"].agg(" ".join)
        .reindex(movies.index, fill_value=""))
tfidf = TfidfVectorizer(max_features=500, min_df=3, max_df=0.8,
                        stop_words="english", dtype=np.float32)
tags = TruncatedSVD(15, random_state=42).fit_transform(tfidf.fit_transform(text))
X = np.column_stack((genres, StandardScaler().fit_transform(numeric),
                     StandardScaler(with_mean=False).fit_transform(tags)))
pca = PCA(25, random_state=42)
P = np.ascontiguousarray(pca.fit_transform(X), dtype=np.float32)
del X, text

# Score each candidate on the same movies, separate from its centroid fit.
def fit_k(data, k):
    return KMeans(n_clusters=k, n_init=10, random_state=42).fit(data)

train, valid = np.random.default_rng(42).choice(len(P), (2, 4_000), replace=False)
A, B = P[train], P[valid]
D = pairwise_distances(B)  # ~61 MiB; reuse for every k
ks, scores = range(2, 9), []
for k in ks:
    predicted = fit_k(A, k).predict(B)
    scores.append(silhouette_score(D, predicted, metric="precomputed")
                  if np.unique(predicted).size > 1 else np.nan)
del D

best = np.nanargmax(scores)
k = ks[best]
model = fit_k(P, k)
labels = model.labels_
movies["cluster"] = labels
print(f"Selected k={k} | Sample validation silhouette: {scores[best]:.3f}")

fig, (ax, score_ax, heat_ax) = plt.subplots(1, 3, figsize=(16, 5), constrained_layout=True)
for c, center in enumerate(model.cluster_centers_):
    rows = np.flatnonzero(labels == c)
    distance_sq = ((P[rows] - center) ** 2).sum(axis=1)
    nearest = rows[distance_sq.argsort()[:5]]
    print(f"C{c} ({rows.size:,} movies): {movies['title'].iloc[nearest].tolist()}")

    ax.scatter(*B[labels[valid] == c, :2].T, color=f"C{c}", s=8, alpha=.5,
               linewidths=0, label=f"C{c} ({rows.size:,})")
    ax.scatter(*center[:2], color=f"C{c}", marker="X", s=75, edgecolors="black")

var = pca.explained_variance_ratio_
ax.set(title="Movie clusters · X marks centers",
       xlabel=f"PC1 ({var[0]:.1%})", ylabel=f"PC2 ({var[1]:.1%})")
ax.legend(ncol=2, fontsize=8, markerscale=2)

score_ax.plot(ks, scores, "o-")
score_ax.axvline(k, color="0.5", linestyle="--")
score_ax.set(title="Choosing k", xlabel="Number of clusters",
             ylabel="Validation silhouette", xticks=ks)

profile = pd.DataFrame(genres, columns=mlb.classes_).groupby(labels).mean().reindex(range(k))
shown = (profile.max() - profile.min()).nlargest(10).index
im = heat_ax.imshow(profile[shown], aspect="auto", cmap="viridis", vmin=0, vmax=1)
heat_ax.set(title="Genres that distinguish clusters",
            xticks=range(len(shown)), xticklabels=shown,
            yticks=range(k), yticklabels=[f"C{c}" for c in range(k)])
plt.setp(heat_ax.get_xticklabels(), rotation=45, ha="right")
fig.colorbar(im, ax=heat_ax, format=PercentFormatter(1))
plt.show()