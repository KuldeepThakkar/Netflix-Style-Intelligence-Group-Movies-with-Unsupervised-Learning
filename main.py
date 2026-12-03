from pathlib import Path
from urllib.request import urlretrieve
from zipfile import ZipFile

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.cluster import KMeans
from sklearn.decomposition import PCA, TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import MultiLabelBinarizer, StandardScaler

# 1) Download MovieLens 32M and read movie metadata
DATA = Path("data")
DATA.mkdir(exist_ok=True)
archive = DATA / "ml-32m.zip"
urlretrieve("https://files.grouplens.org/datasets/movielens/ml-32m.zip", archive)

with ZipFile(archive) as z:
    for name in ("movies.csv", "ratings.csv", "tags.csv"):
        z.extract(f"ml-32m/{name}", DATA)

folder = DATA / "ml-32m"
movies = pd.read_csv(folder / "movies.csv").set_index("movieId")

# 2) Aggregate ratings in chunks rather than loading all 32M rows at once
parts = []
for chunk in pd.read_csv(
    folder / "ratings.csv",
    usecols=["movieId", "rating"],
    chunksize=2_000_000
):
    parts.append(chunk.groupby("movieId")["rating"].agg(["sum", "count"]))

stats = pd.concat(parts).groupby(level=0).sum()
global_mean = stats["sum"].sum() / stats["count"].sum()
movies = movies.join(stats)

count = movies["count"].fillna(0)
rating_sum = movies["sum"].fillna(0)

# Bayesian-smoothed rating avoids overvaluing movies with very few ratings
movies["bayes_rating"] = (
    rating_sum + 50 * global_mean
) / (count + 50)
movies["log_count"] = np.log1p(count)

year = pd.to_numeric(
    movies["title"].str.extract(r"\((\d{4})\)\s*$")[0],
    errors="coerce"
)
movies["release_year"] = year.fillna(year.median())

# 3) Genre features
genre_lists = movies["genres"].fillna("").apply(
    lambda s: [g for g in s.split("|") if g and g != "(no genres listed)"]
)
mlb = MultiLabelBinarizer()
genre_X = mlb.fit_transform(genre_lists).astype("float32")

# 4) Tag text: TF-IDF limits the vocabulary; SVD makes compact text features
tags = pd.read_csv(folder / "tags.csv", usecols=["movieId", "tag"])
tag_text = (
    tags.assign(tag=tags["tag"].fillna("").str.lower())
        .groupby("movieId")["tag"].agg(" ".join)
        .reindex(movies.index)
        .fillna("")
)

tfidf = TfidfVectorizer(max_features=500, min_df=3, max_df=0.8, stop_words="english")
tag_sparse = tfidf.fit_transform(tag_text)
tag_X = TruncatedSVD(n_components=15, random_state=42).fit_transform(tag_sparse)
tag_X = StandardScaler(with_mean=False).fit_transform(tag_X)

# 5) Combine features, scale numeric features, then apply PCA
numeric_X = StandardScaler().fit_transform(
    movies[["release_year", "bayes_rating", "log_count"]]
)
X = np.column_stack([genre_X, numeric_X, tag_X])

n_components = min(25, X.shape[1], X.shape[0] - 1)
pca = PCA(n_components=n_components, svd_solver="randomized", random_state=42)
Xp = pca.fit_transform(X)

# 6) Select k by silhouette on a fixed-size sample; fit final model on all movies
rng = np.random.default_rng(42)
sample = rng.choice(len(Xp), size=min(4000, len(Xp)), replace=False)

scores = {}
for k in range(2, 9):
    candidate = KMeans(n_clusters=k, n_init=10, random_state=42)
    sample_labels = candidate.fit_predict(Xp[sample])
    scores[k] = silhouette_score(Xp[sample], sample_labels)

best_k = max(scores, key=scores.get)
model = KMeans(n_clusters=best_k, n_init=10, random_state=42)
labels = model.fit_predict(Xp)

movies["cluster"] = labels
print("Silhouette scores:", scores)
print("Selected k:", best_k)

# 7) Visualize clusters and the genres that characterize them
profiles = (
    pd.DataFrame(genre_X, columns=mlb.classes_)
      .assign(cluster=labels)
      .groupby("cluster")
      .mean()
)
top_genres = profiles.mean().nlargest(min(12, len(mlb.classes_))).index

fig, axes = plt.subplots(1, 3, figsize=(17, 5))

axes[0].scatter(
    Xp[sample, 0], Xp[sample, 1],
    c=labels[sample], cmap="tab10", s=8, alpha=0.6
)
axes[0].set(title="Movie clusters: first two PCs", xlabel="PC1", ylabel="PC2")

axes[1].plot(
    np.arange(1, n_components + 1),
    np.cumsum(pca.explained_variance_ratio_), marker="o"
)
axes[1].set(title="Cumulative PCA variance", xlabel="Number of PCs",
            ylabel="Variance explained")

axes[2].imshow(profiles[top_genres], aspect="auto", cmap="viridis")
axes[2].set(
    title="Genre profile by cluster",
    xlabel="Genre", ylabel="Cluster",
    xticks=range(len(top_genres)), xticklabels=top_genres
)
axes[2].tick_params(axis="x", rotation=60)

plt.tight_layout()
plt.show()

# Inspect a few movie titles from each cluster
for cluster_id in sorted(movies["cluster"].unique()):
    titles = movies.loc[movies["cluster"] == cluster_id, "title"].head(8).tolist()
    print(f"\nCluster {cluster_id}: {titles}")