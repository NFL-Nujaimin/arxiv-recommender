# Discover topics on a 300k sample: UMAP (5-D) + HDBSCAN, labelled with c-TF-IDF.

import json
import time
from pathlib import Path

import hdbscan
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import umap
from scipy import sparse
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, CountVectorizer

EMB = Path("data/embeddings/embeddings_3283256_f16.npy")
PAPERS = Path("data/papers.parquet")
OUT = Path("data/topics")
SAMPLE_N = 300_000
MIN_CLUSTER = 300
MAX_SHARE = 0.05
SEED = 0

EXTRA_STOP = {
    "paper", "propose", "proposed", "method", "methods", "approach", "results", "result", "show",
    "shown", "study", "studied", "using", "use", "used", "based", "model", "models", "new", "present",
    "data", "also", "two", "one", "three", "however", "well", "different", "case", "cases", "order",
    "number", "given", "find", "found", "obtain", "obtained", "first", "second", "work", "known",
    "provide", "consider", "general", "problem", "problems", "analysis", "framework", "performance",
    "demonstrate", "significant", "significantly", "existing", "novel", "various", "high", "low",
    "large", "small", "non", "via", "within", "thus", "terms", "respectively", "able",
    "mathrm", "mathbf", "mathcal", "frac", "sqrt", "rm", "bf", "cal", "em", "le", "ge", "sim",
    "times", "pm", "infty", "log", "left", "right", "mathbb", "text", "textit", "emph", "mathfrak",
}


def reduce(X):
    return umap.UMAP(n_neighbors=15, n_components=5, min_dist=0.0, metric="cosine",
                     low_memory=True, compatibility_layout=True).fit_transform(X)


def cluster(U, min_cluster):
    return hdbscan.HDBSCAN(min_cluster_size=min_cluster, min_samples=10,
                           core_dist_n_jobs=-1).fit_predict(U)


def split_big_topics(X, labels):
    labels = labels.copy()
    next_id = labels.max() + 1
    for t in np.unique(labels[labels >= 0]):
        members = np.flatnonzero(labels == t)
        if len(members) <= MAX_SHARE * len(labels):
            continue
        sub = cluster(reduce(X[members]), MIN_CLUSTER)
        n_sub = sub.max() + 1
        print(f"  split topic {t} ({len(members):,} papers) into {n_sub} subtopics, "
              f"{np.mean(sub == -1):.0%} of them unassigned", flush=True)
        if n_sub < 2:
            continue
        labels[members] = np.where(sub >= 0, sub + next_id, -1)
        next_id += n_sub
    kept = np.unique(labels[labels >= 0])
    new = np.full_like(labels, -1)
    new[labels >= 0] = np.searchsorted(kept, labels[labels >= 0])
    return new


def read_sample_text(idx):
    pf = pq.ParquetFile(PAPERS)
    parts, offset = [], 0
    for batch in pf.iter_batches(batch_size=200_000, columns=["title", "abstract", "primary_category"]):
        n_b = batch.num_rows
        local = idx[(idx >= offset) & (idx < offset + n_b)] - offset
        if len(local):
            parts.append(batch.take(pa.array(local)).to_pandas())
        offset += n_b
    return pd.concat(parts, ignore_index=True)


def main():
    t0 = time.time()
    rng = np.random.default_rng(SEED)
    E = np.load(EMB, mmap_mode="r")
    idx = np.sort(rng.choice(len(E), SAMPLE_N, replace=False))
    X = np.asarray(E[idx], dtype=np.float32)

    # UMAP + HDBSCAN on the whole sample
    labels = cluster(reduce(X), MIN_CLUSTER)
    print(f"first pass: {labels.max() + 1} topics, {np.mean(labels == -1):.0%} unassigned "
          f"({time.time() - t0:.0f}s)", flush=True)

    # Split oversized topics
    labels = split_big_topics(X, labels)
    k = int(labels.max()) + 1
    sizes = np.bincount(labels[labels >= 0])
    print(f"after split: {k} topics, {np.mean(labels == -1):.0%} unassigned, "
          f"largest topic {sizes.max():,} papers ({time.time() - t0:.0f}s)", flush=True)

    # Text for the sampled papers only
    df = read_sample_text(idx)
    df["topic"] = labels
    texts = (df["title"] + ". " + df["abstract"]).to_numpy()

    # c-TF-IDF keywords per topic
    mask = labels >= 0
    cv = CountVectorizer(stop_words=list(ENGLISH_STOP_WORDS | EXTRA_STOP), ngram_range=(1, 2),
                         min_df=20, max_features=100_000,
                         token_pattern=r"(?u)\b[a-zA-Z][a-zA-Z\-]+\b")
    counts = cv.fit_transform(texts[mask])
    lab = labels[mask]
    onehot = sparse.csr_matrix((np.ones(len(lab)), (lab, np.arange(len(lab)))), shape=(k, len(lab)))
    C = np.asarray((onehot @ counts).todense(), dtype=np.float64)
    tf = C / C.sum(1, keepdims=True)
    idf = np.log(1 + C.sum(1).mean() / C.sum(0))
    score = tf * idf
    vocab = cv.get_feature_names_out()

    # Centroids and a summary per topic
    topics, centroids = [], np.zeros((k, X.shape[1]), np.float32)
    for t in range(k):
        members = labels == t
        c = X[members].mean(0)
        centroids[t] = c / np.linalg.norm(c)
        cats = df.loc[members, "primary_category"].value_counts().head(3)
        topics.append({"id": t, "size": int(members.sum()),
                       "keywords": vocab[np.argsort(-score[t])[:8]].tolist(),
                       "top_categories": {c_: int(v) for c_, v in cats.items()}})

    OUT.mkdir(parents=True, exist_ok=True)
    np.save(OUT / "centroids.npy", centroids)
    (OUT / "topics.json").write_text(json.dumps(topics, indent=1))
    pd.DataFrame({"row": idx, "topic": labels}).to_parquet(OUT / "sample_topics.parquet", index=False)

    print(f"\nDone in {time.time() - t0:.0f}s. 30 largest topics:")
    for tp in sorted(topics, key=lambda d: -d["size"])[:30]:
        top_cat = next(iter(tp["top_categories"]))
        print(f"  {tp['id']:4d} {tp['size']:6,d}  {top_cat:18s} {', '.join(tp['keywords'][:6])}")


if __name__ == "__main__":
    main()