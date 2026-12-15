# Assign paper to nearest topic and export 2-D map

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import umap

EMB = Path("data/embeddings/embeddings_3283256_f16.npy")
PAPERS = Path("data/papers.parquet")
TOPICS = Path("data/topics")
SITE = Path("site/data")
RESULTS = Path("results")
CHUNK = 200_000
MAP_N = 50_000
SEED = 0


def main():
    t0 = time.time()
    E = np.load(EMB, mmap_mode="r")
    n = len(E)
    C = np.load(TOPICS / "centroids.npy")
    topics = json.loads((TOPICS / "topics.json").read_text())
    k = len(topics)

    # Nearest centroid for every paper
    topic = np.empty(n, np.int16)
    sim = np.empty(n, np.float32)
    for s in range(0, n, CHUNK):
        S = np.asarray(E[s:s + CHUNK], dtype=np.float32) @ C.T
        topic[s:s + CHUNK] = S.argmax(1)
        sim[s:s + CHUNK] = S.max(1)
    print(f"assigned {n:,} papers to {k} topics ({time.time() - t0:.0f}s)", flush=True)

    meta = pd.read_parquet(PAPERS, columns=["id", "title", "published"])
    meta["topic"] = topic
    meta["topic_sim"] = sim
    meta["year"] = meta["published"].dt.year
    meta[["id", "topic", "topic_sim"]].to_parquet(TOPICS / "paper_topics.parquet", index=False)

    # Check centroid assignment against HDBSCAN on the sampled papers
    samp = pd.read_parquet(TOPICS / "sample_topics.parquet")
    samp = samp[samp["topic"] >= 0]
    agree = np.mean(topic[samp["row"].to_numpy()] == samp["topic"].to_numpy())
    print(f"nearest centroid agrees with HDBSCAN on {agree:.0%} of clustered sample papers")

    # Compute topic trend
    m = meta[meta["year"].between(2000, 2025)]
    counts = pd.crosstab(m["topic"], m["year"]).reindex(range(k), fill_value=0)
    share = counts.div(m["year"].value_counts().sort_index(), axis=1)
    recent = share.loc[:, 2021:2025].to_numpy()               # topics x 5 years
    slope = np.polyfit(np.arange(recent.shape[1]), recent.T, 1)[0] * 100
    size_all = np.bincount(topic, minlength=k)

    table = pd.DataFrame({
        "topic": range(k),
        "label": [", ".join(t["keywords"][:3]) for t in topics],
        "papers": size_all,
        "share_2025_%": np.round(share[2025].to_numpy() * 100, 2),
        "growth_pp_per_year": np.round(slope, 3),
    })
    RESULTS.mkdir(exist_ok=True)
    table.sort_values("papers", ascending=False).to_csv(RESULTS / "topics.csv", index=False)
    cols = ["label", "papers", "share_2025_%", "growth_pp_per_year"]
    print("\nFastest rising topics (2021-2025):")
    print(table.nlargest(10, "growth_pp_per_year")[cols].to_string(index=False))
    print("\nFastest falling topics (2021-2025):")
    print(table.nsmallest(10, "growth_pp_per_year")[cols].to_string(index=False))

    # Export 2-D map
    rng = np.random.default_rng(SEED)
    rows = np.sort(rng.choice(n, MAP_N, replace=False))
    xy = umap.UMAP(n_neighbors=15, n_components=2, min_dist=0.1, metric="cosine",
                   low_memory=True, compatibility_layout=True
                   ).fit_transform(np.asarray(E[rows], dtype=np.float32))
    pts = meta.iloc[rows]
    data = {
        "n_papers": int(n),
        "topics": [{
            "id": t["id"],
            "label": ", ".join(t["keywords"][:3]),
            "keywords": t["keywords"],
            "papers": int(size_all[t["id"]]),
            "growth_pp_per_year": round(float(slope[t["id"]]), 3),
            "trend": {str(y): round(float(share.loc[t["id"], y]), 5) for y in share.columns},
        } for t in topics],
        "points": {
            "x": np.round(xy[:, 0], 2).tolist(),
            "y": np.round(xy[:, 1], 2).tolist(),
            "topic": pts["topic"].astype(int).tolist(),
            "id": pts["id"].tolist(),
            "title": pts["title"].str.slice(0, 100).tolist(),
            "year": pts["year"].astype(int).tolist(),
        },
    }
    SITE.mkdir(parents=True, exist_ok=True)
    (SITE / "map.json").write_text(json.dumps(data, separators=(",", ":")))
    size_mb = (SITE / "map.json").stat().st_size / 1e6
    print(f"\nsaved site/data/map.json ({size_mb:.1f} MB), total {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()