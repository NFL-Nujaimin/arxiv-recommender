# Diagnostic script for multi-interest retrieval

import sys
from collections import Counter
from pathlib import Path

import faiss
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from eval_retrieval import (CUTOFF, EMB, INDEX, LABELS, NPROBE, PAPERS, TOPICS, USERS,
                            interests, search)


def table(df, col, bins, names):
    g = pd.cut(df[col], bins, labels=names, right=False)
    out = df.groupby(g, observed=False)["hit"].agg(share="size", recall="mean")
    out["share"] = (out["share"] / len(df)).round(3)
    out["recall"] = out["recall"].round(3)
    print(f"by {col}:\n{out.to_string()}\n")


def main():
    E = np.load(EMB, mmap_mode="r")
    index = faiss.read_index(str(INDEX))
    index.nprobe = NPROBE
    pub = pd.read_parquet(PAPERS, columns=["published"])["published"].dt.tz_convert(None).to_numpy()
    before_cut = pub < CUTOFF
    topic = pd.read_parquet(TOPICS, columns=["topic"])["topic"].to_numpy()
    users = pd.read_parquet(USERS).set_index("user")
    labels = pd.read_parquet(LABELS)
    labels = labels[labels["split"] == "test"]
    cited_by = Counter(int(t) for ts in labels["targets"] for t in set(ts))

    rows = []
    for _, lab in labels.iterrows():
        u = users.loc[lab["user"]]
        prof = np.sort(np.concatenate([u["history"], u["val_papers"]]).astype(np.int64))
        own = np.concatenate([prof, u["test_papers"]]).astype(np.int64)
        targets = np.array(sorted({int(t) for t in lab["targets"] if before_cut[t]}), dtype=np.int64)
        if len(targets) == 0:
            continue
        V = np.asarray(E[prof], dtype=np.float32)
        cand = set(search(index, interests(V), before_cut, own).tolist())
        T = np.asarray(E[targets], dtype=np.float32)
        best_sim = (T @ V.T).max(axis=1)
        my_topics = set(topic[prof].tolist())
        age = (CUTOFF - pub[targets]) / np.timedelta64(1, "D") / 365.25
        for t, a, s in zip(targets, age, best_sim):
            rows.append({"hit": int(t) in cand, "age": a, "sim": float(s),
                         "in_my_topics": int(topic[t] in my_topics), "cited_by": cited_by[int(t)]})

    df = pd.DataFrame(rows)
    print(f"{len(df):,} cited papers, pooled recall@1000 {df['hit'].mean():.3f}\n")
    table(df, "age", [0, 1, 3, 5, 10, 100], ["<1y", "1-3y", "3-5y", "5-10y", "10y+"])
    table(df, "sim", [-1, 0.3, 0.4, 0.5, 0.6, 1.01], ["<0.3", "0.3-0.4", "0.4-0.5", "0.5-0.6", "0.6+"])
    table(df, "in_my_topics", [0, 1, 2], ["no", "yes"])
    table(df, "cited_by", [1, 2, 5, 20, 10**6], ["1 user", "2-4", "5-19", "20+"])
    print(f"median sim: hits {df.loc[df.hit, 'sim'].median():.3f}, misses {df.loc[~df.hit, 'sim'].median():.3f}")


if __name__ == "__main__":
    main()