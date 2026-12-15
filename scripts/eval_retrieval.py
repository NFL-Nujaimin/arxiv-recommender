# Retrieve candidates for each test user

import time
from pathlib import Path

import faiss
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans

EMB = Path("data/embeddings/embeddings_3283256_f16.npy")
INDEX = Path("data/index/ivfpq.faiss")
PAPERS = Path("data/papers.parquet")
TOPICS = Path("data/topics/paper_topics.parquet")
USERS = Path("data/users/users.parquet")
LABELS = Path("data/users/labels.parquet")
CUTOFF = np.datetime64("2025-07-01")
KS = [100, 500, 1000]
N_CAND = 1000
OVERFETCH = 3000
NPROBE = 64
SEED = 0


def interests(V, max_k=5, per=5):
    k = int(min(max_k, max(1, len(V) // per)))
    c = V.mean(0, keepdims=True) if k == 1 else \
        KMeans(k, n_init=3, random_state=SEED).fit(V).cluster_centers_
    return (c / np.linalg.norm(c, axis=1, keepdims=True)).astype(np.float32)


def search(index, Q, before_cut, own, n=N_CAND):
    S, I = index.search(Q, OVERFETCH)
    s, i = S.ravel(), I.ravel()
    keep = i >= 0
    s, i = s[keep], i[keep]
    keep = before_cut[i] & ~np.isin(i, own)
    s, i = s[keep], i[keep]
    i = i[np.argsort(-s)]
    _, first = np.unique(i, return_index=True)
    return i[np.sort(first)][:n]


def recent_in_topics(prof, topic, newest_by_topic, own, n=N_CAND):
    ts, counts = np.unique(topic[prof], return_counts=True)
    top = np.argsort(-counts)[:3]
    out = []
    for t, c in zip(ts[top], counts[top]):
        quota = int(round(n * c / counts[top].sum()))
        rows = newest_by_topic[t]
        out.extend(rows[~np.isin(rows, own)][:quota].tolist())
    return np.array(out[:n])


def ndcg10(ranked, targets):
    gains = [1 / np.log2(r + 2) for r, p in enumerate(ranked[:10]) if p in targets]
    ideal = sum(1 / np.log2(r + 2) for r in range(min(10, len(targets))))
    return sum(gains) / ideal


def main():
    t0 = time.time()
    E = np.load(EMB, mmap_mode="r")
    index = faiss.read_index(str(INDEX))
    index.nprobe = NPROBE
    pub = pd.read_parquet(PAPERS, columns=["published"])["published"].dt.tz_convert(None).to_numpy()
    before_cut = pub < CUTOFF
    topic = pd.read_parquet(TOPICS, columns=["topic"])["topic"].to_numpy()

    elig = np.flatnonzero(before_cut)
    elig = elig[np.argsort(-pub[elig].astype("int64"))]
    newest_by_topic = {t: elig[topic[elig] == t][:3000] for t in np.unique(topic)}

    users = pd.read_parquet(USERS).set_index("user")
    labels = pd.read_parquet(LABELS)
    labels = labels[labels["split"] == "test"]
    print(f"setup done ({time.time() - t0:.0f}s), evaluating {len(labels):,} users", flush=True)

    sources = ["recent in top topics", "semantic, 1 vector", "semantic, multi-interest"]
    rows = []
    for n_done, (_, lab) in enumerate(labels.iterrows(), 1):
        u = users.loc[lab["user"]]
        prof = np.sort(np.concatenate([u["history"], u["val_papers"]]).astype(np.int64))
        own = np.concatenate([prof, u["test_papers"]]).astype(np.int64)
        targets = {int(t) for t in lab["targets"] if before_cut[t]}
        if not targets:
            continue
        V = np.asarray(E[prof], dtype=np.float32)
        mean = V.mean(0, keepdims=True)
        mean /= np.linalg.norm(mean)
        cands = {
            "recent in top topics": recent_in_topics(prof, topic, newest_by_topic, own),
            "semantic, 1 vector": search(index, mean, before_cut, own),
            "semantic, multi-interest": search(index, interests(V), before_cut, own),
        }
        row = {"user": lab["user"], "n_targets": len(targets)}
        for name in sources:
            c = cands[name]
            for k in KS:
                row[f"{name} | R@{k}"] = len(targets & set(c[:k].tolist())) / len(targets)
            row[f"{name} | nDCG@10"] = ndcg10(c.tolist(), targets)
        union = set(cands["semantic, multi-interest"].tolist()) | set(cands["recent in top topics"].tolist())
        row["union | size"] = len(union)
        row["union | recall"] = len(targets & union) / len(targets)
        rows.append(row)
        if n_done % 500 == 0:
            print(f"  {n_done:,} users ({time.time() - t0:.0f}s)", flush=True)

    df = pd.DataFrame(rows)
    Path("results").mkdir(exist_ok=True)
    df.to_csv("results/retrieval_per_user.csv", index=False)
    summary = pd.DataFrame([{
        "source": name,
        **{f"R@{k}": round(df[f"{name} | R@{k}"].mean(), 3) for k in KS},
        "nDCG@10": round(df[f"{name} | nDCG@10"].mean(), 3),
    } for name in sources])
    summary.to_csv("results/retrieval_eval.csv", index=False)
    print(f"\n{len(df):,} users evaluated, median {df['n_targets'].median():.0f} eligible targets each")
    print(summary.to_string(index=False))
    print(f"\nunion (multi-interest + topics): {df['union | size'].mean():.0f} candidates on average, "
          f"recall {df['union | recall'].mean():.3f}")
    print(f"total {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()