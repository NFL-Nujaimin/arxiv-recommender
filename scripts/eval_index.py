# Recall@10 and latency of the IVF-PQ index vs exact search

import time
from pathlib import Path

import faiss
import numpy as np
import pandas as pd

EMB = Path("data/embeddings/embeddings_3283256_f16.npy")
INDEX = Path("data/index/ivfpq.faiss")
K = 10


def exact_topk(Q, E, k=K, chunk=50_000):
    best_s = np.full((len(Q), k), -np.inf, np.float32)
    best_i = np.zeros((len(Q), k), np.int64)
    for s in range(0, len(E), chunk):
        S = Q @ np.asarray(E[s:s + chunk], dtype=np.float32).T
        part = np.argpartition(-S, k, axis=1)[:, :k]
        all_s = np.hstack([best_s, np.take_along_axis(S, part, 1)])
        all_i = np.hstack([best_i, part + s])
        top = np.argsort(-all_s, axis=1)[:, :k]
        best_s = np.take_along_axis(all_s, top, 1)
        best_i = np.take_along_axis(all_i, top, 1)
    return best_i


def rerank(Q, I, E, k=K):
    out = []
    for q, row in zip(Q, I):
        ids = np.sort(row[row >= 0])
        scores = np.asarray(E[ids], dtype=np.float32) @ q
        out.append(ids[np.argsort(-scores)[:k]])
    return np.array(out)


def evaluate(index, E, Q, gt, nprobe, rerank_k=None, n_lat=200):
    index.nprobe = nprobe
    kk = rerank_k or K
    _, I = index.search(Q, kk)
    if rerank_k:
        I = rerank(Q, I, E)
    recall = np.mean([len(set(a) & set(b)) / K for a, b in zip(I[:, :K], gt)])
    lat = []
    for q in Q[:n_lat]:
        t = time.perf_counter()
        _, i = index.search(q[None], kk)
        if rerank_k:
            rerank(q[None], i, E)
        lat.append((time.perf_counter() - t) * 1000)
    return recall, np.percentile(lat, 50), np.percentile(lat, 95)


def main():
    E = np.load(EMB, mmap_mode="r")
    index = faiss.read_index(str(INDEX))
    rng = np.random.default_rng(1)
    Q = np.asarray(E[np.sort(rng.choice(len(E), 1000, replace=False))], dtype=np.float32)

    t = time.time()
    gt = exact_topk(Q, E)
    print(f"exact search for 1,000 queries: {time.time() - t:.0f}s")

    rows = []
    for nprobe in [1, 8, 32, 128]:
        for rk in [None, 100]:
            r, p50, p95 = evaluate(index, E, Q, gt, nprobe, rk)
            rows.append({"nprobe": nprobe, "rerank_top": rk or "-", "recall@10": round(r, 3),
                         "p50_ms": round(p50, 2), "p95_ms": round(p95, 2)})
            print(rows[-1], flush=True)
    Path("results").mkdir(exist_ok=True)
    pd.DataFrame(rows).to_csv("results/index_eval.csv", index=False)
    print("\n" + pd.DataFrame(rows).to_string(index=False))


if __name__ == "__main__":
    main()