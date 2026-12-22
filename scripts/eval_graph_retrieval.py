# Citation-graph retrieval vs semantic retrieval, plus a hybrid
import sys
import time
from itertools import zip_longest
from pathlib import Path

import faiss
import numpy as np
import pandas as pd
from scipy import sparse

sys.path.insert(0, str(Path(__file__).parent))
from eval_retrieval import (CUTOFF, EMB, INDEX, KS, LABELS, N_CAND, NPROBE, PAPERS, USERS,
                            interests, ndcg10, search)

GRAPH = Path("data/graph")
N_NEIGH = 200
OWN_W = 2.0


def graph_source(cites, seeds, weights, before_cut, own, pop, n=N_CAND):
    sub = cites[seeds]
    idx = sub.indices
    wts = np.repeat(weights, np.diff(sub.indptr))
    keep = before_cut[idx] & ~np.isin(idx, own)
    idx, wts = idx[keep], wts[keep]
    if len(idx) == 0:
        return np.array([], dtype=np.int64)
    uniq, inv = np.unique(idx, return_inverse=True)
    tiebreak = 1e-3 * np.log1p(pop[uniq]) / np.log1p(pop.max())
    score = np.bincount(inv, weights=wts) + tiebreak
    return uniq[np.argsort(-score)][:n]


def interleave(a, b, n=N_CAND):
    out, seen = [], set()
    for x, y in zip_longest(a.tolist(), b.tolist()):
        for v in (x, y):
            if v is not None and v not in seen:
                seen.add(v)
                out.append(v)
        if len(out) >= n:
            break
    return np.array(out[:n], dtype=np.int64)


def main():
    t0 = time.time()
    E = np.load(EMB, mmap_mode="r")
    index = faiss.read_index(str(INDEX))
    index.nprobe = NPROBE
    cites = sparse.load_npz(GRAPH / "cites.npz").tocsr()
    pop = np.load(GRAPH / "citations_before_cutoff.npy")
    pub = pd.read_parquet(PAPERS, columns=["published"])["published"].dt.tz_convert(None).to_numpy()
    before_cut = pub < CUTOFF
    popular = np.argsort(-pop)[: N_CAND + 1000]
    popular = popular[before_cut[popular]]

    users = pd.read_parquet(USERS).set_index("user")
    labels = pd.read_parquet(LABELS)
    labels = labels[labels["split"] == "test"]
    print(f"setup done ({time.time() - t0:.0f}s), evaluating {len(labels):,} users", flush=True)

    sources = ["popular (global)", "semantic, multi-interest", "graph: your refs",
               "graph: you + 200 neighbours", "hybrid 500+500"]
    rows = []
    for n_done, (_, lab) in enumerate(labels.iterrows(), 1):
        u = users.loc[lab["user"]]
        prof = np.sort(np.concatenate([u["history"], u["val_papers"]]).astype(np.int64))
        own = np.concatenate([prof, u["test_papers"]]).astype(np.int64)
        targets = {int(t) for t in lab["targets"] if before_cut[t]}
        if not targets:
            continue
        V = np.asarray(E[prof], dtype=np.float32)
        sem = search(index, interests(V), before_cut, own)
        neigh = sem[:N_NEIGH]
        g_own = graph_source(cites, prof, np.full(len(prof), OWN_W), before_cut, own, pop)
        g_full = graph_source(cites, np.concatenate([prof, neigh]),
                              np.concatenate([np.full(len(prof), OWN_W), np.ones(len(neigh))]),
                              before_cut, own, pop)
        cands = {
            "popular (global)": popular[~np.isin(popular, own)][:N_CAND],
            "semantic, multi-interest": sem,
            "graph: your refs": g_own,
            "graph: you + 200 neighbours": g_full,
            "hybrid 500+500": interleave(sem, g_full),
        }
        row = {"user": lab["user"], "n_targets": len(targets)}
        for name in sources:
            c = cands[name]
            for k in KS:
                row[f"{name} | R@{k}"] = len(targets & set(c[:k].tolist())) / len(targets)
            row[f"{name} | nDCG@10"] = ndcg10(c.tolist(), targets)
        union = set(sem.tolist()) | set(g_full.tolist())
        row["union | size"] = len(union)
        row["union | recall"] = len(targets & union) / len(targets)
        rows.append(row)
        if n_done % 500 == 0:
            print(f"  {n_done:,} users ({time.time() - t0:.0f}s)", flush=True)

    df = pd.DataFrame(rows)
    Path("results").mkdir(exist_ok=True)
    df.to_csv("results/retrieval_graph_per_user.csv", index=False)
    summary = pd.DataFrame([{
        "source": name,
        **{f"R@{k}": round(df[f"{name} | R@{k}"].mean(), 3) for k in KS},
        "nDCG@10": round(df[f"{name} | nDCG@10"].mean(), 3),
    } for name in sources])
    summary.to_csv("results/retrieval_graph_eval.csv", index=False)
    print(f"\n{len(df):,} users evaluated")
    print(summary.to_string(index=False))
    print(f"\nunion (semantic 1000 + graph 1000): {df['union | size'].mean():.0f} candidates on average, "
          f"recall {df['union | recall'].mean():.3f}")
    print(f"total {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
