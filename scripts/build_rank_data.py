# Build learning-to-rank data: train world (cutoff 2025-01-01) and test world (cutoff 2025-07-01)
import sys
import time
from pathlib import Path

import faiss
import numpy as np
import pandas as pd
from scipy import sparse

sys.path.insert(0, str(Path(__file__).parent))
from eval_retrieval import EMB, INDEX, LABELS, NPROBE, PAPERS, TOPICS, USERS, interests, search

GRAPH = Path("data/graph")
OUT = Path("data/rank")
TRAIN_CUT = np.datetime64("2025-01-01")
TEST_CUT = np.datetime64("2025-07-01")
N_SEM, N_GRAPH, N_NEIGH, OWN_W = 1000, 1000, 200, 2.0
N_TRAIN_USERS, NEG_PER_USER, SEED = 8000, 200, 0
FEATURES = ["sem_rank", "in_sem", "graph_rank", "in_graph", "graph_own", "graph_neigh",
            "sim_max", "sim_mean", "sim_centroid", "sim_interest",
            "log_cit", "log_cit_1y", "age", "cit_per_year",
            "topic_share", "cat_share", "user_log_n", "user_k"]


class World:
    def __init__(self, cutoff, cites, pub):
        self.before = pub < cutoff
        last_year = self.before & (pub >= cutoff - np.timedelta64(365, "D"))
        self.cit = np.asarray(cites.T @ self.before.astype(np.float32)).ravel()
        self.cit_1y = np.asarray(cites.T @ last_year.astype(np.float32)).ravel()
        self.age = (cutoff - pub) / np.timedelta64(1, "D") / 365.25
        self.cit_max = self.cit.max()


def candidates(prof, own, w, ctx):
    V = np.asarray(ctx["E"][prof], dtype=np.float32)
    C = interests(V)
    sem = search(ctx["index"], C, w.before, own, n=N_SEM)
    neigh = sem[:N_NEIGH]
    a = ctx["cites"][prof].indices
    b = ctx["cites"][neigh].indices
    idx = np.concatenate([a, b])
    is_own = np.r_[np.ones(len(a)), np.zeros(len(b))]
    keep = w.before[idx] & ~np.isin(idx, own)
    idx, is_own = idx[keep], is_own[keep]
    g, inv = np.unique(idx, return_inverse=True)
    own_cnt = np.bincount(inv, weights=is_own, minlength=len(g))
    neigh_cnt = np.bincount(inv, weights=1 - is_own, minlength=len(g))
    score = OWN_W * own_cnt + neigh_cnt + 1e-3 * np.log1p(w.cit[g]) / np.log1p(w.cit_max)
    top = np.argsort(-score)[:N_GRAPH]
    cand = {"V": V, "C": C, "sem": sem, "g": g[top], "own_cnt": own_cnt[top], "neigh_cnt": neigh_cnt[top]}
    return np.union1d(sem, cand["g"]), cand


def features(items, prof, w, ctx, cand):
    il = items.tolist()
    sem_pos = {p: r for r, p in enumerate(cand["sem"].tolist())}
    g_pos = {p: r for r, p in enumerate(cand["g"].tolist())}
    sem_rank = np.array([sem_pos.get(i, N_SEM) for i in il], dtype=np.float32)
    gi = np.array([g_pos.get(i, -1) for i in il])
    in_graph = gi >= 0
    V, C = cand["V"], cand["C"]
    X = np.asarray(ctx["E"][items], dtype=np.float32)
    S = X @ V.T
    centroid = V.mean(0)
    centroid /= np.linalg.norm(centroid)
    topic, pcat = ctx["topic"], ctx["pcat"]
    t_u, t_c = np.unique(topic[prof], return_counts=True)
    tshare = dict(zip(t_u.tolist(), (t_c / len(prof)).tolist()))
    c_u, c_c = np.unique(pcat[prof], return_counts=True)
    cshare = dict(zip(c_u.tolist(), (c_c / len(prof)).tolist()))
    cit, age = w.cit[items], w.age[items]
    df = pd.DataFrame({
        "item": items.astype(np.int32),
        "sem_rank": sem_rank,
        "in_sem": sem_rank < N_SEM,
        "graph_rank": np.where(in_graph, gi, N_GRAPH),
        "in_graph": in_graph,
        "graph_own": np.where(in_graph, cand["own_cnt"][gi], 0),
        "graph_neigh": np.where(in_graph, cand["neigh_cnt"][gi], 0),
        "sim_max": S.max(1),
        "sim_mean": S.mean(1),
        "sim_centroid": X @ centroid,
        "sim_interest": (X @ C.T).max(1),
        "log_cit": np.log1p(cit),
        "log_cit_1y": np.log1p(w.cit_1y[items]),
        "age": age,
        "cit_per_year": cit / (age + 0.5),
        "topic_share": [tshare.get(t, 0.0) for t in topic[items].tolist()],
        "cat_share": [cshare.get(c, 0.0) for c in pcat[items].tolist()],
        "user_log_n": np.log1p(len(prof)),
        "user_k": len(C),
    })
    df[FEATURES] = df[FEATURES].astype(np.float32)
    return df


def main():
    t0 = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(SEED)
    index = faiss.read_index(str(INDEX))
    index.nprobe = NPROBE
    cites = sparse.load_npz(GRAPH / "cites.npz").tocsr()
    papers = pd.read_parquet(PAPERS, columns=["published", "primary_category"])
    pub = papers["published"].dt.tz_convert(None).to_numpy()
    ctx = {"E": np.load(EMB, mmap_mode="r"), "index": index, "cites": cites,
           "topic": pd.read_parquet(TOPICS, columns=["topic"])["topic"].to_numpy(),
           "pcat": pd.Categorical(papers["primary_category"]).codes}
    users = pd.read_parquet(USERS).set_index("user")
    labels = pd.read_parquet(LABELS)
    labels = labels[labels["split"] == "test"]
    print(f"setup done ({time.time() - t0:.0f}s)", flush=True)

    # Train world
    w = World(TRAIN_CUT, cites, pub)
    pool = users[~users.index.isin(labels["user"]) & (users["val_papers"].map(len) > 0)]
    picked = rng.choice(len(pool), size=min(N_TRAIN_USERS, len(pool)), replace=False)
    parts, n_targets, n_found = [], 0, 0
    for n_done, i in enumerate(picked, 1):
        u = pool.iloc[i]
        prof = np.sort(np.asarray(u["history"], dtype=np.int64))
        own = np.concatenate([u["history"], u["val_papers"], u["test_papers"]]).astype(np.int64)
        refs = cites[np.asarray(u["val_papers"], dtype=np.int64)].indices
        targets = np.unique(refs[w.before[refs] & ~np.isin(refs, own)])
        if len(prof) == 0 or len(targets) == 0:
            continue
        items, cand = candidates(prof, own, w, ctx)
        is_pos = np.isin(items, targets)
        n_targets += len(targets)
        n_found += int(is_pos.sum())
        if not is_pos.any():
            continue
        negs = items[~is_pos]
        negs = rng.choice(negs, size=min(NEG_PER_USER, len(negs)), replace=False)
        sel = np.sort(np.concatenate([items[is_pos], negs]))
        df = features(sel, prof, w, ctx, cand)
        df.insert(0, "qid", n_done)
        df["label"] = np.isin(sel, targets).astype(np.int8)
        parts.append(df)
        if n_done % 1000 == 0:
            print(f"  train {n_done:,} users ({time.time() - t0:.0f}s)", flush=True)
    train = pd.concat(parts, ignore_index=True)
    train.to_parquet(OUT / "train.parquet", index=False)
    print(f"TRAIN: {train['qid'].nunique():,} users, {len(train):,} rows, {train['label'].mean():.1%} positive | "
          f"pooled candidate recall {n_found / n_targets:.3f}", flush=True)

    # Test world
    w = World(TEST_CUT, cites, pub)
    parts, recalls = [], []
    for n_done, (_, lab) in enumerate(labels.iterrows(), 1):
        u = users.loc[lab["user"]]
        prof = np.sort(np.concatenate([u["history"], u["val_papers"]]).astype(np.int64))
        own = np.concatenate([prof, u["test_papers"]]).astype(np.int64)
        targets = np.unique([int(t) for t in lab["targets"] if w.before[t]])
        if len(targets) == 0:
            continue
        items, cand = candidates(prof, own, w, ctx)
        df = features(items, prof, w, ctx, cand)
        df.insert(0, "qid", n_done)
        df["label"] = np.isin(items, targets).astype(np.int8)
        df["n_targets"] = np.int16(len(targets))
        recalls.append(df["label"].sum() / len(targets))
        parts.append(df)
        if n_done % 1000 == 0:
            print(f"  test {n_done:,} users ({time.time() - t0:.0f}s)", flush=True)
    test = pd.concat(parts, ignore_index=True)
    test.to_parquet(OUT / "test.parquet", index=False)
    print(f"TEST: {test['qid'].nunique():,} users, {len(test):,} rows, {test['label'].mean():.2%} positive | "
          f"candidate recall {np.mean(recalls):.3f} (should match the 0.342 union)")
    print(f"total {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
