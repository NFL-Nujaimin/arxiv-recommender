# Ranker quality with small profiles (cold start) and MMR diversity
import sys
import time
from pathlib import Path

import lightgbm as lgb
import faiss
import numpy as np
import pandas as pd
from scipy import sparse

sys.path.insert(0, str(Path(__file__).parent))
from build_rank_data import FEATURES, GRAPH, TEST_CUT, World, candidates, features
from eval_retrieval import EMB, INDEX, LABELS, NPROBE, PAPERS, TOPICS, USERS, ndcg10
from train_ranker import DATA, SEED

N_USERS = 1000
PROFILE_SIZES = [1, 3, 5, None]
LAMBDAS = [1.0, 0.8, 0.6, 0.4]
MMR_POOL = 100


def mmr(scores, X, lam, n=10):
    s = (scores - scores.min()) / (scores.max() - scores.min() + 1e-9)
    chosen = [int(np.argmax(s))]
    max_sim = X @ X[chosen[0]]
    while len(chosen) < n:
        val = lam * s - (1 - lam) * max_sim
        val[chosen] = -np.inf
        j = int(np.argmax(val))
        chosen.append(j)
        max_sim = np.maximum(max_sim, X @ X[j])
    return np.array(chosen)


def main():
    t0 = time.time()
    rng = np.random.default_rng(SEED)
    index = faiss.read_index(str(INDEX))
    index.nprobe = NPROBE
    faiss.omp_set_num_threads(1)
    cites = sparse.load_npz(GRAPH / "cites.npz").tocsr()
    papers = pd.read_parquet(PAPERS, columns=["published", "primary_category"])
    pub = papers["published"].dt.tz_convert(None).to_numpy()
    E = np.load(EMB, mmap_mode="r")
    topic = pd.read_parquet(TOPICS, columns=["topic"])["topic"].to_numpy()
    ctx = {"E": E, "index": index, "cites": cites, "topic": topic,
           "pcat": pd.Categorical(papers["primary_category"]).codes}
    booster = lgb.Booster(model_file=str(DATA / "lgbm_ranker.txt"))
    w = World(TEST_CUT, cites, pub)
    users = pd.read_parquet(USERS).set_index("user")
    labels = pd.read_parquet(LABELS)
    labels = labels[labels["split"] == "test"]
    labels = labels.iloc[rng.choice(len(labels), N_USERS, replace=False)]
    print(f"setup done ({time.time() - t0:.0f}s)", flush=True)

    cold, div = [], []
    for n_done, (_, lab) in enumerate(labels.iterrows(), 1):
        u = users.loc[lab["user"]]
        prof_all = np.concatenate([u["history"], u["val_papers"]]).astype(np.int64)
        prof_all = prof_all[np.argsort(pub[prof_all])]
        own = np.concatenate([prof_all, u["test_papers"]]).astype(np.int64)
        targets = {int(t) for t in lab["targets"] if w.before[t]}
        if not targets:
            continue
        for k in PROFILE_SIZES:
            prof = np.sort(prof_all if k is None else prof_all[-k:])
            items, cand = candidates(prof, own, w, ctx)
            df = features(items, prof, w, ctx, cand)
            score = booster.predict(df[FEATURES], num_threads=1)
            order = np.argsort(-score)
            ranked = items[order].tolist()
            cold.append({
                "profile": "full" if k is None else f"{k} paper{'s' if k > 1 else ''}",
                "cand_recall": len(targets & set(items.tolist())) / len(targets),
                "R@10": len(targets & set(ranked[:10])) / len(targets),
                "R@100": len(targets & set(ranked[:100])) / len(targets),
                "nDCG@10": ndcg10(ranked, targets),
            })
            if k is None:
                pool = order[:MMR_POOL]
                X = np.asarray(E[items[pool]], dtype=np.float32)
                for lam in LAMBDAS:
                    pick = mmr(score[pool], X, lam)
                    top = items[pool][pick]
                    Xt = X[pick]
                    sims = Xt @ Xt.T
                    ild = 1 - (sims.sum() - len(pick)) / (len(pick) * (len(pick) - 1))
                    div.append({"lambda": lam, "nDCG@10": ndcg10(top.tolist(), targets),
                                "diversity (ILD)": ild, "topics in top 10": len(set(topic[top].tolist()))})
        if n_done % 200 == 0:
            print(f"  {n_done:,} users ({time.time() - t0:.0f}s)", flush=True)

    Path("results").mkdir(exist_ok=True)
    order_ = ["1 paper", "3 papers", "5 papers", "full"]
    cold = pd.DataFrame(cold).groupby("profile").mean().reindex(order_).round(3)
    div = pd.DataFrame(div).groupby("lambda").mean().sort_index(ascending=False).round(3)
    cold.to_csv("results/cold_start.csv")
    div.to_csv("results/mmr_diversity.csv")
    print("\nCOLD START (same ranker, profile = most recent k papers)")
    print(cold.to_string())
    print("\nMMR DIVERSITY (re-rank top 100, full profile)")
    print(div.to_string())
    print(f"\ntotal {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
