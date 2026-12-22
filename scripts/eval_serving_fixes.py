# Test popularity penalty and interest rule before serving
import os
os.environ.setdefault("OMP_NUM_THREADS", "1")

import sys
import time
from pathlib import Path

import lightgbm as lgb
import faiss
import numpy as np
import pandas as pd
from scipy import sparse

sys.path.insert(0, str(Path(__file__).parent))
import build_rank_data as brd
from build_rank_data import FEATURES, GRAPH, TEST_CUT, World, candidates, features
from eval_retrieval import EMB, INDEX, LABELS, NPROBE, PAPERS, TOPICS, USERS, interests, ndcg10
from train_ranker import DATA, SEED, evaluate

BETAS = [0.0, 0.25, 0.5, 1.0]
N_USERS_B = 500
SIZES = [1, 2, 3, 5]


def interests_per_paper(V, max_k=5, per=5):
    if len(V) <= max_k:
        return (V / np.linalg.norm(V, axis=1, keepdims=True)).astype(np.float32)
    return interests(V, max_k, per)


def part_a(booster):
    test = pd.read_parquet(DATA / "test.parquet")
    base = booster.predict(test[FEATURES])
    qid = test["qid"].to_numpy()
    rows = []
    for beta in BETAS:
        s = base - beta * test["log_cit_1y"].to_numpy()
        r = evaluate(test, s, f"beta = {beta}")
        rank = pd.Series(s).groupby(qid).rank(ascending=False, method="first").to_numpy()
        top = test[rank <= 10]
        r["median cites/yr in top 10"] = int(np.expm1(top["log_cit_1y"]).median())
        r["mean sim_max in top 10"] = round(float(top["sim_max"].mean()), 3)
        rows.append(r)
        print(f"  A: beta {beta} done", flush=True)
    return pd.DataFrame(rows)


def part_b(booster):
    rng = np.random.default_rng(SEED)
    index = faiss.read_index(str(INDEX))
    index.nprobe = NPROBE
    cites = sparse.load_npz(GRAPH / "cites.npz").tocsr()
    papers = pd.read_parquet(PAPERS, columns=["published", "primary_category"])
    pub = papers["published"].dt.tz_convert(None).to_numpy()
    ctx = {"E": np.load(EMB, mmap_mode="r"), "index": index, "cites": cites,
           "topic": pd.read_parquet(TOPICS, columns=["topic"])["topic"].to_numpy(),
           "pcat": pd.Categorical(papers["primary_category"]).codes}
    w = World(TEST_CUT, cites, pub)
    users = pd.read_parquet(USERS).set_index("user")
    labels = pd.read_parquet(LABELS)
    labels = labels[labels["split"] == "test"]
    labels = labels.iloc[rng.choice(len(labels), N_USERS_B, replace=False)]

    res = []
    for rule, fn in [("mean vector (current)", interests), ("one per paper", interests_per_paper)]:
        brd.interests = fn
        for _, lab in labels.iterrows():
            u = users.loc[lab["user"]]
            prof_all = np.concatenate([u["history"], u["val_papers"]]).astype(np.int64)
            prof_all = prof_all[np.argsort(pub[prof_all])]
            own = np.concatenate([prof_all, u["test_papers"]]).astype(np.int64)
            targets = {int(t) for t in lab["targets"] if w.before[t]}
            if not targets:
                continue
            for k in SIZES:
                prof = np.sort(prof_all[-k:])
                items, cand = candidates(prof, own, w, ctx)
                df = features(items, prof, w, ctx, cand)
                ranked = items[np.argsort(-booster.predict(df[FEATURES]))].tolist()
                res.append({"profile": k, "rule": rule,
                            "cand_recall": len(targets & set(items.tolist())) / len(targets),
                            "R@100": len(targets & set(ranked[:100])) / len(targets),
                            "nDCG@10": ndcg10(ranked, targets)})
        print(f"  B: {rule} done", flush=True)
    brd.interests = interests
    return pd.DataFrame(res).groupby(["profile", "rule"]).mean().round(3)


def main():
    t0 = time.time()
    booster = lgb.Booster(model_file=str(DATA / "lgbm_ranker.txt"))
    a = part_a(booster)
    b = part_b(booster)
    Path("results").mkdir(exist_ok=True)
    a.to_csv("results/fix_popularity_penalty.csv", index=False)
    b.to_csv("results/fix_interest_rule.csv")
    print("\nA) POPULARITY PENALTY (all 4,008 test users)")
    print(a.to_string(index=False))
    print(f"\nB) INTEREST RULE FOR SMALL PROFILES ({N_USERS_B} users)")
    print(b.to_string())
    print(f"\ntotal {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
