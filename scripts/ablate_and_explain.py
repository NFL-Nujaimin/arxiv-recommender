# Feature-group ablations and SHAP explanations for the ranker
import sys
import warnings
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from build_rank_data import FEATURES
from eval_retrieval import PAPERS
from train_ranker import DATA, SEED, evaluate, groups

warnings.filterwarnings("ignore", message=".*eval_set.*deprecated.*")

GROUPS = {
    "all features": [],
    "- own-reference count": ["graph_own"],
    "- all graph features": ["in_graph", "graph_rank", "graph_own", "graph_neigh"],
    "- popularity and age": ["log_cit", "log_cit_1y", "cit_per_year", "age"],
    "- similarity": ["sim_max", "sim_mean", "sim_centroid", "sim_interest", "sem_rank", "in_sem"],
}


def fit(tr, va, feats):
    m = lgb.LGBMRanker(
        objective="lambdarank", n_estimators=2000, learning_rate=0.05, num_leaves=63,
        min_child_samples=100, subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
        random_state=SEED, verbose=-1)
    m.fit(tr[feats], tr["label"], group=groups(tr),
          eval_set=[(va[feats], va["label"])], eval_group=[groups(va)], eval_at=[10],
          callbacks=[lgb.early_stopping(100, verbose=False)])
    return m


def reason(f, r):
    if f == "graph_own":
        return f"cited by {int(r.graph_own)} of your papers"
    if f == "graph_neigh":
        return f"cited by {int(r.graph_neigh)} papers close to yours"
    if f in ("graph_rank", "in_graph"):
        return "often cited in your research area"
    if f == "log_cit_1y":
        return f"{int(round(np.expm1(r.log_cit_1y)))} citations in the last year"
    if f in ("log_cit", "cit_per_year"):
        return f"{int(round(np.expm1(r.log_cit)))} citations in total"
    if f == "age":
        return f"published {r.age:.1f} years ago"
    if f in ("sim_max", "sim_mean", "sim_centroid", "sim_interest", "sem_rank", "in_sem"):
        return f"close to your work (similarity {r.sim_max:.2f})"
    if f in ("topic_share", "cat_share"):
        return "in one of your main topics"
    return f


def main():
    rng = np.random.default_rng(SEED)
    train = pd.read_parquet(DATA / "train.parquet")
    qids = train["qid"].unique()
    rng.shuffle(qids)
    is_va = train["qid"].isin(qids[: int(0.15 * len(qids))])
    tr, va = train[~is_va], train[is_va]
    test = pd.read_parquet(DATA / "test.parquet")

    # Ablations
    rows = []
    for name, drop in GROUPS.items():
        feats = [f for f in FEATURES if f not in drop]
        m = fit(tr, va, feats)
        r = evaluate(test, m.predict(test[feats]), name)
        r["trees"] = m.best_iteration_
        rows.append(r)
        print(f"  done: {name}", flush=True)
    abl = pd.DataFrame(rows)
    abl["nDCG@10 change"] = (abl["nDCG@10"] - abl["nDCG@10"].iloc[0]).round(3)
    Path("results").mkdir(exist_ok=True)
    abl.to_csv("results/ranker_ablation.csv", index=False)
    print("\nABLATIONS (same candidates, ranker retrained without each group)")
    print(abl.to_string(index=False))

    # Global SHAP importance
    booster = lgb.Booster(model_file=str(DATA / "lgbm_ranker.txt"))
    sample = test.sample(200_000, random_state=SEED)
    contrib = booster.predict(sample[FEATURES], pred_contrib=True)[:, :-1]
    shap_imp = pd.Series(np.abs(contrib).mean(0), index=FEATURES).sort_values(ascending=False)
    shap_imp.round(4).to_csv("results/ranker_shap.csv", header=["mean_abs_shap"])
    print("\nmean |SHAP| (top 8):")
    print(shap_imp.head(8).round(3).to_string())

    # Explain one user's top 5
    test["score"] = booster.predict(test[FEATURES])
    top10 = test.sort_values(["qid", "score"], ascending=[True, False]).groupby("qid").head(10)
    hits = top10.groupby("qid")["label"].sum()
    qid = rng.choice(hits[hits >= 3].index.to_numpy())
    recs = top10[top10["qid"] == qid].head(5)
    c = booster.predict(recs[FEATURES], pred_contrib=True)[:, :-1]
    titles = pd.read_parquet(PAPERS, columns=["title"])["title"]
    print(f"\nEXAMPLE: test user {qid}, top 5 (+ = they really cited it later)")
    for (_, r), cc in zip(recs.iterrows(), c):
        best = [j for j in np.argsort(-cc)[:3] if cc[j] > 0]
        why = list(dict.fromkeys(reason(FEATURES[j], r) for j in best))[:2]
        print(f" {'+' if r['label'] else ' '} {titles.iat[int(r['item'])][:85]}")
        print(f"     why: {'; '.join(why)}")


if __name__ == "__main__":
    main()
