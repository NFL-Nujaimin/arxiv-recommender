# Train LightGBM LambdaMART ranker and compare with graph and semantic order
import sys
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from build_rank_data import FEATURES

DATA = Path("data/rank")
SEED = 0


def groups(df):
    return df.groupby("qid", sort=False).size().to_numpy()


def evaluate(test, score, name):
    d = test[["qid", "label", "n_targets"]].copy()
    d["s"] = score
    d["rank"] = d.groupby("qid")["s"].rank(ascending=False, method="first")
    hit = d["label"] == 1
    n_t = d.groupby("qid")["n_targets"].first()
    out = {"ordering": name}
    for k in (10, 100, 500):
        out[f"R@{k}"] = ((hit & (d["rank"] <= k)).groupby(d["qid"]).sum() / n_t).mean()
    disc = pd.Series(np.where(hit & (d["rank"] <= 10), 1 / np.log2(d["rank"] + 1), 0.0), index=d.index)
    dcg = disc.groupby(d["qid"]).sum()
    ideal = n_t.map(lambda n: sum(1 / np.log2(r + 2) for r in range(min(10, n))))
    out["nDCG@10"] = (dcg / ideal).mean()
    return {k: round(v, 3) if isinstance(v, float) else v for k, v in out.items()}


def main():
    train = pd.read_parquet(DATA / "train.parquet")
    rng = np.random.default_rng(SEED)
    qids = train["qid"].unique()
    rng.shuffle(qids)
    is_va = train["qid"].isin(qids[: int(0.15 * len(qids))])
    tr, va = train[~is_va], train[is_va]
    print(f"train {tr['qid'].nunique():,} users / {len(tr):,} rows | valid {va['qid'].nunique():,} users", flush=True)

    model = lgb.LGBMRanker(
        objective="lambdarank", n_estimators=2000, learning_rate=0.05, num_leaves=63,
        min_child_samples=100, subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
        random_state=SEED, verbose=-1)
    model.fit(tr[FEATURES], tr["label"], group=groups(tr),
              eval_set=[(va[FEATURES], va["label"])], eval_group=[groups(va)], eval_at=[10],
              callbacks=[lgb.early_stopping(100), lgb.log_evaluation(100)])
    model.booster_.save_model(str(DATA / "lgbm_ranker.txt"))

    test = pd.read_parquet(DATA / "test.parquet")
    rows = [
        evaluate(test, -(test["sem_rank"] + test["graph_rank"] / 1e4), "semantic order"),
        evaluate(test, -(test["graph_rank"] + test["sem_rank"] / 1e4), "graph order"),
        evaluate(test, model.predict(test[FEATURES]), "LightGBM ranker"),
    ]
    res = pd.DataFrame(rows)
    Path("results").mkdir(exist_ok=True)
    res.to_csv("results/ranker_eval.csv", index=False)
    print(f"\ntest: {test['qid'].nunique():,} users, ceiling (candidate recall) 0.342")
    print(res.to_string(index=False))

    gain = model.booster_.feature_importance("gain")
    imp = pd.Series(gain / gain.sum(), index=FEATURES).sort_values(ascending=False).round(3)
    imp.to_csv("results/ranker_importance.csv", header=["gain_share"])
    print("\nfeature importance (share of gain):")
    print(imp.to_string())


if __name__ == "__main__":
    main()
