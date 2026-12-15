# Simulate user from arXiv authors

import re
import time
import unicodedata
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

PAPERS = Path("data/papers.parquet")
TOPICS = Path("data/topics/paper_topics.parquet")
OUT = Path("data/users")
TRAIN_END = np.datetime64("2025-01-01")
VAL_END = np.datetime64("2025-07-01")
MIN_HISTORY = 5
MAX_PAPERS = 200
MAX_AUTHORS = 30
N_USERS = 20_000
SEED = 0


def norm(s):
    s = re.sub(r"\\[^a-zA-Z]|\\[a-zA-Z]+\s?|[{}]", "", s)
    s = unicodedata.normalize("NFKD", s).encode("ascii", "ignore").decode()
    return re.sub(r"[^a-z]", "", s.lower())


def author_key(parts):
    if len(parts) < 2 or not parts[1].split():
        return None
    last, first = norm(parts[0]), norm(parts[1].split()[0])
    if len(first) < 2:
        return None
    return f"{last}_{first}"


def main():
    t0 = time.time()
    meta = pd.read_parquet(PAPERS, columns=["title", "published"])
    pub = meta["published"].dt.tz_convert(None).to_numpy()
    topic = pd.read_parquet(TOPICS, columns=["topic"])["topic"].to_numpy()

    papers_by = defaultdict(list)
    row = 0
    for batch in pq.ParquetFile(PAPERS).iter_batches(batch_size=200_000, columns=["authors_parsed"]):
        for authors in batch.column("authors_parsed").to_pylist():
            if len(authors) <= MAX_AUTHORS:
                for a in {author_key(x) for x in authors} - {None}:
                    papers_by[a].append(row)
            row += 1
    print(f"{len(papers_by):,} author keys ({time.time() - t0:.0f}s)", flush=True)

    users, too_many = [], 0
    for a, rows in papers_by.items():
        if len(rows) < MIN_HISTORY + 1:
            continue
        if len(rows) > MAX_PAPERS:
            too_many += 1
            continue
        r = np.array(rows)
        d = pub[r]
        hist, test = r[d < TRAIN_END], r[d >= VAL_END]
        if len(hist) >= MIN_HISTORY and len(test) >= 1:
            val = r[(d >= TRAIN_END) & (d < VAL_END)]
            users.append({"user": a, "history": hist.tolist(), "val_papers": val.tolist(),
                          "test_papers": test.tolist()})
    print(f"{len(users):,} eligible users, {too_many:,} keys dropped as likely name collisions")

    df = pd.DataFrame(users).sample(min(N_USERS, len(users)), random_state=SEED).reset_index(drop=True)
    OUT.mkdir(parents=True, exist_ok=True)
    df.to_parquet(OUT / "users.parquet", index=False)

    n_hist = df["history"].str.len()
    n_topics = df["history"].apply(lambda h: len(set(topic[h])))
    print(f"\nsaved {len(df):,} users")
    print(f"history length: median {n_hist.median():.0f}, 90th pct {n_hist.quantile(0.9):.0f}")
    print(f"test papers per user: median {df['test_papers'].str.len().median():.0f}")
    print(f"distinct topics in history: median {n_topics.median():.0f}, "
          f"share with 3+ topics {np.mean(n_topics >= 3):.0%}")

    for _, u in df.head(3).iterrows():
        print(f"\nUSER {u['user']}  ({len(u['history'])} history papers)")
        for i in u["history"][-3:]:
            print(f"  before: {meta.at[i, 'title'][:90]}")
        for i in u["test_papers"][:2]:
            print(f"  after:  {meta.at[i, 'title'][:90]}")
    print(f"\ntotal {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()