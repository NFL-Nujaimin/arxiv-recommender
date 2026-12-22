# Scalability benchmark: profile size, many distinct users, text queries, adding new papers, memory
import resource
import sys
import time
from pathlib import Path

import faiss
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from api.engine import DATA, Engine

OUT = Path("results/scale_bench.csv")
PROFILE_SIZES = [1, 3, 10, 30, 100]
N_CALLS = 50
N_USERS = 2000
N_ADD = 100_000
N_ENCODE = 1000
rng = np.random.default_rng(0)


def pct(lat):
    return round(float(np.percentile(lat, 50)), 1), round(float(np.percentile(lat, 95)), 1)


def timed(fn):
    t = time.perf_counter()
    fn()
    return (time.perf_counter() - t) * 1000


def main():
    t0 = time.perf_counter()
    eng = Engine()
    load_s = time.perf_counter() - t0
    eng.recommend(saved=["1706.03762"], k=20)
    ids = eng.meta["id"].to_numpy()
    out_deg = np.diff(eng.cites.indptr)
    seeds = np.flatnonzero(out_deg >= max(PROFILE_SIZES))
    rows = []

    def profile(size):
        s = rng.choice(seeds)
        refs = eng.cites[s].indices
        return [ids[s]] + list(ids[rng.choice(refs, size - 1, replace=False)])

    print(f"\nengine load {load_s:.0f}s | {len(seeds):,} seed papers with >= {max(PROFILE_SIZES)} references")

    # Latency vs profile size
    print("\nprofile size -> recommend latency")
    for size in PROFILE_SIZES:
        lat = [timed(lambda: eng.recommend(saved=profile(size), k=20)) for _ in range(N_CALLS)]
        p50, p95 = pct(lat)
        rows.append(("profile_size", size, p50, p95))
        print(f"  {size:>3} saved papers: p50 {p50:6.1f} ms | p95 {p95:6.1f} ms")

    # Many distinct users: latency should not grow with users served
    print(f"\n{N_USERS:,} distinct users (3-10 saved papers each)")
    lat = [timed(lambda: eng.recommend(saved=profile(int(rng.integers(3, 11))), k=20)) for _ in range(N_USERS)]
    for name, part in (("first_200", lat[:200]), ("last_200", lat[-200:]), ("all", lat)):
        p50, p95 = pct(part)
        rows.append(("many_users", name, p50, p95))
        print(f"  {name:>9}: p50 {p50:6.1f} ms | p95 {p95:6.1f} ms")

    # Free-text queries (encoder on CPU + index search)
    print("\nfree-text search")
    titles = eng.meta["title"].to_numpy()[rng.choice(eng.n, N_CALLS, replace=False)]
    eng.encode("warm up")
    lat = [timed(lambda q=q: eng.search_text(str(q), k=10)) for q in titles]
    p50, p95 = pct(lat)
    rows.append(("text_search", "k10", p50, p95))
    print(f"  p50 {p50:6.1f} ms | p95 {p95:6.1f} ms")

    # Adding new papers: encode abstracts, then add to the index without retraining
    print("\nadding new papers")
    sample = rng.choice(eng.n, N_ENCODE, replace=False)
    texts = (eng.meta["title"].iloc[sample] + ". " + eng.meta["abstract"].iloc[sample]).tolist()
    t = time.perf_counter()
    eng._encoder.encode(texts, batch_size=64, normalize_embeddings=True)
    enc_rate = N_ENCODE / (time.perf_counter() - t)
    rows.append(("add_papers", "encode_cpu_papers_per_s", round(enc_rate, 1), None))
    print(f"  encode on CPU: {enc_rate:,.0f} papers/s")
    idx = faiss.clone_index(eng.index)
    X = np.asarray(eng.E[rng.choice(eng.n, N_ADD, replace=False)], dtype=np.float32)
    t = time.perf_counter()
    idx.add(X)
    add_s = time.perf_counter() - t
    rows.append(("add_papers", "index_add_papers_per_s", round(N_ADD / add_s), None))
    print(f"  index add: {N_ADD:,} papers in {add_s:.1f}s ({N_ADD / add_s:,.0f} papers/s), no retraining")
    del idx, X

    # Memory and disk
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    rss_gb = rss / 1e9 if sys.platform == "darwin" else rss / 1e6
    rows.append(("memory", "peak_rss_gb", round(rss_gb, 2), None))
    print(f"\npeak memory: {rss_gb:.2f} GB")
    files = {"index": DATA / "index" / "ivfpq.faiss",
             "embeddings": DATA / "embeddings" / "embeddings_3283256_f16.npy",
             "graph": DATA / "graph" / "cites.npz",
             "metadata": DATA / "serve" / "meta.parquet",
             "ranker": DATA / "rank" / "lgbm_ranker.txt"}
    for name, f in files.items():
        gb = f.stat().st_size / 1e9
        rows.append(("disk_gb", name, round(gb, 3), None))
        print(f"  {name:>10}: {gb:6.2f} GB on disk")

    pd.DataFrame(rows, columns=["test", "setting", "p50_or_value", "p95"]).to_csv(OUT, index=False)
    print(f"\nsaved {OUT}")


if __name__ == "__main__":
    main()
