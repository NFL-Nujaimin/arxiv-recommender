# Precompute catalog, related lists and feeds for the static GitHub Pages demo
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from api.engine import Engine

OUT = Path("site/data")
N_TOP_ALL, N_TOP_RECENT = 25_000, 5_000
K_RELATED, K_FEED, N_SHARDS = 15, 20, 256


def shard_of(pid):
    h = 0
    for ch in pid:
        h = (h * 31 + ord(ch)) % 4294967296
    return h % N_SHARDS


def slim(c):
    return {k: c[k] for k in ("id", "title", "authors", "date", "topic", "citations", "why")}


def dump(obj, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(obj, f, ensure_ascii=False, separators=(",", ":"))


def main():
    t0 = time.time()
    eng = Engine()
    ids = eng.meta["id"].to_numpy()

    # Catalog
    top_all = np.argsort(-eng.cit)[:N_TOP_ALL]
    recent = np.flatnonzero(eng.age <= 2.0)
    top_recent = recent[np.argsort(-eng.cit_1y[recent])[:N_TOP_RECENT]]
    cat_rows = np.unique(np.concatenate([top_all, top_recent]))
    catalog = [{"id": ids[r], "t": eng.meta["title"].iat[r], "a": eng.meta["authors"].iat[r],
                "y": int(str(eng.pub[r])[:4]), "c": int(eng.cit[r]), "tp": int(eng.topic[r])}
               for r in cat_rows]
    dump(catalog, OUT / "catalog.json")
    print(f"catalog: {len(catalog):,} papers", flush=True)

    # Related lists, sharded by paper id
    shards = [{} for _ in range(N_SHARDS)]
    for i, r in enumerate(cat_rows, 1):
        pid = ids[r]
        shards[shard_of(pid)][pid] = [slim(c) for c in eng.related(pid, k=K_RELATED)]
        if i % 2000 == 0:
            rate = i / (time.time() - t0)
            print(f"  related {i:,}/{len(cat_rows):,} | {rate:.0f}/s | ~{(len(cat_rows) - i) / rate / 60:.0f} min left",
                  flush=True)
    for s, d in enumerate(shards):
        dump(d, OUT / "related" / f"{s}.json")

    # Feeds
    topics = eng.topics()
    dump({"trending": eng.trending(k=K_FEED)}, OUT / "feeds" / "all.json")
    for t in topics:
        dump({"trending": eng.trending(k=K_FEED, topic=t["id"]), "recent": eng.recent(t["id"], k=K_FEED)},
             OUT / "feeds" / f"{t['id']}.json")
    dump(topics, OUT / "topics.json")

    # Meta
    dump({"snapshot_date": str(eng.pub.max())[:10], "n_papers": int(eng.n), "n_catalog": len(catalog),
          "k_related": K_RELATED, "n_shards": N_SHARDS}, OUT / "meta.json")

    size = {p: sum(f.stat().st_size for f in (OUT / p).glob("*.json")) / 1e6 for p in ["related", "feeds"]}
    print(f"\nsizes: catalog {(OUT / 'catalog.json').stat().st_size / 1e6:.1f} MB | "
          f"related {size['related']:.1f} MB (largest shard "
          f"{max(f.stat().st_size for f in (OUT / 'related').glob('*.json')) / 1e3:.0f} KB) | "
          f"feeds {size['feeds']:.1f} MB")
    print(f"total {(time.time() - t0) / 60:.1f} min")


if __name__ == "__main__":
    main()
