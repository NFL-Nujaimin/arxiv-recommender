# Cited papers are filtered to those in our corpus (arXiv IDs)

import json
import os
import re
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

API = "https://api.openalex.org/works"
KEY = os.environ["OPENALEX_API_KEY"]
USERS = Path("data/users/users.parquet")
PAPERS = Path("data/papers.parquet")
CACHE = Path("data/openalex")
OUT = Path("data/users/labels.parquet")
N_EVAL_USERS = 5_000
BATCH = 100


def get(params, retries=6):
    url = API + "?" + urllib.parse.urlencode({**params, "api_key": KEY}, safe=":|,")
    for attempt in range(retries):
        try:
            with urllib.request.urlopen(url, timeout=60) as r:
                return json.loads(r.read())
        except urllib.error.HTTPError as e:
            if e.code not in (429, 500, 502, 503, 504):
                raise
            print(f"  HTTP {e.code}, retrying in {2 ** attempt}s", flush=True)
        except urllib.error.URLError:
            print(f"  network error, retrying in {2 ** attempt}s", flush=True)
        time.sleep(2 ** attempt)
    raise RuntimeError("OpenAlex keeps refusing (daily budget used up?). "
                       "Rerun later: finished batches are cached.")


def arxiv_id(work):
    doi = (work.get("doi") or "").lower()
    if "10.48550/arxiv." in doi:
        return doi.split("10.48550/arxiv.")[-1]
    for loc in work.get("locations") or []:
        url = loc.get("landing_page_url") or ""
        if "arxiv.org/abs/" in url:
            return re.sub(r"v\d+$", "", url.split("arxiv.org/abs/")[-1])
    return None


def load_jsonl(path):
    return [json.loads(line) for line in path.open()] if path.exists() else []


def fetch_in_batches(keys, make_filter, select, to_record, cache_path, label):
    done = {r["key"] for r in load_jsonl(cache_path)}
    todo = [k for k in keys if k not in done]
    n_req = -(-len(todo) // BATCH)
    print(f"{label}: {len(keys):,} total, {len(todo):,} to fetch = {n_req:,} requests "
          f"(about ${n_req * 0.0001:.2f})", flush=True)
    t0 = time.time()
    with cache_path.open("a") as f:
        for i in range(0, len(todo), BATCH):
            chunk = todo[i:i + BATCH]
            res = get({"filter": make_filter(chunk), "per-page": BATCH, "select": select})
            got = {}
            for w in res["results"]:
                rec = to_record(w)
                got[rec["key"]] = rec
            for k in chunk:
                f.write(json.dumps(got.get(k, {"key": k, "missing": True})) + "\n")
            f.flush()
            done_req = i // BATCH + 1
            if done_req % 50 == 0 or done_req == n_req:
                rate = done_req / (time.time() - t0)
                print(f"  {done_req:,}/{n_req:,} requests, ETA {(n_req - done_req) / rate / 60:.0f} min",
                      flush=True)


def main():
    t0 = time.time()
    CACHE.mkdir(parents=True, exist_ok=True)
    users = pd.read_parquet(USERS).head(N_EVAL_USERS)
    ids = pd.read_parquet(PAPERS, columns=["id"])["id"].to_numpy()
    row_of = {a: i for i, a in enumerate(ids)}

    src_rows = sorted({int(r) for col in ("val_papers", "test_papers") for rows in users[col] for r in rows})
    fetch_in_batches(
        [ids[r] for r in src_rows],
        lambda c: "doi:" + "|".join(f"10.48550/arxiv.{a}" for a in c),
        "id,doi,referenced_works",
        lambda w: {"key": arxiv_id(w), "refs": [x.rsplit("/", 1)[-1] for x in w["referenced_works"]]},
        CACHE / "source_works.jsonl", "1) users' 2025 papers")
    src = {r["key"]: r["refs"] for r in load_jsonl(CACHE / "source_works.jsonl") if not r.get("missing")}

    all_refs = sorted({x for refs in src.values() for x in refs})
    fetch_in_batches(
        all_refs,
        lambda c: "openalex_id:" + "|".join(c),
        "id,doi,locations",
        lambda w: {"key": w["id"].rsplit("/", 1)[-1], "arxiv": arxiv_id(w)},
        CACHE / "ref_map.jsonl", "2) referenced works")
    ref2row = {r["key"]: row_of.get(r.get("arxiv")) for r in load_jsonl(CACHE / "ref_map.jsonl")}

    rows_out, self_cites = [], 0
    for _, u in users.iterrows():
        own = set(u["history"]) | set(u["val_papers"]) | set(u["test_papers"])
        for split, col in (("val", "val_papers"), ("test", "test_papers")):
            targets = set()
            for r in u[col]:
                for w in src.get(ids[r], []):
                    t = ref2row.get(w)
                    if t is None:
                        continue
                    if t in own:
                        self_cites += 1
                    else:
                        targets.add(int(t))
            if targets:
                rows_out.append({"user": u["user"], "split": split, "targets": sorted(targets)})
    labels = pd.DataFrame(rows_out)
    labels.to_parquet(OUT, index=False)

    mapped = np.mean([v is not None for v in ref2row.values()])
    print(f"\nsource papers found in OpenAlex: {len(src):,} of {len(src_rows):,} "
          f"({len(src) / len(src_rows):.0%})")
    print(f"referenced works that are papers in our corpus: {mapped:.0%} of {len(ref2row):,}")
    print(f"self-citations removed: {self_cites:,}")
    for split in ("val", "test"):
        s = labels[labels["split"] == split]
        print(f"{split}: {len(s):,} users with targets, median {s['targets'].str.len().median():.0f} "
              f"targets per user")
    usage = json.loads(urllib.request.urlopen(
        f"https://api.openalex.org/rate-limit?api_key={KEY}", timeout=30).read())
    print(f"API budget used today: ${usage['rate_limit']['daily_used_usd']:.2f} of "
          f"${usage['rate_limit']['daily_budget_usd']}")
    print(f"total {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()