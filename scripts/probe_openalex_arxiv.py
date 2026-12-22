# Probe OpenAlex for arXiv works and estimate the citation-graph crawl cost
import json
import os
import re
import time
import urllib.parse
import urllib.request

import pandas as pd

API = "https://api.openalex.org"
KEY = os.environ["OPENALEX_API_KEY"]
ARXIV_SOURCE = "S4306400194"
FILTER = f"locations.source.id:{ARXIV_SOURCE}"
SELECT = "id,doi,publication_year,locations,referenced_works"


def get(path, **params):
    params["api_key"] = KEY
    url = f"{API}{path}?{urllib.parse.urlencode(params)}"
    with urllib.request.urlopen(url, timeout=60) as r:
        body = r.read()
    return json.loads(body), len(body)


def clean(s):
    s = re.sub(r"\.pdf$", "", s.strip().lower())
    return re.sub(r"v\d+$", "", s)


def arxiv_id(work):
    m = re.search(r"10\.48550/arxiv\.(.+)$", work.get("doi") or "", re.I)
    if m:
        return clean(m.group(1))
    for loc in work.get("locations") or []:
        for url in (loc.get("landing_page_url"), loc.get("pdf_url")):
            m = re.search(r"arxiv\.org/(?:abs|pdf)/(.+)$", url or "", re.I)
            if m:
                return clean(m.group(1))
    return None


def main():
    src, _ = get(f"/sources/{ARXIV_SOURCE}")
    print(f"source: {src['display_name']} | works_count {src['works_count']:,}")

    years, _ = get("/works", filter=FILTER, group_by="publication_year")
    groups = sorted(years["group_by"], key=lambda g: -g["count"])
    total = sum(g["count"] for g in groups)
    print(f"works with an arXiv location: {total:,}; biggest years: "
          + ", ".join(f"{g['key']}={g['count']:,}" for g in groups[:5]))

    t = time.time()
    page, nbytes = get("/works", filter=FILTER, select=SELECT, per_page=200, cursor="*")
    dt = time.time() - t
    works = page["results"]
    ours = set(pd.read_parquet("data/papers.parquet", columns=["id"])["id"].str.lower())
    ids = [arxiv_id(w) for w in works]
    found = sum(i is not None for i in ids)
    matched = sum(i in ours for i in ids if i)
    refs = sorted(len(w.get("referenced_works") or []) for w in works)
    print(f"one page of {len(works)}: {dt:.1f}s, {nbytes / 1e6:.2f} MB | arXiv id found {found}, "
          f"in our corpus {matched} | median refs {refs[len(refs) // 2]}")
    print("examples (OpenAlex id -> arXiv id):",
          [(w["id"].rsplit("/", 1)[-1], i) for w, i in zip(works[:3], ids[:3])])

    n_req = total / 200
    print(f"\nfull crawl estimate: ~{n_req:,.0f} requests, ~${n_req * 0.0001:.2f}, "
          f"~{n_req * dt / 3600:.1f} h at this speed")
    usage, _ = get("/rate-limit")
    print("usage:", json.dumps(usage)[:500])


if __name__ == "__main__":
    main()
