# Find users in OpenAlex and map reference back to arXiv

import json
import os
import re
import statistics
import urllib.parse
import urllib.request

import pandas as pd

API = "https://api.openalex.org/works"
KEY = os.environ["OPENALEX_API_KEY"]


def get(params):
    params = {**params, "api_key": KEY}
    url = API + "?" + urllib.parse.urlencode(params, safe=":|,")
    with urllib.request.urlopen(url, timeout=60) as r:
        return json.loads(r.read())


def arxiv_id(work):
    doi = (work.get("doi") or "").lower()
    if "10.48550/arxiv." in doi:
        return doi.split("10.48550/arxiv.")[-1]
    for loc in work.get("locations") or []:
        url = loc.get("landing_page_url") or ""
        if "arxiv.org/abs/" in url:
            return re.sub(r"v\d+$", "", url.split("arxiv.org/abs/")[-1])
    return None


def main():
    users = pd.read_parquet("data/users/users.parquet")
    ids = pd.read_parquet("data/papers.parquet", columns=["id"])["id"].to_numpy()
    corpus = set(ids)

    rows = sorted({r for tp in users["test_papers"].head(60) for r in tp})[:100]
    wanted = [ids[r] for r in rows]
    dois = "|".join(f"10.48550/arxiv.{a}" for a in wanted)
    res = get({"filter": f"doi:{dois}", "per-page": 100,
               "select": "id,doi,referenced_works"})
    found = res["results"]
    print(f"1) asked for {len(wanted)} papers, OpenAlex found {len(found)}")

    n_refs = [len(w["referenced_works"]) for w in found]
    print(f"2) references per paper: median {statistics.median(n_refs):.0f}, "
          f"papers with 0 references: {sum(n == 0 for n in n_refs)}")

    refs = [r.rsplit("/", 1)[-1] for w in found for r in w["referenced_works"]][:100]
    res2 = get({"filter": "openalex_id:" + "|".join(refs), "per-page": 100,
                "select": "id,doi,locations"})
    mapped = [arxiv_id(w) for w in res2["results"]]
    on_arxiv = [m for m in mapped if m]
    in_corpus = [m for m in on_arxiv if m in corpus]
    print(f"3) of {len(refs)} references: {len(on_arxiv)} are on arXiv, "
          f"{len(in_corpus)} are in our corpus")
    print("   examples:", in_corpus[:5])

    usage = json.loads(urllib.request.urlopen(
        f"https://api.openalex.org/rate-limit?api_key={KEY}", timeout=30).read())
    print("\nAPI usage today:", json.dumps(usage)[:300])


if __name__ == "__main__":
    main()