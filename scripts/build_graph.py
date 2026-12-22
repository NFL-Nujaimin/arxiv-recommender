# Build the in-corpus citation graph and leak-free citation counts
import json
import time
from array import array
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse

GRAPH_IN = Path("data/openalex/graph")
OUT = Path("data/graph")
PAPERS = Path("data/papers.parquet")
CUTOFF = np.datetime64("2025-07-01")


def main():
    t0 = time.time()
    OUT.mkdir(parents=True, exist_ok=True)

    # Read every crawled work once
    seen, ax_ids = set(), []
    oa_ids, n_refs, ref_oa = array("q"), array("i"), array("q")
    for path in sorted(GRAPH_IN.glob("*.jsonl")):
        with open(path) as f:
            for line in f:
                w = json.loads(line)
                if w["oa"] in seen:
                    continue
                seen.add(w["oa"])
                oa_ids.append(w["oa"])
                ax_ids.append(w["ax"])
                n_refs.append(len(w["refs"]))
                ref_oa.extend(w["refs"])
    del seen
    oa_ids = np.frombuffer(oa_ids, dtype=np.int64)
    n_refs = np.frombuffer(n_refs, dtype=np.int32)
    ref_oa = np.frombuffer(ref_oa, dtype=np.int64)
    print(f"read {len(oa_ids):,} unique works, {len(ref_oa):,} references ({time.time() - t0:.0f}s)", flush=True)

    # Map OpenAlex works to our rows through the arXiv id
    papers = pd.read_parquet(PAPERS, columns=["id", "title", "published"])
    n = len(papers)
    row_of = pd.Series(np.arange(n, dtype=np.int32), index=papers["id"].str.lower())
    row_of = row_of[~row_of.index.duplicated()]
    work_row = row_of.reindex(ax_ids).fillna(-1).to_numpy(np.int32)
    del ax_ids
    print(f"works matched to our corpus: {(work_row >= 0).sum():,} ({(work_row >= 0).mean():.1%})", flush=True)

    # Map references to rows with searchsorted
    order = np.argsort(oa_ids)
    sorted_oa = oa_ids[order]
    pos = np.searchsorted(sorted_oa, ref_oa)
    pos[pos == len(sorted_oa)] = 0
    found = sorted_oa[pos] == ref_oa
    dst = np.where(found, work_row[order[pos]], -1).astype(np.int32)
    del pos, found, ref_oa
    src = np.repeat(work_row, n_refs)
    keep = (src >= 0) & (dst >= 0) & (src != dst)
    src, dst = src[keep], dst[keep]
    del keep

    cites = sparse.coo_matrix((np.ones(len(src), dtype=np.float32), (src, dst)), shape=(n, n)).tocsr()
    cites.data[:] = 1
    del src, dst
    sparse.save_npz(OUT / "cites.npz", cites)
    out_deg = np.diff(cites.indptr)
    print(f"in-corpus edges: {cites.nnz:,} | papers citing >=1 arXiv paper: {(out_deg > 0).sum():,} | "
          f"median in-corpus refs (those papers): {np.median(out_deg[out_deg > 0]):.0f}", flush=True)

    # Citation counts: leak-free (citing paper before cutoff) and all-time
    pub = papers["published"].dt.tz_convert(None).to_numpy()
    before = (pub < CUTOFF).astype(np.float32)
    cit_before = np.asarray(cites.T @ before).ravel().astype(np.int32)
    cit_all = np.asarray(cites.sum(axis=0)).ravel().astype(np.int32)
    np.save(OUT / "citations_before_cutoff.npy", cit_before)
    np.save(OUT / "citations_all.npy", cit_all)
    print(f"papers cited >=1 time before cutoff: {(cit_before > 0).sum():,}")

    # Most cited papers as a sanity check
    top = np.argsort(-cit_before)[:10]
    print("\nmost cited before 2025-07-01:")
    for r in top:
        print(f"  {cit_before[r]:>7,}  {papers['title'].iat[r][:90]}")
    print(f"\ntotal {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
