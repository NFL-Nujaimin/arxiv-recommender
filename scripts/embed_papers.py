# Embed title and abstract into float16 array

import argparse
import json
import time
from pathlib import Path
import numpy as np
import pyarrow.parquet as pq
import torch
from sentence_transformers import SentenceTransformer

PAPERS = Path("data/papers.parquet")
OUT_DIR = Path("data/embeddings")
MODEL = "sentence-transformers/all-MiniLM-L6-v2"
DIM = 384
READ_BATCH = 20_000 


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, help="only embed the first N papers (for testing)")
    args = ap.parse_args()

    pf = pq.ParquetFile(PAPERS)
    n = args.limit or pf.metadata.num_rows
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    emb_path = OUT_DIR / f"embeddings_{n}_f16.npy"
    progress_path = OUT_DIR / f"progress_{n}.json"

    mode = "r+" if emb_path.exists() else "w+"
    emb = np.lib.format.open_memmap(emb_path, mode=mode, dtype=np.float16, shape=(n, DIM))
    start = json.loads(progress_path.read_text())["done"] if progress_path.exists() else 0
    print(f"{n:,} papers, resuming from {start:,}")

    device = "mps" if torch.backends.mps.is_available() else "cpu"
    model = SentenceTransformer(MODEL, device=device)

    offset, t0 = 0, time.time()
    for batch in pf.iter_batches(batch_size=READ_BATCH, columns=["title", "abstract"]):
        size = batch.num_rows
        if offset >= n:
            break
        if offset + size <= start:
            offset += size
            continue
        d = batch.to_pydict()
        texts = [f"{t}. {a}" for t, a in zip(d["title"], d["abstract"])]
        lo, hi = max(start - offset, 0), min(size, n - offset)
        vecs = model.encode(texts[lo:hi], batch_size=128, normalize_embeddings=True,
                            convert_to_numpy=True)
        emb[offset + lo: offset + hi] = vecs.astype(np.float16)
        emb.flush()
        offset += size
        done = min(offset, n)
        progress_path.write_text(json.dumps({"done": done}))
        rate = (done - start) / (time.time() - t0)
        print(f"{done:,}/{n:,}  {rate:.0f}/s  ETA {(n - done) / rate / 60:.0f} min", flush=True)


if __name__ == "__main__":
    main()