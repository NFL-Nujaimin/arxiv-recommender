# Train IVF-PQ index on a sample of embeddings

import time
from pathlib import Path

import faiss
import numpy as np

EMB = Path("data/embeddings/embeddings_3283256_f16.npy")
OUT = Path("data/index/ivfpq.faiss")
NLIST = 4096
M, NBITS = 48, 8
TRAIN_N = 200_000
CHUNK = 100_000


def main():
    E = np.load(EMB, mmap_mode="r")
    n, d = E.shape
    OUT.parent.mkdir(parents=True, exist_ok=True)

    empty = 0
    for s in range(0, n, CHUNK):
        c = np.asarray(E[s:s + CHUNK], dtype=np.float32)
        empty += int((np.linalg.norm(c, axis=1) < 0.5).sum())
    print(f"{n:,} vectors, {empty} empty rows (should be 0)")

    rng = np.random.default_rng(0)
    sample = np.sort(rng.choice(n, TRAIN_N, replace=False))
    train = np.asarray(E[sample], dtype=np.float32)

    quantizer = faiss.IndexFlatIP(d)
    index = faiss.IndexIVFPQ(quantizer, d, NLIST, M, NBITS, faiss.METRIC_INNER_PRODUCT)
    t = time.time()
    index.train(train)
    print(f"trained in {time.time() - t:.0f}s")

    t = time.time()
    for s in range(0, n, CHUNK):
        index.add(np.asarray(E[s:s + CHUNK], dtype=np.float32))
        print(f"  added {min(s + CHUNK, n):,}", flush=True)
    print(f"added in {time.time() - t:.0f}s")

    faiss.write_index(index, str(OUT))
    print(f"saved {OUT} ({OUT.stat().st_size / 1e6:.0f} MB)")


if __name__ == "__main__":
    main()