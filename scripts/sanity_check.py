# Check if embed vectors make sense

import sys
import numpy as np
import pandas as pd

n = int(sys.argv[1]) if len(sys.argv) > 1 else 20000
E = np.load(f"data/embeddings/embeddings_{n}_f16.npy").astype(np.float32)
titles = pd.read_parquet("data/papers.parquet", columns=["title"])["title"].iloc[:n].tolist()
for q in [0, 1234, 9999]:
    sims = E @ E[q]
    top = np.argsort(-sims)[1:6]
    print("\nQUERY:", titles[q])
    for i in top:
        print(f"  {sims[i]:.2f}  {titles[i]}")