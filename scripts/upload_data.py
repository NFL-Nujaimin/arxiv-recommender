# Upload serving data to a public Hugging Face dataset repo
import time
from pathlib import Path

from huggingface_hub import HfApi

FILES = ["serve/meta.parquet", "serve/map.json", "embeddings/embeddings_3283256_f16.npy",
         "index/ivfpq.faiss", "graph/cites.npz", "rank/lgbm_ranker.txt"]
CARD = """---
license: cc0-1.0
---
# arXiv recommender: serving data

Artifacts for https://github.com/NFL-Nujaimin/arxiv-recommender (3.28M arXiv papers).

- `serve/meta.parquet`: id, title, first 3 authors, abstract (first 300 chars), category, date, topic
- `embeddings/`: all-MiniLM-L6-v2 vectors (float16, normalised), row order = meta.parquet
- `index/ivfpq.faiss`: FAISS IVF-PQ index (nlist 4096, M 48)
- `graph/cites.npz`: in-corpus citation graph (scipy CSR, row cites column)
- `rank/lgbm_ranker.txt`: LightGBM LambdaMART ranker

Sources: arXiv metadata (Kaggle snapshot, CC0) and OpenAlex (CC0).
"""


def main():
    api = HfApi()
    user = api.whoami()["name"]
    repo = f"{user}/arxiv-recommender-data"
    api.create_repo(repo, repo_type="dataset", exist_ok=True)
    api.upload_file(path_or_fileobj=CARD.encode(), path_in_repo="README.md", repo_id=repo, repo_type="dataset")
    for f in FILES:
        p = Path("data") / f
        t = time.time()
        print(f"uploading {f} ({p.stat().st_size / 1e6:,.0f} MB)...", flush=True)
        api.upload_file(path_or_fileobj=str(p), path_in_repo=f, repo_id=repo, repo_type="dataset")
        print(f"  done in {time.time() - t:.0f}s", flush=True)
    print(f"\nhttps://huggingface.co/datasets/{repo}")


if __name__ == "__main__":
    main()
