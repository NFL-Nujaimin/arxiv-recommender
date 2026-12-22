# arXiv Recommender

A two-stage paper recommender over **all 3.28M arXiv papers**: you save a few papers you like, and it finds what to read next, explains why, and stays fast no matter how many people use it.

**Live demo:** https://nfl-nujaimin.github.io/arxiv-recommender/ &nbsp;·&nbsp; **Serving data:** [Hugging Face dataset](https://huggingface.co/datasets/NFL-Nujaimin/arxiv-recommender-data)

| | |
|---|---|
| Corpus | 3,283,256 arXiv papers (Kaggle snapshot, 2026-12-03) |
| Citation graph | 64.0M in-corpus citation links (OpenAlex) |
| Ranking quality | nDCG@10 **0.251** on 4,008 held-out researchers, 7× semantic search alone |
| Cold start | 3 saved papers reach **93%** of full-profile quality |
| Latency | **28 ms** p50 per recommendation on a MacBook Air M4, one thread |
| Throughput | 156 req/s from one API process (p95 122 ms) |

## How it works

```mermaid
flowchart LR
    U[Saved papers<br/>or free text] --> S[Semantic retrieval<br/>MiniLM + FAISS IVF-PQ<br/>1,000 candidates]
    U --> G[Citation-graph retrieval<br/>what do papers like yours cite?<br/>1,000 candidates]
    S --> R[LightGBM LambdaMART<br/>18 features]
    G --> R
    R --> P[Popularity penalty<br/>+ MMR diversity]
    P --> O[Top 20 with<br/>SHAP 'why' reasons]
```

1. **Retrieval.** Two sources find about 2,000 candidates.
   - *Semantic:* every title and abstract is embedded with `all-MiniLM-L6-v2` (384-d) and searched with a FAISS IVF-PQ index (4,096 lists, 48-byte codes). Exact similarities are recomputed for every candidate as ranking features. If a profile mixes unrelated interests, each paper is searched on its own instead of averaging them into a vector that matches nothing.
   - *Citation graph:* papers cited by your saved papers (weight 2) and by the 200 papers closest to yours.
2. **Ranking.** A LightGBM LambdaMART model scores each candidate with 18 features covering graph signals, similarity, popularity, age and topic overlap.
3. **Re-ranking.** A popularity penalty (β = 0.25) stops the list from being only famous papers, and MMR (λ = 0.6) spreads it across topics.
4. **Explanations.** The top SHAP contributions of each item become plain reasons, such as "cited by 2 of your saved papers" or "37 citations in the last year".

Topics come from unsupervised clustering: UMAP (5-D) + HDBSCAN on a 300k sample finds 152 topics. c-TF-IDF keywords describe each one, and I named them by hand from the keywords and their most-cited papers. Every paper is assigned to its nearest topic, which powers the topic feeds and the map.

## Results

### Evaluation setup

There are no public click logs for arXiv, so users are simulated from authorship. An author's papers before a cutoff are their profile, and the papers those later papers **cite** are what they "liked". Two worlds keep training and testing apart:

| | Profile | Labels | Used for |
|---|---|---|---|
| Train world | papers before 2025-01-01 | citations from papers in Jan–Jun 2025 | training the ranker |
| Test world | papers before 2025-07-01 | citations from papers from Jul 2025 | every number below |

Citation counts used as features are **leak-free**: they count only citing papers published before the cutoff.

### Retrieval: recall of what the user later cited (R@1000)

| Source | R@1000 |
|---|---|
| Popular papers (global) | 0.076 |
| Semantic, one vector | 0.120 |
| Semantic, multi-interest | 0.128 |
| Citation graph (your refs + 200 neighbours) | **0.306** |

Semantic similarity alone misses most of what researchers actually cite. The citation graph more than doubles recall, which is why it is a first-class retrieval source and not just a feature.

### Ranking

| Ordering | R@10 | R@100 | nDCG@10 |
|---|---|---|---|
| Semantic order | 0.008 | 0.040 | 0.035 |
| Graph order | 0.033 | 0.124 | 0.175 |
| **LightGBM ranker** | **0.051** | **0.173** | **0.251** |

Feature-group ablation (change in nDCG@10 when a group is removed):

| Removed | nDCG@10 change |
|---|---|
| All graph features | −0.080 |
| Popularity and age | −0.045 |
| Own-reference count | −0.020 |
| Similarity | −0.003 |

Similarity barely matters once the graph is there: it is already used to find candidates, so the ranker learns to order them by citation evidence and recency.

### Cold start, diversity and popularity bias

| Saved papers | nDCG@10 |
|---|---|
| 1 | 0.183 |
| 3 | 0.231 (93% of full) |
| 5 | 0.249 |
| Full profile | 0.249 |

| Setting | nDCG@10 | Effect |
|---|---|---|
| MMR λ = 1.0 → 0.6 | 0.249 → 0.241 | topics in top 10: 4.6 → 5.3 |
| Popularity penalty β = 0 → 0.25 | 0.251 → 0.223 | median citations/year in top 10: **136 → 10** |

Offline metrics reward recommending famous papers, because everyone cites them. Accepting an 11% offline drop for a list that is no longer the same 10 classics for everyone is a deliberate product choice.

## Scalability

The engine keeps **no per-user state**. A "user" is just the list of paper IDs sent with each request, so serving more people costs CPU time, not memory or model updates.

Measured with `scripts/benchmark_scale.py` on a MacBook Air M4 (16 GB), one thread:

| Test | p50 | p95 |
|---|---|---|
| 2,000 distinct users, first 200 requests | 30.8 ms | 57.3 ms |
| 2,000 distinct users, last 200 requests | 27.1 ms | 36.2 ms |
| Profile of 3 saved papers | 68.6 ms | 131.9 ms |
| Profile of 100 saved papers | 42.9 ms | 75.5 ms |
| Free-text search (encode + ANN) | 5.8 ms | 7.6 ms |

- **More users do not slow it down.** Latency for the last 200 users matches the first 200 (it is slightly lower because the memory-mapped embeddings warm up).
- **Bigger profiles do not slow it down.** Large profiles are clustered into at most 5 interests before searching.
- **New papers are cheap to add.** Encoding runs at 142 papers/s on CPU, and IVF-PQ takes new vectors without retraining (22k papers/s). A day of new arXiv papers takes seconds.
- **Footprint.** The index is 0.19 GB, the graph 0.20 GB, metadata 0.62 GB and embeddings 2.5 GB (memory-mapped). Peak RAM is 3.9 GB.
- **Index trade-off.** Re-ranked IVF-PQ reaches recall@10 of 0.95 against exact search at 0.41 ms per query (`results/index_eval.csv`).
- **Scaling out.** Because requests are stateless, more API processes behind a load balancer scale linearly. The precomputed demo goes further: it needs no server at all.

## The demo

GitHub Pages cannot run Python, so the live site is a **static** version of the engine:
- The full engine precomputed related papers for the 29,655 best-known papers, sharded into 256 files.
- Your browser combines the related lists of your saved papers (item-to-item collaborative filtering) and diversifies them by topic.
- Saved and hidden papers stay in `localStorage` and never leave your browser.

The full engine (free-text queries over all 3.28M papers) runs locally through the API below.

## Run it locally

```bash
git clone https://github.com/NFL-Nujaimin/arxiv-recommender
cd arxiv-recommender
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# Serving data (about 3.5 GB) from Hugging Face into data/
hf download NFL-Nujaimin/arxiv-recommender-data --repo-type dataset --local-dir data

python scripts/try_engine.py 1706.03762          # recommendations for a saved paper
uvicorn api.main:app --port 8000                 # API: /recommend /related /search /trending /topics
```

```bash
curl -X POST localhost:8000/recommend -H "Content-Type: application/json" \
     -d '{"saved": ["1706.03762", "1810.04805"], "k": 5}'
```

The API docs are at http://localhost:8000/docs.

## Rebuild from scratch

Run all scripts from the repo root, in this order. Outputs go to `data/` (git-ignored) and `results/`.

| Stage | Scripts |
|---|---|
| Data and embeddings | `prepare_metadata` → `embed_papers` → `build_index` → `eval_index` |
| Topics | `fit_topics` → `assign_topics` → `apply_topic_names` |
| Simulated users | `build_users` → `fetch_labels` → `eval_retrieval` → `diagnose_misses` |
| Citation graph | `probe_openalex_arxiv` → `fetch_graph` (needs `OPENALEX_API_KEY`) → `build_graph` → `eval_graph_retrieval` |
| Ranker | `build_rank_data` → `train_ranker` → `ablate_and_explain` → `eval_cold_start_mmr` |
| Serving | `export_serving` → `eval_serving_fixes` → `try_engine` → `quick_load` → `benchmark_scale` |
| Demo and data | `precompute_static` → `apply_topic_names` → `upload_data` |

Embedding runs on Apple MPS (or CUDA). The OpenAlex crawl cost about $1.62 over three daily runs.

## Repository layout

```
api/        serving engine + FastAPI app
scripts/    the pipeline above, one script per step
results/    evaluation tables (CSV)
site/       static demo (HTML/JS) and its precomputed data
```

## Limitations

- **Simulated users.** Citations are a proxy for interest. Real clicks and saves would be noisier and might reward different features.
- **Topic names** were written by hand for this clustering. Refitting the topics means naming them again.
- **Graph freshness.** New papers enter semantic search right away, but their citation links need another OpenAlex crawl.
- **English-only encoder**, with titles and abstracts only (no full text).

## License

Code: MIT. arXiv metadata: CC0. Citation data: OpenAlex (CC0).
