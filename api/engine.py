# Serving engine: loads all artifacts once, then answers each request in milliseconds
# lightgbm must be imported before faiss and OpenMP kept to one thread (macOS library clash)
import os
os.environ.setdefault("OMP_NUM_THREADS", "1")

import json
import re
import threading
import time
from pathlib import Path

import lightgbm as lgb
import faiss
import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.cluster import KMeans

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
FEATURES = ["sem_rank", "in_sem", "graph_rank", "in_graph", "graph_own", "graph_neigh",
            "sim_max", "sim_mean", "sim_centroid", "sim_interest",
            "log_cit", "log_cit_1y", "age", "cit_per_year",
            "topic_share", "cat_share", "user_log_n", "user_k"]
N_SEM, N_GRAPH, N_NEIGH, OWN_W = 1000, 1000, 200, 2.0
NPROBE, OVERFETCH, MMR_POOL = 64, 3000, 100
POP_BETA = 0.25
SPLIT_SIM = 0.4
MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"


def interests(V, max_k=5, per=5):
    Vn = V / np.linalg.norm(V, axis=1, keepdims=True)
    if 1 < len(V) <= max_k and (Vn @ Vn.T).min() < SPLIT_SIM:
        return Vn.astype(np.float32)
    k = int(min(max_k, max(1, len(V) // per)))
    c = Vn.mean(0, keepdims=True) if k == 1 else \
        KMeans(k, n_init=3, random_state=0).fit(V).cluster_centers_
    return (c / np.linalg.norm(c, axis=1, keepdims=True)).astype(np.float32)


def mmr(scores, X, lam, n):
    n = min(n, len(scores))
    s = (scores - scores.min()) / (scores.max() - scores.min() + 1e-9)
    chosen = [int(np.argmax(s))]
    max_sim = X @ X[chosen[0]]
    while len(chosen) < n:
        val = lam * s - (1 - lam) * max_sim
        val[chosen] = -np.inf
        j = int(np.argmax(val))
        chosen.append(j)
        max_sim = np.maximum(max_sim, X @ X[j])
    return np.array(chosen)


def reason(f, r):
    if f == "graph_own":
        return f"cited by {int(r['graph_own'])} of your saved papers"
    if f == "graph_neigh":
        return f"cited by {int(r['graph_neigh'])} papers close to yours"
    if f in ("graph_rank", "in_graph"):
        return "often cited in your research area"
    if f == "log_cit_1y":
        return f"{int(round(np.expm1(r['log_cit_1y'])))} citations in the last year"
    if f in ("log_cit", "cit_per_year"):
        return f"{int(round(np.expm1(r['log_cit'])))} citations in total"
    if f == "age":
        return f"published {r['age']:.1f} years ago"
    if f in ("sim_max", "sim_mean", "sim_centroid", "sim_interest", "sem_rank", "in_sem"):
        return f"close to your interests (similarity {r['sim_max']:.2f})"
    if f in ("topic_share", "cat_share"):
        return "in one of your main topics"
    return f


class Engine:
    def __init__(self, data=DATA):
        t0 = time.time()
        self.meta = pd.read_parquet(data / "serve" / "meta.parquet")
        self.n = len(self.meta)
        row_of = pd.Series(np.arange(self.n), index=self.meta["id"].str.lower())
        self.row_of = row_of[~row_of.index.duplicated()]
        self.E = np.load(data / "embeddings" / "embeddings_3283256_f16.npy", mmap_mode="r")
        self.index = faiss.read_index(str(data / "index" / "ivfpq.faiss"))
        self.index.nprobe = NPROBE
        self.cites = sparse.load_npz(data / "graph" / "cites.npz").tocsr()
        self.booster = lgb.Booster(model_file=str(data / "rank" / "lgbm_ranker.txt"))
        self.topic = self.meta["topic"].to_numpy()
        self.pcat = pd.Categorical(self.meta["primary_category"]).codes
        self.pub = self.meta["published"].to_numpy()
        now = self.pub.max()
        last_year = (self.pub >= now - np.timedelta64(365, "D")).astype(np.float32)
        self.cit = np.asarray(self.cites.sum(axis=0)).ravel()
        self.cit_1y = np.asarray(self.cites.T @ last_year).ravel()
        self.cit_max = self.cit.max()
        self.age = (now - self.pub) / np.timedelta64(1, "D") / 365.25
        topics = json.loads((ROOT / "site" / "data" / "map.json").read_text())["topics"]
        self.topic_label = {t["id"]: t["label"] for t in topics}
        self._encoder = None
        self._enc_lock = threading.Lock()
        print(f"engine ready: {self.n:,} papers, {self.cites.nnz:,} citations ({time.time() - t0:.0f}s)")

    # Helpers
    def rows(self, ids):
        clean = [re.sub(r"v\d+$", "", re.sub(r"^arxiv:", "", str(i).strip().lower())) for i in ids or []]
        r = self.row_of.reindex(clean).dropna().astype(np.int64).to_numpy()
        return np.unique(r)

    def encode(self, text):
        with self._enc_lock:
            if self._encoder is None:
                from sentence_transformers import SentenceTransformer
                self._encoder = SentenceTransformer(MODEL_NAME, device="cpu")
            return self._encoder.encode([text], normalize_embeddings=True).astype(np.float32)

    def card(self, r, why):
        m = self.meta.iloc[r]
        return {"id": m["id"], "title": m["title"], "authors": m["authors"],
                "date": str(m["published"])[:10], "category": m["primary_category"],
                "topic": self.topic_label.get(int(m["topic"]), ""), "abstract": m["abstract"],
                "citations": int(self.cit[r]), "why": why}

    def _search(self, C, excl):
        S, I = self.index.search(C, OVERFETCH)
        s, i = S.ravel(), I.ravel()
        ok = (i >= 0) & ~np.isin(i, excl)
        s, i = s[ok], i[ok]
        i = i[np.argsort(-s)]
        _, first = np.unique(i, return_index=True)
        return i[np.sort(first)][:N_SEM]

    def _graph(self, prof, neigh, excl):
        a, b = self.cites[prof].indices, self.cites[neigh].indices
        idx = np.concatenate([a, b])
        is_own = np.r_[np.ones(len(a)), np.zeros(len(b))]
        keep = ~np.isin(idx, excl)
        idx, is_own = idx[keep], is_own[keep]
        g, inv = np.unique(idx, return_inverse=True)
        own_cnt = np.bincount(inv, weights=is_own, minlength=len(g))
        neigh_cnt = np.bincount(inv, weights=1 - is_own, minlength=len(g))
        score = OWN_W * own_cnt + neigh_cnt + 1e-3 * np.log1p(self.cit[g]) / np.log1p(self.cit_max)
        top = np.argsort(-score)[:N_GRAPH]
        return g[top], own_cnt[top], neigh_cnt[top]

    def _features(self, items, share_rows, n_prof, V, C, sem, g, own_cnt, neigh_cnt):
        il = items.tolist()
        sem_pos = {p: r for r, p in enumerate(sem.tolist())}
        g_pos = {p: r for r, p in enumerate(g.tolist())}
        sem_rank = np.array([sem_pos.get(i, N_SEM) for i in il], dtype=np.float32)
        gi = np.array([g_pos.get(i, -1) for i in il])
        in_graph = gi >= 0
        X = np.asarray(self.E[items], dtype=np.float32)
        S = X @ V.T
        centroid = V.mean(0)
        centroid /= np.linalg.norm(centroid)
        t_u, t_c = np.unique(self.topic[share_rows], return_counts=True)
        tshare = dict(zip(t_u.tolist(), (t_c / len(share_rows)).tolist()))
        c_u, c_c = np.unique(self.pcat[share_rows], return_counts=True)
        cshare = dict(zip(c_u.tolist(), (c_c / len(share_rows)).tolist()))
        cit, age = self.cit[items], self.age[items]
        df = pd.DataFrame({
            "sem_rank": sem_rank,
            "in_sem": sem_rank < N_SEM,
            "graph_rank": np.where(in_graph, gi, N_GRAPH),
            "in_graph": in_graph,
            "graph_own": np.where(in_graph, own_cnt[gi], 0),
            "graph_neigh": np.where(in_graph, neigh_cnt[gi], 0),
            "sim_max": S.max(1),
            "sim_mean": S.mean(1),
            "sim_centroid": X @ centroid,
            "sim_interest": (X @ C.T).max(1),
            "log_cit": np.log1p(cit),
            "log_cit_1y": np.log1p(self.cit_1y[items]),
            "age": age,
            "cit_per_year": cit / (age + 0.5),
            "topic_share": [tshare.get(t, 0.0) for t in self.topic[items].tolist()],
            "cat_share": [cshare.get(c, 0.0) for c in self.pcat[items].tolist()],
            "user_log_n": np.log1p(n_prof),
            "user_k": len(C),
        })
        return df[FEATURES].astype(np.float32), X

    # Public calls
    def recommend(self, saved=(), dismissed=(), text=None, k=20, lam=0.6, beta=POP_BETA):
        prof = self.rows(saved)
        excl = np.union1d(prof, self.rows(dismissed))
        vecs = [np.asarray(self.E[prof], dtype=np.float32)] if len(prof) else []
        if text and text.strip():
            vecs.append(self.encode(text.strip()))
        if not vecs:
            return self.trending(k)
        V = np.vstack(vecs)
        C = interests(V)
        sem = self._search(C, excl)
        g, own_cnt, neigh_cnt = self._graph(prof, sem[:N_NEIGH], excl)
        items = np.union1d(sem, g)
        share_rows = prof if len(prof) else sem[:10]
        F, X = self._features(items, share_rows, len(prof), V, C, sem, g, own_cnt, neigh_cnt)
        score = self.booster.predict(F, num_threads=1) - beta * F["log_cit_1y"].to_numpy()
        pool = np.argsort(-score)[:MMR_POOL]
        pick = pool[mmr(score[pool], X[pool], lam, k)]
        contrib = self.booster.predict(F.iloc[pick], pred_contrib=True, num_threads=1)[:, :-1]
        out = []
        for r_i, cc in zip(pick, contrib):
            frow = F.iloc[r_i]
            best = [j for j in np.argsort(-cc)[:3] if cc[j] > 0]
            why = list(dict.fromkeys(reason(FEATURES[j], frow) for j in best))[:2]
            out.append(self.card(int(items[r_i]), why))
        return out

    def related(self, paper_id, k=10):
        return self.recommend(saved=[paper_id], k=k, lam=0.8)

    def trending(self, k=20, topic=None, max_age_years=2.0):
        mask = self.age <= max_age_years
        if topic is not None:
            mask &= self.topic == topic
        cand = np.flatnonzero(mask)
        top = cand[np.argsort(-self.cit_1y[cand])[:k]]
        return [self.card(int(r), [f"{int(self.cit_1y[r])} citations in the last year"]) for r in top]

    def recent(self, topic, k=20):
        cand = np.flatnonzero(self.topic == topic)
        top = cand[np.argsort(-self.pub[cand].astype("int64"))[:k]]
        return [self.card(int(r), [f"new in {self.topic_label.get(int(topic), 'this topic')}"]) for r in top]

    def paper(self, paper_id):
        r = self.rows([paper_id])
        return self.card(int(r[0]), []) if len(r) else None

    def search_text(self, q, k=10):
        sem = self._search(self.encode(q), np.array([], dtype=np.int64))
        return [self.card(int(r), []) for r in sem[:k]]

    def topics(self):
        return [{"id": i, "label": label} for i, label in sorted(self.topic_label.items())]
