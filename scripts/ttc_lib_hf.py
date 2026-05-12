"""HF/CUDA port of ttc_lib for L4 experiments.

Same API surface (load_mteb_task, embed_with_cache, rank_to_results, score_results,
BASELINE_NDCG10, BASELINE_NDCG5, ...). Differences:
  * No MLX dependency.
  * `embed_with_cache(model_id_or_key, items, task_type, cache_tag)` -- model_id_or_key is
    a HuggingFace model id like "jinaai/jina-embeddings-v5-text-small-retrieval".
  * Embedder cached per process keyed by model_id.
"""
from __future__ import annotations

import hashlib
import sys
import time
from pathlib import Path
from typing import Iterable

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from embed_hf import JinaHFEncoder, hf_model_id  # noqa: E402

CACHE_DIR = Path("~/results/_emb_cache").expanduser()
CACHE_DIR.mkdir(parents=True, exist_ok=True)


# ---------------------------------------------------------------------------
# Task loading
# ---------------------------------------------------------------------------

_TASK_CACHE: dict = {}


def load_mteb_task(name: str, split: str = None, subset: str = "default"):
    cache_key = (name, split, subset)
    if cache_key in _TASK_CACHE:
        return _TASK_CACHE[cache_key]
    import mteb
    task = mteb.get_task(name)
    task.load_data()

    queries: dict = {}
    corpus: dict = {}
    qrels_raw = None

    # Path A: AbsTaskRetrieval populates .corpus / .queries / .relevant_docs (split keyed).
    has_corpus_attr = hasattr(task, "corpus") and isinstance(task.corpus, dict) and len(task.corpus) > 0
    if has_corpus_attr:
        # Split selection: prefer test, fallback train, fallback first.
        all_splits = list(task.corpus.keys())
        chosen_split = split
        if chosen_split is None:
            for cand in ("test", "dev", "validation", "train"):
                if cand in all_splits:
                    chosen_split = cand; break
            if chosen_split is None:
                chosen_split = all_splits[0]
        c_blob = task.corpus[chosen_split]
        q_blob = task.queries[chosen_split]
        qrels_raw = task.relevant_docs[chosen_split]
        # corpus may be dict {id: {title, text}} or HF Dataset with rows
        if isinstance(c_blob, dict):
            for did, doc in c_blob.items():
                if isinstance(doc, str):
                    corpus[did] = doc
                else:
                    title = (doc.get("title") or "").strip()
                    text = (doc.get("text") or "").strip()
                    if title and text and title != text:
                        corpus[did] = title + " " + text
                    else:
                        corpus[did] = text or title
        else:
            for row in c_blob:
                did = row["id"] if "id" in row else row.get("_id")
                title = (row.get("title") or "").strip()
                text = (row.get("text") or "").strip()
                if title and text and title != text:
                    corpus[did] = title + " " + text
                else:
                    corpus[did] = text or title
        if isinstance(q_blob, dict):
            for qid, q in q_blob.items():
                if isinstance(q, str):
                    queries[qid] = q
                else:
                    queries[qid] = q.get("text") or q.get("query") or ""
        else:
            for row in q_blob:
                qid = row["id"] if "id" in row else row.get("_id")
                queries[qid] = row.get("text") or row.get("query") or ""
    else:
        # Path B: nested dataset[subset][split] format with queries/corpus/relevant_docs lists
        if subset not in task.dataset:
            subset = list(task.dataset.keys())[0]
        ds_subset = task.dataset[subset]
        chosen_split = split
        if chosen_split is None:
            for cand in ("test", "dev", "validation", "train"):
                if cand in ds_subset:
                    chosen_split = cand; break
            if chosen_split is None:
                chosen_split = list(ds_subset.keys())[0]
        blob = ds_subset[chosen_split]
        q_ds = blob["queries"]
        c_ds = blob["corpus"]
        qrels_raw = blob["relevant_docs"]
        for row in q_ds:
            queries[row["id"]] = row["text"]
        for row in c_ds:
            title = (row.get("title") or "").strip()
            text = (row.get("text") or "").strip()
            if title and text and title != text:
                corpus[row["id"]] = title + " " + text
            else:
                corpus[row["id"]] = text or title

    plain_qrels = {qid: dict(d) for qid, d in qrels_raw.items()}
    out = (queries, corpus, plain_qrels)
    _TASK_CACHE[cache_key] = out
    return out


def task_ignore_identical_ids(name: str) -> bool:
    import mteb
    return bool(getattr(mteb.get_task(name), "ignore_identical_ids", False))


# ---------------------------------------------------------------------------
# Encoder cache + cached embedding
# ---------------------------------------------------------------------------

_EMBEDDER_CACHE: dict[str, JinaHFEncoder] = {}


def get_embedder(model_id: str) -> JinaHFEncoder:
    if model_id not in _EMBEDDER_CACHE:
        print(f"  [load] {model_id}", flush=True)
        _EMBEDDER_CACHE[model_id] = JinaHFEncoder(model_id)
    return _EMBEDDER_CACHE[model_id]


def _content_hash(items: list[str]) -> str:
    h = hashlib.sha256()
    for s in items:
        h.update(s.encode("utf-8"))
        h.update(b"\x00")
    return h.hexdigest()[:16]


def embed_with_cache(
    model_id: str,
    items: list[str],
    task_type: str,
    cache_tag: str,
    batch_size: int = 64,
    force: bool = False,
) -> np.ndarray:
    name = model_id.split("/")[-1]
    h = _content_hash(items)
    cache_file = CACHE_DIR / f"{name}__{task_type}__{cache_tag}__{h}.npy"
    if cache_file.is_file() and not force:
        try:
            arr = np.load(cache_file)
            if arr.shape[0] == len(items):
                return arr
        except Exception:
            pass
    emb = get_embedder(model_id)
    t0 = time.time()
    out = emb.encode(items, task_type=task_type, batch_size=batch_size)
    print(f"  [enc] {name} task={task_type} tag={cache_tag} N={len(items)} in {time.time()-t0:.1f}s -> {out.shape}", flush=True)
    np.save(cache_file, out.astype(np.float32))
    return out


# ---------------------------------------------------------------------------
# Ranking + scoring
# ---------------------------------------------------------------------------

def rank_to_results(sim, q_ids, d_ids, top_k=1000, ignore_identical_ids=True):
    sim = sim.copy()
    if ignore_identical_ids:
        d_id_to_pos = {d: j for j, d in enumerate(d_ids)}
        for i, qid in enumerate(q_ids):
            j = d_id_to_pos.get(qid)
            if j is not None:
                sim[i, j] = -1e9
    N_q, N_d = sim.shape
    k = min(top_k, N_d)
    out = {}
    for i in range(N_q):
        row = sim[i]
        if k < N_d:
            idx = np.argpartition(-row, k - 1)[:k]
            idx = idx[np.argsort(-row[idx])]
        else:
            idx = np.argsort(-row)
        out[q_ids[i]] = {d_ids[j]: float(row[j]) for j in idx if row[j] > -1e8}
    return out


def score_results(results, qrels, k_values=(1, 3, 5, 10, 100, 1000)):
    from mteb._evaluators.retrieval_metrics import calculate_retrieval_scores
    res = calculate_retrieval_scores(results, qrels, list(k_values))
    out: dict[str, float] = {}

    def norm(prefix, src):
        for k, v in src.items():
            try:
                kn = k.split("@")[1]
            except Exception:
                kn = k
            out[f"{prefix}_at_{kn}"] = float(v)
    norm("ndcg", res.ndcg)
    norm("map", res.map)
    norm("recall", res.recall)
    norm("precision", res.precision)
    norm("mrr", res.mrr)
    return out


# ---------------------------------------------------------------------------
# Baselines (mirror ttc_lib.py)
# ---------------------------------------------------------------------------

BASELINE_NDCG10 = {
    ("small", "NFCorpus"): 0.39762,
    ("nano", "NFCorpus"): 0.38754,
    ("small", "SciFact"): 0.76588,
    ("nano", "SciFact"): 0.75908,
    ("small", "ArguAna"): 0.64710,
    ("nano", "ArguAna"): 0.65629,
    ("small", "FiQA2018"): 0.49522,
    ("nano", "FiQA2018"): 0.47869,
}
BASELINE_NDCG5 = {
    ("small", "NFCorpus"): 0.43922,
    ("nano",  "NFCorpus"): 0.41803,
    ("small", "SciFact"):  0.73770,
    ("nano",  "SciFact"):  0.73703,
    ("small", "ArguAna"):  0.60634,
    ("nano",  "ArguAna"):  0.61982,
    ("small", "FiQA2018"): 0.46715,
    ("nano",  "FiQA2018"): 0.45248,
}


def model_id_for(variant: str, lora: str = "retrieval") -> str:
    return hf_model_id(variant, lora)


def task_type_q_for(lora: str) -> str:
    return {"retrieval": "retrieval.query", "text-matching": "text-matching",
            "classification": "classification", "clustering": "clustering"}[lora]


def task_type_d_for(lora: str) -> str:
    return {"retrieval": "retrieval.passage", "text-matching": "text-matching",
            "classification": "classification", "clustering": "clustering"}[lora]


# ---------------------------------------------------------------------------
# Wave-6 helpers (reused by P258 first-sent amp)
# ---------------------------------------------------------------------------
import re as _re

_FIRST_SENT_SPLIT = _re.compile(r"(?<=[.!?])\s+")


def first_sentence_texts(corpus: dict, d_ids: list[str], cap_chars: int = 500) -> list[str]:
    out = []
    for did in d_ids:
        text = corpus[did] or ""
        sents = _FIRST_SENT_SPLIT.split(text, maxsplit=1)
        fs = sents[0].strip()[:cap_chars] if sents else text
        out.append(fs or " ")
    return out
