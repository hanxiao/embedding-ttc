"""Unified L4 experiment runner: E1 (P258 instruction-prefix gate),
E2 (P259 doc-side projection amp top-K), E3 (SoftCentroid K=3 alpha=0.5 tau=0.05).

Sweeps over a configurable list of (model_variant, lora, task) cells.

Output: JSON to ~/results/<exp_name>.json with per-cell baseline + program metrics + delta.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Optional

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ttc_lib_hf import (  # noqa: E402
    load_mteb_task, embed_with_cache, rank_to_results, score_results,
    model_id_for, task_type_q_for, task_type_d_for, first_sentence_texts,
    task_ignore_identical_ids,
)

K_VALUES = [1, 3, 5, 10, 100, 1000]


# --------------------------------------------------------------------------
# Common helpers
# --------------------------------------------------------------------------

def l2norm(x: np.ndarray, axis: int = -1, eps: float = 1e-12) -> np.ndarray:
    n = np.linalg.norm(x, axis=axis, keepdims=True)
    return x / (n + eps)


def encode_q_d(model_id: str, queries: dict, corpus: dict, task: str,
               q_task_type: str = "retrieval.query",
               d_task_type: str = "retrieval.passage"):
    q_ids = sorted(queries.keys())
    d_ids = sorted(corpus.keys())
    q_texts = [queries[i] for i in q_ids]
    d_texts = [corpus[i] for i in d_ids]
    q_emb = embed_with_cache(model_id, q_texts, q_task_type, f"{task}-Q")
    d_emb = embed_with_cache(model_id, d_texts, d_task_type, f"{task}-D")
    return q_emb, d_emb, q_ids, d_ids


def gap_confident(sim: np.ndarray, k: int = 10):
    """Confidence proxy: top-1 score - mean(top-2..k)."""
    n = sim.shape[1]
    k = min(k, n)
    top_idx = np.argpartition(-sim, k - 1, axis=1)[:, :k]
    top_vals = np.take_along_axis(sim, top_idx, axis=1)
    sorted_vals = np.sort(top_vals, axis=1)[:, ::-1]
    top1 = sorted_vals[:, 0]
    rest = sorted_vals[:, 1:].mean(axis=1)
    gap = top1 - rest
    confident = gap > np.median(gap)
    top1_idx = np.argmax(sim, axis=1)
    return confident, top1_idx, gap


# --------------------------------------------------------------------------
# Programs
# --------------------------------------------------------------------------

def baseline(model_id, queries, corpus, qrels, task, ignore_ids):
    q, d, q_ids, d_ids = encode_q_d(model_id, queries, corpus, task)
    q = l2norm(q); d = l2norm(d)
    sim = q @ d.T
    res = rank_to_results(sim, q_ids, d_ids, top_k=1000, ignore_identical_ids=ignore_ids)
    return score_results(res, qrels, K_VALUES)


def p258_instruction_prefix(model_id, queries, corpus, qrels, task, ignore_ids):
    q, d, q_ids, d_ids = encode_q_d(model_id, queries, corpus, task)
    q = l2norm(q); d = l2norm(d)
    sim_full = q @ d.T

    # prefixed query embedding
    PREFIX = "Search query: "
    q_pref_texts = [PREFIX + queries[qid] for qid in q_ids]
    q_pref = embed_with_cache(model_id, q_pref_texts, "retrieval.query",
                              f"{task}-Q-prefix-search")
    q_pref = l2norm(q_pref)
    sim_pref = q_pref @ d.T

    top1_full = np.argmax(sim_full, axis=1)
    top1_pref = np.argmax(sim_pref, axis=1)
    pref_robust = top1_full == top1_pref
    confident, _, _ = gap_confident(sim_full, k=10)
    gate = pref_robust & confident

    sim_out = sim_full.copy()
    if gate.any():
        fire_idx = np.where(gate)[0]
        fs_texts = first_sentence_texts(corpus, d_ids, cap_chars=500)
        d_fs = embed_with_cache(model_id, fs_texts, "retrieval.passage",
                                f"{task}-D-firstsent")
        d_fs = l2norm(d_fs)
        # Per-fire query: anchor = first-sentence emb of its current top-1 doc
        for fi in fire_idx:
            anchor = d_fs[top1_full[fi]]
            q_amp = l2norm(q[fi] + 0.5 * anchor)
            sim_out[fi] = q_amp @ d.T
    res = rank_to_results(sim_out, q_ids, d_ids, top_k=1000, ignore_identical_ids=ignore_ids)
    return score_results(res, qrels, K_VALUES)


def p259_docside_amp(model_id, queries, corpus, qrels, task, ignore_ids, K: int = 10):
    q, d, q_ids, d_ids = encode_q_d(model_id, queries, corpus, task)
    q = l2norm(q); d = l2norm(d)
    sim_full = q @ d.T
    confident, _, _ = gap_confident(sim_full, k=10)
    sim_out = sim_full.copy()
    fire_idx = np.where(confident)[0]
    if fire_idx.size > 0:
        sim_fire = sim_full[fire_idx]
        topk_idx = np.argpartition(-sim_fire, K - 1, axis=1)[:, :K]
        d_topk = d[topk_idx]                              # [F, K, D]
        q_sub = q[fire_idx]                               # [F, D]
        dq = (d_topk * q_sub[:, None, :]).sum(axis=-1)    # [F, K]
        w = np.clip(dq, 0, None)[..., None]               # [F, K, 1]
        d_amp = d_topk + w * q_sub[:, None, :]
        d_amp = d_amp / (np.linalg.norm(d_amp, axis=-1, keepdims=True) + 1e-12)
        new_scores = (d_amp * q_sub[:, None, :]).sum(axis=-1)  # [F, K]
        rows = np.repeat(fire_idx[:, None], K, axis=1)
        sim_out[rows, topk_idx] = new_scores
    res = rank_to_results(sim_out, q_ids, d_ids, top_k=1000, ignore_identical_ids=ignore_ids)
    return score_results(res, qrels, K_VALUES)


def p259v2_doc_softcentroid(model_id, queries, corpus, qrels, task, ignore_ids,
                            K: int = 5, alpha: float = 0.3, tau: float = 0.1):
    """E2.1 pivot: doc-side SoftCentroid. Each doc's k-NN (excluding itself) form
    a small cluster in DOC space; pull each d toward this cluster centroid by alpha.
    Computed once per doc at index time (query-independent), then re-rank with new d."""
    q, d, q_ids, d_ids = encode_q_d(model_id, queries, corpus, task)
    q = l2norm(q); d = l2norm(d)
    sim_dd = d @ d.T  # [Nd, Nd]; can be large for full BEIR but fine for nano
    np.fill_diagonal(sim_dd, -np.inf)
    Kc = min(K, sim_dd.shape[1] - 1)
    nn_idx = np.argpartition(-sim_dd, Kc - 1, axis=1)[:, :Kc]
    nn_sim = np.take_along_axis(sim_dd, nn_idx, axis=1)
    z = nn_sim / max(tau, 1e-6); z = z - z.max(axis=1, keepdims=True)
    w = np.exp(z); w = w / w.sum(axis=1, keepdims=True)
    d_nn = d[nn_idx]                            # [Nd, K, dim]
    centroid = (w[..., None] * d_nn).sum(axis=1)
    centroid = l2norm(centroid)
    d_new = l2norm(d + alpha * centroid)
    sim_new = q @ d_new.T
    res = rank_to_results(sim_new, q_ids, d_ids, top_k=1000, ignore_identical_ids=ignore_ids)
    return score_results(res, qrels, K_VALUES)


def softcentroid(model_id, queries, corpus, qrels, task, ignore_ids,
                 K: int = 3, alpha: float = 0.5, tau: float = 0.05):
    """SoftCentroid (paper P0): take top-K docs by initial similarity, soft-weight
    by softmax(sim/tau), interpolate q_new = l2norm(q + alpha * centroid), rescore."""
    q, d, q_ids, d_ids = encode_q_d(model_id, queries, corpus, task)
    q = l2norm(q); d = l2norm(d)
    sim = q @ d.T  # [Q, D]
    # top-K per query
    Kc = min(K, sim.shape[1])
    topk = np.argpartition(-sim, Kc - 1, axis=1)[:, :Kc]
    topk_sim = np.take_along_axis(sim, topk, axis=1)  # [Q, K]
    # softmax over the K candidates with temp tau
    z = topk_sim / max(tau, 1e-6)
    z = z - z.max(axis=1, keepdims=True)
    w = np.exp(z); w = w / w.sum(axis=1, keepdims=True)  # [Q, K]
    # gather doc embeddings [Q, K, D]
    d_topk = d[topk]
    centroid = (w[..., None] * d_topk).sum(axis=1)  # [Q, D]
    centroid = l2norm(centroid)
    q_new = l2norm(q + alpha * centroid)
    sim_new = q_new @ d.T
    res = rank_to_results(sim_new, q_ids, d_ids, top_k=1000, ignore_identical_ids=ignore_ids)
    return score_results(res, qrels, K_VALUES)


# --------------------------------------------------------------------------
# Driver
# --------------------------------------------------------------------------

# --------------------------------------------------------------------------
# E4 — FiQA-targeted query-side substrates
# --------------------------------------------------------------------------

FIQA_QUESTION_PREFIXES = [
    "Find the financial answer to: ",
    "Search for the document discussing: ",
    "What is the financial reasoning behind: ",
    "Retrieve a financial passage answering: ",
    "Document with finance advice on: ",
]


def e4_question_prefix_ensemble(model_id, queries, corpus, qrels, task, ignore_ids):
    """E4-A: Encode each query with K finance-question prefixes; max-pool sim per doc."""
    q_ids = sorted(queries.keys()); d_ids = sorted(corpus.keys())
    d_emb = embed_with_cache(model_id, [corpus[i] for i in d_ids], "retrieval.passage", f"{task}-D")
    d_emb = l2norm(d_emb)
    base_q = embed_with_cache(model_id, [queries[qid] for qid in q_ids], "retrieval.query", f"{task}-Q")
    base_q = l2norm(base_q)
    sim_max = base_q @ d_emb.T
    for k, prefix in enumerate(FIQA_QUESTION_PREFIXES):
        texts = [prefix + queries[qid] for qid in q_ids]
        qe = embed_with_cache(model_id, texts, "retrieval.query", f"{task}-Q-fiqaprefix{k}")
        qe = l2norm(qe)
        sim_k = qe @ d_emb.T
        sim_max = np.maximum(sim_max, sim_k)
    res = rank_to_results(sim_max, q_ids, d_ids, top_k=1000, ignore_identical_ids=ignore_ids)
    return score_results(res, qrels, K_VALUES)


def e4_prefix_ensemble_mean(model_id, queries, corpus, qrels, task, ignore_ids):
    """E4-A2: same K prefixes, but mean-pool the QUERY embeddings (avg of the 5+1=6 query reps)."""
    q_ids = sorted(queries.keys()); d_ids = sorted(corpus.keys())
    d_emb = embed_with_cache(model_id, [corpus[i] for i in d_ids], "retrieval.passage", f"{task}-D")
    d_emb = l2norm(d_emb)
    base_q = embed_with_cache(model_id, [queries[qid] for qid in q_ids], "retrieval.query", f"{task}-Q")
    reps = [l2norm(base_q)]
    for k, prefix in enumerate(FIQA_QUESTION_PREFIXES):
        texts = [prefix + queries[qid] for qid in q_ids]
        qe = embed_with_cache(model_id, texts, "retrieval.query", f"{task}-Q-fiqaprefix{k}")
        reps.append(l2norm(qe))
    q_mean = l2norm(np.stack(reps, axis=0).mean(axis=0))
    sim = q_mean @ d_emb.T
    res = rank_to_results(sim, q_ids, d_ids, top_k=1000, ignore_identical_ids=ignore_ids)
    return score_results(res, qrels, K_VALUES)


def _last_paragraph(text: str, max_chars: int = 800) -> str:
    text = (text or "").strip()
    if not text:
        return ""
    parts = [p.strip() for p in text.split("\n") if p.strip()]
    if not parts:
        # fall back to last 800 chars
        return text[-max_chars:]
    last = parts[-1]
    if len(last) < 80 and len(parts) > 1:
        last = parts[-2] + " " + last
    return last[-max_chars:]


def e4_lastpara_prf(model_id, queries, corpus, qrels, task, ignore_ids,
                   K: int = 10, alpha: float = 0.5, tau: float = 0.05):
    """E4-B: PRF using top-K LAST-paragraph embeddings (instead of full-doc means)."""
    q, d, q_ids, d_ids = encode_q_d(model_id, queries, corpus, task)
    q = l2norm(q); d = l2norm(d)
    sim = q @ d.T
    Kc = min(K, sim.shape[1])
    topk = np.argpartition(-sim, Kc - 1, axis=1)[:, :Kc]
    # encode last-paragraph for ALL docs (cached, reused per query via take)
    lp_texts = [_last_paragraph(corpus[did]) for did in d_ids]
    d_lp = embed_with_cache(model_id, lp_texts, "retrieval.passage", f"{task}-D-lastpara")
    d_lp = l2norm(d_lp)
    topk_sim = np.take_along_axis(sim, topk, axis=1)
    z = topk_sim / max(tau, 1e-6); z -= z.max(axis=1, keepdims=True)
    w = np.exp(z); w /= w.sum(axis=1, keepdims=True)
    centroid = (w[..., None] * d_lp[topk]).sum(axis=1)
    centroid = l2norm(centroid)
    q_new = l2norm(q + alpha * centroid)
    sim_new = q_new @ d.T
    res = rank_to_results(sim_new, q_ids, d_ids, top_k=1000, ignore_identical_ids=ignore_ids)
    return score_results(res, qrels, K_VALUES)


def e4_hybrid_score(model_id, queries, corpus, qrels, task, ignore_ids,
                   beta: float = 0.3, K: int = 3, alpha: float = 0.5, tau: float = 0.05):
    """E4-C: Hybrid score = (1-beta)*cos(q,d) + beta*cos(softcentroid(q),d)."""
    q, d, q_ids, d_ids = encode_q_d(model_id, queries, corpus, task)
    q = l2norm(q); d = l2norm(d)
    sim = q @ d.T
    Kc = min(K, sim.shape[1])
    topk = np.argpartition(-sim, Kc - 1, axis=1)[:, :Kc]
    topk_sim = np.take_along_axis(sim, topk, axis=1)
    z = topk_sim / max(tau, 1e-6); z -= z.max(axis=1, keepdims=True)
    w = np.exp(z); w /= w.sum(axis=1, keepdims=True)
    centroid = l2norm((w[..., None] * d[topk]).sum(axis=1))
    q_new = l2norm(q + alpha * centroid)
    sim_new = q_new @ d.T
    sim_hybrid = (1.0 - beta) * sim + beta * sim_new
    res = rank_to_results(sim_hybrid, q_ids, d_ids, top_k=1000, ignore_identical_ids=ignore_ids)
    return score_results(res, qrels, K_VALUES)


def e4_softcentroid_K10(model_id, queries, corpus, qrels, task, ignore_ids):
    return softcentroid(model_id, queries, corpus, qrels, task, ignore_ids, K=10, alpha=0.5, tau=0.05)


def e4_softcentroid_K5_a035(model_id, queries, corpus, qrels, task, ignore_ids):
    return softcentroid(model_id, queries, corpus, qrels, task, ignore_ids, K=5, alpha=0.35, tau=0.05)


def e4_softcentroid_K3_a07(model_id, queries, corpus, qrels, task, ignore_ids):
    return softcentroid(model_id, queries, corpus, qrels, task, ignore_ids, K=3, alpha=0.7, tau=0.05)


# E11 low-alpha SoftCentroid variants: preserve question intent on QA-style asymmetric tasks.
def e11_sc_a02(model_id, queries, corpus, qrels, task, ignore_ids):
    return softcentroid(model_id, queries, corpus, qrels, task, ignore_ids, K=3, alpha=0.2, tau=0.05)

def e11_sc_a03(model_id, queries, corpus, qrels, task, ignore_ids):
    return softcentroid(model_id, queries, corpus, qrels, task, ignore_ids, K=3, alpha=0.3, tau=0.05)

def e11_sc_K2_a03(model_id, queries, corpus, qrels, task, ignore_ids):
    return softcentroid(model_id, queries, corpus, qrels, task, ignore_ids, K=2, alpha=0.3, tau=0.05)

def e11_sc_K1_a03(model_id, queries, corpus, qrels, task, ignore_ids):
    return softcentroid(model_id, queries, corpus, qrels, task, ignore_ids, K=1, alpha=0.3, tau=0.05)


def classical_rocchio(model_id, queries, corpus, qrels, task, ignore_ids,
                     K: int = 5, alpha: float = 1.0, beta: float = 0.5):
    """E6: Classical Rocchio. q' = l2norm(alpha*q + beta*mean(top-K)). UNWEIGHTED mean,
    no softmax. Standard 1965/1971 textbook formulation. Re-rank with q'."""
    q, d, q_ids, d_ids = encode_q_d(model_id, queries, corpus, task)
    q = l2norm(q); d = l2norm(d)
    sim = q @ d.T
    Kc = min(K, sim.shape[1])
    topk = np.argpartition(-sim, Kc - 1, axis=1)[:, :Kc]
    centroid = d[topk].mean(axis=1)               # [Q, D]
    centroid = l2norm(centroid)
    q_new = l2norm(alpha * q + beta * centroid)
    sim_new = q_new @ d.T
    res = rank_to_results(sim_new, q_ids, d_ids, top_k=1000, ignore_identical_ids=ignore_ids)
    return score_results(res, qrels, K_VALUES)


# Generate Rocchio grid programs (K x beta)
def _make_rocchio(K, beta):
    def _f(model_id, queries, corpus, qrels, task, ignore_ids):
        return classical_rocchio(model_id, queries, corpus, qrels, task, ignore_ids,
                                K=K, alpha=1.0, beta=beta)
    _f.__name__ = f"Rocchio_K{K}_b{int(beta*10):02d}"
    return _f

ROCCHIO_GRID = {
    f"Rocchio_K{K}_b{int(b*10):02d}": _make_rocchio(K, b)
    for K in (2, 3, 5, 10) for b in (0.1, 0.3, 0.5, 0.7)
}


# E7: ANN top-K candidate pool sensitivity for SoftCentroid
def _softcentroid_with_pool(K_pool: int):
    def _f(model_id, queries, corpus, qrels, task, ignore_ids):
        q, d, q_ids, d_ids = encode_q_d(model_id, queries, corpus, task)
        q = l2norm(q); d = l2norm(d)
        sim = q @ d.T
        # Restrict the SoftCentroid + scoring to top K_pool candidates per query
        Nd = sim.shape[1]
        Kp = min(K_pool, Nd)
        # Step 1: take top K_pool docs per query
        cand_idx = np.argpartition(-sim, Kp - 1, axis=1)[:, :Kp]   # [Q, Kp]
        # Step 2: SoftCentroid (K=3, alpha=0.5, tau=0.05) over the pool
        cand_sim = np.take_along_axis(sim, cand_idx, axis=1)        # [Q, Kp]
        Kc = min(3, Kp)
        # find top-K within the pool
        topk_in_pool = np.argpartition(-cand_sim, Kc - 1, axis=1)[:, :Kc]
        topk_global = np.take_along_axis(cand_idx, topk_in_pool, axis=1)
        topk_sim = np.take_along_axis(sim, topk_global, axis=1)
        z = topk_sim / 0.05; z -= z.max(axis=1, keepdims=True)
        w = np.exp(z); w /= w.sum(axis=1, keepdims=True)
        centroid = l2norm((w[..., None] * d[topk_global]).sum(axis=1))
        q_new = l2norm(q + 0.5 * centroid)
        # rescore ONLY the candidate pool (everything else keeps original sim)
        sim_out = sim.copy()
        cand_d = d[cand_idx]                                        # [Q, Kp, dim]
        new_scores = (q_new[:, None, :] * cand_d).sum(axis=-1)      # [Q, Kp]
        rows = np.repeat(np.arange(sim.shape[0])[:, None], Kp, axis=1)
        sim_out[rows, cand_idx] = new_scores
        res = rank_to_results(sim_out, q_ids, d_ids, top_k=1000, ignore_identical_ids=ignore_ids)
        return score_results(res, qrels, K_VALUES)
    _f.__name__ = f"SC_pool{K_pool}"
    return _f

ANN_POOL_PROGRAMS = {
    f"SC_pool{Kp}": _softcentroid_with_pool(Kp)
    for Kp in (100, 250, 500, 1000, 2500, 5000)
}


PROGRAMS = {
    "baseline": baseline,
    "ClassicalRocchio": classical_rocchio,
    "P258": p258_instruction_prefix,
    "P259": p259_docside_amp,
    "P259v2": p259v2_doc_softcentroid,
    "SoftCentroid": softcentroid,
    "E4_PrefixMax": e4_question_prefix_ensemble,
    "E4_PrefixMean": e4_prefix_ensemble_mean,
    "E4_LastParaPRF": e4_lastpara_prf,
    "E4_Hybrid03": e4_hybrid_score,
    "E4_SC_K10": e4_softcentroid_K10,
    "E4_SC_K5a035": e4_softcentroid_K5_a035,
    "E4_SC_K3a07": e4_softcentroid_K3_a07,
    "E11_SC_a02": e11_sc_a02,
    "E11_SC_a03": e11_sc_a03,
    "E11_SC_K2_a03": e11_sc_K2_a03,
    "E11_SC_K1_a03": e11_sc_K1_a03,
    **ROCCHIO_GRID,
    **ANN_POOL_PROGRAMS,
}


def run_cells(programs: list[str], cells: list[tuple[str, str, str]], out_path: str):
    results: list[dict] = []
    for (variant, lora, task) in cells:
        model_id = model_id_for(variant, lora)
        ignore_ids = task_ignore_identical_ids(task)
        try:
            queries, corpus, qrels = load_mteb_task(task)
            print(f"\n=== {variant}/{lora} on {task}  ({len(queries)}q × {len(corpus)}d) ===", flush=True)
        except Exception as e:
            print(f"FAIL load {task}: {e}", flush=True)
            results.append({"variant": variant, "lora": lora, "task": task, "error": f"load: {e}"})
            continue

        # Always compute baseline first (cached embeddings reused).
        cell_out: dict = {"variant": variant, "lora": lora, "task": task,
                          "n_queries": len(queries), "n_docs": len(corpus)}
        try:
            t0 = time.time()
            base_metrics = baseline(model_id, queries, corpus, qrels, task, ignore_ids)
            cell_out["baseline"] = base_metrics
            cell_out["baseline_seconds"] = time.time() - t0
            print(f"  baseline: nDCG@10={base_metrics['ndcg_at_10']:.4f}, recall@100={base_metrics.get('recall_at_100','?')}", flush=True)
        except Exception as e:
            print(f"  FAIL baseline: {e}", flush=True)
            cell_out["error_baseline"] = str(e)
            results.append(cell_out)
            continue

        for prog_name in programs:
            if prog_name == "baseline":
                continue
            fn = PROGRAMS[prog_name]
            try:
                t0 = time.time()
                m = fn(model_id, queries, corpus, qrels, task, ignore_ids)
                d = m["ndcg_at_10"] - base_metrics["ndcg_at_10"]
                cell_out[prog_name] = {"metrics": m, "delta_ndcg10": d, "seconds": time.time() - t0}
                tag = "+" if d > 0 else ""
                print(f"  {prog_name}: nDCG@10={m['ndcg_at_10']:.4f} (Δ {tag}{d*100:.2f})", flush=True)
            except Exception as e:
                import traceback as tb
                tb.print_exc()
                cell_out[prog_name] = {"error": str(e)}
        results.append(cell_out)

        # Save incrementally so we never lose work.
        op = Path(out_path).expanduser()
        op.parent.mkdir(parents=True, exist_ok=True)
        with open(op, "w") as f:
            json.dump({"cells": results}, f, indent=2, default=str)

    return results


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cells", required=True,
                    help="Comma-separated list of variant:lora:task triples, e.g. small:retrieval:NanoNFCorpusRetrieval")
    ap.add_argument("--programs", default="baseline,P258,P259,SoftCentroid")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    cells: list[tuple[str, str, str]] = []
    for c in args.cells.split(","):
        c = c.strip()
        if not c:
            continue
        parts = c.split(":")
        if len(parts) != 3:
            raise SystemExit(f"bad cell: {c}")
        cells.append((parts[0], parts[1], parts[2]))

    progs = [p.strip() for p in args.programs.split(",") if p.strip()]
    print(f"cells={cells}\nprograms={progs}\nout={args.out}", flush=True)
    t0 = time.time()
    run_cells(progs, cells, args.out)
    print(f"\nTOTAL elapsed: {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
