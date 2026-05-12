"""
Generation 3 programs.

Rationale (from PROGRAM_LOG.md gen-2 result):
- P7 (amp_when_confident) gets ALL 6 screen cells positive (min Δ +0.00039) but
  fails the +0.005 universality bar on SciFact by ~0.005. P7 is "all-or-nothing"
  amplification; smoothing the gate to a continuous weight is the next move.
- The 7000-experiment evidence shows two distinct SciFact-helpers: per-query
  z-score normalization (c1z, +0.012) and first-sentence doc views (F10, +0.010
  at 2x). Both are embedding-derived signals, so they pass our control-flow
  rules. Generation 3 wraps each in a hyperparam-free program.
"""
from __future__ import annotations

import numpy as np

from . import (
    register_program,
    encode_query_doc,
    encode_texts,
    load_mteb_task,
    l2norm,
    rank_to_results,
    score_results,
    first_sentence_texts,
    K_VALUES,
)


# ---------------------------------------------------------------------------
# P10 : gap_weighted_amp
# ---------------------------------------------------------------------------

@register_program(
    name="P10_gap_weighted_amp",
    motivation=(
        "Smooth version of P7. Amp weight = max(0, gap_12 - gap_2_10). When the "
        "top-1 stands clearly above the rest, big weight -> strong amp; when "
        "uncertain, weight -> 0 -> baseline. No magic threshold; no per-task "
        "tuning. Removes P7's binary all-or-nothing harshness."
    ),
    parent="P7_amp_when_confident",
    hyperparams=0,
    generation=3,
)
def p10_gap_weighted_amp(variant: str, task: str) -> dict:
    queries, corpus, qrels = load_mteb_task(task)
    q_r, d_r, q_ids, d_ids = encode_query_doc(variant, "retrieval", queries, corpus, task)
    sim1 = q_r @ d_r.T
    N = sim1.shape[1]
    k = min(10, N)
    topk_idx = np.argpartition(-sim1, kth=k - 1, axis=1)[:, :k]
    row_idx = np.arange(sim1.shape[0])[:, None]
    topk_sorted = topk_idx[row_idx, np.argsort(-sim1[row_idx, topk_idx], axis=1)]
    s_top1 = sim1[row_idx[:, 0], topk_sorted[:, 0]]
    s_top2 = sim1[row_idx[:, 0], topk_sorted[:, 1]] if k >= 2 else s_top1
    s_top10 = sim1[row_idx[:, 0], topk_sorted[:, k - 1]]
    w = (s_top1 - s_top2) - (s_top2 - s_top10)
    w = np.clip(w, 0.0, None)[:, None]
    top1_emb = d_r[topk_sorted[:, 0]]
    q_new = l2norm(q_r + w * top1_emb)
    sim2 = q_new @ d_r.T
    return score_results(rank_to_results(sim2, q_ids, d_ids, top_k=1000),
                         qrels, k_values=K_VALUES)


# ---------------------------------------------------------------------------
# P11 : z_self_amp  (per-query z-score amp weight)
# ---------------------------------------------------------------------------

@register_program(
    name="P11_z_self_amp",
    motivation=(
        "Per-query z-normalize the cosine vector against the corpus, then amp "
        "by the top-1 z-score. The z-score is data-derived (mean+std of the "
        "query's similarity distribution), not a magic threshold. A confident "
        "query has top-1 z >> 0 -> heavy amp; a flat-distribution query has "
        "z near 0 -> near-baseline. Inherits c1z's SciFact win without the "
        "(k, beta) hyperparams."
    ),
    parent="P1_self_amplify",
    hyperparams=0,
    generation=3,
)
def p11_z_self_amp(variant: str, task: str) -> dict:
    queries, corpus, qrels = load_mteb_task(task)
    q_r, d_r, q_ids, d_ids = encode_query_doc(variant, "retrieval", queries, corpus, task)
    sim1 = q_r @ d_r.T
    mu = sim1.mean(axis=1, keepdims=True)
    sd = sim1.std(axis=1, keepdims=True) + 1e-8
    z = (sim1 - mu) / sd
    top1 = sim1.argmax(axis=1)
    top1_emb = d_r[top1]
    z_top1 = z[np.arange(sim1.shape[0]), top1]
    w = np.clip(z_top1, 0.0, None)[:, None]
    q_new = l2norm(q_r + w * top1_emb)
    sim2 = q_new @ d_r.T
    return score_results(rank_to_results(sim2, q_ids, d_ids, top_k=1000),
                         qrels, k_values=K_VALUES)


# ---------------------------------------------------------------------------
# P12 : firstsent_consensus_amp
# ---------------------------------------------------------------------------

@register_program(
    name="P12_firstsent_consensus_amp",
    motivation=(
        "Two views of each doc: full-doc emb and first-sentence-only emb (both "
        "under retrieval-LoRA). Compute top-1 under each. If they AGREE, that "
        "doc's first-sentence emb (the cleaner signal) becomes the PRF anchor; "
        "weight = self-cos. If they DISAGREE, baseline. Inherits F10's SciFact "
        "+0.010 win, gated by equality. Cost 2x but cache-amortized."
    ),
    parent="P8_consensus_pseudo_doc",
    hyperparams=0,
    generation=3,
)
def p12_firstsent_consensus_amp(variant: str, task: str) -> dict:
    queries, corpus, qrels = load_mteb_task(task)
    q_r, d_r, q_ids, d_ids = encode_query_doc(variant, "retrieval", queries, corpus, task)
    fs_texts = first_sentence_texts(corpus, d_ids, cap_chars=500)
    d_fs = encode_texts(variant, "retrieval", fs_texts,
                        cache_tag=f"{task}-D-firstsent", role="D")
    sim_full = q_r @ d_r.T
    sim_fs = q_r @ d_fs.T
    top_full = sim_full.argmax(axis=1)
    top_fs = sim_fs.argmax(axis=1)
    agree = top_full == top_fs
    # PRF anchor for agree rows: first-sentence emb of the consensus doc
    anchor = l2norm(d_fs[top_full])
    w = (q_r * anchor).sum(axis=1).clip(min=0.0)[:, None]
    q_new = l2norm(q_r + w * anchor)
    sim_amp = q_new @ d_r.T
    sim_out = np.where(agree[:, None], sim_amp, sim_full)
    return score_results(rank_to_results(sim_out, q_ids, d_ids, top_k=1000),
                         qrels, k_values=K_VALUES)
