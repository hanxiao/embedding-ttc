"""
Generation 10 programs.

Reasoning (gen-9 outcomes; full notes in PROGRAM_LOG.md):
- P29 double_inequality: gate too strict; effectively no-op. Min Δ -0.00018.
- P30 top3_pca: PCA-1 of top-3 anchored amp catastrophic on ArguAna. The PC
  direction over only 3 docs is noisy.
- P31 tail-gap-weighted firstsent amp: ALL 6 cells positive; min Δ +0.00114.
  Slightly behind P20 in min, but cleanly always-on (no gate). Has the best
  small-SciFact among all programs (+0.0039) due to its smooth weight.

Top 3 leaderboard after 9 generations (min Δ over 6 screen cells):
  P20  min=+0.00126  mean=+0.02157
  P31  min=+0.00114  mean=+0.01994
  P7   min=+0.00039  mean=+0.01820

The structural plateau aligns with the 7000-experiment evidence: nano-SciFact
caps near +0.005 even with hyperparameter-tuned tricks. Universal HIT is the
right asymptote but unlikely without leaving training-free constraints.

Generation 10 explores three near-leader hybrids:
- P32: P20 gate + P31 weight (multiplicative confidence signal).
- P33: corpus-centered P31 (anisotropy correction over an already-cleanest
  trick).
- P34: P7 gate but with top-3 centroid anchor (vs P20's first-sent anchor,
  vs P7's full-doc anchor) - adds robustness via averaging.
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
from .v6 import _gap_confident


# ---------------------------------------------------------------------------
# P32 : gap_gated_tail_weighted_firstsent_amp
# ---------------------------------------------------------------------------

@register_program(
    name="P32_gap_gated_tail_weighted_firstsent_amp",
    motivation=(
        "Combine P20's gap-gated routing with P31's tail-gap weight. Amp only "
        "when gap_12 > gap_2_10 (gate); when amping, weight = max(0, sim_top1 "
        "- sim_top10). Anchor = first-sent of top-1. Two confidence signals "
        "compounded; both inequalities, no thresholds."
    ),
    parent="P31_tail_gap_weighted_firstsent_amp",
    hyperparams=0,
    generation=10,
)
def p32_gap_gated_tail_weighted_firstsent_amp(variant: str, task: str) -> dict:
    queries, corpus, qrels = load_mteb_task(task)
    q_r, d_r, q_ids, d_ids = encode_query_doc(variant, "retrieval", queries, corpus, task)
    fs_texts = first_sentence_texts(corpus, d_ids, cap_chars=500)
    d_fs = encode_texts(variant, "retrieval", fs_texts,
                        cache_tag=f"{task}-D-firstsent", role="D")
    sim_full = q_r @ d_r.T
    confident, top1, _ = _gap_confident(sim_full, k=10)
    N = sim_full.shape[1]
    k = min(10, N)
    topk_idx = np.argpartition(-sim_full, kth=k - 1, axis=1)[:, :k]
    row = np.arange(sim_full.shape[0])[:, None]
    topk_sorted = topk_idx[row, np.argsort(-sim_full[row, topk_idx], axis=1)]
    s_top1 = sim_full[row[:, 0], topk_sorted[:, 0]]
    s_top10 = sim_full[row[:, 0], topk_sorted[:, k - 1]]
    w = np.clip(s_top1 - s_top10, 0.0, None)[:, None]
    anchor = d_fs[top1]
    q_amp = l2norm(q_r + w * anchor)
    sim_amp = q_amp @ d_r.T
    sim_out = np.where(confident[:, None], sim_amp, sim_full)
    return score_results(rank_to_results(sim_out, q_ids, d_ids, top_k=1000),
                         qrels, k_values=K_VALUES)


# ---------------------------------------------------------------------------
# P33 : centered_tail_weighted_firstsent_amp
# ---------------------------------------------------------------------------

@register_program(
    name="P33_centered_tail_weighted_firstsent_amp",
    motivation=(
        "P31 in corpus-centered space. Subtract corpus mean from queries and "
        "docs (D1 anisotropy correction), renormalize, then run P31's tail-"
        "gap-weighted firstsent amp. Hypothesis: centering removes the global "
        "common direction, sharpens 'top-1 stands out from tail' signal."
    ),
    parent="P31_tail_gap_weighted_firstsent_amp",
    hyperparams=0,
    generation=10,
)
def p33_centered_tail_weighted_firstsent_amp(variant: str, task: str) -> dict:
    queries, corpus, qrels = load_mteb_task(task)
    q_r, d_r, q_ids, d_ids = encode_query_doc(variant, "retrieval", queries, corpus, task)
    fs_texts = first_sentence_texts(corpus, d_ids, cap_chars=500)
    d_fs = encode_texts(variant, "retrieval", fs_texts,
                        cache_tag=f"{task}-D-firstsent", role="D")
    mu = d_r.mean(axis=0, keepdims=True)
    q_c = l2norm(q_r - mu)
    d_c = l2norm(d_r - mu)
    d_fs_c = l2norm(d_fs - mu)
    sim_full = q_c @ d_c.T
    N = sim_full.shape[1]
    k = min(10, N)
    topk_idx = np.argpartition(-sim_full, kth=k - 1, axis=1)[:, :k]
    row = np.arange(sim_full.shape[0])[:, None]
    topk_sorted = topk_idx[row, np.argsort(-sim_full[row, topk_idx], axis=1)]
    s_top1 = sim_full[row[:, 0], topk_sorted[:, 0]]
    s_top10 = sim_full[row[:, 0], topk_sorted[:, k - 1]]
    w = np.clip(s_top1 - s_top10, 0.0, None)[:, None]
    top1 = topk_sorted[:, 0]
    anchor = d_fs_c[top1]
    q_amp = l2norm(q_c + w * anchor)
    sim_amp = q_amp @ d_c.T
    return score_results(rank_to_results(sim_amp, q_ids, d_ids, top_k=1000),
                         qrels, k_values=K_VALUES)


# ---------------------------------------------------------------------------
# P34 : gap_gated_top3_centroid_amp
# ---------------------------------------------------------------------------

@register_program(
    name="P34_gap_gated_top3_centroid_amp",
    motivation=(
        "P7 gate but anchor = centroid of top-3 docs (in retrieval space) "
        "instead of P7's top-1 alone or P20's first-sent of top-1. Centroid "
        "is more robust to single-doc noise while still inheriting P7's safety "
        "gate."
    ),
    parent="P7_amp_when_confident",
    hyperparams=0,
    generation=10,
)
def p34_gap_gated_top3_centroid_amp(variant: str, task: str) -> dict:
    queries, corpus, qrels = load_mteb_task(task)
    q_r, d_r, q_ids, d_ids = encode_query_doc(variant, "retrieval", queries, corpus, task)
    sim_full = q_r @ d_r.T
    confident, _, _ = _gap_confident(sim_full, k=10)
    N = sim_full.shape[1]
    k = min(3, N)
    top3_idx = np.argpartition(-sim_full, kth=k - 1, axis=1)[:, :k]
    centroid = l2norm(d_r[top3_idx].mean(axis=1))
    w = (q_r * centroid).sum(axis=1).clip(min=0.0)[:, None]
    q_amp = l2norm(q_r + w * centroid)
    sim_amp = q_amp @ d_r.T
    sim_out = np.where(confident[:, None], sim_amp, sim_full)
    return score_results(rank_to_results(sim_out, q_ids, d_ids, top_k=1000),
                         qrels, k_values=K_VALUES)
