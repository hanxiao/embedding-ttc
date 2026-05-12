"""
Generation 50 programs.

Gen 49 established: diffuse aggregates (corpus mean, top-100 centroid,
bottom-half mean) all FAIL. Signal lives in SHARP per-query features.
The first-sentence anchor amp substrate is saturated on the <=6x
Pareto frontier (P104 @ 2x +0.0236 avg, P113 @ 5x +0.0275 avg).

Gen 50 explores 3 NEW substrates that use sharp per-query signals
WITHOUT first-sentence anchor amp:

- P139: TM-LoRA margin reranking (pairwise margin under 2nd projection)
- P140: cross-encoding interaction (joint q+d scored against top-K anchor)
- P141: query-doc interpolation (l2-mix q with top-1 doc embedding directly)

All cost 2-3x. All have per-query gates. 0 hyperparams each.
"""

import gc

import numpy as np

from . import (
    register_program,
    encode_query_doc,
    load_mteb_task,
    l2norm,
    pair_sim,
    rank_to_results,
    score_results,
    K_VALUES,
)
from .v34 import _concentration_gate


# ===========================================================================
# P139 : TM-LoRA pairwise margin reranking (NEW SUBSTRATE -- 2nd projection)
# ===========================================================================
#
# Substrate: margin-based reranking under text-matching LoRA.
# For each query, after baseline retrieval, take top-100 docs and
# re-score them using sim_TM(q, d_i). The margin signal:
# for each doc in top-100, count how many other top-100 docs it beats
# under TM-LoRA (Copeland score = majority pairwise wins). Re-rank
# top-100 by Copeland score, keep rest unchanged.
#
# Per-query gate (Principle 1): concentration gate on baseline sim.
# Only rerank when baseline ranking is concentrated (the query has a
# clear retrieval signal to refine). Otherwise keep baseline.
#
# Why TM-LoRA: it captures semantic similarity differently from retrieval
# LoRA (symmetric matching vs asymmetric retrieval). Docs that win
# majority of pairwise comparisons under TM are "centrally relevant"
# -- they match the query well from multiple angles.
#
# Cost: 1x baseline + 1x TM(q, top100_docs) = 2x (TM encoding of full
# corpus is cached; TM query encoding is Nq vectors; the pairwise
# comparison uses the TM sim matrix on top-100 subset which is derived
# from the full pair_sim call).
# Actually: we need pair_sim(q_tm, d_tm) for the full corpus to get
# TM scores for top-100. That's 2x. But we can be smarter: we only
# need TM scores for top-100 per query. However pair_sim is batch and
# the top-100 varies per query. For simplicity and correct cost
# tracking, we compute the full TM sim matrix (1x cost) and index into
# it. Total = 2x.

@register_program(
    name="P139_TM_lora_copeland_rerank",
    motivation=(
        "NEW SUBSTRATE: pairwise margin reranking under text-matching LoRA "
        "(2nd projection). For concentration-gated queries, retrieve "
        "top-100 from baseline, then re-score each doc by its Copeland "
        "score = count of pairwise TM-sim wins against other top-100 "
        "docs (how many other candidates does this doc beat under TM?). "
        "Re-rank top-100 by Copeland score; rest unchanged. The TM-LoRA "
        "provides a structurally different similarity signal (symmetric "
        "matching vs asymmetric retrieval). Docs that beat most of their "
        "peers under TM are 'centrally relevant'. Cost 2x. 0 hyperparams. "
        "Embodies Principle 1 (concentration gate), Principle 4 (TM as "
        "reranking signal, not score fusion), Principle 6 (cost in the "
        "2nd-projection signal). NEW substrate: no first-sentence anchor, "
        "no query amp -- pure doc-vs-doc comparison under 2nd projection."
    ),
    parent=None,
    hyperparams=0,
    generation=50,
)
def p139_tm_lora_copeland_rerank(variant: str, task: str) -> dict:
    queries, corpus, qrels = load_mteb_task(task)

    # Retrieval encoding (baseline)
    q_r, d_r, q_ids, d_ids = encode_query_doc(variant, "retrieval", queries, corpus, task)
    q_r = l2norm(q_r)
    d_r = l2norm(d_r)
    sim_r = pair_sim(q_r, d_r)  # 1x
    Nq, Nd = sim_r.shape

    # Per-query gate
    concentrated, _ = _concentration_gate(sim_r)

    # TM encoding (2nd projection)
    q_tm, d_tm, _, _ = encode_query_doc(variant, "text-matching", queries, corpus, task)
    q_tm = l2norm(q_tm)
    d_tm = l2norm(d_tm)
    sim_tm = pair_sim(q_tm, d_tm)  # 1x -- total cost = 2x

    # For each concentrated query, rerank top-100 by Copeland score
    k100 = min(100, Nd)
    sim_out = sim_r.copy()

    for qi in range(Nq):
        if not concentrated[qi]:
            continue
        # Get top-100 doc indices from baseline
        top100_idx = np.argpartition(-sim_r[qi], kth=k100 - 1)[:k100]
        # TM scores for this query against top-100 docs
        tm_scores_qi = sim_tm[qi, top100_idx]  # [100]
        # Copeland score: for each doc, count how many others it beats
        # tm_scores_qi[i] > tm_scores_qi[j] means doc i beats doc j
        # Vectorized: copeland[i] = sum(tm_scores_qi[i] > tm_scores_qi[j] for all j)
        copeland = (tm_scores_qi[:, None] > tm_scores_qi[None, :]).sum(axis=1)  # [100]
        # Re-rank: assign synthetic scores so top-100 are ordered by Copeland
        # while maintaining separation from rank-101+
        rank101_max = np.partition(sim_r[qi], -k100 - 1)[-k100 - 1] if Nd > k100 else -1.0
        copeland_order = np.argsort(-copeland)  # descending Copeland
        for rank, idx_in_top100 in enumerate(copeland_order):
            doc_idx = top100_idx[idx_in_top100]
            sim_out[qi, doc_idx] = rank101_max + (k100 - rank) * 0.001

    return score_results(rank_to_results(sim_out, q_ids, d_ids, top_k=1000),
                         qrels, k_values=K_VALUES)


# ===========================================================================
# P140 : Cross-encoding interaction (NEW SUBSTRATE -- joint q+d signal)
# ===========================================================================
#
# Substrate: cross-encoding via embedding interaction.
# Instead of pure dot product, use a 2-term score:
#   score(q, d) = sim_r(q, d) + lambda_q * sim_r(q + d, anchor_q)
# where:
#   anchor_q = l2norm(mean of top-5 docs under baseline) -- per-query
#   lambda_q = sign-detected: clip(sim_r(q, anchor_q), 0) -- fires
#              only when q is aligned with the top-5 centroid
#   q + d = joint representation capturing query-doc interaction
#
# The interaction term cos(q+d, anchor) measures whether the doc MOVES
# the query toward or away from the top-5 consensus direction. Docs that
# push q toward the consensus get a boost; docs that push away get none.
#
# Per-query gate: concentration AND lambda_q > 0 (Principle 1).
# Cost: 1x baseline + 1x interaction sim = 2x.
# 0 hyperparams: top-5 is structural (5 = argmin stable centroid, per
# P19/P32 convention); lambda is sign-detected.

@register_program(
    name="P140_cross_encoding_interaction",
    motivation=(
        "NEW SUBSTRATE: cross-encoding via embedding interaction. Score = "
        "sim_r(q,d) + lambda_q * sim_r(q+d, anchor_q) where anchor_q = "
        "l2norm(mean of top-5 baseline docs) and lambda_q = "
        "clip(sim_r(q, anchor_q), 0) (sign-detected per-query weight). "
        "The interaction term cos(q+d, anchor) measures whether doc d "
        "moves q toward the top-5 consensus. Docs aligned with consensus "
        "get boosted; orthogonal docs unaffected. Per-query gate: "
        "concentration AND lambda > 0. Cost 2x. 0 hyperparams (top-5 "
        "is structural, lambda is sign-detected). Embodies Principles 1 "
        "(concentration + sign gate), 2 (top-5 centroid as anchor), 6. "
        "NEW substrate: no first-sentence text, no query amp -- uses "
        "vector-space interaction q+d as the signal carrier."
    ),
    parent=None,
    hyperparams=0,
    generation=50,
)
def p140_cross_encoding_interaction(variant: str, task: str) -> dict:
    queries, corpus, qrels = load_mteb_task(task)
    q_r, d_r, q_ids, d_ids = encode_query_doc(variant, "retrieval", queries, corpus, task)
    q_r = l2norm(q_r)
    d_r = l2norm(d_r)

    sim_r = pair_sim(q_r, d_r)  # 1x
    Nq, Nd = sim_r.shape

    concentrated, _ = _concentration_gate(sim_r)

    # Per-query anchor = l2norm(mean of top-5 docs)
    k5 = min(5, Nd)
    top5_idx = np.argpartition(-sim_r, kth=k5 - 1, axis=1)[:, :k5]  # [Nq, 5]
    row = np.arange(Nq)[:, None]
    top5_embs = d_r[top5_idx]  # [Nq, 5, dim]
    anchor_q = l2norm(top5_embs.mean(axis=1))  # [Nq, dim]

    # Lambda: sign-detected per-query weight
    lambda_q = np.clip((q_r * anchor_q).sum(axis=1), 0, None)  # [Nq]

    # Gate: concentration AND lambda > 0
    gate = concentrated & (lambda_q > 0)

    # Interaction term: for gated queries, compute cos(q+d, anchor_q)
    # q_r[qi] + d_r[di] for all (qi, di) pairs -- expensive to materialize.
    # Instead: cos(q+d, anchor) = (q+d) . anchor / |q+d|
    #   = (q.anchor + d.anchor) / |q+d|
    # We can compute q.anchor [Nq] and d.anchor [Nq, Nd] (= pair_sim)
    # But d @ anchor.T where anchor is [Nq, dim] is not a standard pair_sim.
    # We need per-query: for each doc, d . anchor_q[qi].
    # This is sim_d_anchor[qi, di] = d_r[di] . anchor_q[qi]
    # = anchor_q @ d_r.T  -- this IS a pair_sim call [Nq, Nd]

    sim_d_anchor = pair_sim(anchor_q, d_r)  # 1x -- total cost = 2x
    q_dot_anchor = (q_r * anchor_q).sum(axis=1)  # [Nq] -- not pair_sim (self-dot)

    # cos(q+d, anchor) ≈ (q.anchor + d.anchor) / |q+d|
    # |q+d|^2 = |q|^2 + |d|^2 + 2*q.d = 1 + 1 + 2*sim_r = 2*(1 + sim_r)
    norm_qd = np.sqrt(2.0 * (1.0 + np.clip(sim_r, -0.999, 0.999)))  # [Nq, Nd]
    interaction = (q_dot_anchor[:, None] + sim_d_anchor) / (norm_qd + 1e-12)

    # Final score: baseline + lambda * interaction, gated
    boost = lambda_q[:, None] * interaction  # [Nq, Nd]
    sim_out = np.where(gate[:, None], sim_r + boost, sim_r)

    return score_results(rank_to_results(sim_out, q_ids, d_ids, top_k=1000),
                         qrels, k_values=K_VALUES)


# ===========================================================================
# P141 : Query-doc direct interpolation (NEW SUBSTRATE -- vector interp)
# ===========================================================================
#
# Substrate: query-doc interpolation in embedding space.
# Instead of extracting the first sentence of the top-1 doc and encoding
# it as an anchor (P19/P20/P32 family), directly interpolate q with the
# top-1 doc EMBEDDING: q' = l2norm(q + w * d_top1) where w is per-query
# sign-detected: w = clip(gap_12, 0) (gap_12 = sim(q,d1) - sim(q,d2)).
#
# This is fundamentally different from first-sentence anchor amp:
# - No text extraction, no re-encoding -- pure vector space operation
# - The "anchor" is the FULL doc embedding, not a summary
# - Weight is gap-based (P32 style), not cosine-based (P20 style)
#
# Hypothesis: the full doc embedding carries more information than the
# first-sentence encoding, but also more noise. The gap gate limits
# damage: only interpolate when top-1 is confidently separated.
#
# Per-query gate: concentration AND gap > 0 (Principle 1).
# Cost: 2x (1x baseline + 1x re-score with interpolated q).
# 0 hyperparams.

@register_program(
    name="P141_query_doc_direct_interpolation",
    motivation=(
        "NEW SUBSTRATE: query-doc interpolation in embedding space. "
        "q' = l2norm(q + w * d_top1) where d_top1 is the top-1 doc "
        "embedding (NOT its first-sentence re-encoding). w = "
        "clip(gap_12, 0) (sign-detected per-query from sim gap between "
        "top-1 and top-2). Re-score all docs with sim(q', d). Per-query "
        "gate: concentration AND gap > 0. Cost 2x. 0 hyperparams. "
        "Embodies Principles 1 (concentration + gap gate), 2 (single "
        "top-1 anchor), 6 (cost in re-scoring). NEW substrate: no "
        "first-sentence text extraction, no re-encoding -- pure vector "
        "space interpolation using the full doc embedding as anchor."
    ),
    parent=None,
    hyperparams=0,
    generation=50,
)
def p141_query_doc_direct_interpolation(variant: str, task: str) -> dict:
    queries, corpus, qrels = load_mteb_task(task)
    q_r, d_r, q_ids, d_ids = encode_query_doc(variant, "retrieval", queries, corpus, task)
    q_r = l2norm(q_r)
    d_r = l2norm(d_r)

    sim_r = pair_sim(q_r, d_r)  # 1x
    Nq, Nd = sim_r.shape

    concentrated, top1_r = _concentration_gate(sim_r)

    # Gap gate: gap_12 = sim(q, d_top1) - sim(q, d_top2)
    # Get top-2 per query
    top2_idx = np.argpartition(-sim_r, kth=1, axis=1)[:, :2]
    row = np.arange(Nq)
    top2_sorted = top2_idx[row[:, None], np.argsort(-sim_r[row[:, None], top2_idx], axis=1)]
    sim_top1 = sim_r[row, top2_sorted[:, 0]]
    sim_top2 = sim_r[row, top2_sorted[:, 1]]
    gap_12 = sim_top1 - sim_top2  # [Nq]
    w = np.clip(gap_12, 0, None)  # [Nq] -- sign-detected weight

    gate = concentrated & (w > 0)

    # Build interpolated query: q' = l2norm(q + w * d_top1)
    d_top1 = d_r[top1_r]  # [Nq, dim]
    q_prime = l2norm(q_r + w[:, None] * d_top1)

    # Re-score
    sim_prime = pair_sim(q_prime, d_r)  # 1x -- total cost = 2x

    sim_out = np.where(gate[:, None], sim_prime, sim_r)

    return score_results(rank_to_results(sim_out, q_ids, d_ids, top_k=1000),
                         qrels, k_values=K_VALUES)
