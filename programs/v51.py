"""
Generation 56 programs. Continuing NEW SUBSTRATE pivot.

Gen 55 findings:
  P154 corpus prior subtraction: NOT universal (4/6 negative). CLOSED.
  P155 pseudo-doc-as-query: NOT universal (SciFact -0.018/-0.038, small-NF -0.005).
    But ArguAna +0.047/+0.059 = strongest single-cell signal seen outside P19.
  P156 entropy-routed dual-substrate: 5/6 positive, nano-Sc = -0.003. NOT universal.
    Entropy router WORKS (new signal axis); P147 push+pull hurts SciFact's flat-tail.

Gen 56 designs:

1. P157 = Pseudo-doc INTERPOLATION (not replacement). P155 replaced q entirely
   with pseudo_doc centroid -> killed SciFact precision. P157 INTERPOLATES:
   q' = l2norm(q + w*pseudo_doc) where w = clip(gap_12, 0). This preserves
   q's claim-specific precision while adding centroid signal for ArguAna.
   SUBSTRATE: pseudo-doc interpolation (different from P155 full-replacement
   AND from P141 direct d_top1 interpolation). Cost 2x.

2. P158 = Entropy-routed with mean-centered flat-tail scoring. Same admission
   gate and entropy median split as P156. Peaky queries -> P104 first-sent amp
   (same). Flat-tail queries -> score using MEAN-CENTERED doc embeddings
   d' = d - d_bar INSTEAD of P147 push+pull. This is gentler than P147's
   aggressive push (which causes nano-Sc regression). SUBSTRATE: entropy
   router + mean-centering (combines new signal axis with doc-side transform).
   Cost 3x.

3. P159 = Pairwise margin reranking in mean-centered subspace (Han Direction #3).
   For gated queries, compute sim under mean-centered doc embeddings, then
   promote docs whose mean-centered-rank improves over baseline-rank (consensus
   between two views). SUBSTRATE: dual-view rank consensus via mean-centering
   (not multi-LoRA; single LoRA, two projections). Cost 2x.

All: 0 hyperparams, cost <= 3x, banned archetypes avoided.
"""

import gc

import numpy as np

from . import (
    register_program,
    encode_query_doc,
    encode_texts,
    load_mteb_task,
    l2norm,
    pair_sim,
    rank_to_results,
    score_results,
    first_sentence_texts,
    K_VALUES,
)
from .v34 import _concentration_gate
from .v6 import _gap_confident
from .v46 import _top2_and_gap
from .v48 import _bottom_noise_dir


# ===========================================================================
# P157 : Pseudo-doc interpolation (not replacement)
# ===========================================================================
#
# Lineage: P155 (gen 55, NOT universal -- ArguAna +0.047/+0.059 but
# SciFact -0.018/-0.038). P155's failure mode: replacing q entirely
# with pseudo_doc centroid erases query-specific precision. P157 keeps
# q and ADDS the pseudo_doc signal, scaled by gap confidence.
#
# Mechanism:
#   1. Compute top-3 docs per query (same as P155).
#   2. Per-position gaps w_k = clip(s_k - s_{k+1}, 0) for k=0..2.
#   3. pseudo_doc = l2norm(sum_k w_k * d_top_k).
#   4. w = clip(gap_12, 0) -- scale interpolation by confidence.
#   5. q' = l2norm(q + w * pseudo_doc).
#   6. Rescore sim(q', d).
#
# Gate: concentrated AND gap_12 > 0 (same as P155).
#
# Key difference from P141 (direct d_top1 interpolation): P157 uses a
# CENTROID of top-3 (gap-weighted), not just d_top1. The centroid
# captures the consensus direction of the top-K cluster, which is
# structurally richer than a single doc embedding.
#
# Key difference from P155: q is PRESERVED (interpolated, not replaced).
# SciFact's claim-specific precision survives because q remains the
# dominant component when gap_12 is small (which it often is for
# claim-evidence queries).
#
# Cost: 2x. 0 hyperparams.

@register_program(
    name="P157_pseudo_doc_interpolation",
    motivation=(
        "P155 (pseudo-doc-as-query) showed massive ArguAna gains "
        "(+0.047/+0.059) but killed SciFact (-0.018/-0.038) because "
        "REPLACING q erases claim-specific precision. P157 INTERPOLATES "
        "q' = l2norm(q + w*pseudo_doc) where w = clip(gap_12, 0). "
        "Preserves q's precision while adding centroid signal. "
        "pseudo_doc = gap-weighted centroid of top-3 docs (structurally "
        "richer than P141's single d_top1). Cost 2x. 0 hp. Embodies "
        "Principle 1 (concentration + gap gate + sign-derived w), "
        "Principle 2 (centroid > single anchor). SUBSTRATE: pseudo-doc "
        "interpolation, NEW (not full replacement like P155, not single "
        "d_top1 like P141)."
    ),
    parent="P155_pseudo_doc_as_query",
    hyperparams=0,
    generation=56,
)
def p157_pseudo_doc_interpolation(variant: str, task: str) -> dict:
    queries, corpus, qrels = load_mteb_task(task)
    q_r, d_r, q_ids, d_ids = encode_query_doc(variant, "retrieval", queries, corpus, task)

    q_r = l2norm(q_r)
    d_r = l2norm(d_r)

    sim_r = pair_sim(q_r, d_r)  # 1x
    Nq, Nd = sim_r.shape

    concentrated, _ = _concentration_gate(sim_r)
    top1, gap_12 = _top2_and_gap(sim_r)
    gate = concentrated & (gap_12 > 0)

    # Top-3 docs + per-position gaps (same as P155)
    K = 3
    topk1_idx = np.argpartition(-sim_r, kth=K, axis=1)[:, :K + 1]
    row_idx = np.arange(Nq)[:, None]
    topk1_sims = sim_r[row_idx, topk1_idx]
    order = np.argsort(-topk1_sims, axis=1)
    topk1_idx = topk1_idx[row_idx, order]
    topk1_sims = topk1_sims[row_idx, order]

    gaps = np.clip(topk1_sims[:, :K] - topk1_sims[:, 1:K + 1], 0, None)
    gap_sum = gaps.sum(axis=1, keepdims=True)
    gaps = np.where(gap_sum > 0, gaps, np.ones_like(gaps) / K)

    topk_idx = topk1_idx[:, :K]
    topk_docs = d_r[topk_idx]  # [Nq, K, D]
    pseudo_doc = l2norm((gaps[:, :, None] * topk_docs).sum(axis=1))

    # Interpolate q with pseudo_doc, weighted by gap confidence
    w = np.clip(gap_12, 0, None)[:, None]  # [Nq, 1]
    q_interp = l2norm(q_r + w * pseudo_doc)

    sim_interp = pair_sim(q_interp, d_r)  # 1x -- total = 2x

    sim_out = np.where(gate[:, None], sim_interp, sim_r)
    return score_results(rank_to_results(sim_out, q_ids, d_ids, top_k=1000),
                         qrels, k_values=K_VALUES)


# ===========================================================================
# P158 : Entropy-routed with mean-centered flat-tail scoring
# ===========================================================================
#
# Lineage: P156 (gen 55, 5/6 positive, nano-Sc = -0.003 -- NOT universal).
# P156's failure: flat-tail queries routed to P147 push+pull, which
# over-pushes on SciFact claims. P158 replaces P147 with a GENTLER
# mechanism for flat-tail queries: mean-centered doc scoring.
#
# Mean-centering: d' = d - d_bar (where d_bar = mean of all d). This
# removes the shared bias direction from ALL docs simultaneously, which
# is exactly what flat-tail queries need -- their top-100 is noisy
# because docs cluster around the bias direction rather than around the
# query-specific direction. Mean-centering disambiguates them.
#
# P154 (corpus prior subtraction) FAILED as a standalone program because
# it applied the subtraction uniformly. P158 applies it ONLY to the
# flat-tail routed queries (high entropy), where the bias direction IS
# the dominant noise source. Peaky queries (low entropy) don't need
# centering -- their top-1 is already disambiguated.
#
# Cost: 3x (1 baseline + 1 P104 substep + 1 mean-centered rescore).
# 0 hyperparams.

@register_program(
    name="P158_entropy_routed_meancenter_flat",
    motivation=(
        "P156 (entropy-routed dual-substrate) was 5/6 positive but "
        "nano-Sc = -0.003 because flat-tail queries were routed to "
        "P147 push+pull which over-pushes on SciFact. P158 replaces "
        "the flat-tail mechanism with MEAN-CENTERED doc scoring: "
        "d' = d - d_bar. Gentler than push+pull -- removes shared bias "
        "direction from all docs, disambiguating flat-tail retrievals "
        "without modifying the query. P154 failed standalone because it "
        "applied centering to ALL queries; P158 only centers the "
        "flat-tail bucket where bias IS the dominant noise. Peaky bucket "
        "still gets P104 first-sent amp. Cost 3x. 0 hp. Embodies "
        "Principle 1 (concentration + gap gate + entropy median route), "
        "Principle 6 (cost on gated queries only). SUBSTRATE: entropy "
        "router + selective mean-centering, NEW combination."
    ),
    parent="P156_entropy_routed_dual_substrate_amp",
    hyperparams=0,
    generation=56,
)
def p158_entropy_routed_meancenter_flat(variant: str, task: str) -> dict:
    queries, corpus, qrels = load_mteb_task(task)
    q_r, d_r, q_ids, d_ids = encode_query_doc(variant, "retrieval", queries, corpus, task)

    fs_texts = first_sentence_texts(corpus, d_ids, cap_chars=500)
    d_fs = encode_texts(variant, "retrieval", fs_texts,
                        cache_tag=f"{task}-D-firstsent", role="D")

    q_r = l2norm(q_r)
    d_r = l2norm(d_r)
    d_fs = l2norm(d_fs)

    sim_r = pair_sim(q_r, d_r)  # 1x
    Nq, Nd = sim_r.shape

    # Admission gate
    concentrated, _ = _concentration_gate(sim_r)
    top1, gap_12 = _top2_and_gap(sim_r)
    admit = concentrated & (gap_12 > 0)

    # Entropy of softmax(top-100)
    n_top = min(100, Nd)
    top_idx = np.argpartition(-sim_r, kth=n_top - 1, axis=1)[:, :n_top]
    row_idx = np.arange(Nq)[:, None]
    top_sims = sim_r[row_idx, top_idx]
    top_sims_shifted = top_sims - top_sims.max(axis=1, keepdims=True)
    exp_s = np.exp(top_sims_shifted)
    probs = exp_s / exp_s.sum(axis=1, keepdims=True)
    entropy = -(probs * np.log(probs + 1e-12)).sum(axis=1)

    if admit.any():
        ent_med = float(np.median(entropy[admit]))
    else:
        ent_med = float(np.median(entropy))

    route_p104 = admit & (entropy < ent_med)   # peaky -> first-sent amp
    route_center = admit & (entropy >= ent_med)  # flat -> mean-centered scoring

    # P104 substep: first-sent anchor amp
    anchor = d_fs[top1]
    w_amp = (q_r * anchor).sum(axis=1).clip(min=0.0)
    q_p104 = l2norm(q_r + w_amp[:, None] * anchor)
    sim_p104 = pair_sim(q_p104, d_r)  # 1x

    # Mean-centered substep: d' = d - d_bar, score = sim(q, d')
    d_bar = d_r.mean(axis=0, keepdims=True)  # [1, D]
    d_centered = l2norm(d_r - d_bar)
    sim_centered = pair_sim(q_r, d_centered)  # 1x -- total = 3x

    sim_out = sim_r.copy()
    sim_out = np.where(route_p104[:, None], sim_p104, sim_out)
    sim_out = np.where(route_center[:, None], sim_centered, sim_out)

    return score_results(rank_to_results(sim_out, q_ids, d_ids, top_k=1000),
                         qrels, k_values=K_VALUES)


# ===========================================================================
# P159 : Dual-view rank consensus via mean-centering (Han Direction #3)
# ===========================================================================
#
# Lineage: NEW SUBSTRATE. Inspired by Han direction #3 (margin-based
# reranking under a SECOND projection).
#
# Idea: compute sim under TWO views of the doc embeddings:
#   View 1: original d_r (baseline retrieval).
#   View 2: mean-centered d' = l2norm(d - d_bar).
# For each query, get rank_1(d) and rank_2(d). Final score favors docs
# that rank well in BOTH views (consensus):
#   score(d) = -(rank_1(d) + rank_2(d))  [lower sum = higher consensus]
#
# This is NOT multi-LoRA (single LoRA, two projections of the same
# embedding space). The mean-centered view emphasizes directions that
# DIFFER from the corpus mean, surfacing docs that are distinctive
# (not just popular). The baseline view keeps relevance signal.
# Docs that rank highly under both views are both relevant AND
# distinctive -- a stronger relevance signal than either alone.
#
# Per-query gate: concentrated AND gap_12 > 0.
# Cost: 2x (1 baseline + 1 mean-centered scoring). 0 hp.

@register_program(
    name="P159_dual_view_rank_consensus_meancenter",
    motivation=(
        "NEW SUBSTRATE per Han direction #3 spirit (dual-view reranking). "
        "Score each doc under TWO views: (1) baseline sim(q, d), "
        "(2) sim(q, l2norm(d - d_bar)) where d_bar = corpus mean. "
        "Final ranking = rank-sum consensus (docs ranking well in BOTH "
        "views promoted). NOT multi-LoRA: single LoRA, two projections. "
        "Mean-centered view surfaces distinctive docs (far from corpus "
        "mean); baseline view preserves relevance. Consensus = docs that "
        "are BOTH relevant AND distinctive. Per-query gate: concentrated "
        "+ gap > 0. Cost 2x. 0 hp. Embodies Principle 1 (concentration "
        "+ gap gate), Principle 4-spirit (use second view as gate/filter, "
        "not as direct score). SUBSTRATE: dual-view rank consensus via "
        "mean-centering, NEW."
    ),
    parent=None,
    hyperparams=0,
    generation=56,
)
def p159_dual_view_rank_consensus_meancenter(variant: str, task: str) -> dict:
    queries, corpus, qrels = load_mteb_task(task)
    q_r, d_r, q_ids, d_ids = encode_query_doc(variant, "retrieval", queries, corpus, task)

    q_r = l2norm(q_r)
    d_r = l2norm(d_r)

    sim_r = pair_sim(q_r, d_r)  # 1x
    Nq, Nd = sim_r.shape

    concentrated, _ = _concentration_gate(sim_r)
    _, gap_12 = _top2_and_gap(sim_r)
    gate = concentrated & (gap_12 > 0)

    # Mean-centered view
    d_bar = d_r.mean(axis=0, keepdims=True)
    d_centered = l2norm(d_r - d_bar)
    sim_centered = pair_sim(q_r, d_centered)  # 1x -- total = 2x

    # Rank-sum consensus: lower rank = better.
    # Use argsort-based ranking for both views.
    rank_r = np.argsort(np.argsort(-sim_r, axis=1), axis=1).astype(np.float32)
    rank_c = np.argsort(np.argsort(-sim_centered, axis=1), axis=1).astype(np.float32)
    # Score = negative rank-sum (higher = better, compatible with rank_to_results)
    consensus_score = -(rank_r + rank_c)

    sim_out = np.where(gate[:, None], consensus_score, sim_r)
    return score_results(rank_to_results(sim_out, q_ids, d_ids, top_k=1000),
                         qrels, k_values=K_VALUES)
