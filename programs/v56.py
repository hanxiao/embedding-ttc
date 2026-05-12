"""
Generation 61 programs. Following gen-60 steer #1, #2, #3.

Gen 60 results recap (from PROGRAM_LOG):
  P169 (P168 + sim<median sub-gate): NOT universal (small-Sc -0.0054).
    sim-magnitude sub-gate is NOT the small-Sc fix. CLOSED.
  P170 (P168 stability + P167 soft blend): UNIVERSAL at 2x but tiny
    (avg +0.0059). Pareto-DOMINATED by P104. The blend alpha=clip(gap_12,0)
    is bounded ~0.05-0.1 so blend ~= q -> behaves like P167.
  P171 (P148 -> P168 cascade): NEW (cost,avg) Pareto point at 4x +0.0267.
    Inserts between P148 (3x +0.0257) and P113 (5x +0.0275). NOT universal:
    small-Sc -0.0068. nano-Ar +0.0699 = 2nd-best EVER (only P19 +0.075 ahead).

Gen-60 steer (priorities for gen 61):
  #1 P172 = P171 with TOP-3 HOMOGENEITY SKIP. Skip stage-3 q-projection
     when cos(d_top1, d_top2) > per-batch median (claim queries with
     near-duplicate top-2 evidence -- SciFact style; projection adds
     noise). Heterogeneous top-2 (NF/Ar style) keeps stage-3.
     If lifts small-Sc above 0, P172 becomes a NEW 4x universal AND
     keeps the (cost,avg) Pareto position.
  #2 P174 = P170 with per-batch percentile-normalized alpha. Alpha as
     gap_12's percentile rank within concentrated queries (sign-derived,
     no magic threshold). Higher dynamic range than clip(gap_12, 0)
     -- top-confidence queries get near-full projection contribution.
  #3 P175 = pairwise-margin reranking using BASELINE + Q-PROJECTION as
     dual views (Direction #3, FIRST PURE PAIRWISE-MARGIN program).
     For each query passing the P168 stability gate: among baseline
     top-100 candidates, rerank by Borda majority across two views
     (sim_baseline + sim_proj). Fuses two productive signals at the
     pairwise level rather than at the score level.

All three target NEW substrate combinations:
  P172: cascade refinement gated by top-K doc homogeneity (NEW gate axis).
  P174: q-side soft blend with per-batch percentile alpha (NEW alpha rule).
  P175: dual-view pairwise margin reranking (Direction #3, first pure form).

None violate hard bans (no K>=100 anti-amp, no 4+ LoRA, no PRF >3 iters,
no ngram pseudo-doc, no sentence-level max-pool). All <= 4x cost ceiling.

Principles cited:
  P172: Principle 1 (per-batch median split, sign-derived), Principle 2
        (anchor quality at each cascade stage), Principle 6 (compute
        only on disjoint productive subsets).
  P174: Principle 1 (per-query identity gate, sign-derived alpha rank),
        Principle 6 (alpha = embedding-derived percentile rank).
  P175: Principle 1 (per-query stability gate + pairwise majority),
        Principle 4 (dual-view as pairwise gate, not score fusion).
"""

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
    K_VALUES,
    first_sentence_texts,
)
from .v34 import _concentration_gate
from .v46 import _top2_and_gap
from .v6 import _gap_confident
from .v53 import _topk_orthonormal_basis, _project_q_onto_basis
from .v48 import _bottom_noise_dir


# ===========================================================================
# P172 : P171 cascade with TOP-2 homogeneity skip on stage-3 q-projection
# ===========================================================================
#
# Per gen-60 steer #1. Defends the P171 (cost,avg) frontier point at
# 4x +0.0267 by patching its small-Sc -0.0068 leak.
#
# Mechanism intuition:
#   - P171 stage-3 q-projection on stage-2 misses helps NF/Ar
#     (heterogeneous top-2 -> projection extracts shared semantic
#     structure not present in the baseline query) but hurts
#     small-SciFact (homogeneous top-2 = near-duplicate claim
#     evidence -> projection collapses to that consensus and erases
#     sub-claim discriminators).
#   - Per-batch sign signal: cos(d_top1, d_top2) measured for each
#     concentrated query. Median split over concentrated queries.
#     Heterogeneous (cos < median) -> stage-3 fires; Homogeneous
#     (cos >= median) -> skip stage-3 even if proj_stable.
#
# Per-query gates:
#   Stage 1 (P147 push+pull): concentration AND gap > 0
#   Stage 2 (P148 first-sent amp): stage-1 fired AND gap_confident
#                                  AND stability (top1_pre == top1_post)
#   Stage 3 (P168 q-projection): stage-2 DID NOT fire AND
#                                concentration AND gap > 0 AND
#                                proj_stable AND
#                                top12_homogeneity < per-batch median.
#
# 0 hp. Cost 4x (same as P171; the cosine + median is per-query
# scalar, not metered).

@register_program(
    name="P172_p171_with_top12_homogeneity_skip",
    motivation=(
        "Per gen-60 steer #1. Defends P171 (cost,avg) Pareto point at "
        "4x +0.0267 by patching small-Sc -0.0068. Stage-3 q-projection "
        "(active on stage-2 misses) gated by ADDITIONAL per-batch "
        "homogeneity sub-gate: skip when cos(d_top1, d_top2) >= "
        "per-batch median over concentrated queries. Hypothesis: "
        "homogeneous top-2 (near-duplicate claim evidence, SciFact-"
        "style) cause projection to collapse onto consensus and erase "
        "sub-claim discriminators; heterogeneous top-2 (NF/Ar-style) "
        "benefit from manifold cleaning. Median split is sign-derived "
        "per-batch (no magic threshold). 0 hp. Cost 4x. Embodies "
        "Principle 1 (per-batch median split), Principle 2 (anchor "
        "quality at each stage), Principle 6 (compute only on disjoint "
        "productive subsets). SUBSTRATE: doc-side cascade + q-projection "
        "on misses + top-K homogeneity sub-gate (NEW gate axis on the "
        "cascade-with-projection substrate)."
    ),
    parent="P171_p148_then_p168_qproj_cascade",
    hyperparams=0,
    generation=61,
)
def p172_p171_with_top12_homogeneity_skip(variant: str, task: str) -> dict:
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

    concentrated, _ = _concentration_gate(sim_r)
    top1_pre, gap_12 = _top2_and_gap(sim_r)
    stage1_gate = concentrated & (gap_12 > 0)

    # Stage 1: P147 push+pull (gives q'')
    noise_dir = _bottom_noise_dir(sim_r, d_r)
    r_push = (q_r * noise_dir).sum(axis=1).clip(min=0.0)
    w_pull = np.clip(gap_12, 0, None)
    d_top1 = d_r[top1_pre]
    q_dprime = l2norm(q_r + w_pull[:, None] * d_top1 - r_push[:, None] * noise_dir)
    sim_dprime = pair_sim(q_dprime, d_r)  # 1x  -> 2x
    sim_after_s1 = np.where(stage1_gate[:, None], sim_dprime, sim_r)

    # Stage 2: P148 first-sent amp on q'' with stability gate
    confident_s2, top1_post, _ = _gap_confident(sim_after_s1, k=10)
    stability = (top1_pre == top1_post)
    stage2_gate = stage1_gate & confident_s2 & stability

    anchor_s2 = d_fs[top1_post]
    w2 = (q_dprime * anchor_s2).sum(axis=1).clip(min=0.0)
    q_tprime = l2norm(q_dprime + w2[:, None] * anchor_s2)
    sim_tprime = pair_sim(q_tprime, d_r)  # 1x  -> 3x
    sim_after_s2 = np.where(stage2_gate[:, None], sim_tprime, sim_after_s1)

    # Stage 3: P168 q-projection on stage-2 MISSES, gated by NEW
    # top-1/top-2 doc cosine homogeneity sub-gate.
    basis = _topk_orthonormal_basis(sim_r, d_r, K=3)
    q_proj = l2norm(_project_q_onto_basis(q_r, basis))
    sim_proj = pair_sim(q_proj, d_r)  # 1x  -> 4x
    top1_proj = np.argmax(sim_proj, axis=1)
    proj_stable = top1_proj == top1_pre

    # Per-query top-2 from baseline (top1_pre is already known)
    # Get top2 idx by masking top1.
    sim_masked = sim_r.copy()
    sim_masked[np.arange(Nq), top1_pre] = -np.inf
    top2_pre = np.argmax(sim_masked, axis=1)
    cos_12 = (d_r[top1_pre] * d_r[top2_pre]).sum(axis=1)

    # Per-batch median over concentrated queries
    if concentrated.sum() > 0:
        med_homog = np.median(cos_12[concentrated])
    else:
        med_homog = np.median(cos_12)
    heterogeneous = cos_12 < med_homog

    stage2_missed = ~stage2_gate
    stage3_gate = stage2_missed & stage1_gate & proj_stable & heterogeneous

    sim_out = np.where(stage3_gate[:, None], sim_proj, sim_after_s2)
    return score_results(rank_to_results(sim_out, q_ids, d_ids, top_k=1000),
                         qrels, k_values=K_VALUES)


# ===========================================================================
# P174 : P170 with per-batch percentile-rank-normalized alpha
# ===========================================================================
#
# Per gen-60 steer #2. P170 (stability gate + soft blend with
# alpha=clip(gap_12,0)) is universal at 2x but tiny (+0.0059) because
# alpha is bounded ~0.05-0.10 in practice. Replace alpha with the
# PER-BATCH PERCENTILE RANK of gap_12 within concentrated queries:
#   alpha_i = rank(gap_12_i | concentrated) / N_concentrated  in [0,1]
# Sign-derived (rank), no magic constants. Top-confidence queries get
# alpha close to 1 (near-full projection); bottom-confidence queries
# get alpha close to 0 (baseline preserved).
#
# Mechanism intuition:
#   - Confidence ordering (rank) is more robust than gap_12 magnitude
#     across cells (small-NF and small-Sc have very different gap_12
#     scales; magnitude-based alpha undershoots on the small-scale
#     cells).
#   - Stability gate still admits ~40% of queries; within those, the
#     percentile-rank alpha gives meaningful blend strength.
#
# Per-query gate: concentrated AND gap_12 > 0 AND
#                 top1(sim_blend) == top1(sim_baseline).
# 0 hp. Cost 2x.

@register_program(
    name="P174_p170_with_percentile_rank_alpha",
    motivation=(
        "Per gen-60 steer #2. P170's blend alpha=clip(gap_12,0) was "
        "bounded ~0.05-0.10 in practice -> blend ~= q -> magnitude "
        "tiny (+0.0059 vs P104 +0.0236). Replace alpha with the "
        "PER-BATCH PERCENTILE RANK of gap_12 within concentrated "
        "queries -- sign-derived from embedding signal (rank, no "
        "magic constants), giving alpha in [0, 1] with full dynamic "
        "range. Top-confidence queries get near-full projection "
        "contribution; bottom-confidence baseline-preserved. "
        "Stability gate (top1_blend == top1_baseline) still filters "
        "destructive admits. 0 hp. Cost 2x. Embodies Principle 1 "
        "(per-query identity gate, sign-derived rank), Principle 6 "
        "(alpha = embedding-derived percentile rank). SUBSTRATE: "
        "q-side soft blend + identity stability + per-batch percentile "
        "alpha (NEW alpha rule on Direction #1)."
    ),
    parent="P170_p168_stability_with_soft_blend",
    hyperparams=0,
    generation=61,
)
def p174_p170_with_percentile_rank_alpha(variant: str, task: str) -> dict:
    queries, corpus, qrels = load_mteb_task(task)
    q_r, d_r, q_ids, d_ids = encode_query_doc(variant, "retrieval", queries, corpus, task)

    q_r = l2norm(q_r)
    d_r = l2norm(d_r)

    sim_r = pair_sim(q_r, d_r)  # 1x
    Nq, Nd = sim_r.shape

    concentrated, _ = _concentration_gate(sim_r)
    top1_baseline, gap_baseline = _top2_and_gap(sim_r)
    base_gate = concentrated & (gap_baseline > 0)

    # Per-batch percentile rank of gap_12 within concentrated queries.
    # Bottom-confidence -> alpha ~0; Top-confidence -> alpha ~1.
    alpha = np.zeros(Nq, dtype=np.float32)
    conc_idx = np.where(concentrated)[0]
    if len(conc_idx) > 0:
        gaps_conc = gap_baseline[conc_idx]
        # argsort ascending; rank in [0, N-1] -> normalized [0, 1).
        order = np.argsort(gaps_conc)
        ranks = np.empty_like(order)
        ranks[order] = np.arange(len(order))
        # Avoid division by zero if only one concentrated query.
        denom = max(len(conc_idx) - 1, 1)
        alpha_conc = ranks.astype(np.float32) / float(denom)
        alpha[conc_idx] = alpha_conc

    # Top-3 subspace projection
    basis = _topk_orthonormal_basis(sim_r, d_r, K=3)
    q_proj_raw = _project_q_onto_basis(q_r, basis)

    # Soft blend with per-batch percentile alpha
    a = alpha[:, None]
    q_blend_raw = (1.0 - a) * q_r + a * q_proj_raw
    q_blend = l2norm(q_blend_raw)

    sim_blend = pair_sim(q_blend, d_r)  # 1x  -> 2x

    # Identity stability gate (on blend)
    top1_blend = np.argmax(sim_blend, axis=1)
    stable = top1_blend == top1_baseline

    gate = base_gate & stable
    sim_out = np.where(gate[:, None], sim_blend, sim_r)
    return score_results(rank_to_results(sim_out, q_ids, d_ids, top_k=1000),
                         qrels, k_values=K_VALUES)


# ===========================================================================
# P175 : Dual-view pairwise margin reranking (sim_baseline + sim_proj)
# ===========================================================================
#
# Per gen-60 steer #3. FIRST PURE form of Han Direction #3
# (margin-based reranking).
#
# Mechanism:
#   1. Compute baseline sim_r and q-projection sim_proj (P164 substrate).
#   2. Per-query gate: concentrated AND gap > 0 AND top1_proj == top1_baseline
#      (P168 stability filter -- only fire when the second view AGREES on top-1).
#   3. For gated queries: take the BASELINE top-100 candidates and rerank by
#      Borda count across two views:
#        score(i) = #{j in top100: sim_baseline(i) > sim_baseline(j)}
#                 + #{j in top100: sim_proj(i)     > sim_proj(j)}
#      Doc i wins if it beats more competitors under EITHER view summed.
#      A doc that loses ground in baseline but is RESCUED by sim_proj
#      moves up; a doc that wins in baseline but loses in sim_proj gets
#      demoted only if other docs win consistently in proj.
#   4. Replace baseline ranking on top-100 with the Borda ranking;
#      ranks > 100 unchanged.
#
# Why pairwise vs score addition: score addition would require a
# magic lambda. Pairwise majority is sign-derived per pair (no
# magnitude calibration needed). Principle 4: dual-view as gate-via-
# pairwise-majority, NOT as score fusion.
#
# Per-query gate: concentrated AND gap_12 > 0 AND proj_stable.
# 0 hp. Cost 2x (1 baseline sim + 1 q-projection sim).

@register_program(
    name="P175_dual_view_pairwise_margin_rerank",
    motivation=(
        "Per gen-60 steer #3. FIRST pure form of Han Direction #3 "
        "(margin-based reranking). Two views: baseline sim_r and "
        "q-projection sim_proj (P164 substrate). Per-query stability "
        "gate (top1_proj == top1_baseline) admits queries where both "
        "views agree on top-1. Within admitted queries: rerank "
        "BASELINE top-100 by Borda majority count summed across both "
        "views: score(i) = #{j: sim_r(i)>sim_r(j)} + "
        "#{j: sim_proj(i)>sim_proj(j)}. Pairwise majority is sign-"
        "derived per pair (no magic lambda). Principle 4: dual-view "
        "as pairwise GATE not score fusion. 0 hp. Cost 2x. Embodies "
        "Principle 1 (per-query stability + pairwise majority), "
        "Principle 4 (multi-view as gate, max 2 LoRAs/views per "
        "program, both retrieval LoRA here so well within bound). "
        "SUBSTRATE: dual-view (baseline + q-projection) pairwise "
        "Borda margin reranking on top-100 (NEW; FIRST Direction #3 "
        "pure form)."
    ),
    parent="P168_q_proj_top1_stability_gate",
    hyperparams=0,
    generation=61,
)
def p175_dual_view_pairwise_margin_rerank(variant: str, task: str) -> dict:
    queries, corpus, qrels = load_mteb_task(task)
    q_r, d_r, q_ids, d_ids = encode_query_doc(variant, "retrieval", queries, corpus, task)

    q_r = l2norm(q_r)
    d_r = l2norm(d_r)

    sim_r = pair_sim(q_r, d_r)  # 1x
    Nq, Nd = sim_r.shape

    concentrated, _ = _concentration_gate(sim_r)
    top1_baseline, gap_baseline = _top2_and_gap(sim_r)
    base_gate = concentrated & (gap_baseline > 0)

    # Top-3 subspace projection
    basis = _topk_orthonormal_basis(sim_r, d_r, K=3)
    q_proj = l2norm(_project_q_onto_basis(q_r, basis))
    sim_proj = pair_sim(q_proj, d_r)  # 1x  -> 2x

    # Stability gate: top1 agreement between views.
    top1_proj = np.argmax(sim_proj, axis=1)
    stable = top1_proj == top1_baseline
    gate = base_gate & stable

    sim_out = sim_r.copy()

    # Top-100 candidates by baseline (or all docs if Nd < 100).
    K_RERANK = min(100, Nd)
    # Get top-K indices per query under baseline.
    if K_RERANK >= Nd:
        topk_idx = np.broadcast_to(np.arange(Nd), (Nq, Nd))
    else:
        # argpartition for efficiency; not order-preserving but fine for
        # downstream pairwise scoring.
        part = np.argpartition(-sim_r, K_RERANK - 1, axis=1)[:, :K_RERANK]
        topk_idx = part  # [Nq, K]

    # For each gated query, compute Borda count under both views and rewrite
    # those rows of sim_out so the new ranking on top-100 follows Borda.
    # Implementation: replace sim_out[q, idx_in_top_K] with a synthetic score
    # = baseline_min_of_topK + 1 + borda_count, so docs outside top-K keep
    # their baseline values BELOW the new top-K. Docs inside top-K get
    # reranked by borda; docs outside top-K stay below them.
    gated_idx = np.where(gate)[0]
    if len(gated_idx) > 0:
        for q in gated_idx:
            idx = topk_idx[q]  # [K]
            sb = sim_r[q, idx]      # [K]
            sp = sim_proj[q, idx]   # [K]
            # Borda counts: rank within top-K (0..K-1), summed across views.
            # rank_b[i] = #{j: sb[i] > sb[j]} (0..K-1, ties -> tied rank).
            # Use argsort-ranks for efficiency.
            order_b = np.argsort(sb)
            rank_b = np.empty(len(idx), dtype=np.int32)
            rank_b[order_b] = np.arange(len(idx))
            order_p = np.argsort(sp)
            rank_p = np.empty(len(idx), dtype=np.int32)
            rank_p[order_p] = np.arange(len(idx))
            borda = rank_b + rank_p  # range [0, 2*(K-1)]
            # Assign synthetic scores well above remaining baseline values to
            # preserve top-K membership; ordering within top-K follows borda.
            base_max = sim_r[q].max()
            base_min_topK = sb.min()
            # Offset so smallest borda score still > max baseline of OUT-of-topK.
            # Top-K doc with min sim_r already >= the (K+1)-th. We add
            # (base_max - base_min_topK + 1.0) + borda * eps_unit.
            # Choose eps_unit so all 2K distinct borda values fit within
            # a small band that doesn't disturb out-of-topK.
            band = max(base_max - base_min_topK, 1e-6) + 1.0
            eps_unit = band / (2.0 * len(idx))
            # New score = base_min_topK + band + borda * eps_unit
            new_score = base_min_topK + band + borda.astype(np.float32) * eps_unit
            sim_out[q, idx] = new_score

    return score_results(rank_to_results(sim_out, q_ids, d_ids, top_k=1000),
                         qrels, k_values=K_VALUES)
