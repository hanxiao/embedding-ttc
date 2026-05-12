"""
Generation 51 programs.

Gen 50 finding: P141 (query-doc DIRECT vector interpolation) is the
FIRST non-first-sentence-anchor substrate to achieve 5/6 positive at 2x.
Avg +0.0114, but nano-SciFact -0.0003 (razor-thin miss).

Gen 51 builds on the P141 substrate breakthrough with 3 probes:

- P142: P141 with TIGHTER gate (concentration AND gap_12 > MEDIAN(gap_12))
        -- median is sign-derived from per-batch distribution. Goal: flip
        nano-Sc to positive while preserving Ar/NF wins. Cost 2x.
- P143: P141 then first-sent anchor amp CASCADE. Stage1 interpolates q
        with d_top1; stage2 uses new top-1 first-sentence as anchor and
        amps the interpolated query (P104 substrate). Combines two
        successful substrates. Cost 3x.
- P144: MULTI-WEIGHT interpolation with rank-intersection boost. Three
        interpolation weights {0.5g, 1.0g, 2.0g} where g=gap_12. Re-score
        under each. Doc score lift = count of weights where doc enters
        top-10 (sign-detected per-doc gate, K>=2 of 3 = consensus per
        Principle 5). Cost 4x.

All have 0 hyperparameters. All explore the P141-substrate axis.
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


# Helper: returns top-2 indices and gap_12 per query
def _top2_and_gap(sim_r: np.ndarray):
    Nq, Nd = sim_r.shape
    top2_idx = np.argpartition(-sim_r, kth=1, axis=1)[:, :2]
    row = np.arange(Nq)
    top2_sorted = top2_idx[row[:, None], np.argsort(-sim_r[row[:, None], top2_idx], axis=1)]
    sim_top1 = sim_r[row, top2_sorted[:, 0]]
    sim_top2 = sim_r[row, top2_sorted[:, 1]]
    gap_12 = sim_top1 - sim_top2
    return top2_sorted[:, 0], gap_12


# ===========================================================================
# P142 : P141 with concentration AND gap > median(gap) double gate
# ===========================================================================
#
# Lineage: P141 (gen 50, +0.0114 avg, -0.0003 min on nano-Sc).
#
# Substrate: same query-doc direct interpolation as P141. Only the gate
# changes: in P141, gate = concentration AND gap_12 > 0 (any positive
# gap). In P142, gate = concentration AND gap_12 > median(gap_12 over
# concentrated queries) -- i.e. only the TOP HALF of confident-gap
# queries get interpolated.
#
# Rationale: nano-SciFact has fine-grained claim-evidence structure; even
# small gap_12 lets P141 fire. The median split is a per-batch sign-
# derived threshold (no magic number). It tightens the gate to fire only
# on queries where top-1 is DECISIVELY separated, where interpolation
# carries genuine signal.
#
# Per-query gate: concentration AND gap_12 > median(gap_12). (Principle 1.)
# Cost: 2x (1x baseline + 1x re-score with q'). 0 hyperparams.

@register_program(
    name="P142_p141_concentration_AND_gap_above_median",
    motivation=(
        "P141-substrate (query-doc direct vector interpolation, the first "
        "successful non-first-sentence-anchor substrate) with TIGHTER "
        "gate. P141 fired on concentration AND gap > 0 (any positive gap) "
        "and lifted 5/6 cells but missed nano-SciFact by 0.0003. P142 "
        "narrows the gate to concentration AND gap_12 > MEDIAN(gap_12) "
        "across concentrated queries -- a sign-derived per-batch quantile "
        "(no magic number). Hypothesis: SciFact's fine-grained "
        "claim-evidence queries fire P141's loose gate but lose because "
        "doc-embedding interpolation amplifies stale claim chunks. Median "
        "split on gap restricts firing to DECISIVELY separated queries "
        "where the top-1 doc is genuinely the right amp target. Cost 2x. "
        "0 hyperparams. Embodies Principle 1 (double sign gate) AND "
        "Principle 6 (cost lives where signal lives -- median-split "
        "reduces firing rate, concentrating compute on high-signal queries)."
    ),
    parent="P141_query_doc_direct_interpolation",
    hyperparams=0,
    generation=51,
)
def p142_p141_concentration_AND_gap_above_median(variant: str, task: str) -> dict:
    queries, corpus, qrels = load_mteb_task(task)
    q_r, d_r, q_ids, d_ids = encode_query_doc(variant, "retrieval", queries, corpus, task)
    q_r = l2norm(q_r)
    d_r = l2norm(d_r)

    sim_r = pair_sim(q_r, d_r)  # 1x
    Nq, Nd = sim_r.shape

    concentrated, _ = _concentration_gate(sim_r)
    top1_idx, gap_12 = _top2_and_gap(sim_r)

    # Median of gap_12 over CONCENTRATED queries (sign-derived threshold).
    # If <2 concentrated queries, fall back to median over all.
    conc_gaps = gap_12[concentrated]
    if conc_gaps.size >= 2:
        gap_median = float(np.median(conc_gaps))
    else:
        gap_median = float(np.median(gap_12))

    gate = concentrated & (gap_12 > gap_median) & (gap_12 > 0)

    # Interpolation weight = clip(gap_12, 0)
    w = np.clip(gap_12, 0, None)
    d_top1 = d_r[top1_idx]
    q_prime = l2norm(q_r + w[:, None] * d_top1)

    sim_prime = pair_sim(q_prime, d_r)  # 1x -- total cost = 2x

    sim_out = np.where(gate[:, None], sim_prime, sim_r)
    return score_results(rank_to_results(sim_out, q_ids, d_ids, top_k=1000),
                         qrels, k_values=K_VALUES)


# ===========================================================================
# P143 : P141 -> first-sentence anchor amp cascade (TWO substrates)
# ===========================================================================
#
# Lineage: stage 1 = P141 substrate; stage 2 = P104 substrate.
#
# Two structurally distinct substrates compose:
#  Stage 1 (P141): for concentration+gap-gated queries, build q' =
#                  l2norm(q + w * d_top1) where w = clip(gap_12, 0).
#                  Re-score docs with sim(q', d) to get top-1' (post-interp).
#  Stage 2 (P104): for the interpolated queries, extract first-sentence of
#                  NEW top-1' doc, encode as anchor, compute amp weight
#                  w' = clip(q'.anchor, 0), build q'' = l2norm(q' + w'*anchor),
#                  re-score. Stage-2 fires only if stage-1 fired AND the new
#                  top-1' is gap_confident under sim(q', d).
#
# Hypothesis: the two substrates capture orthogonal signals -- vector-space
# interpolation refines the QUERY direction; first-sent anchor amp refines
# the DOC focus. Stacking them on confident queries should compound gains.
#
# Per-query gates: stage-1 = concentration AND gap > 0; stage-2 = stage-1
# fired AND gap_confident on the post-interp ranking. (Principle 1.)
# Cost: 3x (1x baseline + 1x re-score with q' + 1x re-score with q'').
# 0 hyperparams.

@register_program(
    name="P143_p141_then_firstsent_amp_cascade",
    motivation=(
        "TWO-SUBSTRATE CASCADE: P141 (vector-space query-doc "
        "interpolation) -> P104 (first-sent anchor amp). Stage-1 builds "
        "q' = l2norm(q + clip(gap_12,0)*d_top1) on concentration+gap-gated "
        "queries. Stage-2 takes the NEW top-1' under sim(q',d), extracts "
        "first-sent, encodes as anchor, builds q'' = l2norm(q' + "
        "clip(q'.anchor,0)*anchor), re-scores. Stage-2 only fires when "
        "stage-1 fired AND the post-interp ranking is gap_confident "
        "(top-1' is decisively separated under q'). The two substrates are "
        "structurally independent: stage-1 refines query DIRECTION via "
        "doc-embedding interp; stage-2 refines query FOCUS via first-sent "
        "text. Compounding hypothesis: stage-1 lifts ArguAna/NF; stage-2 "
        "preserves SciFact via first-sent precision. Cost 3x. 0 "
        "hyperparams. Embodies Principle 1 (two-stage independent gates), "
        "Principle 2 (sharpest possible anchors at each stage), Principle "
        "6 (cost in signal-rich substrate fusion)."
    ),
    parent="P141_query_doc_direct_interpolation",
    hyperparams=0,
    generation=51,
)
def p143_p141_then_firstsent_amp_cascade(variant: str, task: str) -> dict:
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
    top1_r, gap_12 = _top2_and_gap(sim_r)
    stage1_gate = concentrated & (gap_12 > 0)

    # Stage 1: interpolate q with d_top1 (P141 substrate)
    w1 = np.clip(gap_12, 0, None)
    d_top1 = d_r[top1_r]
    q_prime = l2norm(q_r + w1[:, None] * d_top1)
    sim_prime = pair_sim(q_prime, d_r)  # 1x -- total so far = 2x

    # Apply stage-1 selection
    sim_after_s1 = np.where(stage1_gate[:, None], sim_prime, sim_r)

    # Stage 2: gap_confident gate on post-interp ranking
    confident_s2, top1_s2, _ = _gap_confident(sim_after_s1, k=10)
    stage2_gate = stage1_gate & confident_s2

    # Anchor = first-sent of post-interp top-1; amp weight = clip(q'.anchor, 0)
    anchor_s2 = d_fs[top1_s2]
    w2 = (q_prime * anchor_s2).sum(axis=1).clip(min=0.0)
    q_double_prime = l2norm(q_prime + w2[:, None] * anchor_s2)
    sim_double_prime = pair_sim(q_double_prime, d_r)  # 1x -- total = 3x

    sim_out = np.where(stage2_gate[:, None], sim_double_prime, sim_after_s1)
    return score_results(rank_to_results(sim_out, q_ids, d_ids, top_k=1000),
                         qrels, k_values=K_VALUES)


# ===========================================================================
# P144 : Multi-weight interpolation with rank-intersection consensus
# ===========================================================================
#
# Lineage: P141 (substrate). Extends single-weight interpolation to a
# weight-fan (3 weights: 0.5*gap, 1.0*gap, 2.0*gap) and uses rank
# agreement as a per-doc consensus gate.
#
# Mechanism: for each gap-confident query, build 3 interpolated queries
#   q'_w = l2norm(q + w * d_top1)  for w in {0.5*g, 1.0*g, 2.0*g}
# where g = clip(gap_12, 0). Re-score under each. For each doc, count
# how many of the 3 interpolated rankings place it in top-10. Final
# score lift = baseline + (count >= 2) * gap (only docs that appear in
# top-10 under MAJORITY of weights get amped, by adding the per-query
# gap as a sign-derived boost magnitude).
#
# This is a per-doc K>=2 consensus signal (Principle 5: signals only
# count when K>=2 sources agree) applied at the WEIGHT-FAN level rather
# than the chunk/sentence level.
#
# Per-query gate: concentration AND gap > 0 (firing rate matches P141).
# Per-doc gate: count >= 2 of 3 (majority across weight fan).
# Cost: 4x (1x baseline + 3x re-score). 0 hyperparams (3 weights {0.5,
# 1.0, 2.0} are dyadic structural choice, not tuned; K>=2 is sign).

@register_program(
    name="P144_p141_multi_weight_rank_consensus",
    motivation=(
        "P141-SUBSTRATE WEIGHT FAN with per-doc K>=2 rank consensus. "
        "For concentration+gap-gated queries, generate THREE interpolated "
        "queries q'_w = l2norm(q + w * d_top1) at w in {0.5g, 1.0g, 2.0g} "
        "(g = clip(gap_12, 0); dyadic spread is structural, not tuned). "
        "Re-score under each weight. Per-doc gate (Principle 5): doc gets "
        "boost ONLY IF it enters top-10 under >=2 of the 3 weighted "
        "rankings (majority consensus across the weight fan). Boost "
        "magnitude = gap_12 (sign-derived per-query). Untargeted docs "
        "keep baseline score. The weight fan is the per-doc CONSENSUS "
        "axis; it tests whether interpolation puts a doc near top "
        "ROBUSTLY (not just at one fragile weight). Cost 4x. 0 "
        "hyperparams (3 dyadic weights + K>=2 majority). Embodies "
        "Principles 1 (gate), 5 (K>=2 consensus), 6 (cost in robust "
        "weight-fan signal)."
    ),
    parent="P141_query_doc_direct_interpolation",
    hyperparams=0,
    generation=51,
)
def p144_p141_multi_weight_rank_consensus(variant: str, task: str) -> dict:
    queries, corpus, qrels = load_mteb_task(task)
    q_r, d_r, q_ids, d_ids = encode_query_doc(variant, "retrieval", queries, corpus, task)
    q_r = l2norm(q_r)
    d_r = l2norm(d_r)

    sim_r = pair_sim(q_r, d_r)  # 1x
    Nq, Nd = sim_r.shape

    concentrated, _ = _concentration_gate(sim_r)
    top1_r, gap_12 = _top2_and_gap(sim_r)
    g = np.clip(gap_12, 0, None)
    gate = concentrated & (gap_12 > 0)

    d_top1 = d_r[top1_r]

    # Three interpolated queries at dyadic weights
    q05 = l2norm(q_r + (0.5 * g)[:, None] * d_top1)
    q10 = l2norm(q_r + (1.0 * g)[:, None] * d_top1)
    q20 = l2norm(q_r + (2.0 * g)[:, None] * d_top1)

    sim05 = pair_sim(q05, d_r)  # 1x
    sim10 = pair_sim(q10, d_r)  # 1x
    sim20 = pair_sim(q20, d_r)  # 1x -- total = 4x

    # Per-(q, weight) top-10 set membership masks. Use argpartition.
    k10 = min(10, Nd)
    def top_k_mask(sim, k):
        idx = np.argpartition(-sim, kth=k - 1, axis=1)[:, :k]
        m = np.zeros_like(sim, dtype=bool)
        np.put_along_axis(m, idx, True, axis=1)
        return m

    m05 = top_k_mask(sim05, k10)
    m10 = top_k_mask(sim10, k10)
    m20 = top_k_mask(sim20, k10)

    consensus_count = m05.astype(np.int8) + m10.astype(np.int8) + m20.astype(np.int8)
    majority = consensus_count >= 2  # [Nq, Nd]

    # Boost magnitude per query = gap_12 (sign-derived)
    boost = majority.astype(sim_r.dtype) * gap_12[:, None]

    sim_out = np.where(gate[:, None], sim_r + boost, sim_r)

    return score_results(rank_to_results(sim_out, q_ids, d_ids, top_k=1000),
                         qrels, k_values=K_VALUES)
