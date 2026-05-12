"""
Generation 60 programs. Refining Han Direction #1 (Q-SIDE REWRITES) per
gen-59 steer. Three programs, all 0 hp, all <= 4x cost. All explore
NEW gate axes / NEW combinations on the q-projection substrate.

Gen 59 results recap (from PROGRAM_LOG):
  P166 (rank-1 q proj on top-1): CATASTROPHIC FAIL on SciFact
    (-0.033, -0.032). Rank-1 collapses ranking onto sim-to-top1,
    erases SciFact secondary discriminators. CLOSED.
  P167 (q soft blend, gap-weighted): UNIVERSAL at 2x but Pareto-DOMINATED
    by P104 (+0.0236 vs +0.0055). Magnitude too small because
    alpha=gap_12 is bounded above by ~0.1 in practice. First Direction-#1
    universal -- substrate IS viable.
  P168 (q top-3 proj + top-1 stability gate): 5/6 POSITIVE,
    NOT universal. small-Sc -0.0064 (same as P164). STRONGEST 2x
    program on small-NF (+0.0198), small-Ar (+0.0341), nano-NF
    (+0.0149), nano-Ar (+0.0312). Identity-stability gate is a
    powerful new signal -- the only blocker is the persistent
    small-Sc regression.

Gen-59 steer (priorities for gen 60):
  #2 P169 = P168 with top1_sim < median sub-gate (only fire on
     low-confidence top-1 queries; high-confidence top-1 queries
     don't need projection cleanup -- they should pass through).
     Targets the small-Sc -0.0064 failure: SciFact claim queries
     with very-tight top-1 are exactly those that get hurt by
     the projection swap.
  #3 P170 = P168 stability gate + P167 soft blend hybrid.
     Combine the two productive Direction-#1 mechanisms: use the
     IDENTITY-STABILITY gate from P168 (admits ~40% of queries,
     non-destructive) and within those, BLEND with alpha=gap_12
     instead of full projection. Should preserve P167's small-Sc
     universality while approaching P168's small-NF/Ar magnitude.
  #4 P171 = P148 -> P168 cascade. P148 is the 3x avg champion
     (+0.0257), uses doc-side first-sent amp on cleaned q''.
     P168 q-projection is a STRUCTURALLY DIFFERENT signal on
     different misses. Stack: P148 stage-1 (push+pull + first-sent
     amp on stable queries), then P168 q-projection on stage-1
     misses (queries where stability failed but projection-stability
     holds). Cost 4x. If misses are disjoint, this could break the
     +0.0275 5x ceiling at lower cost.

All three target NEW substrate combinations (q-projection +
{secondary sim-magnitude gate / soft-blend / cascade with P148})
that have NEVER been on the Pareto frontier. None violate hard bans
(no K>=100, no 4+ LoRA, no PRF >3 iters, no ngram pseudo-doc, no
sentence max-pool). All <= 4x cost ceiling.

Substrates explored:
  P169: q-projection + top-1 sim-magnitude conditioning gate (NEW).
  P170: q-projection + stability gate + soft blend (NEW hybrid).
  P171: P148 cascade -> q-projection on stage-1 misses (NEW; first
        cascade combining doc-side amp with q-side projection).

Principles cited:
  P169: Principle 1 (per-query sim-quantile sub-gate, sign-derived).
        Principle 6 (cost lives where signal lives -- projection
        targets the queries it can ACTUALLY help).
  P170: Principle 1 (per-query identity gate). Principle 6
        (alpha = gap_12 modulates contribution). Principle 5-spirit
        (top-1 preservation as consistency check).
  P171: Principle 1 (per-stage gates: P148 stages + P168 stability
        on misses). Principle 2 (anchor quality at each stage).
        Principle 6 (compute only on disjoint productive subsets).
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
# P169 : P168 + top-1 sim < median sub-gate
# ===========================================================================
#
# Per gen-59 steer #2. P168 substrate (q top-3 projection + top-1
# identity stability gate) restricted to LOW-CONFIDENCE top-1
# queries: only fire when sim(q, d_top1) is BELOW the per-batch
# median (over concentrated queries).
#
# Mechanism intuition:
#   - High-confidence top-1 queries (sim(q,top1) above median)
#     already have a strong, decisive top-1. Cleaning q via
#     manifold projection adds nothing -- just risks reordering
#     mid-rank positions where SciFact false positives live.
#   - Low-confidence top-1 queries are exactly those where the
#     manifold projection can SURFACE a better signal: the
#     baseline top-1 is shaky, the top-3 manifold is structurally
#     more reliable than q's noisy individual direction.
#   - Median split is per-batch sign-derived (no magic threshold).
#
# Hypothesis: P168's small-Sc -0.0064 comes from over-firing on
# high-confidence SciFact claim queries where projection over-amps
# the manifold and erases sub-claim distinctions. The sim-quantile
# sub-gate excludes those queries by construction.
#
# Per-query gate: concentrated AND gap_12 > 0 AND
#                 top1(sim_proj) == top1(sim_baseline) AND
#                 sim(q, d_top1) < median(sim(q, d_top1) | concentrated).
# 0 hp. Cost 2x.

@register_program(
    name="P169_p168_with_top1_sim_below_median_subgate",
    motivation=(
        "Direction #1 (q-side rewrites) per gen-59 steer #2. P168 "
        "substrate (q top-3 projection + top-1 stability gate) "
        "restricted to LOW-CONFIDENCE top-1 queries via per-batch "
        "median sim split. Fire only when sim(q, d_top1) is BELOW "
        "median(sim_top1 | concentrated). Hypothesis: P168's "
        "small-Sc -0.0064 comes from over-firing on high-confidence "
        "SciFact claim queries where projection erases sub-claim "
        "discriminators; the sim-quantile sub-gate excludes those by "
        "construction (high-sim queries pass through baseline). "
        "Median split is per-batch sign-derived (no magic threshold). "
        "0 hp. Cost 2x. Embodies Principle 1 (per-query sim-quantile "
        "sub-gate + identity gate, both sign-derived), Principle 6 "
        "(cost lives where signal lives -- projection targets queries "
        "it can actually help). SUBSTRATE: q-side projection + "
        "stability gate + sim-magnitude conditioning sub-gate "
        "(NEW gate combination on Direction #1)."
    ),
    parent="P168_q_proj_top1_stability_gate",
    hyperparams=0,
    generation=60,
)
def p169_p168_with_top1_sim_below_median_subgate(variant: str, task: str) -> dict:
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
    basis = _topk_orthonormal_basis(sim_r, d_r, K=3)  # [Nq, 3, D]
    q_proj_raw = _project_q_onto_basis(q_r, basis)  # [Nq, D]
    q_proj = l2norm(q_proj_raw)

    sim_proj = pair_sim(q_proj, d_r)  # 1x -- total 2x

    # Top-1 identity stability
    top1_proj = np.argmax(sim_proj, axis=1)
    stable = top1_proj == top1_baseline

    # Sim-quantile sub-gate: only fire when top1_sim is BELOW median over
    # concentrated queries (low-confidence top-1 = projection helps;
    # high-confidence top-1 = projection over-cleans).
    sim_top1 = sim_r[np.arange(Nq), top1_baseline]
    if concentrated.sum() > 0:
        med = np.median(sim_top1[concentrated])
    else:
        med = np.median(sim_top1)
    low_conf = sim_top1 < med

    gate = base_gate & stable & low_conf
    sim_out = np.where(gate[:, None], sim_proj, sim_r)
    return score_results(rank_to_results(sim_out, q_ids, d_ids, top_k=1000),
                         qrels, k_values=K_VALUES)


# ===========================================================================
# P170 : P168 stability gate + P167 soft blend (hybrid)
# ===========================================================================
#
# Per gen-59 steer #3. Combine the two productive Direction-#1
# mechanisms:
#   - IDENTITY-STABILITY gate (from P168): admits ~40% of queries
#     where top-1 doc identity is preserved under projection.
#   - SOFT BLEND (from P167): within admitted queries, blend with
#     alpha = clip(gap_12, 0) instead of full replacement.
#     q_blend = l2norm((1 - alpha) * q + alpha * q_proj)
#
# Mechanism intuition:
#   - P167's universality at 2x came from the soft blend (preserves
#     SciFact sub-claim discriminators). Magnitude was small because
#     no further filter on which queries to blend.
#   - P168's magnitude on NF/Ar came from the identity-stability
#     gate (filters destructive rewrites cleanly). Universality
#     missed because hard projection over-amps SciFact admits.
#   - Hybrid: stability gate ADMITS ~40% safely; soft blend within
#     admits keeps the magnitude conservative on SciFact.
#
# Hypothesis: hybrid achieves both P167's universality AND P168's
# small-NF/Ar magnitude. Predicted nano/small-Sc deltas: positive
# (soft blend rescues SciFact admits). Predicted small-NF/Ar deltas:
# slightly under P168's hard-projection magnitude but well above
# P167's gap-weighted-only blend.
#
# Per-query gate: concentrated AND gap_12 > 0 AND
#                 top1(sim_blend) == top1(sim_baseline).
# 0 hp. Cost 2x.

@register_program(
    name="P170_p168_stability_with_soft_blend",
    motivation=(
        "Direction #1 (q-side rewrites) per gen-59 steer #3. Hybrid "
        "of P168 (stability gate, magnitude) and P167 (soft blend, "
        "universality). Use IDENTITY-STABILITY gate to admit queries "
        "where top-1 is preserved under projection, then BLEND "
        "q_blend = l2norm((1-alpha)*q + alpha*q_proj) with "
        "alpha = clip(gap_12, 0) instead of full replacement. "
        "Hypothesis: stability gate filters destructive admits "
        "(P168's strength), soft blend within admits preserves "
        "SciFact sub-claim discriminators (P167's strength). "
        "Stability is computed on the BLEND (not hard projection) to "
        "match the actual rewrite. 0 hp. Cost 2x. Embodies Principle 1 "
        "(per-query identity gate, sign-derived), Principle 6 (alpha "
        "modulates contribution by per-query confidence), Principle "
        "5-spirit (top-1 preservation as consistency check). "
        "SUBSTRATE: q-side soft blend + identity stability gate "
        "(NEW hybrid on Direction #1)."
    ),
    parent="P168_q_proj_top1_stability_gate",
    hyperparams=0,
    generation=60,
)
def p170_p168_stability_with_soft_blend(variant: str, task: str) -> dict:
    queries, corpus, qrels = load_mteb_task(task)
    q_r, d_r, q_ids, d_ids = encode_query_doc(variant, "retrieval", queries, corpus, task)

    q_r = l2norm(q_r)
    d_r = l2norm(d_r)

    sim_r = pair_sim(q_r, d_r)  # 1x
    Nq, Nd = sim_r.shape

    concentrated, _ = _concentration_gate(sim_r)
    top1_baseline, gap_baseline = _top2_and_gap(sim_r)
    base_gate = concentrated & (gap_baseline > 0)

    # Top-3 subspace projection (raw, not l2-normed yet)
    basis = _topk_orthonormal_basis(sim_r, d_r, K=3)  # [Nq, 3, D]
    q_proj_raw = _project_q_onto_basis(q_r, basis)  # [Nq, D]

    # Soft blend with alpha = gap_12
    alpha = np.clip(gap_baseline, 0, None)[:, None]  # [Nq, 1]
    q_blend_raw = (1.0 - alpha) * q_r + alpha * q_proj_raw
    q_blend = l2norm(q_blend_raw)

    sim_blend = pair_sim(q_blend, d_r)  # 1x -- total 2x

    # Identity stability gate (on blend, not hard projection)
    top1_blend = np.argmax(sim_blend, axis=1)
    stable = top1_blend == top1_baseline

    gate = base_gate & stable
    sim_out = np.where(gate[:, None], sim_blend, sim_r)
    return score_results(rank_to_results(sim_out, q_ids, d_ids, top_k=1000),
                         qrels, k_values=K_VALUES)


# ===========================================================================
# P171 : P148 cascade -> P168 q-projection on stage-1 misses
# ===========================================================================
#
# Per gen-59 steer #4. P148 (3x avg champion +0.0257, doc-side
# first-sent amp cascade on push+pull cleaned q'') as stage 1.
# P168 q-projection (q-side rewrite, structurally different signal)
# as stage 2 on queries where the P148 stage-2 (first-sent) gate
# DID NOT fire but the P168 stability gate DOES fire.
#
# Mechanism intuition:
#   - P148's stages already cover queries where stability holds
#     (top1_pre == top1_post under P147 push+pull) AND post-rejection
#     gap is confident. These get the first-sent amp.
#   - P148 misses: queries where P148's stage-2 stability failed
#     (top1 changed under push+pull) OR post-rejection gap was not
#     confident -- but where the q-side projection might still
#     produce a stable, productive rewrite.
#   - P168 q-projection operates on BASELINE q (not q''), so its
#     stability check is independent of P148's pipeline. The signal
#     spaces are STRUCTURALLY DISJOINT.
#
# Cost:
#   - sim_r baseline: 1x
#   - sim_dprime (P148 stage-1 push+pull): 1x  -> 2x
#   - sim_tprime (P148 stage-2 first-sent amp): 1x  -> 3x
#   - sim_proj (P168 q-projection on stage-1 misses): 1x  -> 4x
# Total 4x cost.
#
# Per-query gates:
#   Stage 1 (P147 push+pull): concentration AND gap > 0
#   Stage 2 (P148 first-sent amp): stage-1 fired AND gap_confident
#                                  AND stability (top1_pre == top1_post)
#   Stage 3 (P168 q-projection): stage-2 DID NOT fire AND
#                                concentration AND gap > 0 AND
#                                top1(sim_proj) == top1(sim_baseline)
#
# 0 hp. Cost 4x.

@register_program(
    name="P171_p148_then_p168_qproj_cascade",
    motivation=(
        "Direction #1 (q-side rewrites) cascade per gen-59 steer #4. "
        "P148 (3x avg champion +0.0257, doc-side first-sent amp "
        "cascade on cleaned q'') as stage 1. P168 q-projection as "
        "stage 2 ONLY on queries where P148's stage-2 first-sent "
        "amp DID NOT fire (stability failed or post-rejection gap "
        "non-confident) AND P168's stability gate (top1_proj == "
        "top1_baseline) DOES fire. Combines doc-side amp signal "
        "with q-side projection signal on STRUCTURALLY DISJOINT "
        "query subsets. Hypothesis: if misses are truly disjoint, "
        "this could break the +0.0275 5x ceiling at lower cost. "
        "Cost: baseline 1x + P147 push+pull 1x + P148 first-sent "
        "1x + P168 q-projection 1x = 4x. 0 hp. Embodies Principle "
        "1 (per-stage gates), Principle 2 (anchor quality at each "
        "stage), Principle 6 (compute only on disjoint productive "
        "subsets). SUBSTRATE: doc-side amp cascade + q-side "
        "projection on cascade misses (NEW; first cascade combining "
        "Direction #1 with first-sent amp lineage)."
    ),
    parent="P148_p147_then_firstsent_cascade_with_stability",
    hyperparams=0,
    generation=60,
)
def p171_p148_then_p168_qproj_cascade(variant: str, task: str) -> dict:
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

    # Apply stage-1 conditionally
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

    # Stage 3: P168 q-projection on stage-2 MISSES.
    # Compute on baseline q (not q''), so the projection signal is
    # independent of the P148 pipeline.
    basis = _topk_orthonormal_basis(sim_r, d_r, K=3)  # [Nq, 3, D]
    q_proj_raw = _project_q_onto_basis(q_r, basis)
    q_proj = l2norm(q_proj_raw)
    sim_proj = pair_sim(q_proj, d_r)  # 1x  -> 4x

    top1_proj = np.argmax(sim_proj, axis=1)
    proj_stable = top1_proj == top1_pre

    # Stage 3 fires only on stage-2 MISSES, gated by base + projection stability
    stage2_missed = ~stage2_gate
    stage3_gate = stage2_missed & stage1_gate & proj_stable

    sim_out = np.where(stage3_gate[:, None], sim_proj, sim_after_s2)
    return score_results(rank_to_results(sim_out, q_ids, d_ids, top_k=1000),
                         qrels, k_values=K_VALUES)
