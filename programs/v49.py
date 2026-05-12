"""
Generation 54 programs.

CRITICAL CORRECTION: Gen 53 log used delta_ndcg10 from runner display
but labeled as delta_ndcg5. Actual ndcg5 results:
  P148: ALL 6 POSITIVE. avg=+0.0257, min=+0.0008, cost 3x.
        -> NEW UNIVERSAL, enters (cost, avg) Pareto frontier at 3x.
        -> NEW UNIVERSAL AVG CHAMPION at <=3x (above P104 +0.0236 at 2x).
        -> small-Sc ndcg5 = +0.0066 (NOT -0.0007 which was ndcg10).
  P149: ALL 6 POSITIVE. avg=+0.0079, min=+0.0019, cost 2x. Universal, dominated.
  P150: 5/6 POSITIVE. nano-Sc ndcg5 = -0.00005. NOT universal.

Corrected (cost, avg) Pareto frontier among universals:
  2x: P104 avg=+0.0236
  3x: P148 avg=+0.0257 (NEW FRONTIER POINT)
  5x: P113 avg=+0.0275

Gen 54 builds on the CORRECTED P148 finding:

1. P151 = P148 cascade WITHOUT the stability gate. P148's stability gate
   (top1_pre == top1_post) is the only restriction between stage-1 and
   stage-2. On ndcg5, ALL cells including SciFact are positive WITH the
   gate. Hypothesis: REMOVING the gate lets stage-2 fire on MORE queries
   (including top-1-swap queries), which may increase avg on Ar/NF at the
   risk of SciFact regression. If SciFact stays positive, we get a
   higher-avg universal. Cost 3x.

2. P152 = P147 with gap-weighted rejection magnitude. Instead of
   r = clip(<q, noise_dir>, 0), use r = clip(<q, noise_dir>, 0) * gap_12.
   Multiplicative coupling: push magnitude scales with confidence. When
   gap_12 is large (decisive top-1), push hard; when gap_12 is small
   (ambiguous), push softly. Cost 2x. Per gen-52 steer #4.

3. P153 = Disjoint cascade: P104 on gap_confident queries, P147 on
   the rest. Stage-1 P104 fires on gap_confident queries (first-sent
   amp). Stage-2 P147 fires on queries where P104 did NOT fire
   (push+pull). Mutually exclusive gates by design -- no stability-gate
   trap. Cost 3x. Hypothesis: P104 covers ~60-70% of concentrated
   queries; the remaining 30-40% (low-gap, ambiguous) benefit from
   P147's rejection-cleaned interpolation more than from baseline.

All programs: 0 hyperparams, cost <= 3x, banned archetypes avoided.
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
# P151 : P147 -> first-sent amp CASCADE WITHOUT stability gate
# ===========================================================================
#
# Lineage: P148 (gen 53, NEW UNIVERSAL at 3x +0.0257/+0.0008, Pareto
# frontier point). P148 has THREE gates for stage-2: concentration,
# post-stage-1 gap_confident, AND top1_pre==top1_post stability.
#
# P151 drops the stability gate, keeping only TWO gates for stage-2:
# stage-1 fired AND post-stage-1 gap_confident.
#
# Hypothesis: the stability gate in P148 RESTRICTS some productive
# cascade firings. On ndcg5, P148 is already all-positive including
# SciFact cells (+0.0066 small-Sc, +0.0009 nano-Sc). Without the
# stability restriction, MORE queries get the full cascade, which
# should increase ArguAna/NFCorpus gains. The risk is nano-Sc regression
# (SciFact's claim-evidence structure may be sensitive to top-1 swaps
# in the cascade), but the P147 stage-1 already rejection-cleans
# the noise, so the swap risk should be limited.
#
# Per-query gates (Principle 1):
#   Stage 1: concentration AND gap > 0
#   Stage 2: stage-1 fired AND post-stage-1 gap_confident
# Cost: 3x. 0 hyperparams.

@register_program(
    name="P151_p147_then_firstsent_cascade_no_stability",
    motivation=(
        "P148 (P147->first-sent cascade with stability gate) is a NEW "
        "UNIVERSAL FRONTIER POINT at 3x avg=+0.0257 (corrected ndcg5). "
        "P151 removes the stability gate (top1_pre == top1_post), keeping "
        "only concentration + gap_confident for stage-2. Hypothesis: "
        "stability gate restricts productive cascade firings; removing it "
        "increases stage-2 firing rate and should lift avg on ArguAna/NF "
        "where cascade swaps are beneficial. SciFact risk mitigated by "
        "P147's stage-1 rejection-cleaning. Cost 3x. 0 hyperparams. "
        "Embodies Principle 1 (concentration + gap_confident double gate), "
        "Principle 2 (first-sent anchor on rejection-cleaned top-1), "
        "Principle 6 (cost only on gated cascades). SUBSTRATE: "
        "rejection-cleaned cascade without stability restriction."
    ),
    parent="P148_p147_then_firstsent_cascade_with_stability",
    hyperparams=0,
    generation=54,
)
def p151_p147_then_firstsent_cascade_no_stability(variant: str, task: str) -> dict:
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

    # Stage 1: P147 push+pull
    noise_dir = _bottom_noise_dir(sim_r, d_r)
    r_push = (q_r * noise_dir).sum(axis=1).clip(min=0.0)
    w_pull = np.clip(gap_12, 0, None)
    d_top1 = d_r[top1_pre]
    q_dprime = l2norm(q_r + w_pull[:, None] * d_top1 - r_push[:, None] * noise_dir)
    sim_dprime = pair_sim(q_dprime, d_r)  # 1x -- total = 2x

    # Apply stage-1 conditionally
    sim_after_s1 = np.where(stage1_gate[:, None], sim_dprime, sim_r)

    # Stage-2 gate: stage-1 fired AND post-stage-1 gap_confident (NO stability)
    confident_s2, top1_post, _ = _gap_confident(sim_after_s1, k=10)
    stage2_gate = stage1_gate & confident_s2

    # Stage 2: first-sent amp on q_dprime using post-rejection top-1
    anchor_s2 = d_fs[top1_post]
    w2 = (q_dprime * anchor_s2).sum(axis=1).clip(min=0.0)
    q_tprime = l2norm(q_dprime + w2[:, None] * anchor_s2)
    sim_tprime = pair_sim(q_tprime, d_r)  # 1x -- total = 3x

    sim_out = np.where(stage2_gate[:, None], sim_tprime, sim_after_s1)
    return score_results(rank_to_results(sim_out, q_ids, d_ids, top_k=1000),
                         qrels, k_values=K_VALUES)


# ===========================================================================
# P152 : P147 with gap-weighted rejection magnitude
# ===========================================================================
#
# Lineage: P147 (gen 52, UNIVERSAL at 2x +0.0108/+0.0011).
#
# P147 uses r = clip(<q, noise_dir>, 0) for rejection magnitude.
# P152 modulates this by gap_12: r = clip(<q, noise_dir>, 0) * clip(gap_12, 0).
#
# Rationale: gap_12 measures confidence in top-1 identity. When gap_12
# is large (decisive top-1), the noise direction is well-defined (the
# bottom-100 are clearly anti-relevant), so push HARD. When gap_12 is
# small (ambiguous top-1), the noise floor is less diagnostic, so push
# SOFTLY. This multiplicatively couples the two sign-derived magnitudes.
#
# The pull magnitude w = clip(gap_12, 0) is already gap-weighted (P141);
# this makes the PUSH also gap-weighted, creating symmetric confidence
# scaling on both the pull and push components.
#
# Per-query gate: concentration AND gap > 0 (unchanged from P147).
# Cost: 2x. 0 hyperparams.

@register_program(
    name="P152_p147_with_gap_weighted_rejection",
    motivation=(
        "P147 push+pull (UNIVERSAL at 2x) uses r = clip(<q, noise>, 0) "
        "for push magnitude, independent of gap confidence. P152 couples "
        "push to confidence: r = clip(<q, noise>, 0) * clip(gap_12, 0). "
        "Multiplicative scaling: push hard on decisive queries (large gap, "
        "well-defined noise floor), push softly on ambiguous queries "
        "(small gap, uncertain noise). Creates symmetric confidence "
        "scaling: PULL w = clip(gap, 0) and PUSH r = clip(<q,noise>,0) * "
        "clip(gap, 0). Hypothesis: gap-weighted push avoids over-rejection "
        "on borderline SciFact queries (where gap is small and push "
        "should be gentle), potentially lifting min above P147's +0.0011. "
        "Cost 2x. 0 hyperparams. Embodies Principle 1 (concentration + "
        "gap gate + sign-derived push/pull magnitudes), Principle 2 "
        "(anchor quality applied inversely with confidence modulation). "
        "SUBSTRATE: confidence-symmetric rejection-pull."
    ),
    parent="P147_p141_with_per_query_bottom_rejection",
    hyperparams=0,
    generation=54,
)
def p152_p147_with_gap_weighted_rejection(variant: str, task: str) -> dict:
    queries, corpus, qrels = load_mteb_task(task)
    q_r, d_r, q_ids, d_ids = encode_query_doc(variant, "retrieval", queries, corpus, task)
    q_r = l2norm(q_r)
    d_r = l2norm(d_r)

    sim_r = pair_sim(q_r, d_r)  # 1x
    Nq, Nd = sim_r.shape

    concentrated, _ = _concentration_gate(sim_r)
    top1_pre, gap_12 = _top2_and_gap(sim_r)
    gate = concentrated & (gap_12 > 0)

    # Bottom-100 noise direction
    noise_dir = _bottom_noise_dir(sim_r, d_r)

    # Gap-weighted push: r = clip(<q, noise>, 0) * clip(gap_12, 0)
    noise_align = (q_r * noise_dir).sum(axis=1).clip(min=0.0)
    gap_clipped = np.clip(gap_12, 0, None)
    r_push = noise_align * gap_clipped  # [Nq]

    # Pull magnitude (same as P147): w = clip(gap_12, 0)
    w_pull = gap_clipped  # [Nq]
    d_top1 = d_r[top1_pre]

    # Combined push+pull
    q_combined = l2norm(q_r + w_pull[:, None] * d_top1 - r_push[:, None] * noise_dir)
    sim_combined = pair_sim(q_combined, d_r)  # 1x -- total = 2x

    sim_out = np.where(gate[:, None], sim_combined, sim_r)
    return score_results(rank_to_results(sim_out, q_ids, d_ids, top_k=1000),
                         qrels, k_values=K_VALUES)


# ===========================================================================
# P153 : Disjoint cascade -- P104 on gap_confident, P147 on the rest
# ===========================================================================
#
# Lineage: Composition of P104 (UNIVERSAL at 2x +0.0236) and P147
# (UNIVERSAL at 2x +0.0108).
#
# Key insight: P104 and P147 have DIFFERENT gate-firing populations.
# P104 fires on gap_confident queries (top-2 vs top-2..10 gap sign test).
# P147 fires on concentrated queries with positive gap (concentration +
# gap_12 > 0 test). These overlap but are NOT identical.
#
# P153 applies them DISJOINTLY:
#   - Queries that ARE gap_confident: use P104 (first-sent anchor amp)
#   - Queries that are NOT gap_confident BUT ARE concentrated with
#     positive gap: use P147 (push+pull)
#   - All others: baseline
#
# This is a COVERAGE play: P104 handles the confident queries where
# first-sent anchor precision matters most; P147 handles the remaining
# concentrated-but-less-confident queries where the noise-cleaned
# interpolation adds incremental signal that P104 would leave on
# the table.
#
# Per-query gates (Principle 1): THREE mutually exclusive buckets via
# gap_confident sign test. Each bucket has its own mechanism.
# Cost: 3x. 0 hyperparams.
# The gates are mutually exclusive by construction -- no stability trap.

@register_program(
    name="P153_disjoint_cascade_p104_then_p147",
    motivation=(
        "DISJOINT COVERAGE cascade (gen-53 steer #5). P104 fires on "
        "gap_confident queries (~60-70%); P147 fires on concentrated + "
        "gap > 0 queries (~50-70%). Their OVERLAP is high but not "
        "complete. P153 routes gap_confident queries to P104 (first-sent "
        "amp) and remaining concentrated+gap>0 queries to P147 "
        "(push+pull). Mutually exclusive by construction -- avoids "
        "stability-gate failure mode. Hypothesis: P147 handles the "
        "non-gap_confident tail where first-sent amp has nothing to "
        "anchor on but noise-cleaned interpolation adds signal. Should "
        "increase coverage over either program alone, lifting avg above "
        "both while maintaining universality. Cost 3x. 0 hyperparams. "
        "Embodies Principle 1 (disjoint sign-gate routing), Principle 2 "
        "(best anchor per query confidence tier), Principle 6 (cost on "
        "separate disjoint populations). SUBSTRATE: mutually-exclusive "
        "dual-substrate coverage -- P104 for confident, P147 for "
        "concentrated-but-ambiguous."
    ),
    parent=None,  # composition of P104 + P147
    hyperparams=0,
    generation=54,
)
def p153_disjoint_cascade_p104_then_p147(variant: str, task: str) -> dict:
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

    # Gate computation
    concentrated, _ = _concentration_gate(sim_r)
    top1_pre, gap_12 = _top2_and_gap(sim_r)
    gap_confident_mask, _, _ = _gap_confident(sim_r, k=10)

    # Disjoint routing masks
    use_p104 = gap_confident_mask  # P104 path: gap_confident
    use_p147 = (~gap_confident_mask) & concentrated & (gap_12 > 0)
    # remaining: baseline (sim_r)

    # P104 path: first-sent anchor amp
    anchor_p104 = d_fs[top1_pre]
    w_amp = (q_r * anchor_p104).sum(axis=1).clip(min=0.0)
    q_p104 = l2norm(q_r + w_amp[:, None] * anchor_p104)
    sim_p104 = pair_sim(q_p104, d_r)  # 1x -- total = 2x

    # P147 path: push+pull
    noise_dir = _bottom_noise_dir(sim_r, d_r)
    r_push = (q_r * noise_dir).sum(axis=1).clip(min=0.0)
    w_pull = np.clip(gap_12, 0, None)
    d_top1 = d_r[top1_pre]
    q_p147 = l2norm(q_r + w_pull[:, None] * d_top1 - r_push[:, None] * noise_dir)
    sim_p147 = pair_sim(q_p147, d_r)  # 1x -- total = 3x

    # Compose
    sim_out = sim_r.copy()
    sim_out = np.where(use_p104[:, None], sim_p104, sim_out)
    sim_out = np.where(use_p147[:, None], sim_p147, sim_out)

    return score_results(rank_to_results(sim_out, q_ids, d_ids, top_k=1000),
                         qrels, k_values=K_VALUES)
