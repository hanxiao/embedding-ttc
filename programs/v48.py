"""
Generation 53 programs.

Gen 52 outcomes:
- P145 (P143 + stability gate): traded cells, broke small-Sc (+0.0066 ->
  -0.0008). Stability gate conflates noise-swap with improvement-swap.
  Stability-gate cascade axis on P143 lineage CLOSED.
- P146 (per-query router on scalar gap_12): FAILED min -0.0042. SciFact
  queries are HIGH gap AND need P104, but P141 path; routing signal
  was wrong -- gap_12 alone does not distinguish substrate-failure
  modes. Need 2D routing signal.
- P147 (P141 + per-query bottom rejection): NEW UNIVERSAL at 2x. Fixed
  P141's nano-Sc miss (-0.0003 -> +0.0025) by pushing q AWAY from
  per-query bottom-100 noise floor while pulling toward top-1.
  Confirmed Han direction #4 (anchor rejection) is alive.

Gen 53 follows the gen-52 steer:

1. P148 = P147 -> first-sent amp cascade with stability gate. The
   rejection-cleaned q'' from P147 should be a CLEANER substrate for
   stage-2 first-sent amp than P141's pull-only q'. The P145 stability
   conflict (which broke small-Sc) may be MITIGATED here because the
   stage-1 P147 is rejection-cleaned and less likely to swap top-1
   spuriously. Cost 3x.

2. P149 = P147 + concentration AND gap > median gate (the P142 tightening
   trick on the P147 substrate). Hypothesis: tightens to higher avg
   per fired query, raising min on the borderline cells. Cost 2x.

3. P150 = per-query 2D router (Han direction #5 done CORRECTLY): bucket
   queries by JOINT signs of (concentration_strength, gap_12) tertile
   tightened versions, route to {baseline, P104, P147}. The 2D signal
   can distinguish SciFact's HIGH-gap-but-WEAK-concentration profile
   from ArguAna's HIGH-gap-AND-STRONG-concentration profile. Cost 3x.
   0 hp (medians per-batch sign-derived).

All programs:
- 0 hyperparams.
- Cost in [2, 3] x.
- Substrates explored: P147 cascade (P148), P147 tightened gate (P149),
  per-query 2D mode router (P150 -- Han direction #5 corrected).
- Banned archetypes avoided: NO K>=100, NO 4-LoRA, NO multi-round PRF,
  NO ngram pseudo-doc, NO sentence-level max-pool.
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


# Helper: per-query concentration STRENGTH = drop_1 - drop_2.
# Reuses the P102 gate machinery but exposes the strength scalar.
def _concentration_strength(sim_r: np.ndarray):
    """Returns (strength, concentrated_mask, top1_idx).

    strength[i] = (sum_top1..10 - sum_top11..20) - (sum_top11..20 - sum_top21..30)
    concentrated[i] = strength[i] > 0  (== P102's concentration gate)
    """
    Nq, Nd = sim_r.shape
    k30 = min(30, Nd)
    topK_idx = np.argpartition(-sim_r, kth=k30 - 1, axis=1)[:, :k30]
    row = np.arange(Nq)[:, None]
    topK_sorted = topK_idx[row, np.argsort(-sim_r[row, topK_idx], axis=1)]
    topK_sims = sim_r[row, topK_sorted]

    band_1_10 = topK_sims[:, :10].sum(axis=1)
    band_11_20 = topK_sims[:, 10:20].sum(axis=1)
    band_21_30 = topK_sims[:, 20:30].sum(axis=1)
    drop_1 = band_1_10 - band_11_20
    drop_2 = band_11_20 - band_21_30
    strength = drop_1 - drop_2
    concentrated = strength > 0
    return strength, concentrated, topK_sorted[:, 0]


def _bottom_noise_dir(sim_r: np.ndarray, d_r: np.ndarray):
    """l2norm of per-query bottom-100 doc-embedding mean. P147 helper."""
    Nq, Nd = sim_r.shape
    n_bot = min(100, Nd)
    bot_idx = np.argpartition(sim_r, kth=n_bot - 1, axis=1)[:, :n_bot]
    noise_dir = d_r[bot_idx].mean(axis=1)
    return l2norm(noise_dir)


# ===========================================================================
# P148 : P147 (push+pull) -> first-sent amp CASCADE with stability gate
# ===========================================================================
#
# Lineage: P147 (gen 52, NEW UNIVERSAL at 2x +0.0121/+0.0014) cascade
# extension. Following gen-52 steer #1(a): rejection-cleaned q'' is a
# better substrate for stage-2 first-sent amp than P141's pull-only q'
# because the noise direction has been projected out.
#
# Stage-1: P147's combined push+pull
#   noise_dir = l2norm(mean of bottom-100 docs)
#   r = clip(<q, noise_dir>, 0)
#   w = clip(gap_12, 0)
#   q'' = l2norm(q + w*d_top1 - r*noise_dir)
#
# Stage-2: P104-style first-sent anchor amp on q'' using NEW post-rejection
# top-1' from sim(q'', d).
#   anchor = first_sent(d_top1')
#   w2 = clip(<q'', anchor>, 0)
#   q''' = l2norm(q'' + w2 * anchor)
#
# Stability gate (NEW): stage-2 fires only if top1_pre == top1_post (where
# top1_post is post-rejection top-1). This is the P145 stability check
# RE-APPLIED to the P147 substrate. Hypothesis: P145 broke small-Sc
# because P143's pull-only stage-1 changed top-1 capriciously on SciFact;
# but P147's rejection-cleaned stage-1 should preserve top-1 more
# faithfully on stable claim-evidence pairs (the rejection vetoes noise
# swaps). Stability gate becomes a less destructive filter here.
#
# Per-query gates (Principle 1):
#   Stage 1: concentration AND gap > 0
#   Stage 2: stage-1 fired AND post-rejection gap_confident
#                            AND top1_pre == top1_post (stability)
# Cost: 3x. 0 hyperparams.

@register_program(
    name="P148_p147_then_firstsent_cascade_with_stability",
    motivation=(
        "P147 (rejection-cleaned q'' = q + w*d_top1 - r*noise_dir, "
        "NEW UNIVERSAL at 2x +0.0121/+0.0014) extended via cascade: "
        "stage-2 first-sent anchor amp on q'' (P104 substrate) gated by "
        "top-1 stability (top1_pre == top1_post). Hypothesis (gen-52 "
        "steer #1a): rejection-cleaned q'' is a CLEANER stage-1 than "
        "P143's pull-only q' -- the explicit noise rejection should "
        "PRESERVE the top-1 identity on legitimate matches and only "
        "swap on cases where the noise rejection itself surfaced a "
        "different doc. The stability gate (which broke small-Sc on "
        "P145) becomes useful here because P147's stage-1 already "
        "filters bad swaps. Should compound P147's universal floor "
        "with P143-style ArguAna lift while avoiding the small-Sc "
        "regression. Cost 3x. 0 hyperparams. Embodies Principle 1 "
        "(THREE gates: concentration+gap, post-cascade gap_confident, "
        "stability), Principle 2 (sharpest anchor at each stage -- "
        "rejection-cleaned doc top-1 then its first-sent), Principle 6 "
        "(cost only on confirmed-stable cascades). NEW SUBSTRATE: "
        "anchor-rejection cleaned base for first-sent amp."
    ),
    parent="P147_p141_with_per_query_bottom_rejection",
    hyperparams=0,
    generation=53,
)
def p148_p147_then_firstsent_cascade_with_stability(variant: str, task: str) -> dict:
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

    # Apply stage-1 conditionally on gate
    sim_after_s1 = np.where(stage1_gate[:, None], sim_dprime, sim_r)

    # Stability gate: post-rejection top-1 must equal pre top-1
    confident_s2, top1_post, _ = _gap_confident(sim_after_s1, k=10)
    stability = (top1_pre == top1_post)
    stage2_gate = stage1_gate & confident_s2 & stability

    # Stage 2: first-sent amp on q_dprime using top1_post (== top1_pre when stable)
    anchor_s2 = d_fs[top1_post]
    w2 = (q_dprime * anchor_s2).sum(axis=1).clip(min=0.0)
    q_tprime = l2norm(q_dprime + w2[:, None] * anchor_s2)
    sim_tprime = pair_sim(q_tprime, d_r)  # 1x -- total = 3x

    sim_out = np.where(stage2_gate[:, None], sim_tprime, sim_after_s1)
    return score_results(rank_to_results(sim_out, q_ids, d_ids, top_k=1000),
                         qrels, k_values=K_VALUES)


# ===========================================================================
# P149 : P147 with concentration AND gap > median(gap) tightened gate
# ===========================================================================
#
# Lineage: P147 (gen 52, NEW UNIVERSAL at 2x). Tightening the gate via
# the P142 trick (sign-derived per-batch median gap split) on the P147
# substrate. Following gen-52 steer #1(b).
#
# P147 fires its push+pull on every concentrated query with positive
# gap. P149 restricts firing to the TOP HALF of gap_12 over concentrated
# queries (gap_12 > median(gap_12 | concentrated)). Sign-derived
# per-batch threshold (no magic number).
#
# Hypothesis: P147 already gets a positive min (+0.0014); tightening to
# only HIGH-gap queries should boost min further (the avg may drop
# slightly because fewer queries fire) -- a min-frontier candidate at
# 2x cost where P32 currently owns +0.0019.
#
# Per-query gate: concentration AND gap_12 > median(gap_12 | concentrated).
# Same push+pull machinery as P147. Cost 2x. 0 hyperparams.

@register_program(
    name="P149_p147_concentration_AND_gap_above_median",
    motivation=(
        "P147 substrate (NEW UNIVERSAL at 2x +0.0121/+0.0014) with the "
        "P142 tightening trick: gate fires only when concentration AND "
        "gap_12 > median(gap_12 | concentrated). Median is per-batch "
        "sign-derived quantile (no hyperparam). Hypothesis (gen-52 "
        "steer #1b): tighter firing on TOP HALF of confident queries "
        "should boost min above P147's +0.0014 toward P32's 2x min "
        "frontier (+0.0019). Cost 2x. The push+pull mechanism is "
        "unchanged from P147; only the gate is more selective. 0 "
        "hyperparams. Embodies Principle 1 (concentration + gap-median "
        "double sign gate), Principle 2 (anchor quality applied "
        "INVERSELY via bottom-100 noise direction), Principle 6 (cost "
        "only on tightened-confidence queries). NEW SUBSTRATE refinement: "
        "rejection-pull substrate at min-frontier-tightened gate."
    ),
    parent="P147_p141_with_per_query_bottom_rejection",
    hyperparams=0,
    generation=53,
)
def p149_p147_concentration_AND_gap_above_median(variant: str, task: str) -> dict:
    queries, corpus, qrels = load_mteb_task(task)
    q_r, d_r, q_ids, d_ids = encode_query_doc(variant, "retrieval", queries, corpus, task)
    q_r = l2norm(q_r)
    d_r = l2norm(d_r)

    sim_r = pair_sim(q_r, d_r)  # 1x
    Nq, Nd = sim_r.shape

    concentrated, _ = _concentration_gate(sim_r)
    top1_pre, gap_12 = _top2_and_gap(sim_r)

    # Sign-derived median over concentrated queries
    conc_gaps = gap_12[concentrated]
    if conc_gaps.size >= 2:
        gap_median = float(np.median(conc_gaps))
    else:
        gap_median = float(np.median(gap_12))

    gate = concentrated & (gap_12 > gap_median)

    # Same push+pull mechanism as P147
    noise_dir = _bottom_noise_dir(sim_r, d_r)
    r_push = (q_r * noise_dir).sum(axis=1).clip(min=0.0)
    w_pull = np.clip(gap_12, 0, None)
    d_top1 = d_r[top1_pre]
    q_combined = l2norm(q_r + w_pull[:, None] * d_top1 - r_push[:, None] * noise_dir)
    sim_combined = pair_sim(q_combined, d_r)  # 1x -- total = 2x

    sim_out = np.where(gate[:, None], sim_combined, sim_r)
    return score_results(rank_to_results(sim_out, q_ids, d_ids, top_k=1000),
                         qrels, k_values=K_VALUES)


# ===========================================================================
# P150 : Per-query 2D mode router (concentration_strength, gap_12)
# ===========================================================================
#
# Lineage: P146 (gen 52, FAILED -- scalar gap_12 routing) FIXED with a
# 2D feature. Following gen-52 steer #2: SciFact queries are NOT
# distinguished by gap_12 alone (they have HIGH gap from claim-evidence
# sharpness). They ARE distinguished by JOINT (concentration_strength,
# gap_12) -- SciFact has SHARP top-1 but weaker tail decay (only top
# evidence-doc concentrated, not a broad cluster), while ArguAna has
# both a sharp top-1 AND strong tail decay (clear pro/con structure
# spreads top-K). NFCorpus is similar to ArguAna.
#
# Routing signal: 2D joint sign over (strong_conc, high_gap), where
# both thresholds are per-batch sign-derived medians (no magic numbers):
#   strong_conc[i] = strength[i] > median(strength | concentrated)
#   high_gap[i]    = gap_12[i]  > median(gap_12  | concentrated)
#
# Routing rule (4 quadrants over concentrated queries, plus baseline):
#   strong_conc   AND high_gap     -> P147 (full push+pull; ArguAna shape)
#   strong_conc   AND NOT high_gap -> P104 (text precision; less decisive)
#   NOT strong_conc AND high_gap   -> P104 (sharp top-1 only; SciFact shape)
#   NOT strong_conc AND NOT high_gap -> baseline (weak signal both axes)
#   NOT concentrated -> baseline
#
# Hypothesis: SciFact queries land in (NOT strong_conc, high_gap) and get
# routed to P104 (text-anchor precision). ArguAna queries land in
# (strong_conc, high_gap) and get the full P147 substrate. Avoids P146's
# failure mode where SciFact got sent to P141.
#
# Cost: 3x (1x baseline + 1x P147 + 1x P104). 0 hyperparams.

@register_program(
    name="P150_per_query_2d_router_p147_p104",
    motivation=(
        "Per-query 2D mode router (Han direction #5 done CORRECTLY). "
        "P146 FAILED with scalar gap_12 routing because SciFact queries "
        "are HIGH gap (sharp claim) but get routed to P141, where "
        "P141 fails. Gen-52 steer #2 prescribes the fix: JOINT signs of "
        "(concentration_strength, gap_12) tertile-bucketed via per-batch "
        "median sign splits. SciFact: HIGH gap + WEAK concentration "
        "(sharp top-1 only, no broad cluster) -> route to P104. "
        "ArguAna: HIGH gap + STRONG concentration -> route to P147 "
        "(full push+pull). NFCorpus: same as ArguAna. Per-query 4-quadrant "
        "router uses sign-derived medians on both axes (no magic). Cost "
        "3x: 1x baseline + 1x P147 path + 1x P104 path. 0 hyperparams. "
        "Embodies Principle 1 (2D sign-gate routing), Principle 2 "
        "(best substrate per query type), Principle 4 (uses P147 + P104 "
        "as gated paths, not LoRAs), Principle 6 (cost only on routed "
        "paths). NEW SUBSTRATE: 2D per-query MODE-DETECTION over two "
        "universal sub-substrates."
    ),
    parent=None,  # combines P147 + P104 via novel 2D routing
    hyperparams=0,
    generation=53,
)
def p150_per_query_2d_router_p147_p104(variant: str, task: str) -> dict:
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

    strength, concentrated, _ = _concentration_strength(sim_r)
    top1_pre, gap_12 = _top2_and_gap(sim_r)

    # Per-batch sign-derived medians over concentrated queries
    conc_strengths = strength[concentrated]
    conc_gaps = gap_12[concentrated]
    if conc_strengths.size >= 2:
        s_median = float(np.median(conc_strengths))
    else:
        s_median = float(np.median(strength))
    if conc_gaps.size >= 2:
        g_median = float(np.median(conc_gaps))
    else:
        g_median = float(np.median(gap_12))

    strong_conc = strength > s_median
    high_gap = gap_12 > g_median

    # Routing masks (mutually exclusive partition over concentrated queries)
    use_p147 = concentrated & strong_conc & high_gap
    use_p104 = concentrated & ((strong_conc & ~high_gap) | (~strong_conc & high_gap))
    # weak-weak concentrated and not-concentrated keep baseline (sim_r)

    # P147 path: push+pull
    noise_dir = _bottom_noise_dir(sim_r, d_r)
    r_push = (q_r * noise_dir).sum(axis=1).clip(min=0.0)
    w_pull = np.clip(gap_12, 0, None)
    d_top1 = d_r[top1_pre]
    q_p147 = l2norm(q_r + w_pull[:, None] * d_top1 - r_push[:, None] * noise_dir)
    sim_p147 = pair_sim(q_p147, d_r)  # 1x -- total = 2x

    # P104 path: first-sent anchor amp
    anchor = d_fs[top1_pre]
    w_amp = (q_r * anchor).sum(axis=1).clip(min=0.0)
    q_p104 = l2norm(q_r + w_amp[:, None] * anchor)
    sim_p104 = pair_sim(q_p104, d_r)  # 1x -- total = 3x

    sim_out = sim_r.copy()
    sim_out = np.where(use_p147[:, None], sim_p147, sim_out)
    sim_out = np.where(use_p104[:, None], sim_p104, sim_out)

    return score_results(rank_to_results(sim_out, q_ids, d_ids, top_k=1000),
                         qrels, k_values=K_VALUES)
