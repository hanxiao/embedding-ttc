"""
Generation 57 programs. Continuing NEW SUBSTRATE pivot (post-Han 2026-05-01).

Gen 56 findings:
  P157 pseudo-doc INTERPOLATION: 5/6 positive, nano-Sc = -0.0014. NOT universal,
    but the closest-to-universal pseudo-doc design seen. ArguAna +0.022/+0.025.
    The 1.4bp miss on nano-Sc is from the gap_12 weight overpowering q on
    SciFact claim queries (where pseudo_doc is too similar to q already).
  P158 entropy + mean-center flat-tail: NOT universal (-0.006 small-NF, -0.007
    nano-Sc). CLOSED -- centering removes domain signal along with bias.
  P159 dual-view RANK-SUM consensus: WEAK (avg = -0.0006). CLOSED -- rank-space
    destroys magnitude info. SCORE-space dual view should work better.

Gen 57 designs (3 programs, all 0 hp, all <= 3x):

1. P160 = P157 + centroid-divergence gate. Skip interpolation when q is ALREADY
   close to pseudo_doc centroid (cos(q, pseudo_doc) > batch median = pseudo_doc
   adds no new info, only amplifies q's own signal). Reduces fire rate on
   SciFact (where q is highly aligned with claim-supporting docs already)
   while preserving ArguAna fire rate (where q is far from the diverse
   pro/con centroid). 0 hp -- median is per-batch, embedding-derived.

2. P161 = Dual-view SCORE blend with adaptive sign-detected weight (gen 56
   steer #2). Han direction #3 redux. Per-query: compute sim_baseline and
   sim_centered. If mean-centering INCREASES the gap_12 (concentration
   sharpens), trust centered view; else trust baseline. Final =
   sim_baseline + sign(gap_centered - gap_baseline) * (sim_centered - sim_baseline).
   Sign-derived blend (Principle 1). Cost 2x.

3. P162 = P147 cascade -> pseudo-doc interpolation as stage-2 (gen 56 steer
   #3). The rejection-cleaned q'' from P147 is a better base for centroid
   interpolation because corpus-noise has been projected out. Stage 2
   re-computes top-3 under q'' and interpolates the cleaned q'' with the
   cleaned-top-3 centroid. Cost 3x.

Substrates explored: pseudo-doc interpolation + divergence gate (NEW), dual-view
SCORE blend with sign-adaptive weight (NEW redo of P159), cleaned-then-pseudo-doc
cascade (NEW combination of P147 + P157).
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
    K_VALUES,
)
from .v34 import _concentration_gate
from .v6 import _gap_confident
from .v46 import _top2_and_gap
from .v48 import _bottom_noise_dir


# ===========================================================================
# Helpers
# ===========================================================================

def _gap_from_sim(sim_row_topk: np.ndarray) -> np.ndarray:
    """gap_12 from a sim matrix [Nq, Nd] -- recompute top-2 and return gap."""
    # Caller passes the full sim matrix.
    Nq, Nd = sim_row_topk.shape
    if Nd < 2:
        return np.zeros(Nq, dtype=np.float32)
    top2 = np.partition(-sim_row_topk, kth=1, axis=1)[:, :2]
    top2.sort(axis=1)  # ascending neg -> top2[:,0] = -s_top1, top2[:,1] = -s_top2
    s_top1 = -top2[:, 0]
    s_top2 = -top2[:, 1]
    return s_top1 - s_top2


def _pseudo_doc_topk(sim_r: np.ndarray, d_r: np.ndarray, K: int = 3):
    """Returns gap-weighted centroid of top-K docs, one per query. [Nq, D]."""
    Nq, Nd = sim_r.shape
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
    return pseudo_doc


# ===========================================================================
# P160 : P157 pseudo-doc interpolation + centroid-divergence gate
# ===========================================================================
#
# Lineage: P157 (gen 56, 5/6 positive, nano-Sc = -0.0014). Per gen-56
# steer #1, the sole failure cell is nano-SciFact, where the pseudo_doc
# centroid is TOO SIMILAR to q already (claim queries match short
# claim-supporting docs whose centroid points the same direction as q).
# Interpolating q with pseudo_doc when they're already aligned amplifies
# q's signal AND its noise -- a wasted compute step that net-hurts.
#
# Fix: SECONDARY GATE on cos(q, pseudo_doc). Skip interpolation when this
# cosine is ABOVE the batch median (pseudo_doc redundant); apply only
# when it's BELOW the median (pseudo_doc carries new directional info).
#
# Why this should work per-task:
#   - SciFact: queries are claim-shaped, top-3 docs are claim-supporting,
#     centroid points where q already points -> cos(q, pseudo_doc) HIGH ->
#     SKIP interpolation -> SciFact regression eliminated.
#   - ArguAna: queries are argument-shaped, top-3 docs are diverse pro/con,
#     centroid points to a new direction (rebuttal-space) -> cos(q,
#     pseudo_doc) LOW -> APPLY interpolation -> ArguAna gain preserved.
#   - NFCorpus: medical queries, centroid varies -> per-query routing.
#
# 0 hp: median is per-batch, sign-derived (Principle 1 + 4-spirit).
# Cost 2x (same as P157, same pair_sim count, just stricter gate).

@register_program(
    name="P160_p157_with_centroid_divergence_gate",
    motivation=(
        "P157 (pseudo-doc interpolation) was 5/6 positive but nano-Sc "
        "= -0.0014 because on SciFact claim queries, pseudo_doc is "
        "ALREADY very close to q (top-3 are similar claim-supporting "
        "docs whose centroid points where q points). Interpolating "
        "q with pseudo_doc when they're already aligned amplifies "
        "noise without adding signal. P160 adds a SECONDARY GATE on "
        "cos(q, pseudo_doc): skip interpolation when this cosine is "
        "ABOVE the batch median (centroid redundant); apply only when "
        "BELOW (centroid carries new directional info). This routes "
        "SciFact away from the failure mode while preserving the "
        "ArguAna gain (where q-vs-centroid divergence is high). "
        "0 hp -- median is per-batch, sign-derived. Cost 2x. Embodies "
        "Principle 1 (concentration + gap + divergence sign gate), "
        "Principle 4-spirit (use second view as gate, not score). "
        "SUBSTRATE: pseudo-doc interpolation + per-query divergence "
        "gate, NEW refinement of P157."
    ),
    parent="P157_pseudo_doc_interpolation",
    hyperparams=0,
    generation=57,
)
def p160_p157_with_centroid_divergence_gate(variant: str, task: str) -> dict:
    queries, corpus, qrels = load_mteb_task(task)
    q_r, d_r, q_ids, d_ids = encode_query_doc(variant, "retrieval", queries, corpus, task)

    q_r = l2norm(q_r)
    d_r = l2norm(d_r)

    sim_r = pair_sim(q_r, d_r)  # 1x
    Nq, Nd = sim_r.shape

    concentrated, _ = _concentration_gate(sim_r)
    top1, gap_12 = _top2_and_gap(sim_r)
    base_gate = concentrated & (gap_12 > 0)

    # Pseudo-doc centroid (gap-weighted top-3)
    pseudo_doc = _pseudo_doc_topk(sim_r, d_r, K=3)  # [Nq, D]

    # Divergence gate: cos(q, pseudo_doc) BELOW batch median = centroid
    # carries new direction. Compute on the base-gated subset only so
    # the median reflects the population that would otherwise fire.
    cos_q_pseudo = (q_r * pseudo_doc).sum(axis=1)  # [Nq]
    if base_gate.any():
        cos_med = float(np.median(cos_q_pseudo[base_gate]))
    else:
        cos_med = float(np.median(cos_q_pseudo))
    divergence_pass = cos_q_pseudo < cos_med  # below median = divergent

    gate = base_gate & divergence_pass

    # Interpolation (same as P157)
    w = np.clip(gap_12, 0, None)[:, None]
    q_interp = l2norm(q_r + w * pseudo_doc)
    sim_interp = pair_sim(q_interp, d_r)  # 1x -- total = 2x

    sim_out = np.where(gate[:, None], sim_interp, sim_r)
    return score_results(rank_to_results(sim_out, q_ids, d_ids, top_k=1000),
                         qrels, k_values=K_VALUES)


# ===========================================================================
# P161 : Dual-view SCORE blend with sign-adaptive weight
# ===========================================================================
#
# Lineage: P159 (gen 56, dual-view rank-sum consensus, FAILED avg=-0.0006).
# Per gen-56 steer #2: P159 failed because rank-space loses magnitude
# info. P161 redoes the dual-view idea in SCORE space with an adaptive
# per-query weight derived from sign(concentration improvement).
#
# Mechanism:
#   1. sim_baseline = sim(q, d).
#   2. d_centered = l2norm(d - d_bar) where d_bar = corpus mean.
#   3. sim_centered = sim(q, d_centered).
#   4. Per query, compute gap_baseline and gap_centered (both top-1 minus
#      top-2 from each sim view).
#   5. If gap_centered > gap_baseline (centering SHARPENS the top-1 vs
#      runner-up), trust centered view: blend = sim_baseline + (sim_centered
#      - sim_baseline) = sim_centered. Else: blend = sim_baseline (trust
#      baseline).
#   6. Equivalently: alpha[i] = 1 if gap_centered[i] > gap_baseline[i] else 0.
#      sim_blend = (1 - alpha) * sim_baseline + alpha * sim_centered.
#
# This is a SIGN-DETECTED per-query routing between two views, with the
# routing decision based on which view DESERVES trust on that query.
# The signal is: queries where corpus-mean removal sharpens the top-1
# are queries where the bias direction was NOISE (centered view is
# better). Queries where it flattens are queries where bias direction
# was SIGNAL (baseline is better).
#
# Per-query gate: concentrated AND gap_12 > 0 (only consider queries
# that have a meaningful top-1 to begin with).
# 0 hp. Cost 2x (1 baseline + 1 centered scoring).

@register_program(
    name="P161_dual_view_score_blend_adaptive",
    motivation=(
        "P159 dual-view RANK-SUM consensus failed (avg=-0.0006) because "
        "rank-space destroys magnitude info. P161 redoes the dual-view "
        "idea in SCORE space with sign-adaptive per-query routing: "
        "compute sim_baseline and sim_centered (d - d_bar). Per query, "
        "if mean-centering SHARPENS gap_12 (gap_centered > gap_baseline), "
        "trust centered view; else trust baseline. The sign of the gap "
        "delta tells us whether the corpus-mean direction was NOISE "
        "(removing it sharpens) or SIGNAL (removing it flattens). "
        "Per-query routing on a sign-derived signal (Principle 1). "
        "0 hp. Cost 2x. SUBSTRATE: dual-view score blend with "
        "sign-adaptive weight, NEW (P159 redo in score space)."
    ),
    parent="P159_dual_view_rank_consensus_meancenter",
    hyperparams=0,
    generation=57,
)
def p161_dual_view_score_blend_adaptive(variant: str, task: str) -> dict:
    queries, corpus, qrels = load_mteb_task(task)
    q_r, d_r, q_ids, d_ids = encode_query_doc(variant, "retrieval", queries, corpus, task)

    q_r = l2norm(q_r)
    d_r = l2norm(d_r)

    sim_r = pair_sim(q_r, d_r)  # 1x
    Nq, Nd = sim_r.shape

    concentrated, _ = _concentration_gate(sim_r)
    _, gap_baseline = _top2_and_gap(sim_r)
    gate = concentrated & (gap_baseline > 0)

    # Mean-centered view
    d_bar = d_r.mean(axis=0, keepdims=True)
    d_centered = l2norm(d_r - d_bar)
    sim_centered = pair_sim(q_r, d_centered)  # 1x -- total = 2x

    # Per-query gap under centered view
    _, gap_centered = _top2_and_gap(sim_centered)

    # Sign-adaptive: trust centered iff it sharpens the top-1
    trust_centered = gap_centered > gap_baseline  # [Nq]

    sim_chosen = np.where(trust_centered[:, None], sim_centered, sim_r)
    sim_out = np.where(gate[:, None], sim_chosen, sim_r)

    return score_results(rank_to_results(sim_out, q_ids, d_ids, top_k=1000),
                         qrels, k_values=K_VALUES)


# ===========================================================================
# P162 : P147 (push+pull) -> pseudo-doc interpolation CASCADE
# ===========================================================================
#
# Lineage: P147 (UNIVERSAL at 2x +0.0121/+0.0014) + P157 (5/6 positive
# +0.0097/-0.0014) cascade. Per gen-56 steer #3.
#
# Hypothesis: P147's rejection-cleaned q'' has corpus-noise projected
# out. Computing pseudo_doc on the CLEANED top-3 (under sim(q'', d))
# and interpolating q'' with that cleaned centroid should give a
# stronger ArguAna gain than P157 (because the centroid is now formed
# from less-noisy docs) AND avoid P157's nano-Sc regression (because
# q'' is already a better pivot than q for SciFact).
#
# Mechanism:
#   Stage 1 (P147 push+pull):
#     1. Compute sim_r (1x).
#     2. Compute pull: q' = l2norm(q + clip(gap_12, 0) * d_top1).
#     3. Compute push: noise_dir = mean of bottom-100 docs.
#        push = clip(<q', noise_dir>, 0) * noise_dir.
#     4. q'' = l2norm(q' - push).
#     5. sim_p147 = sim(q'', d) (1x).
#   Stage 2 (pseudo-doc interpolation on cleaned substrate):
#     6. Compute top-3 under sim_p147, gap-weighted centroid -> pseudo_doc_clean.
#     7. w = clip(gap_12_under_sim_p147, 0).
#     8. q_final = l2norm(q'' + w * pseudo_doc_clean).
#     9. sim_final = sim(q_final, d) (1x).
#
# Gate: concentrated AND gap_12_baseline > 0 (admission gate for both
# stages, ensures we only spend cost on confident queries).
#
# 0 hp. Cost 3x (1 baseline + 1 P147 + 1 final pseudo-doc rescore).

@register_program(
    name="P162_p147_then_pseudo_doc_interp_cascade",
    motivation=(
        "P147 (UNIVERSAL +0.0121) + P157 (5/6 +0.0097) cascade. "
        "Stage 1: P147 push+pull gives cleaned q'' with corpus-noise "
        "projected out. Stage 2: compute pseudo_doc centroid on the "
        "CLEANED top-3 (under sim(q'', d)) and interpolate q'' with "
        "this cleaned centroid (gap-weighted). Hypothesis: cleaned "
        "top-3 = less noisy centroid + cleaned q'' = better SciFact "
        "pivot than raw q. Combines P147's universality with P157's "
        "ArguAna ceiling. Per-query gate: concentrated + gap > 0. "
        "0 hp. Cost 3x. Embodies Principle 1 (cascade gates), "
        "Principle 2 (cleaned anchor better than raw), Principle 6 "
        "(cost only on gated queries). SUBSTRATE: cleaned-q + cleaned-"
        "centroid cascade, NEW combination of P147 + P157."
    ),
    parent="P157_pseudo_doc_interpolation",
    hyperparams=0,
    generation=57,
)
def p162_p147_then_pseudo_doc_interp_cascade(variant: str, task: str) -> dict:
    queries, corpus, qrels = load_mteb_task(task)
    q_r, d_r, q_ids, d_ids = encode_query_doc(variant, "retrieval", queries, corpus, task)

    q_r = l2norm(q_r)
    d_r = l2norm(d_r)

    sim_r = pair_sim(q_r, d_r)  # 1x
    Nq, Nd = sim_r.shape

    concentrated, _ = _concentration_gate(sim_r)
    top1, gap_12 = _top2_and_gap(sim_r)
    gate = concentrated & (gap_12 > 0)

    # Stage 1: P147 push+pull
    # Pull: q' = l2norm(q + clip(gap_12, 0) * d_top1)
    w_pull = np.clip(gap_12, 0, None)[:, None]
    d_top1 = d_r[top1]
    q_pull = l2norm(q_r + w_pull * d_top1)

    # Push: project out bottom-100 noise direction
    noise_dir = _bottom_noise_dir(sim_r, d_r)  # [Nq, D]
    push_align = (q_pull * noise_dir).sum(axis=1)
    push_w = np.clip(push_align, 0, None)[:, None]
    q_pp = l2norm(q_pull - push_w * noise_dir)

    sim_pp = pair_sim(q_pp, d_r)  # 1x -- total 2x

    # Stage 2: pseudo-doc on cleaned substrate
    pseudo_doc_clean = _pseudo_doc_topk(sim_pp, d_r, K=3)  # [Nq, D]
    _, gap_pp = _top2_and_gap(sim_pp)
    w_interp = np.clip(gap_pp, 0, None)[:, None]
    q_final = l2norm(q_pp + w_interp * pseudo_doc_clean)

    sim_final = pair_sim(q_final, d_r)  # 1x -- total 3x

    sim_out = np.where(gate[:, None], sim_final, sim_r)
    return score_results(rank_to_results(sim_out, q_ids, d_ids, top_k=1000),
                         qrels, k_values=K_VALUES)
