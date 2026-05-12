"""
Generation 63 programs. Following gen-62 steer (#2/#3/#4) on Han's
2026-05-01 NEW DIRECTION list. All NEW SUBSTRATES, all <= 3x cost
ceiling, all 0 hp, none violating banned archetypes.

Gen 62 results recap (from PROGRAM_LOG gen 62):
  P176 (q-proj rank-5 + stab): NOT universal (small-Sc -0.0012). Rank-5
    extension lifted small-NF +0.0185 vs P174 +0.0064 but broke small-Sc.
    Rank-K is a per-task tradeoff axis, not a uniform-lift parameter.
  P179 (q noise rejection PURE form, Direction #4): CATASTROPHIC NEUTRAL
    (avg -0.0008). Mathematically vacuous on l2-normed q. Direction #4
    standalone CLOSED.
  P181 (P104 -> P179 cascade): nano-Sc -0.0003 just under 0; not
    universal. Pareto-dominated by P148 at same 3x cost. Cascade with
    P179 dead.

Gen 62 steer #2/#3/#4 priorities for gen 63:
  #2 ADAPTIVE-RANK Direction #1 q-projection (per-query K from
     embedding-derived signal, not a fixed K=3 or K=5). Heterogeneous
     K may unify P164's small-Sc safety with P176's NFCorpus lift.
  #3 HAN DIRECTION #6 (corpus prior subtraction on DOC side) PURE
     PROJECTION-OUT form. Different from P154 mean-centering: instead
     of d - alpha*d_bar (subtraction), the projection-out form is
     d' = l2norm(d - <d, d_bar>*d_bar). Per-query stability gate
     mitigates the known NFCorpus risk.
  #4 HAN DIRECTION #7 (cross-encoding via embedding interaction).
     score = sim_r + lambda * sim_int where sim_int[q,d] is the
     interaction term cos(q+d, c[q]) and c[q] is the gap-weighted
     top-3 centroid. lambda is sign-detected from per-batch
     correlation between sim_int and gap_12 -- 0 hp embedding-
     derived global lambda in {-1, +1}.

Gen 63 designs (3 programs):

1. P182 = ADAPTIVE-RANK Q-PROJECTION + STABILITY GATE.
   Per-query K* = number of basis vectors with positive q-projection
   coefficient (sign-derived rank, 0 magic constants). Project q only
   onto these K* dims of top-5 basis. Stability-gated for safety.
   Cost 2x. SUBSTRATE: q-side adaptive-rank subspace projection
   (NEW; first per-query K selection, sign-only rank).

2. P183 = DOC-SIDE CORPUS PRIOR PROJECTION-OUT + STABILITY GATE.
   Precompute d_bar = l2norm(mean of all d in corpus). Replace each
   d with d' = l2norm(d - <d, d_bar>*d_bar). PROJECTION-OUT, not
   subtraction (different from P154 d - alpha*d_bar). Per-query gate:
   concentrated AND gap > 0 AND top1(sim_d') == top1_baseline. Cost
   2x. SUBSTRATE: doc-side corpus-prior projection-out (NEW; first
   pure form of Direction #6; opens or closes the doc-side prior axis).

3. P184 = QD INTERACTION CENTROID SCORE (Direction #7 PURE FORM).
   sim_int[q,d] = ((q + d) . c[q]) / |q + d| where c[q] = gap-weighted
   top-3 centroid (P157 helper). lambda = sign-detected from per-batch
   correlation between sim_int and sim_r over admitted queries. Final
   score = sim_r + lambda * sim_int. Stability-gated. Cost 2x.
   SUBSTRATE: query-doc additive interaction term against top-K
   centroid, sign-detected lambda (NEW; first pure form of Direction
   #7; never previously tried as a frontier candidate).

All 0 hp, all stability-gated (Principle 1, identity-equality), all
<= 6x cost ceiling.

Banned archetype check:
- No K>=100 anti-amp consensus (max K is 5 for basis).
- No 4+ LoRA fusion (single retrieval LoRA only).
- No PRF beyond 3 iters (no iteration at all here).
- No ngram pseudo-doc / corpus-cluster centroid (top-K centroid is
  per-query, not corpus-level).
- No sentence-level max-pool.

Principles cited:
  P182: Principle 1 (per-query identity stability gate, sign-derived
        rank), Principle 6 (cost only on stable cases).
  P183: Principle 1 (per-query identity stability gate), Principle 6.
  P184: Principle 1 (per-query stability + per-batch sign-detected
        lambda), Principle 4-spirit (centroid as gating reference,
        not score), Principle 6.
"""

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
from .v46 import _top2_and_gap
from .v52 import _pseudo_doc_topk
from .v53 import _topk_orthonormal_basis


# ===========================================================================
# P182 : adaptive-rank q-projection + stability gate
# ===========================================================================
#
# Direction #1 (q-side rewrites) refinement per gen-62 steer #2.
# P164 (rank-3) was 5/6 positive; P176 (rank-5) lifted small-NF +0.0121
# but broke small-Sc -0.0012 -- rank K is a per-task tradeoff axis,
# not a free lift. Hypothesis: the OPTIMAL K differs per query.
# Some queries are well-explained by 2 dims; others need 4-5. Use a
# sign-derived per-query K* and project q only onto those K* dims.
#
# Per-query K* selection (sign-derived, 0 magic constants):
#   coefs[q,k] = <q, basis[q,k]> for k=1..5
#   K*[q] = number of basis vectors with POSITIVE q-projection coef
#           = sum_k 1[coefs[q,k] > 0]
#   This counts how many of the top-5 basis directions q is positively
#   aligned with. A query strongly aligned with all top-5 has K*=5;
#   a query orthogonal to most top docs has K*=1 or 0.
#
# Projection: q_proj = sum_k 1[coefs[q,k] > 0] * coefs[q,k] * basis[q,k]
#   (only positive-coef terms contribute; negative-coef dims are
#    treated as noise and discarded).
#
# Per-query gate (Principle 1):
#   concentrated AND gap_12 > 0 AND K*[q] >= 1 AND top1_proj == top1_baseline
#
# 0 hp. Cost 2x.

@register_program(
    name="P182_q_proj_adaptive_rank_with_stability",
    motivation=(
        "Han Direction #1 (q-side rewrites) per-query adaptive rank "
        "per gen-62 steer #2. P164 (rank-3) 5/6 positive; P176 "
        "(rank-5) lifted NF but broke small-Sc -- K is a per-task "
        "tradeoff axis. P182 picks K* per query from sign-derived "
        "signal: K*[q] = count of basis vectors with POSITIVE q-"
        "projection coefficient over top-5 basis. Projects q only "
        "onto positive-coef dims. NO magic threshold, NO fixed K. "
        "Per-query gate: concentrated AND gap_12 > 0 AND K* >= 1 "
        "AND top1_proj == top1_baseline. 0 hp. Cost 2x. Embodies "
        "Principle 1 (sign-derived per-query rank + identity gate), "
        "Principle 6 (cost only on stable cases). SUBSTRATE: q-side "
        "adaptive-rank subspace projection (NEW; first per-query K "
        "selection driven purely by coefficient signs)."
    ),
    parent="P176_q_proj_rank5_with_stability",
    hyperparams=0,
    generation=63,
)
def p182_q_proj_adaptive_rank_with_stability(variant: str, task: str) -> dict:
    queries, corpus, qrels = load_mteb_task(task)
    q_r, d_r, q_ids, d_ids = encode_query_doc(variant, "retrieval", queries, corpus, task)

    q_r = l2norm(q_r)
    d_r = l2norm(d_r)

    sim_r = pair_sim(q_r, d_r)  # 1x
    Nq, Nd = sim_r.shape

    concentrated, _ = _concentration_gate(sim_r)
    top1_baseline, gap_baseline = _top2_and_gap(sim_r)
    base_gate = concentrated & (gap_baseline > 0)

    # Top-5 orthonormal basis (max K)
    basis = _topk_orthonormal_basis(sim_r, d_r, K=5)  # [Nq, 5, D]

    # Per-query coefficients
    coefs = np.einsum("nd,nkd->nk", q_r, basis)  # [Nq, 5]

    # Sign-derived per-query K*: count of positive coefficients
    pos_mask = (coefs > 0).astype(coefs.dtype)  # [Nq, 5]
    Kstar = pos_mask.sum(axis=1)  # [Nq]

    # Adaptive projection: only positive-coef dims contribute
    # q_proj[q,d] = sum_k pos_mask[q,k] * coefs[q,k] * basis[q,k,d]
    weighted_coefs = coefs * pos_mask  # [Nq, 5]
    q_proj_raw = np.einsum("nk,nkd->nd", weighted_coefs, basis)  # [Nq, D]

    # Avoid div-by-zero for queries with K*=0 (all coefs <=0)
    q_proj = l2norm(q_proj_raw)

    sim_proj = pair_sim(q_proj, d_r)  # 1x -- total 2x

    # Identity stability gate
    top1_proj = np.argmax(sim_proj, axis=1)
    stable = top1_proj == top1_baseline

    gate = base_gate & (Kstar >= 1) & stable
    sim_out = np.where(gate[:, None], sim_proj, sim_r)
    return score_results(rank_to_results(sim_out, q_ids, d_ids, top_k=1000),
                         qrels, k_values=K_VALUES)


# ===========================================================================
# P183 : doc-side corpus prior PROJECTION-OUT + stability gate
# ===========================================================================
#
# Han Direction #6 (corpus prior subtraction on DOC side) PURE
# PROJECTION-OUT form per gen-62 steer #3. P136/P154/P158/P161 all
# tried mean-centering (d - alpha*d_bar, q - alpha*q_bar) and CLOSED
# on NFCorpus. The PROJECTION-OUT form is mathematically distinct:
#
#   subtraction:   d' = d - alpha*d_bar       (alpha in [0,1] reduces magnitude)
#   projection:    d' = d - <d, d_bar>*d_bar  (removes ONLY the d_bar-aligned component)
#
# Projection-out preserves d's orthogonal-to-prior content fully,
# while subtraction shrinks d uniformly. The latter is what broke
# NFCorpus (medical corpus has strong domain prior that IS relevance);
# the former leaves the orthogonal signal intact and only removes the
# prior-aligned bias.
#
# Per-query stability gate is critical for NFCorpus safety: only fire
# the doc-prior-removed scoring when top1_d' == top1_baseline (the
# prior-removed view AGREES with baseline on top-1). On NFCorpus
# medical queries where prior IS relevance, the agreement gate will
# fail and we fall back to baseline -- mitigating the gen-58 closure.
#
# Per-query gate (Principle 1):
#   concentrated AND gap_12 > 0 AND top1_d' == top1_baseline
#
# 0 hp. Cost 2x.

@register_program(
    name="P183_doc_corpus_prior_projection_out",
    motivation=(
        "Han Direction #6 (corpus prior subtraction on DOC side) "
        "PURE PROJECTION-OUT form per gen-62 steer #3. P136/P154/"
        "P158/P161 all tried mean-centering (subtraction d - "
        "alpha*d_bar) and CLOSED on NFCorpus. Projection-out is "
        "mathematically distinct: d' = l2norm(d - <d, d_bar>*d_bar) "
        "removes ONLY the d_bar-aligned component, preserving "
        "orthogonal content fully. Per-query stability gate "
        "(top1_d' == top1_baseline) mitigates the known NFCorpus "
        "risk by falling back when prior IS relevance signal. 0 hp. "
        "Cost 2x. Embodies Principle 1 (per-query identity "
        "equality gate, sign-derived), Principle 6 (cost only on "
        "stable cases). SUBSTRATE: doc-side corpus-prior projection-"
        "out (NEW; first pure form of Direction #6 -- opens or "
        "closes the doc-side prior axis)."
    ),
    parent=None,
    hyperparams=0,
    generation=63,
)
def p183_doc_corpus_prior_projection_out(variant: str, task: str) -> dict:
    queries, corpus, qrels = load_mteb_task(task)
    q_r, d_r, q_ids, d_ids = encode_query_doc(variant, "retrieval", queries, corpus, task)

    q_r = l2norm(q_r)
    d_r = l2norm(d_r)

    sim_r = pair_sim(q_r, d_r)  # 1x
    Nq, Nd = sim_r.shape

    concentrated, _ = _concentration_gate(sim_r)
    top1_baseline, gap_baseline = _top2_and_gap(sim_r)
    base_gate = concentrated & (gap_baseline > 0)

    # Corpus prior direction (one-time precompute over all docs)
    d_bar_raw = d_r.mean(axis=0, keepdims=True)  # [1, D]
    d_bar = l2norm(d_bar_raw)  # [1, D]

    # Doc-side projection-OUT (not subtraction):
    # coefs[d] = <d, d_bar>  -> d' = d - coefs[d] * d_bar
    coefs_d = (d_r * d_bar).sum(axis=1, keepdims=True)  # [Nd, 1]
    d_clean_raw = d_r - coefs_d * d_bar  # [Nd, D]
    d_clean = l2norm(d_clean_raw)

    sim_clean = pair_sim(q_r, d_clean)  # 1x -- total 2x

    # Identity stability gate: prior-removed view must agree with baseline
    top1_clean = np.argmax(sim_clean, axis=1)
    stable = top1_clean == top1_baseline

    gate = base_gate & stable
    sim_out = np.where(gate[:, None], sim_clean, sim_r)
    return score_results(rank_to_results(sim_out, q_ids, d_ids, top_k=1000),
                         qrels, k_values=K_VALUES)


# ===========================================================================
# P184 : qd interaction centroid score (Direction #7 PURE form)
# ===========================================================================
#
# Han Direction #7 from the 2026-05-01 NEW DIRECTION list:
# "Cross-encoding via embedding interaction: instead of dot product,
#  score = cos(q,d) + lambda*cos(q+d, d_centroid_topK) where lambda
#  is sign-detected. Cost 2-3x."
#
# This is the FIRST pure form attempt. Mechanism:
#   - c[q] = gap-weighted top-3 centroid (P157 helper, reused)
#   - sim_int[q,d] = (q + d) . c[q] / |q + d|
#                  = (q.c[q] + d.c[q]) / sqrt(2 + 2*sim_r[q,d])
#   - lambda = sign-detected per-batch from correlation between
#     sim_int and sim_r over the admitted query subset:
#     lambda = +1 if mean per-query Pearson(sim_int, sim_r) > 0
#              over admitted queries; else -1.
#   - Final score = sim_r + lambda * sim_int, gated by stability.
#
# Why this is NEW vs prior centroid programs:
#   - P157 added the centroid INTO q (q' = q + alpha*c).
#   - P163 SUBTRACTED c-aligned component from q.
#   - P184 keeps q untouched and adds an INTERACTION term that depends
#     on BOTH q and d jointly (via the (q+d) sum). This is the only
#     way to use centroid as a per-pair cross-term, not a per-query
#     query enhancement. Mechanistically distinct from PRF or prior
#     subtraction.
#
# Per-query gate (Principle 1):
#   concentrated AND gap_12 > 0 AND top1(sim_out) == top1_baseline
#
# Per-batch lambda detection (sign-only, 0 magic constants):
#   For each admitted q, compute Pearson correlation of sim_int[q,:]
#   and sim_r[q,:] across all docs. Take the per-batch median sign.
#   If median sign > 0, lambda = +1; else lambda = -1.
#
# 0 hp. Cost 2x.

@register_program(
    name="P184_qd_interaction_centroid_score",
    motivation=(
        "Han Direction #7 (cross-encoding via embedding interaction) "
        "PURE FORM, first attempt per gen-62 steer #4. score = sim_r "
        "+ lambda * sim_int where sim_int[q,d] = (q+d).c[q]/|q+d|, "
        "c[q] = gap-weighted top-3 centroid. lambda sign-detected "
        "from per-batch median sign of Pearson(sim_int, sim_r) "
        "across admitted queries. STRUCTURALLY NEW: keeps q and d "
        "untouched, uses the CROSS-PAIR sum (q+d) against centroid as "
        "a context-consistency term -- distinct from PRF (q + c) and "
        "prior subtraction (d - c). Per-query gate: concentrated AND "
        "gap_12 > 0 AND top1(sim_out) == top1_baseline. 0 hp. Cost "
        "2x. Embodies Principle 1 (stability + sign-detected lambda), "
        "Principle 4-spirit (centroid as gating reference, not score "
        "fusion), Principle 6. SUBSTRATE: query-doc additive "
        "interaction against top-K centroid with sign-detected lambda "
        "(NEW; first frontier-candidate Direction #7)."
    ),
    parent=None,
    hyperparams=0,
    generation=63,
)
def p184_qd_interaction_centroid_score(variant: str, task: str) -> dict:
    queries, corpus, qrels = load_mteb_task(task)
    q_r, d_r, q_ids, d_ids = encode_query_doc(variant, "retrieval", queries, corpus, task)

    q_r = l2norm(q_r)
    d_r = l2norm(d_r)

    sim_r = pair_sim(q_r, d_r)  # 1x
    Nq, Nd = sim_r.shape

    concentrated, _ = _concentration_gate(sim_r)
    top1_baseline, gap_baseline = _top2_and_gap(sim_r)
    base_gate = concentrated & (gap_baseline > 0)

    # Per-query gap-weighted top-3 centroid
    c = _pseudo_doc_topk(sim_r, d_r, K=3)  # [Nq, D], l2-normed

    # Cross-pair interaction term:
    #   sim_int[q,d] = (q.c[q] + d.c[q]) / sqrt(2 + 2*sim_r[q,d])
    q_dot_c = (q_r * c).sum(axis=1, keepdims=True)  # [Nq, 1]
    d_dot_c = pair_sim(c, d_r)  # [Nq, Nd]  -- 1x, total 2x
    numer = q_dot_c + d_dot_c  # [Nq, Nd], broadcast
    denom_sq = np.clip(2.0 + 2.0 * sim_r, a_min=1e-12, a_max=None)
    denom = np.sqrt(denom_sq)
    sim_int = numer / denom  # [Nq, Nd]

    # Per-batch sign-detected lambda (from admitted queries only)
    # Per-query Pearson correlation of sim_int and sim_r across docs.
    # Center each row, then dot-product / (norm * norm).
    if base_gate.any():
        adm_idx = np.where(base_gate)[0]
        a = sim_int[adm_idx]  # [Na, Nd]
        b = sim_r[adm_idx]
        a_c = a - a.mean(axis=1, keepdims=True)
        b_c = b - b.mean(axis=1, keepdims=True)
        num = (a_c * b_c).sum(axis=1)
        den_a = np.linalg.norm(a_c, axis=1)
        den_b = np.linalg.norm(b_c, axis=1)
        den = den_a * den_b
        valid = den > 1e-12
        if valid.any():
            corr = np.where(valid, num / np.where(valid, den, 1.0), 0.0)
            median_sign = float(np.median(corr[valid]))
            lam = 1.0 if median_sign >= 0.0 else -1.0
        else:
            lam = 1.0
    else:
        lam = 1.0

    sim_combined = sim_r + lam * sim_int  # [Nq, Nd]

    # Identity stability gate: top-1 must be preserved
    top1_combined = np.argmax(sim_combined, axis=1)
    stable = top1_combined == top1_baseline

    gate = base_gate & stable
    sim_out = np.where(gate[:, None], sim_combined, sim_r)
    return score_results(rank_to_results(sim_out, q_ids, d_ids, top_k=1000),
                         qrels, k_values=K_VALUES)
