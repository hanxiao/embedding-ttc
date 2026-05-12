"""
Generation 64 programs. Following gen-63 steer (#1/#1/#2) -- micro-fix
P182 (5/6 positive, blocked by small-Sc -0.0006) and P184 (5/6 positive,
blocked by small-Sc -0.0043) for SciFact safety. All NEW substrate
variants under the cost-6x ceiling, all 0 hp, none violating banned
archetypes.

Gen 63 results recap (from PROGRAM_LOG gen 63):
  P182 (q-proj adaptive-rank + stab): 5/6 positive, small-Sc -0.0006.
    avg +0.0235 TIES P104 at same 2x cost. Adaptive K* (count of
    positive coefs over top-5 basis) is the strongest Direction-#1
    result EVER. Blocked by 1-2 destructive small-SciFact admissions.
  P183 (doc corpus prior projection-out): catastrophic (NF/Ar all
    negative). Direction #6 fully CLOSED in both subtraction (P154)
    and projection-out (P183) forms.
  P184 (qd interaction centroid): 5/6 positive, small-Sc -0.0043.
    Direction #7 OPENS but inherits q-projection-family SciFact
    fragility -- top-3 SciFact reorderings are slightly destructive.

Gen 63 steer #1 + #2 priorities for gen 64:
  - P185: P182 + tighter rank floor K* >= 2 (single-positive-coef
    is essentially rank-1, P166 catastrophic on SciFact, so K*=1
    queries are the most likely destructive admissions). 0 hp. Cost 2x.
  - P186: P182 + top-2 stability gate (top1_proj == top1_baseline AND
    top2_proj == top2_baseline). SciFact destructive cases involve
    top-2 swaps under projection (already evidenced in P172 design
    notes). 0 hp. Cost 2x.
  - P187: P184 + top-2 stability gate. Same SciFact-safety mechanism
    applied to Direction #7 substrate. 0 hp. Cost 2x.

If P185 OR P186 lands all-6-positive, P182-derivative becomes the
new 2x universal at avg +0.0235 (TIES P104 at same cost; potentially
better min). If P187 lands all-positive, Direction #7 OPENS as a
new universal substrate.

All 3 programs are micro-refinements of existing 5/6-positive
near-champions; the substrate is NEW (adaptive-rank q-projection
with tighter gates; qd-interaction with tighter gates) and not on
any frontier program.

Banned archetype check:
- No K>=100 anti-amp consensus (max K is 5 for basis).
- No 4+ LoRA fusion (single retrieval LoRA only).
- No PRF beyond 3 iters (no iteration at all here).
- No ngram pseudo-doc / corpus-cluster centroid (top-K centroid is
  per-query, not corpus-level).
- No sentence-level max-pool.

Principles cited:
  P185: Principle 1 (sign-derived per-query rank with tighter floor +
        identity stability), Principle 6 (cost only on stable cases).
  P186: Principle 1 (sign-derived per-query rank + top-2 identity
        stability double-gate), Principle 6.
  P187: Principle 1 (per-query top-2 stability + per-batch sign-
        detected lambda), Principle 4-spirit (centroid as gating
        reference, not score), Principle 6.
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


def _top12_indices(sim: np.ndarray):
    """Return (top1_idx, top2_idx) per row of sim, sorted by descending sim."""
    # Use argpartition to get top-2 efficiently then sort within those 2.
    Nq, Nd = sim.shape
    K = min(2, Nd)
    top2_part = np.argpartition(-sim, kth=K - 1, axis=1)[:, :K]
    row = np.arange(Nq)[:, None]
    order = np.argsort(-sim[row, top2_part], axis=1)
    top2_sorted = top2_part[row, order]
    return top2_sorted[:, 0], top2_sorted[:, 1]


# ===========================================================================
# P185 : P182 with K* >= 2 (tighter rank floor)
# ===========================================================================
#
# P182 was 5/6 positive, blocked by small-SciFact -0.0006. The adaptive
# K* = count of basis vectors with positive q-projection coef. P166
# (rank-1 q-projection onto top-1 doc) was CLOSED on SciFact -- the
# destructive admissions were the K*=1 queries (essentially rank-1
# projection). By raising the floor to K* >= 2, we exclude exactly
# those queries while preserving all higher-K admissions.
#
# This is the cleanest possible micro-fix: a single integer change in
# the gate (>= 1 -> >= 2) with directly-evidenced motivation. 0 magic
# constants -- the threshold of 2 is directly motivated by the K=1
# closure (P166) and is the minimal increment from K* >= 1 in P182.
#
# Per-query gate (Principle 1):
#   concentrated AND gap_12 > 0 AND K*[q] >= 2 AND top1_proj == top1_baseline
#
# 0 hp. Cost 2x.

@register_program(
    name="P185_p182_with_Kstar_geq2",
    motivation=(
        "Micro-fix of P182 (5/6 positive, small-Sc -0.0006) per "
        "gen-63 steer #1(a). Tighter rank floor K* >= 2 (instead of "
        "K* >= 1). Motivation: P166 (rank-1 q-projection onto top-1 "
        "doc) was CLOSED on SciFact, so the K*=1 queries in P182 are "
        "essentially rank-1 projections and likely the destructive "
        "admissions. Raising floor to K* >= 2 excludes those queries "
        "while preserving higher-K admissions. 0 hp (the integer 2 "
        "is the minimal-step micro-fix from K* >= 1). Cost 2x. "
        "Embodies Principle 1 (sign-derived per-query rank + identity "
        "stability), Principle 6 (cost only on stable cases). "
        "SUBSTRATE: q-side adaptive-rank subspace projection with "
        "tighter rank floor (NEW micro-variant)."
    ),
    parent="P182_q_proj_adaptive_rank_with_stability",
    hyperparams=0,
    generation=64,
)
def p185_p182_with_Kstar_geq2(variant: str, task: str) -> dict:
    queries, corpus, qrels = load_mteb_task(task)
    q_r, d_r, q_ids, d_ids = encode_query_doc(variant, "retrieval", queries, corpus, task)

    q_r = l2norm(q_r)
    d_r = l2norm(d_r)

    sim_r = pair_sim(q_r, d_r)  # 1x
    Nq, Nd = sim_r.shape

    concentrated, _ = _concentration_gate(sim_r)
    top1_baseline, gap_baseline = _top2_and_gap(sim_r)
    base_gate = concentrated & (gap_baseline > 0)

    # Top-5 orthonormal basis
    basis = _topk_orthonormal_basis(sim_r, d_r, K=5)  # [Nq, 5, D]

    # Per-query coefficients
    coefs = np.einsum("nd,nkd->nk", q_r, basis)  # [Nq, 5]

    # Sign-derived per-query K*: count of positive coefficients
    pos_mask = (coefs > 0).astype(coefs.dtype)
    Kstar = pos_mask.sum(axis=1)

    # Adaptive projection: only positive-coef dims contribute
    weighted_coefs = coefs * pos_mask
    q_proj_raw = np.einsum("nk,nkd->nd", weighted_coefs, basis)  # [Nq, D]
    q_proj = l2norm(q_proj_raw)

    sim_proj = pair_sim(q_proj, d_r)  # 1x -- total 2x

    # Identity stability gate
    top1_proj = np.argmax(sim_proj, axis=1)
    stable = top1_proj == top1_baseline

    # TIGHTER rank floor: K* >= 2 (vs P182's K* >= 1)
    gate = base_gate & (Kstar >= 2) & stable
    sim_out = np.where(gate[:, None], sim_proj, sim_r)
    return score_results(rank_to_results(sim_out, q_ids, d_ids, top_k=1000),
                         qrels, k_values=K_VALUES)


# ===========================================================================
# P186 : P182 with top-2 stability (tighter identity gate)
# ===========================================================================
#
# P182's stability gate only checks top1_proj == top1_baseline. SciFact
# destructive admissions are reorderings within top-3-5 docs; the top-1
# can be preserved while top-2/top-3 swap destructively (already
# evidenced in P172 design notes for the cascade case). Extending the
# stability gate to require top1 AND top2 preservation should filter
# exactly those destructive admissions on small-SciFact.
#
# 0 magic constants -- the "top-2" requirement is the minimal extension
# of "top-1" identity preservation, motivated directly by the family
# of failure modes documented in P172 / P175.
#
# Per-query gate (Principle 1):
#   concentrated AND gap_12 > 0 AND K*[q] >= 1 AND
#     top1_proj == top1_baseline AND top2_proj == top2_baseline
#
# 0 hp. Cost 2x.

@register_program(
    name="P186_p182_with_top12_stability",
    motivation=(
        "Micro-fix of P182 per gen-63 steer #1(b). Tighter identity "
        "gate: top1_proj == top1_baseline AND top2_proj == top2_"
        "baseline (vs P182's top-1 only). Motivation: SciFact "
        "destructive admissions are top-2/top-3 reorderings under "
        "projection (top-1 preserved), already evidenced in P172/"
        "P175 design notes. Top-2 stability is the minimal "
        "extension of top-1 stability that filters exactly those "
        "cases. 0 hp. Cost 2x. Embodies Principle 1 (sign-derived "
        "per-query rank + top-2 identity double-gate), Principle 6. "
        "SUBSTRATE: q-side adaptive-rank subspace projection with "
        "top-2 identity stability (NEW micro-variant)."
    ),
    parent="P182_q_proj_adaptive_rank_with_stability",
    hyperparams=0,
    generation=64,
)
def p186_p182_with_top12_stability(variant: str, task: str) -> dict:
    queries, corpus, qrels = load_mteb_task(task)
    q_r, d_r, q_ids, d_ids = encode_query_doc(variant, "retrieval", queries, corpus, task)

    q_r = l2norm(q_r)
    d_r = l2norm(d_r)

    sim_r = pair_sim(q_r, d_r)  # 1x
    Nq, Nd = sim_r.shape

    concentrated, _ = _concentration_gate(sim_r)
    top1_baseline_old, gap_baseline = _top2_and_gap(sim_r)
    top1_baseline, top2_baseline = _top12_indices(sim_r)
    base_gate = concentrated & (gap_baseline > 0)

    # Top-5 orthonormal basis
    basis = _topk_orthonormal_basis(sim_r, d_r, K=5)  # [Nq, 5, D]

    coefs = np.einsum("nd,nkd->nk", q_r, basis)  # [Nq, 5]
    pos_mask = (coefs > 0).astype(coefs.dtype)
    Kstar = pos_mask.sum(axis=1)
    weighted_coefs = coefs * pos_mask
    q_proj_raw = np.einsum("nk,nkd->nd", weighted_coefs, basis)
    q_proj = l2norm(q_proj_raw)

    sim_proj = pair_sim(q_proj, d_r)  # 1x -- total 2x

    # TIGHTER identity stability: top-1 AND top-2 must be preserved
    top1_proj, top2_proj = _top12_indices(sim_proj)
    stable_top1 = top1_proj == top1_baseline
    stable_top2 = top2_proj == top2_baseline
    stable = stable_top1 & stable_top2

    gate = base_gate & (Kstar >= 1) & stable
    sim_out = np.where(gate[:, None], sim_proj, sim_r)
    return score_results(rank_to_results(sim_out, q_ids, d_ids, top_k=1000),
                         qrels, k_values=K_VALUES)


# ===========================================================================
# P187 : P184 with top-2 stability (Direction #7 SciFact-safe)
# ===========================================================================
#
# P184 (Direction #7 PURE form, qd-interaction centroid score) was 5/6
# positive, blocked by small-Sc -0.0043. The same top-2 stability
# refinement that motivates P186 should apply here: the destructive
# small-SciFact admissions involve top-2/top-3 reorderings under the
# combined sim_r + lambda*sim_int score, while top-1 is preserved.
#
# Direction #7 inherits the q-projection family's SciFact fragility
# at the cross-pair interaction layer. The top-2 gate is the minimal
# extension that targets this failure mode.
#
# Per-query gate (Principle 1):
#   concentrated AND gap_12 > 0 AND
#     top1_combined == top1_baseline AND top2_combined == top2_baseline
#
# 0 hp. Cost 2x.

@register_program(
    name="P187_p184_with_top12_stability",
    motivation=(
        "Micro-fix of P184 (Direction #7 PURE form) per gen-63 "
        "steer #2. Tighter identity gate: top-1 AND top-2 stability "
        "(vs P184's top-1 only). Motivation: Direction #7 inherits "
        "q-projection-family SciFact fragility -- destructive "
        "admissions involve top-2/top-3 reorderings under sim_r + "
        "lambda*sim_int while top-1 is preserved. Top-2 stability "
        "is the minimal extension that filters those cases. 0 hp. "
        "Cost 2x. Embodies Principle 1 (per-query top-2 stability + "
        "per-batch sign-detected lambda), Principle 4-spirit "
        "(centroid as gating reference, not score), Principle 6. "
        "SUBSTRATE: query-doc additive interaction against top-K "
        "centroid with sign-detected lambda + top-2 stability "
        "(NEW micro-variant; first SciFact-safe Direction #7)."
    ),
    parent="P184_qd_interaction_centroid_score",
    hyperparams=0,
    generation=64,
)
def p187_p184_with_top12_stability(variant: str, task: str) -> dict:
    queries, corpus, qrels = load_mteb_task(task)
    q_r, d_r, q_ids, d_ids = encode_query_doc(variant, "retrieval", queries, corpus, task)

    q_r = l2norm(q_r)
    d_r = l2norm(d_r)

    sim_r = pair_sim(q_r, d_r)  # 1x
    Nq, Nd = sim_r.shape

    concentrated, _ = _concentration_gate(sim_r)
    _, gap_baseline = _top2_and_gap(sim_r)
    top1_baseline, top2_baseline = _top12_indices(sim_r)
    base_gate = concentrated & (gap_baseline > 0)

    # Per-query gap-weighted top-3 centroid (P184 helper)
    c = _pseudo_doc_topk(sim_r, d_r, K=3)  # [Nq, D], l2-normed

    # Cross-pair interaction term
    q_dot_c = (q_r * c).sum(axis=1, keepdims=True)  # [Nq, 1]
    d_dot_c = pair_sim(c, d_r)  # [Nq, Nd]  -- 1x, total 2x
    numer = q_dot_c + d_dot_c
    denom_sq = np.clip(2.0 + 2.0 * sim_r, a_min=1e-12, a_max=None)
    denom = np.sqrt(denom_sq)
    sim_int = numer / denom  # [Nq, Nd]

    # Per-batch sign-detected lambda (from admitted queries only)
    if base_gate.any():
        adm_idx = np.where(base_gate)[0]
        a = sim_int[adm_idx]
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

    # TIGHTER identity stability: top-1 AND top-2 must be preserved
    top1_combined, top2_combined = _top12_indices(sim_combined)
    stable_top1 = top1_combined == top1_baseline
    stable_top2 = top2_combined == top2_baseline
    stable = stable_top1 & stable_top2

    gate = base_gate & stable
    sim_out = np.where(gate[:, None], sim_combined, sim_r)
    return score_results(rank_to_results(sim_out, q_ids, d_ids, top_k=1000),
                         qrels, k_values=K_VALUES)
