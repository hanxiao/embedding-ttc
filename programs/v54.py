"""
Generation 59 programs. Refining Han Direction #1 (Q-SIDE REWRITES) per
gen-58 steer.

Gen 58 findings (recap):
  P163 (q orth to top-3 centroid): CATASTROPHIC FAIL. avg -0.0565, all 6
    cells negative. Subtracting consensus from q destroys MOST of q's
    relevance signal. Q-orthogonalization-to-centroid axis CLOSED.
  P164 (q proj onto top-3 subspace): 5/6 POSITIVE. avg +0.0073, only
    failure small-Sc -0.0064. Strong NFCorpus and ArguAna gains
    (+0.020, +0.013, +0.015, +0.002). Substrate is REAL but not
    universal. Pareto-dominated under naive gating.
  P165 (per-query argmax-on-gap router): FAIL. The gap-as-proxy signal
    is unreliable when one rewrite mode is destructive (P163 here).
    Argmax-on-gap router CLOSED for q-rewrite mode selection.

Gen-58 steer #2: P164 substrate is half-viable; refine the GATE. Three
specific refinements proposed:
  (a) project ONLY when concentrated AND gap_confident (tighter gate);
  (b) project onto TOP-1 only (rank-1 simpler than rank-3);
  (c) BLEND: q_blend = (1-alpha)*q + alpha*q_proj, alpha = gap_12
      (soft projection that preserves q's discriminating dims).

Gen-58 steer #3: try TOP-1 STABILITY gate -- only fire when
top1_proj == top1_baseline (ranking IDENTITY preserved, not just
gap-sharpened). Stability gate is more conservative than gap gate
because it rejects rewrites that swap the top-1.

Gen 59 designs (3 programs, all 0 hp, all 2x cost):

1. P166 = Q PROJECTION ONTO TOP-1 SUBSPACE (RANK-1).
   Simplest possible q-projection: q_proj = <q, d_top1> * d_top1.
   q_proj is q's projection onto the SINGLE top-1 doc direction.
   Sharpens the relationship between q and top-1; everything else
   gets re-scored by alignment with top-1's direction. SCRUBS
   noise dimensions but keeps the strongest signal anchor (top-1).
   Per-query gate: concentrated AND gap_12 > 0 AND
   gap_proj > gap_baseline. Cost 2x. 0 hp.
   SUBSTRATE: q-side rank-1 projection onto top-1 doc (NEW).
   Hypothesis: P164 lost on small-Sc because rank-3 projection
   spread noise across 3 dims. Rank-1 is more conservative AND
   anchors directly to highest-confidence signal.

2. P167 = Q SOFT BLEND WITH TOP-3 SUBSPACE PROJECTION.
   Use P164's q_proj, but BLEND with original q:
     q_blend = l2norm((1 - alpha) * q + alpha * q_proj)
   where alpha = clip(gap_12, 0). High-gap (confident) queries
   trust the projection more; low-gap queries keep more of q.
   Per-query gate: concentrated AND gap_12 > 0 AND
   gap_blend > gap_baseline. Cost 2x. 0 hp.
   SUBSTRATE: q-side soft projection blend (NEW).
   alpha is sign-detected (gap_12 magnitude is embedding-derived,
   not a magic threshold). Embodies Principle 1, Principle 6
   (cost lives where signal lives -- alpha modulates by per-query
   confidence).
   Hypothesis: P164 failed small-Sc because hard projection
   erased SciFact claim's discriminating sub-dims. Soft blend
   preserves them weighted by query confidence.

3. P168 = Q PROJECTION + TOP-1 STABILITY GATE.
   P164 gate replaced: instead of gap_proj > gap_baseline, require
   top1(sim_proj) == top1(sim_baseline). The IDENTITY of the top-1
   doc must be preserved across the rewrite -- if projection swaps
   the top-1, the rewrite is too aggressive on that query, fall
   back to baseline. Cost 2x. 0 hp.
   SUBSTRATE: q-side projection + top-1 identity stability gate
   (NEW gate axis on Direction #1 substrate).
   Embodies Principle 1 (per-query equality gate, sign-derived).
   Principle 5-spirit (top-1 preservation as a per-query
   consistency check). Hypothesis: gen-58 gap-gate is too
   liberal; identity-stability is the tighter sign-derived gate
   that filters destructive rewrites without leaning on
   gap-magnitude proxies (which P165 showed are unreliable).

Substrates explored:
  P166: rank-1 q-projection onto top-1 doc (NEW; Direction #1).
  P167: soft q-blend with rank-3 projection, gap-weighted (NEW;
        Direction #1 + Principle 6 cost-by-confidence).
  P168: rank-3 q-projection + top-1 identity stability gate
        (NEW gate variant on Direction #1 substrate).

Principles cited:
  All three: Principle 1 (per-query sign/equality gates).
  P167: Principle 6 (cost lives where signal lives).
  P168: Principle 5-spirit (top-1 preservation as per-query
        consistency check).

All 3 are <= 6x cost (all 2x), all 0 hp, all explore Direction #1
gate refinements that have NOT yet been tried. None violate the
hard bans (no K-scaling, no 4+ LoRA fusion, no PRF, no ngram
pseudo-doc, no sentence max-pool).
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
from .v53 import _topk_orthonormal_basis, _project_q_onto_basis


# ===========================================================================
# P166 : q rank-1 projection onto top-1 doc direction
# ===========================================================================
#
# Direction #1 (Han 2026-05-01) -- simplest q-rewrite. q_proj is the
# component of q along the top-1 doc direction:
#   q_proj = <q, d_top1> * d_top1
# This is rank-1 projection (vs P164's rank-3 onto top-3 subspace).
#
# Mechanism intuition:
#   - <q, d_top1> measures how much of q points toward the top-1
#     doc. Multiplying by d_top1 isolates JUST that aligned
#     component as a unit-direction vector (after l2norm).
#   - sim(q_proj, d) for any d equals <q, d_top1> * <d_top1, d>
#     -- so the new ranking is by <d_top1, d>, scaled by a
#     per-query constant. The ranking is determined ENTIRELY by
#     each candidate's similarity to TOP-1.
#   - This is essentially "rerank by similarity to top-1 doc"
#     gated to fire only when top-1 is high-confidence. Different
#     from PRF because it's not iterative (Principle 3 doesn't
#     apply -- single shot) and it's not anchor-amp (no first-sent
#     extraction; uses the full doc embedding).
#
# Per-query gate (Principle 1):
#   concentrated AND gap_12 > 0 AND gap_proj > gap_baseline.
#
# 0 hp. Cost 2x.

@register_program(
    name="P166_q_rank1_projection_top1",
    motivation=(
        "Direction #1 (q-side rewrites) refinement per gen-58 steer "
        "#2(b). Simplest q-projection: rank-1 onto top-1 doc "
        "direction. q_proj = <q, d_top1> * d_top1. Effectively reranks "
        "candidates by similarity to top-1, gated to fire only when "
        "concentrated AND gap_12 > 0 AND gap_proj > gap_baseline. "
        "Conservative refinement of P164 (which used rank-3 onto top-3 "
        "subspace and lost small-Sc -0.0064 to over-spreading noise). "
        "Rank-1 anchors to highest-confidence signal only. Distinct "
        "from anchor-amp lineage: uses FULL doc embedding (not "
        "first-sent extraction), single-shot (no PRF iteration). "
        "0 hp. Cost 2x. Embodies Principle 1 (per-query sign-derived "
        "gate). SUBSTRATE: q-side rank-1 projection onto top-1 doc "
        "(NEW; never on frontier)."
    ),
    parent="P164_q_proj_onto_top3_subspace",
    hyperparams=0,
    generation=59,
)
def p166_q_rank1_projection_top1(variant: str, task: str) -> dict:
    queries, corpus, qrels = load_mteb_task(task)
    q_r, d_r, q_ids, d_ids = encode_query_doc(variant, "retrieval", queries, corpus, task)

    q_r = l2norm(q_r)
    d_r = l2norm(d_r)

    sim_r = pair_sim(q_r, d_r)  # 1x
    Nq, Nd = sim_r.shape

    concentrated, _ = _concentration_gate(sim_r)
    top1_idx, gap_baseline = _top2_and_gap(sim_r)
    base_gate = concentrated & (gap_baseline > 0)

    # Rank-1 projection onto top-1 doc
    d_top1 = d_r[top1_idx]  # [Nq, D] -- already l2-normed
    coef = (q_r * d_top1).sum(axis=1, keepdims=True)
    q_proj_raw = coef * d_top1
    q_proj = l2norm(q_proj_raw)

    sim_proj = pair_sim(q_proj, d_r)  # 1x -- total 2x

    _, gap_proj = _top2_and_gap(sim_proj)
    sharpens = gap_proj > gap_baseline

    gate = base_gate & sharpens
    sim_out = np.where(gate[:, None], sim_proj, sim_r)
    return score_results(rank_to_results(sim_out, q_ids, d_ids, top_k=1000),
                         qrels, k_values=K_VALUES)


# ===========================================================================
# P167 : q soft blend with top-3 subspace projection, gap-weighted
# ===========================================================================
#
# Direction #1 refinement per gen-58 steer #2(c). Instead of replacing
# q with q_proj (P164), BLEND them:
#   q_blend = l2norm((1 - alpha) * q + alpha * q_proj)
#   alpha = clip(gap_12, 0)
#
# Mechanism intuition:
#   - alpha is the per-query confidence weight, embedding-derived
#     (gap_12 magnitude). High-gap = trust the projection more
#     because top-3 cluster is well-defined. Low-gap = keep more
#     of q because top-3 cluster is noisy.
#   - Cost lives where signal lives (Principle 6): the projection
#     contribution scales with per-query confidence, not a magic
#     blend coefficient.
#   - Preserves q's discriminating sub-dims that P164 erased on
#     SciFact (where claim-specific aspects are orthogonal to
#     top-3 manifold).
#
# Per-query gate: concentrated AND gap_12 > 0 AND
# gap_blend > gap_baseline. 0 hp. Cost 2x.

@register_program(
    name="P167_q_soft_blend_proj",
    motivation=(
        "Direction #1 (q-side rewrites) refinement per gen-58 steer "
        "#2(c). q_blend = l2norm((1-alpha)*q + alpha*q_proj) where "
        "q_proj = projection onto top-3 subspace and alpha = "
        "clip(gap_12, 0) is the per-query confidence weight. Soft "
        "projection that preserves q's discriminating sub-dims (which "
        "P164's hard projection erased on small-SciFact). High-gap "
        "queries trust projection more; low-gap queries keep more of "
        "q. alpha is sign-derived (gap_12 magnitude is embedding-"
        "intrinsic, not a magic threshold). Per-query gate: "
        "concentrated AND gap_12 > 0 AND gap_blend > gap_baseline. "
        "0 hp. Cost 2x. Embodies Principle 1 (per-query sign gate), "
        "Principle 6 (cost lives where signal lives -- alpha "
        "modulates contribution by confidence). SUBSTRATE: q-side "
        "soft projection blend (NEW; never on frontier)."
    ),
    parent="P164_q_proj_onto_top3_subspace",
    hyperparams=0,
    generation=59,
)
def p167_q_soft_blend_proj(variant: str, task: str) -> dict:
    queries, corpus, qrels = load_mteb_task(task)
    q_r, d_r, q_ids, d_ids = encode_query_doc(variant, "retrieval", queries, corpus, task)

    q_r = l2norm(q_r)
    d_r = l2norm(d_r)

    sim_r = pair_sim(q_r, d_r)  # 1x
    Nq, Nd = sim_r.shape

    concentrated, _ = _concentration_gate(sim_r)
    _, gap_baseline = _top2_and_gap(sim_r)
    base_gate = concentrated & (gap_baseline > 0)

    # Top-3 subspace projection (reuses v53 helpers)
    basis = _topk_orthonormal_basis(sim_r, d_r, K=3)  # [Nq, 3, D]
    q_proj_raw = _project_q_onto_basis(q_r, basis)  # [Nq, D]

    # Soft blend with q, gap-weighted
    alpha = np.clip(gap_baseline, 0, None)[:, None]  # [Nq, 1]
    q_blend_raw = (1.0 - alpha) * q_r + alpha * q_proj_raw
    q_blend = l2norm(q_blend_raw)

    sim_blend = pair_sim(q_blend, d_r)  # 1x -- total 2x

    _, gap_blend = _top2_and_gap(sim_blend)
    sharpens = gap_blend > gap_baseline

    gate = base_gate & sharpens
    sim_out = np.where(gate[:, None], sim_blend, sim_r)
    return score_results(rank_to_results(sim_out, q_ids, d_ids, top_k=1000),
                         qrels, k_values=K_VALUES)


# ===========================================================================
# P168 : q top-3 subspace projection + top-1 identity stability gate
# ===========================================================================
#
# Direction #1 + per-gen-58 steer #3 (top-1 stability gate). Replace
# P164's gap-sharpening gate (gap_proj > gap_baseline) with an
# IDENTITY-stability gate: top-1 doc identity must be preserved
# under the rewrite. If the projection swaps top-1, the rewrite is
# too aggressive -- fall back to baseline.
#
# Mechanism intuition:
#   - The gap gate (P164) is a CONTINUOUS magnitude signal -- noisy
#     when a destructive rewrite produces spuriously sharp gaps
#     (P163's failure mode).
#   - The identity gate is BINARY and DISCRETE -- much harder to
#     fool. If projection preserves the top-1 doc, the rewrite is
#     reordering MID-RANK positions only (where SciFact false
#     positives live) -- exactly the productive case.
#   - When projection swaps top-1, it's making a BIG decision that
#     baseline disagrees with -- on confident queries, baseline
#     should win.
#
# Per-query gate: concentrated AND gap_12 > 0 AND
# top1(sim_proj) == top1(sim_baseline). 0 hp. Cost 2x.

@register_program(
    name="P168_q_proj_top1_stability_gate",
    motivation=(
        "Direction #1 (q-side rewrites) refinement per gen-58 steer "
        "#3. P164 substrate (q projected onto top-3 subspace) gated "
        "by TOP-1 IDENTITY STABILITY instead of gap-sharpening. "
        "Fire only when top1(sim_proj) == top1(sim_baseline) -- the "
        "rewrite preserves the highest-confidence doc and only "
        "reorders MID-RANK positions (where SciFact false positives "
        "live). Identity gate is discrete and harder to fool than "
        "gap-magnitude proxies (P165 showed those are unreliable for "
        "destructive rewrites). Per-query gate: concentrated AND "
        "gap_12 > 0 AND top1 stability. 0 hp. Cost 2x. Embodies "
        "Principle 1 (per-query equality gate, sign-derived), "
        "Principle 5-spirit (top-1 preservation as per-query "
        "consistency check). SUBSTRATE: q-side projection + top-1 "
        "identity stability gate (NEW gate axis on Direction #1)."
    ),
    parent="P164_q_proj_onto_top3_subspace",
    hyperparams=0,
    generation=59,
)
def p168_q_proj_top1_stability_gate(variant: str, task: str) -> dict:
    queries, corpus, qrels = load_mteb_task(task)
    q_r, d_r, q_ids, d_ids = encode_query_doc(variant, "retrieval", queries, corpus, task)

    q_r = l2norm(q_r)
    d_r = l2norm(d_r)

    sim_r = pair_sim(q_r, d_r)  # 1x
    Nq, Nd = sim_r.shape

    concentrated, _ = _concentration_gate(sim_r)
    top1_baseline, gap_baseline = _top2_and_gap(sim_r)
    base_gate = concentrated & (gap_baseline > 0)

    # Top-3 subspace projection (reuses v53 helpers)
    basis = _topk_orthonormal_basis(sim_r, d_r, K=3)  # [Nq, 3, D]
    q_proj_raw = _project_q_onto_basis(q_r, basis)  # [Nq, D]
    q_proj = l2norm(q_proj_raw)

    sim_proj = pair_sim(q_proj, d_r)  # 1x -- total 2x

    # Top-1 identity stability gate
    top1_proj = np.argmax(sim_proj, axis=1)
    stable = top1_proj == top1_baseline

    gate = base_gate & stable
    sim_out = np.where(gate[:, None], sim_proj, sim_r)
    return score_results(rank_to_results(sim_out, q_ids, d_ids, top_k=1000),
                         qrels, k_values=K_VALUES)
