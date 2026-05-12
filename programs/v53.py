"""
Generation 58 programs. Continuing NEW SUBSTRATE pivot (post-Han 2026-05-01).

Gen 57 findings:
  P160 (P157 + centroid-divergence gate): NOT universal (nano-Sc -0.0021).
    CLOSED -- centroid-similarity gates do not separate productive from
    unproductive interpolation queries on SciFact.
  P161 (dual-view SCORE blend, sign-adaptive): NOT universal (small-NF
    -0.0022). CLOSED -- mean-centering fundamentally incompatible with
    NFCorpus structure (third confirmation, third closure).
  P162 (P147 -> pseudo-doc interp cascade): UNIVERSAL at 3x (+0.0169 avg,
    +0.0018 min) but Pareto-DOMINATED by P148 (+0.0257 at same 3x cost).

Per the gen-57 steer #4: "HAN DIRECTION #1 (QUERY-SIDE REWRITES) STILL UNTRIED"
is the single most novel remaining substrate. Embedding-level transforms on q
itself (not via doc anchors). All current frontier programs derive q' from
DOC content (anchor amp / push+pull / pseudo-doc). Q-side rewrites instead
restructure q INTERNALLY using its own geometric relation to top-K docs.

Gen 58 designs (3 programs, all 0 hp, all <= 3x):

1. P163 = Q ORTHOGONALIZED TO TOP-3 CONSENSUS DIRECTION.
   pseudo_doc_centroid c = gap-weighted top-3 centroid (P157 helper).
   q_orth = l2norm(q - <q, c> * c).  Removes the consensus-aligned
   component of q -- the part of the query that is ALREADY explained
   by current top-3. What remains is the residual aspect of q that
   differentiates it from consensus. Re-rank by sim(q_orth, d).
   Per-query gate: concentrated AND gap_12 > 0 AND
   gap_orth > gap_baseline (sign-detected: orthogonalization sharpens).
   Hypothesis: surfaces docs that match the UNIQUE aspect of q that
   the current top-3 underrepresents -- complementary precision.
   0 hp. Cost 2x. SUBSTRATE: q-side orthogonalization (NEW; never on
   frontier; OPPOSITE of P157 interpolation which moves q TOWARD
   centroid, this moves q AWAY from centroid).

2. P164 = Q PROJECTED INTO TOP-3 SUBSPACE.
   Build orthonormal basis B from top-3 docs (Gram-Schmidt batch).
   q_proj = sum_i <q, B[i]> * B[i]. Keeps only the part of q that
   is IN the span of current top-3 (the "consensus-explained"
   component, vs P163 which keeps the "consensus-residual"). Re-rank
   by sim(q_proj, d). Per-query gate: concentrated AND gap_12 > 0
   AND gap_proj > gap_baseline (sign-detected).
   Hypothesis: by removing the orthogonal noise dimensions of q, the
   ranking sharpens around the top-3 cluster -- promotes docs near
   the top-3 manifold over outliers. The complement test of P163.
   0 hp. Cost 2x. SUBSTRATE: q-side subspace projection (NEW).

3. P165 = DUAL Q-REWRITE PER-QUERY PICKER.
   Compute BOTH P163's q_orth and P164's q_proj. Per query, pick
   whichever transform produces the SHARPER gap_12 (sign-detected
   argmax). Default to baseline if neither beats baseline_gap.
   Routes each query to its empirically-best q-rewrite mode.
   Per-query gate: concentrated AND gap_12 > 0.
   Hypothesis: queries where consensus-residual sharpens vs queries
   where consensus-projection sharpens are STRUCTURALLY DIFFERENT
   query types. Routing on which-view-wins is a NEW per-query
   discriminator (Direction #5 spirit applied to Q-rewrite axis).
   0 hp. Cost 3x (1 baseline + 1 orth + 1 proj scoring).
   SUBSTRATE: per-query q-rewrite mode selection (NEW; orthogonal
   to P150's P104-vs-P147 substrate router).

Substrates explored: q-side orthogonalization (P163), q-side subspace
projection (P164), per-query q-rewrite mode router (P165). All three
are Han Direction #1 (query-side rewrites at the embedding level)
which the gen-57 steer flagged as the highest-priority untried
direction. None have been on the Pareto frontier before.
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


# ===========================================================================
# Helpers
# ===========================================================================

def _topk_orthonormal_basis(sim_r: np.ndarray, d_r: np.ndarray, K: int = 3):
    """Per-query Gram-Schmidt of top-K docs -> orthonormal basis [Nq, K, D].

    Inputs are assumed l2-normed already. Pads with zeros for any nearly-
    collinear vectors (norm < 1e-6 after orthogonalization).
    """
    Nq, Nd = sim_r.shape
    K = min(K, Nd)
    topk_idx = np.argpartition(-sim_r, kth=K - 1, axis=1)[:, :K]
    row = np.arange(Nq)[:, None]
    # Sort ascending so [:,0] = best
    order = np.argsort(-sim_r[row, topk_idx], axis=1)
    topk_idx = topk_idx[row, order]
    docs = d_r[topk_idx]  # [Nq, K, D]

    eps = 1e-6
    basis = np.zeros_like(docs)  # [Nq, K, D]
    for i in range(K):
        v = docs[:, i, :].copy()  # [Nq, D]
        for j in range(i):
            # Subtract projection onto previous basis vectors
            coef = (v * basis[:, j, :]).sum(axis=1, keepdims=True)
            v = v - coef * basis[:, j, :]
        norms = np.linalg.norm(v, axis=1, keepdims=True)
        # Keep zero vector if collinear; downstream sums will skip it cleanly
        safe = np.where(norms > eps, norms, 1.0)
        v_unit = np.where(norms > eps, v / safe, 0.0)
        basis[:, i, :] = v_unit
    return basis  # [Nq, K, D]


def _project_q_onto_basis(q: np.ndarray, basis: np.ndarray) -> np.ndarray:
    """q [Nq, D] projected onto per-query orthonormal basis [Nq, K, D] -> [Nq, D]."""
    # coefs[i, k] = <q[i], basis[i, k]>
    coefs = np.einsum("nd,nkd->nk", q, basis)
    q_proj = np.einsum("nk,nkd->nd", coefs, basis)
    return q_proj


# ===========================================================================
# P163 : q orthogonalized to top-3 consensus centroid
# ===========================================================================
#
# Direction #1 (Han 2026-05-01): query-side rewrites at the embedding
# level, no new doc encoding. P163 removes the consensus-aligned
# component of q: q_orth = l2norm(q - <q, c> * c) where c = gap-weighted
# top-3 centroid (P157's pseudo_doc helper, reused).
#
# Mechanism intuition:
#   - <q, c> measures how much of q is "explained by" current top-3
#     consensus. Subtracting <q,c>*c leaves the RESIDUAL aspect of q
#     -- what makes q distinct from the average top-3 doc direction.
#   - On confident peaky queries (where top-1 is decisive), the
#     residual q_orth still mostly retrieves the top-1 (because top-1
#     has its own unique direction not entirely captured by centroid).
#   - On ambiguous queries (where top-3 form a degenerate cluster
#     covering similar content), q_orth points toward the part of q
#     that NONE of top-3 fully satisfies -- may surface a better
#     match further down the ranking.
#
# Per-query gate (Principle 1 + 4-spirit):
#   concentrated AND gap_12 > 0 (admission) AND
#   gap_orth > gap_baseline (sign-detected: only fire when the
#   orthogonalization actually SHARPENS the top-1 vs top-2). If
#   orthogonalization flattens, fall back to baseline. This makes
#   the rewrite a per-query opportunistic transform.
#
# 0 hp. Cost 2x.

@register_program(
    name="P163_q_orth_to_topk_centroid",
    motivation=(
        "Han Direction #1 (q-side rewrites) -- the single most novel "
        "untried substrate per gen-57 steer. P163 computes the "
        "gap-weighted top-3 centroid c (the P157 pseudo_doc helper) "
        "and removes its component from q: q_orth = l2norm(q - <q,c>*c). "
        "This isolates the RESIDUAL aspect of q -- the part NOT "
        "explained by current consensus -- and re-ranks under it. "
        "OPPOSITE of P157 (which moves q TOWARDS centroid; this moves "
        "q AWAY). Per-query gate: concentrated AND gap_12 > 0 AND "
        "gap_orth > gap_baseline (sign-detected sharpening signal). "
        "0 hp. Cost 2x. Embodies Principle 1 (per-query sign-derived "
        "gate), Principle 4-spirit (centroid as gating reference, "
        "not score). SUBSTRATE: q-side consensus orthogonalization, "
        "NEW; first frontier-candidate q-rewrite (no doc anchor amp)."
    ),
    parent=None,
    hyperparams=0,
    generation=58,
)
def p163_q_orth_to_topk_centroid(variant: str, task: str) -> dict:
    queries, corpus, qrels = load_mteb_task(task)
    q_r, d_r, q_ids, d_ids = encode_query_doc(variant, "retrieval", queries, corpus, task)

    q_r = l2norm(q_r)
    d_r = l2norm(d_r)

    sim_r = pair_sim(q_r, d_r)  # 1x
    Nq, Nd = sim_r.shape

    concentrated, _ = _concentration_gate(sim_r)
    _, gap_baseline = _top2_and_gap(sim_r)
    base_gate = concentrated & (gap_baseline > 0)

    # Consensus centroid
    pseudo_doc = _pseudo_doc_topk(sim_r, d_r, K=3)  # [Nq, D]

    # Project out: q_orth = q - <q, c>*c, then l2norm
    coef = (q_r * pseudo_doc).sum(axis=1, keepdims=True)
    q_orth_raw = q_r - coef * pseudo_doc
    q_orth = l2norm(q_orth_raw)

    sim_orth = pair_sim(q_orth, d_r)  # 1x -- total 2x

    # Sign-detected sharpening
    _, gap_orth = _top2_and_gap(sim_orth)
    sharpens = gap_orth > gap_baseline

    gate = base_gate & sharpens
    sim_out = np.where(gate[:, None], sim_orth, sim_r)
    return score_results(rank_to_results(sim_out, q_ids, d_ids, top_k=1000),
                         qrels, k_values=K_VALUES)


# ===========================================================================
# P164 : q projected onto top-3 doc subspace
# ===========================================================================
#
# Direction #1 alt -- the COMPLEMENT of P163. Instead of removing the
# consensus component, KEEP ONLY the consensus component:
#   build orthonormal basis B = GS(top-3 docs)  [Nq, 3, D]
#   q_proj = sum_i <q, B[i]> * B[i]
#
# Mechanism intuition:
#   - q_proj is the closest point to q in the span of current top-3
#     (orthogonal projection). Removes the "noise dimensions" of q
#     that don't lie in the top-3 manifold.
#   - sim(q_proj, d) is dominated by docs that are IN the top-3
#     manifold -- so the top-3 themselves remain top-3, but mid-rank
#     positions (4-10) get reordered: docs that lie in the top-3
#     manifold rise; outlier docs fall.
#   - Win condition: when q has NOISE dimensions that mislead it
#     toward outlier docs, the projection cleans them up. Loss
#     condition: when q has a UNIQUE valid dimension orthogonal to
#     top-3 (e.g. a novel-topic NFCorpus query whose true relevant
#     doc is not in current top-3), projection erases it.
#
# Per-query gate (Principle 1):
#   concentrated AND gap_12 > 0 AND gap_proj > gap_baseline.
#
# 0 hp. Cost 2x.

@register_program(
    name="P164_q_proj_onto_top3_subspace",
    motivation=(
        "Han Direction #1 (q-side rewrites) -- COMPLEMENT of P163. "
        "P164 keeps ONLY the consensus-aligned component of q: build "
        "orthonormal basis from top-3 docs (Gram-Schmidt batch), "
        "project q onto it. q_proj is the closest point to q in the "
        "span of current top-3. sim(q_proj, d) reorders mid-rank "
        "docs by manifold-proximity rather than raw q-similarity. "
        "OPPOSITE of P163 (which keeps consensus-residual; this keeps "
        "consensus-explained). Per-query gate: concentrated AND "
        "gap_12 > 0 AND gap_proj > gap_baseline (sign-detected). "
        "0 hp. Cost 2x. Embodies Principle 1, Principle 6 (cost only "
        "where signal lives -- gated). SUBSTRATE: q-side subspace "
        "projection onto top-K doc manifold, NEW."
    ),
    parent=None,
    hyperparams=0,
    generation=58,
)
def p164_q_proj_onto_top3_subspace(variant: str, task: str) -> dict:
    queries, corpus, qrels = load_mteb_task(task)
    q_r, d_r, q_ids, d_ids = encode_query_doc(variant, "retrieval", queries, corpus, task)

    q_r = l2norm(q_r)
    d_r = l2norm(d_r)

    sim_r = pair_sim(q_r, d_r)  # 1x
    Nq, Nd = sim_r.shape

    concentrated, _ = _concentration_gate(sim_r)
    _, gap_baseline = _top2_and_gap(sim_r)
    base_gate = concentrated & (gap_baseline > 0)

    # Orthonormal basis of top-3 docs, batched
    basis = _topk_orthonormal_basis(sim_r, d_r, K=3)  # [Nq, 3, D]
    q_proj_raw = _project_q_onto_basis(q_r, basis)  # [Nq, D]
    q_proj = l2norm(q_proj_raw)

    sim_proj = pair_sim(q_proj, d_r)  # 1x -- total 2x

    _, gap_proj = _top2_and_gap(sim_proj)
    sharpens = gap_proj > gap_baseline

    gate = base_gate & sharpens
    sim_out = np.where(gate[:, None], sim_proj, sim_r)
    return score_results(rank_to_results(sim_out, q_ids, d_ids, top_k=1000),
                         qrels, k_values=K_VALUES)


# ===========================================================================
# P165 : per-query q-rewrite mode picker (P163 vs P164 vs baseline)
# ===========================================================================
#
# Direction #5 (per-query mode detection) applied to the Direction #1
# Q-rewrite axis. Computes BOTH q_orth (P163) and q_proj (P164) per
# query, picks whichever produces sharper gap_12 OR falls back to
# baseline if neither sharpens.
#
# Mechanism intuition:
#   - Some queries benefit from REMOVING consensus (P163 wins): the
#     true relevant doc is OUTSIDE current top-3 manifold, so the
#     residual direction of q points to it.
#   - Other queries benefit from KEEPING consensus (P164 wins): the
#     true relevant doc IS in the top-3 cluster but obscured by
#     q-noise dimensions.
#   - Baseline wins when neither rewrite helps (low-confidence or
#     well-ranked already).
#
# Per-query gate (Principle 1 + Principle 5-spirit):
#   concentrated AND gap_12 > 0 AND
#   argmax(gap_orth, gap_proj, gap_baseline) decides routing.
#
# This is a sign-derived 3-way per-query router. 0 hp.
# Cost 3x (baseline + orth + proj).
#
# Why it's not just P163 or P164 dressed up: the routing CHOICE is
# itself a signal. If it consistently picks one over the other, we
# learn which q-rewrite is dominant. If it splits, both add value
# on disjoint query populations -- a structurally different finding
# from either alone.

@register_program(
    name="P165_per_query_q_rewrite_mode_picker",
    motivation=(
        "Direction #5 (per-query mode detection) applied to Direction "
        "#1 (q-side rewrites). Computes BOTH P163's q_orth (consensus-"
        "residual) and P164's q_proj (consensus-projected) per query, "
        "picks whichever sharpens gap_12 most, falls back to baseline "
        "if neither sharpens. Routes each query to its empirically-"
        "best q-rewrite mode via sign-derived argmax (Principle 1, "
        "Principle 5-spirit). The picking pattern is itself a signal: "
        "if one wins consistently, we learn the dominant q-rewrite "
        "axis; if both win on disjoint populations, both add unique "
        "value. Per-query gate: concentrated AND gap_12 > 0. 0 hp. "
        "Cost 3x. SUBSTRATE: per-query q-rewrite mode selection, NEW "
        "(orthogonal to P150's P104-vs-P147 substrate router which "
        "operates on doc-anchor substrates)."
    ),
    parent="P163_q_orth_to_topk_centroid",
    hyperparams=0,
    generation=58,
)
def p165_per_query_q_rewrite_mode_picker(variant: str, task: str) -> dict:
    queries, corpus, qrels = load_mteb_task(task)
    q_r, d_r, q_ids, d_ids = encode_query_doc(variant, "retrieval", queries, corpus, task)

    q_r = l2norm(q_r)
    d_r = l2norm(d_r)

    sim_r = pair_sim(q_r, d_r)  # 1x
    Nq, Nd = sim_r.shape

    concentrated, _ = _concentration_gate(sim_r)
    _, gap_baseline = _top2_and_gap(sim_r)
    base_gate = concentrated & (gap_baseline > 0)

    # P163 path: q orthogonalized to centroid
    pseudo_doc = _pseudo_doc_topk(sim_r, d_r, K=3)  # [Nq, D]
    coef = (q_r * pseudo_doc).sum(axis=1, keepdims=True)
    q_orth = l2norm(q_r - coef * pseudo_doc)
    sim_orth = pair_sim(q_orth, d_r)  # 1x -- total 2x
    _, gap_orth = _top2_and_gap(sim_orth)

    # P164 path: q projected onto top-3 subspace
    basis = _topk_orthonormal_basis(sim_r, d_r, K=3)
    q_proj = l2norm(_project_q_onto_basis(q_r, basis))
    sim_proj = pair_sim(q_proj, d_r)  # 1x -- total 3x
    _, gap_proj = _top2_and_gap(sim_proj)

    # Per-query argmax over (baseline, orth, proj) gaps
    # 0 = baseline, 1 = orth, 2 = proj
    gaps = np.stack([gap_baseline, gap_orth, gap_proj], axis=1)  # [Nq, 3]
    pick = np.argmax(gaps, axis=1)  # [Nq]

    sim_out = sim_r.copy()
    use_orth = base_gate & (pick == 1)
    use_proj = base_gate & (pick == 2)
    sim_out = np.where(use_orth[:, None], sim_orth, sim_out)
    sim_out = np.where(use_proj[:, None], sim_proj, sim_out)

    return score_results(rank_to_results(sim_out, q_ids, d_ids, top_k=1000),
                         qrels, k_values=K_VALUES)
