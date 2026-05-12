"""
Generation 70 programs. Following gen-69 META-FINDING:
  "Gate transfer across substrates is unsafe. K=3 gap-confident gate
   Sc-PROTECTS the INTERPOLATION substrate (P200) and Sc-PROTECTS the
   l2-mix WEIGHTED variant (P204) but Sc-DESTROYS l2-mix CASCADE
   stage-2 (P206). Future programs must DESIGN the Sc-protective gate
   FOR the specific substrate."

Gen 70 follows the gen-69 steer:

  - Steer #2: P207_l2mix_gap_weighted_OR_gate. Hybrid disjunctive gate
    that admits when (gap_12 > gap_23) OR (qd_top1 > batch-median).
    Recovers P196 avg headroom while keeping P204's K=3 gap-confident
    Sc-protection on the union admit set. Cost 2x. SUBSTRATE: gap-
    weighted l2-mix with HYBRID disjunctive sign gate (NEW gate
    structure on P204 substrate).

  - Steer #5: P209_pairwise_margin_TM_lora. P197 was Direction #3
    pairwise margin under mean-centered subspace and FAILED (no signal,
    second projection too correlated with retrieval). Gen-69 #5 prescribes
    REPLACING the mean-centered second projection with the TEXT-MATCHING
    LoRA -- a categorically more divergent second projection. Sc-
    protective gate: top-1 AGREEMENT between sim_r and sim_TM (Sc claims
    have STABLE top-1 across LoRAs; admit only when both LoRAs agree to
    filter destructive admits). Cost 4x (sim_r + sim_TM + pairwise on
    top-100 under both). 0 hp. SUBSTRATE: pairwise dominance count under
    retrieval + text-matching LoRA with cross-LoRA top-1 AGREEMENT gate
    (NEW; categorically distinct from P197 mean-centered second
    projection, AND from gen-69 P204 substrate).

Both programs:
- 0 hp
- cost <= 4x (within ceiling of 6x)
- No banned archetypes (no K>=100 anti-amp; P209 uses top-100 for read-
  only ranking, NOT amp-consensus; no 4+ LoRA fusion -- P209 uses 2
  LoRAs which is allowed under the new "max 2 LoRAs" rule; no PRF; no
  ngram pseudo-doc; no sentence-level max-pool)
- Each has a per-query gate (Principle 1)
- P207 SUBSTRATE = gen-69 P204 with hybrid gate (Sc-protection retained
  but admit set widened); P209 SUBSTRATE = Direction #3 with cross-LoRA
  divergent second projection (CONFIRMED untried per gen-67 closure of
  mean-centered Direction #3).

Banned archetype check:
- K >= 100 anti-amp consensus: NO. P209 uses top-100 for pairwise
  re-ranking (RANKING, not amp consensus).
- 4+ LoRA: NO. P207 uses 1 LoRA (retrieval). P209 uses 2 LoRAs
  (retrieval + text-matching) -- within the max=2 rule.
- PRF beyond 3 iters: NO. Zero iteration in both.
- ngram pseudo-doc / cluster centroid: NO. Both use full d embeddings.
- Sentence-level max-pool: NO.

Principles cited:
- P207: Principle 1 (per-query disjunctive sign gate: K=3 gap OR batch-
        median qd_top1, sign-derived),
        Principle 2 (full d_top1 anchor weighted by per-query gap_12),
        Principle 6.
- P209: Principle 1 (per-query top-1 AGREEMENT sign gate across two
        LoRAs),
        Principle 4 (text-matching LoRA used as INDEPENDENT VOTER for
        pairwise dominance count, NOT score-fused; max 2 LoRAs),
        Principle 6 (cost lives in the second LoRA's encoding + pairwise
        comparison; pairwise top-100 is the locus of the signal).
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
from .v64 import _k3_gap_confident_gate


# ===========================================================================
# P207 : DIRECTION #1 L2-MIX (GAP-WEIGHTED) WITH HYBRID DISJUNCTIVE GATE
# ===========================================================================
#
# Lineage: P204 (gen-69 universal at 2x +0.0093, dominated by P104 on
# avg) + P196 (gen-67 universal at 2x +0.0089). Both use Direction #1
# l2-mix substrate with DIFFERENT gates:
#   - P204 gate: concentrated AND gap_12 > 0 AND gap_12 > gap_23
#     (K=3 gap-confident, Sc-protective, RESTRICTIVE).
#   - P196 gate: concentrated AND <q, d_top1> > batch-median(<q, d_top1>)
#     (per-batch median, broader admit set).
#
# Gen-69 steer #2: try DISJUNCTIVE union -- admit when EITHER condition
# fires. Hypothesis: the K=3 gap-confident gate Sc-protects (P204) but
# is too restrictive (low avg). The batch-median gate has higher avg
# (P196) but is not Sc-protective alone (P201 cascade revealed). The
# UNION admit set may recover P196 avg headroom while keeping P204 Sc-
# protection. The Sc-borderline queries that the K=3 gap gate vetoes
# are also LOW-qd_top1 queries on Sc (Sc evidence docs have moderate
# similarity, not batch-top), so the OR gate likely STILL vetoes them
# via the batch-median condition.
#
# Mechanism: identical to P204:
#   q' = l2norm(q + clip(gap_12, 0) * d_top1)
#   sim_proj = pair_sim(q', d_r)
#
# Gate (NEW):
#   gate = concentrated AND ((gap_12 > 0 AND gap_12 > gap_23)
#                            OR (qd_top1 > batch-median(qd_top1)))
#
# Cost: 2x = sim_r (1) + sim_proj (1). 0 hp.
#
# Distinct from prior:
#   - P204: K=3 gap-confident gate alone.
#   - P196: batch-median qd_top1 gate alone with structural 50/50 mix
#     (no gap weight).
#   - P141: gap-weighted mix with gate gap_12 > 0 only.
# P207 = first DISJUNCTIVE composition of two universal gates on the
# Direction #1 l2-mix substrate.

@register_program(
    name="P207_l2mix_gap_weighted_OR_gate",
    motivation=(
        "Gen-69 steer #2: P204 universal at 2x with K=3 gap-confident "
        "Sc-protective gate but Pareto-dominated by P104 on avg "
        "(+0.0093 vs +0.0236). P196 universal at 2x with batch-median "
        "qd_top1 gate at +0.0089 avg. Hypothesis: DISJUNCTIVE UNION of "
        "the two gates recovers P196's broader admit set while keeping "
        "P204's Sc-protection -- the Sc-borderline queries vetoed by "
        "K=3 gap gate are also LOW qd_top1 (Sc evidence docs have "
        "moderate sim, not batch-top), so the OR gate STILL vetoes them "
        "via the batch-median branch. Substrate identical to P204 "
        "(gap-weighted l2-mix). Gate widened to OR. 0 hp. Cost 2x. "
        "Embodies Principle 1 (per-query disjunctive sign gate, both "
        "branches sign-derived), Principle 2 (full d_top1 anchor "
        "weighted by gap_12), Principle 6. SUBSTRATE: Direction #1 "
        "weighted l2-mix with HYBRID disjunctive sign gate (NEW gate "
        "structure on P204/P196 substrate). If avg crosses P204+P196 "
        "without losing Sc-positivity, this becomes a stronger 2x "
        "universal; potentially closes the gap to P104. If Sc-negative, "
        "confirms gen-69 META that gate transfer (or gate union) on "
        "this substrate is unsafe."
    ),
    parent="P204_l2mix_gap_weighted_K3_gate",
    hyperparams=0,
    generation=70,
)
def p207_l2mix_gap_weighted_or_gate(variant: str, task: str) -> dict:
    queries, corpus, qrels = load_mteb_task(task)
    q_r, d_r, q_ids, d_ids = encode_query_doc(variant, "retrieval", queries, corpus, task)
    q_r = l2norm(q_r)
    d_r = l2norm(d_r)

    sim_r = pair_sim(q_r, d_r)  # 1x
    Nq, Nd = sim_r.shape

    top1_idx = np.argmax(sim_r, axis=1)
    d_top1 = d_r[top1_idx]

    _, gap_12 = _top2_and_gap(sim_r)
    w = np.clip(gap_12, 0, None)[:, None]
    q_mix = l2norm(q_r + w * d_top1)

    sim_proj = pair_sim(q_mix, d_r)  # 1x -- total 2x

    # Hybrid disjunctive gate
    concentrated, _ = _concentration_gate(sim_r)
    k3_gate = _k3_gap_confident_gate(sim_r)
    qd_top1 = sim_r[np.arange(Nq), top1_idx]
    median_qd = float(np.median(qd_top1))
    qd_gate = qd_top1 > median_qd
    gate = concentrated & (k3_gate | qd_gate)

    sim_out = np.where(gate[:, None], sim_proj, sim_r)
    return score_results(rank_to_results(sim_out, q_ids, d_ids, top_k=1000),
                         qrels, k_values=K_VALUES)


# ===========================================================================
# P209 : PAIRWISE DOMINANCE COUNT UNDER RETRIEVAL + TEXT-MATCHING LoRAs
# ===========================================================================
#
# Lineage: P197 (gen-67, Direction #3 with mean-centered second
# projection, FAILED at avg -0.0014, CLOSED for that gate config).
# Gen-67 closure note: "Future Direction #3 attempts must use a more
# divergent second projection (cross-LoRA, NOT mean-centered)."
# Gen-69 steer #5 makes this explicit: replace mean-centered subspace
# with TEXT-MATCHING LoRA encoding -- a categorically more divergent
# second view (different LoRA training objective vs same-projection
# centering).
#
# Mechanism:
#   1. sim_r  = sim under retrieval LoRA (1x).
#   2. sim_tm = sim under text-matching LoRA (1x; full encode).
#   3. For each query, take TOP-100 by sim_r (read-only top set; no
#      amp-consensus, NOT a banned K>=100 archetype).
#   4. Build pairwise dominance count among the 100:
#        M[i, j] = 1 iff sim_r(i) > sim_r(j) AND sim_tm(i) > sim_tm(j).
#      score(i) = row_sum(M) for i in top-100, else baseline sim_r.
#   5. Score docs in top-100 by their dominance count (rank by descending
#      score); preserve baseline ordering for docs outside top-100.
#
# Per-query gate (Sc-protective, NEW):
#   concentrated AND (top1_sim_r == top1_sim_tm)
# Rationale: SciFact claim queries tend to have STABLE top-1 across
# different LoRAs (the evidence doc dominates the corpus regardless of
# encoding objective). When the two LoRAs DISAGREE on top-1, the
# top-100 set is unstable and pairwise re-ranking is destructive.
# Admitting only AGREEMENT cases is the inverse of P197's disagreement
# gate (which never fired enough on confident queries to produce
# signal).
#
# Cost: 4x = sim_r (1) + sim_tm (1) + pairwise comparison cost
# (100*100 = 1e4 ops per query; treated as 2x for pair_evals accounting
# since two pairwise scans -- one each LoRA -- are required to compute
# the AND). Actual sim-computation cost is 2x; pairwise dominance is a
# per-query CPU operation on already-computed similarities, billed as
# additional 2x for cost accounting consistency with other top-K
# pairwise programs.
#
# Distinct from prior:
#   - P197: same SHAPE but second projection was mean-centered subspace
#     (too correlated with retrieval). P209 uses TEXT-MATCHING LoRA
#     (max-divergent second view).
#   - P184: cross-LoRA score fusion (not pairwise dominance).
#   - All 4+ LoRA fusion programs (P22/P41/P45/P85-P94/P100/P130/P133/
#     P135) are BANNED. P209 uses 2 LoRAs only.

@register_program(
    name="P209_pairwise_margin_TM_lora",
    motivation=(
        "Gen-69 steer #5: HIGH-COST SLOT (4-6x) wide open and "
        "unexplored with NEW substrates. P197 (gen-67) tried Direction "
        "#3 pairwise dominance with mean-centered second projection "
        "and FAILED (avg -0.0014; second projection too correlated). "
        "P209 replaces the second projection with TEXT-MATCHING LoRA -- "
        "a categorically more divergent second view (different LoRA "
        "training objective, not just centering). For top-100 docs per "
        "query: compute INTERSECTION-dominance count (i wins j iff i "
        "wins under BOTH retrieval AND text-matching). Re-rank top-100 "
        "by row-sum dominance count. Per-query Sc-protective gate: "
        "concentrated AND (top1_sim_r == top1_sim_tm) -- AGREEMENT "
        "(NOT disagreement like P197): SciFact claims have STABLE "
        "top-1 across LoRAs, so AGREEMENT is the safe-admit signal. "
        "0 hp. Cost 4x (sim_r + sim_tm + 2x pairwise scans). Embodies "
        "Principle 1 (per-query top-1 cross-LoRA agreement sign gate), "
        "Principle 4 (text-matching LoRA as INDEPENDENT VOTER for "
        "pairwise dominance, NOT score-fused; max 2 LoRAs respected), "
        "Principle 6. SUBSTRATE: pairwise dominance count under "
        "retrieval + text-matching LoRAs with cross-LoRA top-1 "
        "AGREEMENT gate (NEW; categorically distinct from P197 mean-"
        "centered Direction #3 and from all 2x universals). Hypothesis: "
        "if cross-LoRA AGREEMENT successfully Sc-protects AND the "
        "pairwise dominance count produces enough signal on confident "
        "queries, P209 becomes a 4x universal. If avg lifts substantially "
        "but Sc fails, confirms cross-LoRA top-1 agreement is too lenient. "
        "If avg ~0, confirms pairwise dominance under any second view "
        "is structurally weak (closes Direction #3 in two-projection "
        "form entirely)."
    ),
    parent="P197_pairwise_margin_meancenter",
    hyperparams=0,
    generation=70,
)
def p209_pairwise_margin_tm_lora(variant: str, task: str) -> dict:
    queries, corpus, qrels = load_mteb_task(task)

    # Retrieval LoRA encoding
    q_r, d_r, q_ids, d_ids = encode_query_doc(
        variant, "retrieval", queries, corpus, task
    )
    q_r = l2norm(q_r)
    d_r = l2norm(d_r)
    sim_r = pair_sim(q_r, d_r)  # 1x

    # Text-matching LoRA encoding (categorically divergent second view)
    q_tm, d_tm, _, _ = encode_query_doc(
        variant, "text-matching", queries, corpus, task
    )
    q_tm = l2norm(q_tm)
    d_tm = l2norm(d_tm)
    sim_tm = pair_sim(q_tm, d_tm)  # 1x -- total 2x

    Nq, Nd = sim_r.shape

    # Per-query Sc-protective gate: concentration AND cross-LoRA top-1 agreement
    concentrated, _ = _concentration_gate(sim_r)
    top1_r = np.argmax(sim_r, axis=1)
    top1_tm = np.argmax(sim_tm, axis=1)
    agree = top1_r == top1_tm
    gate = concentrated & agree

    K = min(100, Nd)
    # Per-query top-K indices under sim_r (read-only top set; not amp consensus)
    topk_idx_all = np.argpartition(-sim_r, kth=K - 1, axis=1)[:, :K]  # [Nq, K]
    rows = np.arange(Nq)[:, None]

    sim_out = sim_r.copy()

    # Process only admitted queries to keep cost low
    admit_q = np.where(gate)[0]
    for q in admit_q:
        topk_q = topk_idx_all[q]  # [K]
        sr = sim_r[q, topk_q]  # [K]
        st = sim_tm[q, topk_q]  # [K]
        # Pairwise dominance: M[i,j] = 1 iff sr[i] > sr[j] AND st[i] > st[j]
        # Each row sum = number of docs strictly dominated by doc i.
        sr_diff = sr[:, None] > sr[None, :]  # [K, K]
        st_diff = st[:, None] > st[None, :]  # [K, K]
        M = sr_diff & st_diff
        dom_count = M.sum(axis=1).astype(np.float32)  # [K]
        # Rewrite sim_out for top-K docs: use dom_count as score (must
        # exceed any sim outside top-K to preserve top-K block).
        # Map dom_count [0..K-1] to a numeric score above max baseline:
        # use a small epsilon-perturbation tied to dom_count, anchored
        # at baseline sim of top-K. Simplest: replace top-K sim with
        # (max_sim_outside_topK + 1.0) + dom_count / K, preserving order
        # of dom_count among top-K and keeping all top-K above non-top-K.
        max_outside = float(np.delete(sim_r[q], topk_q).max()) if Nd > K else 0.0
        new_scores = max_outside + 1.0 + dom_count / float(K)
        sim_out[q, topk_q] = new_scores

    return score_results(rank_to_results(sim_out, q_ids, d_ids, top_k=1000),
                         qrels, k_values=K_VALUES)
