"""
Generation 67 programs. Following gen-66 steer #1 + #2:
- 3 of Han's 7 NEW DIRECTIONS confirmed CLOSED standalone (#2 pseudo-doc-replacement,
  #4 noise rejection, #6 doc prior subtract).
- PRIORITY: P196 (Direction #1 l2-mix UNTRIED) + P197 (Direction #3 pairwise margin
  UNTRIED) + P200 (P157 with tighter K=3 gap-confident gate -- closure attempt for
  one of the few 5/6-positive interpolation programs).

All 3 programs:
- 0 hp (P200 inherits gate-only modification from P157)
- cost <= 3x
- No banned archetypes (no K>=100 anti-amp consensus, no 4+ LoRA fusion, no PRF
  iteration, no ngram pseudo-doc, no sentence-level max-pool)
- Each has a per-query gate (Principle 1)

Substrates:
- P196: q-side l2-mix with d_top1 (50/50 structural, no scalar w) -- DIFFERENT
  from P141 which used q_interp = l2norm(q + clip(gap_12,0)*d_top1) (variable
  scalar weight); P196 uses STRUCTURAL 50/50 mix and per-batch median sign-derived
  gate. NEW substrate axis (mix-ratio is structural, not data-tuned).
- P197: top-100 pairwise dominance under TWO projections (retrieval LoRA + mean-
  centered doc subspace). Re-rank top-100 by # of strict pairwise wins under BOTH
  projections (intersection dominance count, NOT Borda). Per-query gate fires when
  the two projections DISAGREE on top-1 (sign-derived). NEW substrate axis (multi-
  projection consensus pairwise voting).
- P200: P157 substrate (pseudo-doc INTERPOLATION q + w*pseudo_doc) with TIGHTER
  K=3 gap-confident gate (gap_12 > gap_23 in addition to gap_12 > 0). P157 was 5/6
  positive at +0.0114 avg, blocked by nano-Sc -0.0003. The K=3 gap-confident
  variant filters the borderline confident queries that flip nano-Sc destructive.

Banned archetype check:
- K >= 100 anti-amp: NO. P197 uses top-100 for re-ranking (read-only top set
  identification, NOT amp-consensus).
- 4+ LoRA fusion: NO. P196/P197/P200 all use retrieval LoRA only.
- PRF beyond 3 iters: NO. Zero iteration.
- ngram pseudo-doc / cluster centroid: P200 reuses P157's per-query top-3 gap-
  weighted centroid (per-query, gap-weighted; same shape as P195 but in
  INTERPOLATION form -- P157 already shipped this substrate; P200 only changes
  the gate).
- Sentence-level max-pool: NO.

Principles cited:
- P196: Principle 1 (per-batch median-derived sign gate + concentration AND),
        Principle 2 (d_top1 is a higher-quality anchor than first-sentence text
        when paired structurally), Principle 6.
- P197: Principle 1 (per-query top-1-disagreement sign gate),
        Principle 4-spirit (two projections used as INDEPENDENT VOTERS, not
        score-fused; consensus is intersection),
        Principle 6 (cost lives in the second projection where the consensus
        signal is generated).
- P200: Principle 1 (per-query K=3 gap-confident gate, sign-derived),
        Principle 2 (top-3 gap-weighted centroid as anchor),
        Principle 6.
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


# ===========================================================================
# P196 : L2-MIX OF q AND d_top1 (STRUCTURAL 50/50, SIGN-GATED)
# ===========================================================================
#
# Han Direction #1 (2026-05-01): "at cost 2-4x, generate K alternative
# query forms by structural transforms (... l2-mix with top-1 doc
# embedding at varying weights)".
#
# Construction (per-query):
#   1. sim_r = pair_sim(q, d).
#   2. top1 = argmax(sim_r). d_top1 = d_r[top1].
#   3. q' = l2norm(q + d_top1)   <-- STRUCTURAL 50/50 MIX (no scalar weight).
#   4. sim_proj = pair_sim(q', d).
#
# Per-query gate (Principle 1):
#   gate = concentrated AND <q, d_top1> > batch-median(<q, d_top1>)
#   The batch-median sign is per-batch quantile-derived, NOT a magic
#   threshold; concentrated suppresses queries where top-1 is unreliable.
#   Inner product q.d_top1 = sim_r at top-1 = the row-max of sim_r.
#
# Distinct from P141 (which uses q_interp = l2norm(q + clip(gap_12,0) * d_top1),
# scalar weight = gap_12):
#   - P196 uses STRUCTURAL 50/50 weight (no data-tuned scalar). Mix ratio is
#     fixed; only the GATE is per-query.
#   - P196 gate uses batch-median of <q, d_top1> for sign gating; P141 uses
#     gap_12 > 0 only.
#
# Distinct from anchor-amp family (P19/P104/P148) which embeds first-sentence
# TEXT of d_top1 (re-encodes a substring); P196 uses the FULL d_top1 embedding
# directly (no re-encode, no sentence extraction).
#
# Cost: 2x = sim_r (1) + sim_proj (1). 0 hp (50/50 ratio is structural).

@register_program(
    name="P196_l2mix_q_dtop1_sign_gated",
    motivation=(
        "Han 2026-05-01 PIVOT Direction #1 (UNTRIED in pure form): query-"
        "side l2-mix with top-1 doc embedding. q' = l2norm(q + d_top1) "
        "STRUCTURAL 50/50 (no scalar weight). Per-query gate: concentrated "
        "AND <q, d_top1> > batch-median(<q, d_top1>) (sign-derived from "
        "per-batch quantile, NOT magic threshold). Distinct from P141 "
        "(scalar weight = clip(gap_12,0)) -- here mix ratio is STRUCTURAL "
        "and only the gate is per-query. Distinct from anchor-amp family "
        "(P19/P104) which embeds first-sentence TEXT -- here we use the "
        "FULL d_top1 embedding directly (no re-encode). 0 hp. Cost 2x. "
        "Embodies Principle 1 (per-batch median sign gate AND "
        "concentration), Principle 2 (full d_top1 embedding is a "
        "higher-quality anchor than first-sentence text on confident "
        "queries), Principle 6. SUBSTRATE: q-side STRUCTURAL l2-mix with "
        "FULL d_top1 embedding under per-batch median sign gate (NEW; "
        "Direction #1 explicit; never tried -- P141 used variable scalar "
        "weight, all anchor-amp programs use sentence text)."
    ),
    parent="P141_query_doc_direct_interpolation",
    hyperparams=0,
    generation=67,
)
def p196_l2mix_q_dtop1_sign_gated(variant: str, task: str) -> dict:
    queries, corpus, qrels = load_mteb_task(task)
    q_r, d_r, q_ids, d_ids = encode_query_doc(variant, "retrieval", queries, corpus, task)
    q_r = l2norm(q_r)
    d_r = l2norm(d_r)

    sim_r = pair_sim(q_r, d_r)  # 1x
    Nq, Nd = sim_r.shape

    # Identify top-1 doc per query
    top1_idx = np.argmax(sim_r, axis=1)  # [Nq]
    d_top1 = d_r[top1_idx]  # [Nq, D]

    # STRUCTURAL 50/50 mix
    q_mix = l2norm(q_r + d_top1)  # [Nq, D]

    sim_proj = pair_sim(q_mix, d_r)  # 1x -- total 2x

    # Per-query gate
    qd_top1 = sim_r[np.arange(Nq), top1_idx]  # = <q, d_top1>
    median_qd = float(np.median(qd_top1))
    concentrated, _ = _concentration_gate(sim_r)
    gate = concentrated & (qd_top1 > median_qd)

    sim_out = np.where(gate[:, None], sim_proj, sim_r)
    return score_results(rank_to_results(sim_out, q_ids, d_ids, top_k=1000),
                         qrels, k_values=K_VALUES)


# ===========================================================================
# P197 : PAIRWISE DOMINANCE COUNT UNDER TWO PROJECTIONS
# ===========================================================================
#
# Han Direction #3 (2026-05-01): "for top-100 docs, compute pairwise
# margin sim(q,d_i) - sim(q,d_j) under a SECOND projection (e.g. mean-
# centered subspace). Promote docs that win majority of pairwise
# comparisons. Cost ~3-5x."
#
# The novelty (vs single-projection ranking) is that we use TWO projections
# and take the INTERSECTION-DOMINANCE count: doc i strictly dominates doc j
# only if sim_a(i) > sim_a(j) AND sim_b(i) > sim_b(j). Each doc's score is
# its count of strictly-dominated peers. This is NOT Borda (which sums
# ranks). It is consensus rank intersection -- noisy under one projection
# but clean when both agree.
#
# Construction (per-query):
#   1. sim_r = pair_sim(q, d_r).  (1x)
#   2. d_bar = l2norm(mean(d_r)). d_centered = l2norm(d_r - d_bar) (full
#      subtract, NOT rank-1 projection out as in P194).
#   3. sim_c = pair_sim(q, d_centered).  (1x)
#   4. For each query, take top-100 indices under sim_r. Within this set,
#      build a [100, 100] dominance matrix:
#         M[i,j] = 1 iff (sim_r[i] > sim_r[j]) AND (sim_c[i] > sim_c[j]).
#      Score doc i by row-sum of M (# strict wins).
#   5. Re-rank top-100 by this score (descending); keep tail unchanged.
#
# Per-query gate (Principle 1, sign-derived):
#   gate = (top1_under_sim_r != top1_under_sim_c)  (i.e. only fire on
#   queries where the two projections DISAGREE on the top-1 doc -- the
#   exact set where consensus voting can resolve a real ambiguity).
#   Concentrated AND on top of that for safety.
#
# Cost: 2x (two sim matrices, each 1x). Pairwise comparison on top-100 is
# O(Nq * 100^2) = ~Nq*1e4 ops, dominated. We mark cost as 2x (not 3x)
# because pair_evals counts only sim() calls.
#
# 0 hp.
#
# Distinct from anything on frontier:
#   - P194: full d-side prior subtraction (cost 2x but no pairwise voting).
#     P197 uses mean-centered subspace as the SECOND VOTE, not as
#     replacement scoring. Combined with retrieval projection.
#   - P184: qd-interaction centroid score (Direction #7) is a SINGLE
#     scalar score combination; P197 uses TWO independent projections as
#     INDEPENDENT VOTERS with intersection dominance (categorically
#     different).
#   - All other programs: single-projection rankings, no pairwise voting.

@register_program(
    name="P197_pairwise_margin_meancenter",
    motivation=(
        "Han 2026-05-01 PIVOT Direction #3 (UNTRIED): pairwise margin "
        "voting under TWO projections. sim_r (retrieval LoRA) + sim_c "
        "(mean-centered doc subspace, d - d_bar). For top-100 docs per "
        "query, compute INTERSECTION-DOMINANCE matrix: M[i,j] = 1 iff "
        "BOTH sim_r(i) > sim_r(j) AND sim_c(i) > sim_c(j). Re-rank "
        "top-100 by row-sum of M (# strict wins under BOTH projections). "
        "NOT Borda (which sums ranks); NOT score fusion (which weights "
        "and sums); this is rank-intersection consensus voting. Per-"
        "query gate (Principle 1, sign-derived): concentrated AND "
        "(top1_sim_r != top1_sim_c) -- only fire when the two projections "
        "DISAGREE on the top-1 doc, where consensus voting can resolve "
        "the disagreement. 0 hp. Cost 2x (two sim matrices; pairwise on "
        "top-100 is O(N*1e4), dominated). Embodies Principle 1 (per-"
        "query disagreement sign gate), Principle 4-spirit (two "
        "projections as INDEPENDENT VOTERS, NOT score-fused; consensus "
        "is intersection of strict pairwise wins), Principle 6 (cost "
        "lives in the second projection where the consensus signal "
        "comes from). SUBSTRATE: top-K pairwise dominance count under "
        "TWO projections with disagreement-gated firing (NEW; never on "
        "frontier; categorically different from single-projection score "
        "combination such as P184)."
    ),
    parent=None,
    hyperparams=0,
    generation=67,
)
def p197_pairwise_margin_meancenter(variant: str, task: str) -> dict:
    queries, corpus, qrels = load_mteb_task(task)
    q_r, d_r, q_ids, d_ids = encode_query_doc(variant, "retrieval", queries, corpus, task)
    q_r = l2norm(q_r)
    d_r = l2norm(d_r)

    sim_r = pair_sim(q_r, d_r)  # 1x
    Nq, Nd = sim_r.shape

    # Mean-centered doc subspace
    d_bar = d_r.mean(axis=0)  # [D]
    d_centered = l2norm(d_r - d_bar[None, :])

    sim_c = pair_sim(q_r, d_centered)  # 1x -- total 2x

    # Top-1 under each projection
    top1_r = np.argmax(sim_r, axis=1)
    top1_c = np.argmax(sim_c, axis=1)
    disagree = top1_r != top1_c

    # Per-query gate: concentrated AND disagreement on top-1
    concentrated, _ = _concentration_gate(sim_r)
    gate = concentrated & disagree

    # Build pairwise dominance scores for top-100 of sim_r per query.
    K = min(100, Nd)
    top_idx = np.argpartition(-sim_r, kth=K - 1, axis=1)[:, :K]  # [Nq, K]
    rows = np.arange(Nq)[:, None]

    # Gather sim values for top-K under both projections
    sr_top = sim_r[rows, top_idx]  # [Nq, K]
    sc_top = sim_c[rows, top_idx]  # [Nq, K]

    # Pairwise: for each query, count #j != i where sr_top[i] > sr_top[j]
    # AND sc_top[i] > sc_top[j].
    # win_r[i,j] = sr_top[i] > sr_top[j]  -> [Nq, K, K]
    # Rather than building [Nq, K, K] (Nq*K*K can be large but K=100, so
    # Nq*1e4 entries; for Nq~3000 -> 3e7 booleans = ~30MB, fine).
    win_r = sr_top[:, :, None] > sr_top[:, None, :]  # [Nq, K, K]
    win_c = sc_top[:, :, None] > sc_top[:, None, :]
    win_both = win_r & win_c  # intersection dominance
    win_count = win_both.sum(axis=2).astype(np.float32)  # [Nq, K]

    # Build a new sim row: for top-100 docs, score = win_count (high =
    # dominant); preserve the original sim_r ordering for the tail by
    # leaving sim_r in place and adding a large per-query offset to
    # win_count so promoted docs sit above the original top-100 tier.
    # Concretely: emit sim_proj = sim_r unchanged but for the top-K
    # indices we replace their scores with (max(sim_r) + 1 + win_count /
    # K). This preserves head-tail boundary while internally re-ranking
    # the top-K by win_count.
    sim_proj = sim_r.copy()
    # Compute per-query max for offset stability
    max_sr = sim_r.max(axis=1, keepdims=True)  # [Nq, 1]
    new_top_scores = max_sr + 1.0 + win_count / float(K)  # [Nq, K]
    sim_proj[rows, top_idx] = new_top_scores

    # Apply only on gated queries
    sim_out = np.where(gate[:, None], sim_proj, sim_r)
    return score_results(rank_to_results(sim_out, q_ids, d_ids, top_k=1000),
                         qrels, k_values=K_VALUES)


# ===========================================================================
# P200 : P157 PSEUDO-DOC INTERPOLATION WITH K=3 GAP-CONFIDENT GATE
# ===========================================================================
#
# Lineage: P157 (gen 56, +0.0114 avg, 5/6 positive, blocked by nano-Sc
# -0.0003). The fix proposed by gen-66 steer #3.
#
# P157 mechanism: q' = l2norm(q + w * pseudo_doc) where pseudo_doc =
# gap-weighted top-3 centroid; w = clip(gap_12, 0); gate = concentration
# AND gap_12 > 0.
#
# P200 modification (gate-only, all else identical):
#   gate = concentration AND gap_12 > 0 AND gap_12 > gap_23
#
# Rationale: The destructive nano-Sc admissions in P157 are likely
# borderline-confident queries where gap_12 is positive but small (the
# top-1 doc is barely separated from top-2). On SciFact, these
# borderline-confident queries tend to have small top-2/top-3 gaps too --
# meaning the centroid pseudo-doc smears across multiple plausible
# evidence docs. Demanding gap_12 > gap_23 ensures the top-1 stands out
# MORE from top-2 than top-2 stands out from top-3 -- a structural
# K=3-confident signal where the centroid is dominated by top-1 and
# meaningfully reshaped (not noisy).
#
# This is the same K=3 gap-confident gate used in P195 (REPLACEMENT
# query). P195 was Sc-destructive because REPLACEMENT erased q's
# precision; P200 is INTERPOLATION (q + w*pseudo_doc) so q's precision
# is preserved AND the tighter gate filters borderline admissions.
#
# Cost: 2x (identical to P157). 0 hp (gate is sign-derived).
#
# Distinct from anything on frontier:
#   - P157: gate = gap_12 > 0; this loosens to admit borderline queries.
#   - P195: REPLACEMENT (not interpolation); destructive on Sc.
#   - P141: single d_top1 anchor (not pseudo-doc centroid).
# P200 is the unique combination of INTERPOLATION substrate +
# K=3 gap-confident gate.

@register_program(
    name="P200_p157_with_K3_gap_confident_gate",
    motivation=(
        "Gen-66 steer #3: P157 (pseudo-doc INTERPOLATION) was 5/6 "
        "positive at +0.0114 avg, blocked by nano-Sc -0.0003. P200 "
        "tightens P157's gate from (concentration AND gap_12 > 0) to "
        "(concentration AND gap_12 > 0 AND gap_12 > gap_23) -- the same "
        "K=3 gap-confident gate that helped P195's REPLACEMENT variant "
        "improve over P155 (small-Sc -0.030 -> -0.010, nano-Sc -0.036 -> "
        "-0.008). Hypothesis: nano-Sc destructive admissions sit in the "
        "borderline-confident region where gap_12 > 0 is small AND the "
        "top-2/top-3 gap is comparable -- the pseudo-doc smears across "
        "multiple plausible evidence docs. Demanding gap_12 > gap_23 "
        "filters those out structurally (sign-derived). Cost 2x, 0 hp. "
        "Embodies Principle 1 (per-query K=3 gap-confident gate, sign-"
        "derived), Principle 2 (top-3 gap-weighted centroid is anchor), "
        "Principle 6. SUBSTRATE: pseudo-doc interpolation (P157 family) "
        "+ K=3 gap-confident gate (NEW gate variant; first time the K=3 "
        "gap-confident filter is applied to INTERPOLATION rather than "
        "REPLACEMENT). Closure attempt at 2x; if universal at +0.011+ "
        "avg, becomes a Pareto-non-dominated entry alongside P104 +0.0236 "
        "by virtue of distinct mechanism (interpolation with full doc "
        "centroid, no first-sentence text extraction)."
    ),
    parent="P157_pseudo_doc_interpolation",
    hyperparams=0,
    generation=67,
)
def p200_p157_with_K3_gap_confident_gate(variant: str, task: str) -> dict:
    queries, corpus, qrels = load_mteb_task(task)
    q_r, d_r, q_ids, d_ids = encode_query_doc(variant, "retrieval", queries, corpus, task)
    q_r = l2norm(q_r)
    d_r = l2norm(d_r)

    sim_r = pair_sim(q_r, d_r)  # 1x
    Nq, Nd = sim_r.shape

    concentrated, _ = _concentration_gate(sim_r)
    _, gap_12 = _top2_and_gap(sim_r)

    # Top-3 docs + per-position gaps (same as P157)
    K = 3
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

    # Interpolate q with pseudo_doc (same as P157)
    w = np.clip(gap_12, 0, None)[:, None]
    q_interp = l2norm(q_r + w * pseudo_doc)

    sim_interp = pair_sim(q_interp, d_r)  # 1x -- total 2x

    # K=3 gap-confident gate (NEW vs P157):
    s1 = topk1_sims[:, 0]
    s2 = topk1_sims[:, 1]
    s3 = topk1_sims[:, 2] if topk1_sims.shape[1] >= 3 else s2
    gap_23 = s2 - s3
    gate = concentrated & (gap_12 > 0) & (gap_12 > gap_23)

    sim_out = np.where(gate[:, None], sim_interp, sim_r)
    return score_results(rank_to_results(sim_out, q_ids, d_ids, top_k=1000),
                         qrels, k_values=K_VALUES)
