"""
Generation 65 programs. Following gen-64 steer #3 (a)/(c) and #6 -- two
SciFact-detecting per-batch quantile gates added to P182, plus the
deferred P104 -> P182 cascade for the >=3x universal slot. All NEW
substrates / NEW micro-variants under the cost-6x ceiling, all 0 hp,
none violating banned archetypes.

Gen 64 results recap (PROGRAM_LOG gen 64):
  P185 (P182 + K* >= 2): 5/6 positive, small-Sc -0.00059 (essentially
    no change). HYPOTHESIS FALSIFIED -- destructive admissions are NOT
    concentrated at K*=1. K* floor axis closed.
  P186 (P182 + top1 AND top2 stability): COLLAPSED (small-Ar +0.0098
    vs P182 +0.0509). top-2-stab CLOSED on q-projection substrate.
  P187 (P184 + top1 AND top2 stability): COLLAPSED similarly. top-2-
    stab CLOSED on qd-interaction substrate too.

Gen 64 steer #3 priorities (SciFact-detecting embedding-derived
per-query signals; sign / quantile only, no magic thresholds):
  (a) top-1 sim magnitude rank: SciFact queries have UNUSUALLY HIGH
      top-1 sim. Skip projection IF top-1 sim is in upper batch
      quartile.
  (b) top-K homogeneity (cos(d_top1, d_top2)): defer (P172 closed
      this on cascade substrate, risk of same closure pattern here).
  (c) top-100 entropy: SciFact queries have LOW entropy. Skip
      projection IF entropy < per-batch median.

Gen 64 steer #6 deferred priority:
  P192 = P104 -> P182 cascade. Stage-1 P104 (universal 2x) supplies
  doc-side amp on its eligible queries; stage-2 P182 supplies q-side
  projection on stage-1 misses. SciFact-safety preserved by P104's
  positive small-Sc; P182's small-Sc -0.0006 only acts on the P104-
  miss subset which materially reduces destructive exposure.

Gen 65 designs (3 programs):

1. P188 = P182 + TOP-1 SIM UPPER-QUARTILE SKIP.
   Per-query: skip the q-projection IF sim(q, d_top1) >= per-batch
   75th percentile (upper quartile). Quartile is sign/quantile
   derived (no magic threshold). Cost 2x. SUBSTRATE: q-side
   adaptive-rank q-projection + per-batch top-1-sim quartile veto
   (NEW micro-variant; first SciFact-targeted skip on Direction #1).

2. P190 = P182 + TOP-100 ENTROPY MEDIAN SKIP.
   Per-query: compute Shannon entropy of softmax-normalized top-100
   sim distribution. Skip q-projection IF entropy < per-batch median.
   Median is sign/quantile derived. Cost 2x. SUBSTRATE: q-side
   adaptive-rank q-projection + per-batch top-100 entropy veto
   (NEW micro-variant; first entropy-based skip on any q-projection
   substrate).

3. P192 = P104 -> P182 CASCADE.
   Stage-1: P104 (universal 2x; concentration AND gap-confident gate;
   first-sentence anchor amp). Stage-2 (on stage-1 SKIPPED queries):
   P182 (adaptive-rank q-projection with stability gate). Disjoint
   subsets, no double-amp. Cost 3x. SUBSTRATE: cascade of doc-side
   anchor amp (stage-1) + q-side adaptive-rank projection (stage-2);
   per-query lever selection on disjoint subsets (NEW; first
   stratified composition of P104 + Direction #1 substrate).

All 0 hp, all stability/identity-gated (Principle 1), all <= 6x cost
ceiling, all explore micro-variants of EXISTING NEW SUBSTRATES NOT
yet on the universal Pareto frontier (P182 5/6 positive, P104
universal but blocks SciFact at +0.0007 small-Sc).

Banned archetype check:
- No K>=100 anti-amp consensus (max basis K=5; quartile/median over
  Nq queries is per-batch quantile not anti-amp).
- No 4+ LoRA fusion (single retrieval LoRA only).
- No PRF beyond 3 iters (no iteration at all here).
- No ngram pseudo-doc / corpus-cluster centroid (no centroid here).
- No sentence-level max-pool (only first-sentence anchor in P104
  stage of P192, which is P104's existing universal substrate).

Principles cited:
  P188: Principle 1 (per-query identity stability + per-batch
        quantile-derived skip), Principle 6 (cost only on
        non-skipped + stable cases).
  P190: Principle 1 (per-query identity stability + per-batch
        entropy-quantile skip), Principle 6.
  P192: Principle 1 (two independent embedding-derived gates on
        disjoint subsets), Principle 6 (compute lives where signal
        lives), Principle 4 (LoRA-equivalent: stage-1 doc-anchor
        and stage-2 q-projection are different mechanisms applied
        to disjoint subsets, not fused into a single score).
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
    first_sentence_texts,
    K_VALUES,
)
from .v6 import _gap_confident
from .v34 import _concentration_gate
from .v46 import _top2_and_gap
from .v53 import _topk_orthonormal_basis


# ---------------------------------------------------------------------------
# Shared: P182 core (adaptive-rank q-projection with stability gate)
# ---------------------------------------------------------------------------
# Replicated inline here so we can compose extra per-query skip vetoes
# without touching the original P182 implementation. Returns:
#   sim_r           : baseline sim
#   sim_proj        : projected sim
#   base_gate       : concentrated AND gap_baseline > 0
#   Kstar           : per-query rank
#   stable          : top1_proj == top1_baseline
# Cost contribution: 2x (sim_r + sim_proj).

def _p182_core(variant: str, task: str):
    queries, corpus, qrels = load_mteb_task(task)
    q_r, d_r, q_ids, d_ids = encode_query_doc(variant, "retrieval", queries, corpus, task)

    q_r = l2norm(q_r)
    d_r = l2norm(d_r)

    sim_r = pair_sim(q_r, d_r)  # 1x

    concentrated, _ = _concentration_gate(sim_r)
    top1_baseline, gap_baseline = _top2_and_gap(sim_r)
    base_gate = concentrated & (gap_baseline > 0)

    basis = _topk_orthonormal_basis(sim_r, d_r, K=5)  # [Nq, 5, D]
    coefs = np.einsum("nd,nkd->nk", q_r, basis)
    pos_mask = (coefs > 0).astype(coefs.dtype)
    Kstar = pos_mask.sum(axis=1)
    weighted_coefs = coefs * pos_mask
    q_proj_raw = np.einsum("nk,nkd->nd", weighted_coefs, basis)
    q_proj = l2norm(q_proj_raw)

    sim_proj = pair_sim(q_proj, d_r)  # 1x -- total 2x

    top1_proj = np.argmax(sim_proj, axis=1)
    stable = top1_proj == top1_baseline

    return {
        "sim_r": sim_r,
        "sim_proj": sim_proj,
        "base_gate": base_gate,
        "Kstar": Kstar,
        "stable": stable,
        "top1_baseline": top1_baseline,
        "queries": queries,
        "corpus": corpus,
        "qrels": qrels,
        "q_r": q_r,
        "d_r": d_r,
        "q_ids": q_ids,
        "d_ids": d_ids,
    }


# ===========================================================================
# P188 : P182 + TOP-1 SIM UPPER-QUARTILE SKIP
# ===========================================================================
#
# Per gen-64 steer #3(a). SciFact queries have UNUSUALLY HIGH top-1
# sim (concentrated claim-evidence pairs). Skip the q-projection on
# queries in the upper batch quartile of top-1 sim. The quartile
# threshold is per-batch (varies per task call), purely quantile-
# derived -- 0 magic constants, sign-and-rank only.
#
# 0 hp. Cost 2x.
#
# Predicted behavior: on small-SciFact, the destructive admissions
# (~1-2 queries causing -0.0006 avg loss) sit in the upper-quartile
# of top-1 sim because they are claim-evidence pairs that are ALREADY
# correctly ranked at top-1; the q-projection then over-rotates and
# demotes them. Skipping them preserves the baseline. On NF/Ar, the
# quartile veto removes ~25% of admitted queries; the productive
# subset is preserved (NF/Ar tend to have lower top-1 sim because
# answers are spread, so admissions are NOT concentrated in upper
# quartile).
#
# Per-query gate (Principle 1):
#   base_gate AND Kstar >= 1 AND stable AND
#     sim(q, d_top1) < per_batch_75th_percentile(sim(q, d_top1))

@register_program(
    name="P188_p182_with_top1_sim_quartile_skip",
    motivation=(
        "Micro-fix of P182 (5/6 positive, small-Sc -0.0006) per "
        "gen-64 steer #3(a). SkipDirection-#1 q-projection IF "
        "sim(q, d_top1) is in upper batch quartile. Motivation: "
        "SciFact queries have UNUSUALLY HIGH top-1 sim (concentrated "
        "claim-evidence pairs); the destructive small-SciFact "
        "admissions are likely those high-confidence top-1 pairs "
        "that q-projection over-rotates. Per-batch quartile is "
        "sign/quantile-derived (NO magic threshold). 0 hp. Cost 2x. "
        "Embodies Principle 1 (per-query identity stability + per-"
        "batch quantile-derived skip), Principle 6 (cost only on "
        "non-skipped stable cases). SUBSTRATE: q-side adaptive-rank "
        "q-projection + per-batch top-1-sim quartile veto (NEW "
        "micro-variant; first SciFact-targeted skip on Direction #1)."
    ),
    parent="P182_q_proj_adaptive_rank_with_stability",
    hyperparams=0,
    generation=65,
)
def p188_p182_with_top1_sim_quartile_skip(variant: str, task: str) -> dict:
    core = _p182_core(variant, task)
    sim_r = core["sim_r"]
    sim_proj = core["sim_proj"]
    base_gate = core["base_gate"]
    Kstar = core["Kstar"]
    stable = core["stable"]
    top1_baseline = core["top1_baseline"]
    Nq = sim_r.shape[0]

    # Per-query top-1 sim
    rows = np.arange(Nq)
    top1_sim = sim_r[rows, top1_baseline]  # [Nq]

    # Per-batch upper quartile (75th percentile)
    q75 = np.quantile(top1_sim, 0.75)

    # Skip projection on upper-quartile queries (likely SciFact-style
    # over-confident pairs)
    not_upper_quartile = top1_sim < q75

    gate = base_gate & (Kstar >= 1) & stable & not_upper_quartile
    sim_out = np.where(gate[:, None], sim_proj, sim_r)
    return score_results(rank_to_results(sim_out, core["q_ids"], core["d_ids"], top_k=1000),
                         core["qrels"], k_values=K_VALUES)


# ===========================================================================
# P190 : P182 + TOP-100 ENTROPY MEDIAN SKIP
# ===========================================================================
#
# Per gen-64 steer #3(c). SciFact queries have LOW entropy of top-100
# sim distribution (concentrated answers). Skip projection IF entropy
# is BELOW per-batch median. Median is per-batch quantile -- 0 magic
# constants.
#
# Entropy is computed as Shannon entropy on softmax-normalized
# top-100 sim. Lower entropy = more concentrated = SciFact-style.
# Higher entropy = more spread = NF/Ar-style.
#
# Distinct from P188: top-1 sim quartile measures POINT confidence;
# top-100 entropy measures DISTRIBUTION shape. They are correlated
# but not redundant: SciFact has both high top-1 sim AND low entropy,
# but ArguAna can have high top-1 sim with high entropy (when many
# semantically-similar pro/con docs cluster behind top-1).
#
# Per-query gate (Principle 1):
#   base_gate AND Kstar >= 1 AND stable AND
#     entropy_top100(q) >= per_batch_median(entropy_top100)
#
# 0 hp. Cost 2x.

@register_program(
    name="P190_p182_with_low_entropy_skip",
    motivation=(
        "Micro-fix of P182 (5/6 positive, small-Sc -0.0006) per "
        "gen-64 steer #3(c). Skip Direction-#1 q-projection IF "
        "Shannon entropy of softmax-normalized top-100 sim is BELOW "
        "per-batch median. Motivation: SciFact queries have LOW "
        "entropy (concentrated answers, single-evidence-doc pattern); "
        "the destructive admissions sit there. Per-batch median is "
        "sign/quantile-derived (NO magic threshold). Distinct from "
        "P188 top-1 quartile: P188 measures point confidence, P190 "
        "measures distribution shape (Ar can be high-top-1 but high "
        "entropy due to pro/con clusters; SciFact is both high-top-1 "
        "and low entropy). 0 hp. Cost 2x. Embodies Principle 1 "
        "(per-query identity stability + per-batch entropy-quantile "
        "skip), Principle 6. SUBSTRATE: q-side adaptive-rank "
        "q-projection + per-batch top-100 entropy veto (NEW "
        "micro-variant; first entropy-based skip on q-projection "
        "substrate)."
    ),
    parent="P182_q_proj_adaptive_rank_with_stability",
    hyperparams=0,
    generation=65,
)
def p190_p182_with_low_entropy_skip(variant: str, task: str) -> dict:
    core = _p182_core(variant, task)
    sim_r = core["sim_r"]
    sim_proj = core["sim_proj"]
    base_gate = core["base_gate"]
    Kstar = core["Kstar"]
    stable = core["stable"]
    Nq, Nd = sim_r.shape

    # Top-100 sim per query
    K = min(100, Nd)
    topK_idx = np.argpartition(-sim_r, kth=K - 1, axis=1)[:, :K]
    rows = np.arange(Nq)[:, None]
    topK_sims = sim_r[rows, topK_idx]  # [Nq, K]

    # Stable softmax: subtract row max for numerical safety
    sims_shift = topK_sims - topK_sims.max(axis=1, keepdims=True)
    expx = np.exp(sims_shift)
    p = expx / expx.sum(axis=1, keepdims=True)

    # Shannon entropy in nats; 0 * log(0) handled by adding eps
    eps = 1e-12
    entropy = -(p * np.log(p + eps)).sum(axis=1)  # [Nq]

    # Per-batch median (50th percentile)
    med = np.quantile(entropy, 0.5)

    # Skip projection on LOW-entropy (SciFact-style) queries
    not_low_entropy = entropy >= med

    gate = base_gate & (Kstar >= 1) & stable & not_low_entropy
    sim_out = np.where(gate[:, None], sim_proj, sim_r)
    return score_results(rank_to_results(sim_out, core["q_ids"], core["d_ids"], top_k=1000),
                         core["qrels"], k_values=K_VALUES)


# ===========================================================================
# P192 : P104 -> P182 CASCADE
# ===========================================================================
#
# Per gen-64 steer #6 (deferred). P104 is the universal 2x avg
# champion; P182 is 5/6 positive (blocked by small-Sc). Cascading
# them on disjoint subsets:
#   - Stage 1: queries passing P104's gate (concentration AND
#     gap_confident) get P104's first-sentence anchor amp.
#   - Stage 2: queries that FAILED stage 1 but pass P182's
#     stability + Kstar gate get P182's q-projection.
#   - Other queries get baseline sim_r.
#
# Disjoint subsets: no query is double-amped. SciFact-safety
# argument: P104 fires on concentrated+gap-confident queries
# (P104 small-Sc is positive); P182's projection only acts on
# stage-1 misses, where the destructive small-Sc admissions in
# standalone P182 are STRUCTURALLY DIFFERENT (the P182 small-Sc
# blocker queries are likely IN the P104-pass set, so cascading
# REMOVES those queries from P182's domain).
#
# Cost: 3x = sim_r (1) + sim_amp (1) + sim_proj (1). Even though
# we route on disjoint subsets, all three sim matrices are computed
# in full (matrix-shaped pair_sim calls).
#
# Per-query gate (Principle 1, two independent embedding gates on
# disjoint subsets):
#   stage1_fire = concentrated AND gap_confident
#   stage2_fire = (NOT stage1_fire) AND base_gate AND
#                 Kstar >= 1 AND stable
#
# 0 hp. Cost 3x.

@register_program(
    name="P192_p104_then_p182_cascade",
    motivation=(
        "Cascade of P104 (universal 2x avg champion +0.0236) and "
        "P182 (5/6 positive, blocked by small-Sc -0.0006) on "
        "DISJOINT query subsets per gen-64 steer #6. Stage-1 = "
        "P104's first-sentence anchor amp on concentration AND "
        "gap-confident queries; stage-2 = P182's q-projection on "
        "stage-1-MISSED queries that pass P182's stability gate. "
        "No double-amp; per-query lever selection. SciFact-safety "
        "rationale: P104 (small-Sc positive) handles its eligible "
        "queries; P182's destructive small-Sc admissions are "
        "structurally likely to BE in the P104-pass set (high-"
        "confidence concentrated queries) so cascading REMOVES "
        "them from P182's domain. 0 hp. Cost 3x (sim_r + sim_amp "
        "+ sim_proj, all matrix-shaped). Embodies Principle 1 (two "
        "independent embedding-derived gates on disjoint subsets), "
        "Principle 4 (different mechanisms not fused into a single "
        "score), Principle 6 (compute lives where signal lives). "
        "SUBSTRATE: cascade of doc-side anchor amp (stage-1) + "
        "q-side adaptive-rank projection (stage-2); first stratified "
        "composition of P104 + Direction #1 substrate."
    ),
    parent="P182_q_proj_adaptive_rank_with_stability",
    hyperparams=0,
    generation=65,
)
def p192_p104_then_p182_cascade(variant: str, task: str) -> dict:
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

    # ----- Stage 1: P104 (concentration AND gap_confident, fs anchor amp)
    concentrated, top1_r = _concentration_gate(sim_r)
    confident, _, _ = _gap_confident(sim_r, k=10)
    stage1_fire = concentrated & confident

    anchor = d_fs[top1_r]
    w = (q_r * anchor).sum(axis=1).clip(min=0.0)[:, None]
    q_amp = l2norm(q_r + w * anchor)
    sim_amp = pair_sim(q_amp, d_r)  # 1x -- total 2x

    # ----- Stage 2: P182 q-projection on stage-1 MISSED queries
    top1_baseline, gap_baseline = _top2_and_gap(sim_r)
    base_gate = concentrated & (gap_baseline > 0)

    basis = _topk_orthonormal_basis(sim_r, d_r, K=5)  # [Nq, 5, D]
    coefs = np.einsum("nd,nkd->nk", q_r, basis)
    pos_mask = (coefs > 0).astype(coefs.dtype)
    Kstar = pos_mask.sum(axis=1)
    weighted_coefs = coefs * pos_mask
    q_proj_raw = np.einsum("nk,nkd->nd", weighted_coefs, basis)
    q_proj = l2norm(q_proj_raw)
    sim_proj = pair_sim(q_proj, d_r)  # 1x -- total 3x

    top1_proj = np.argmax(sim_proj, axis=1)
    stable_proj = top1_proj == top1_baseline

    stage2_fire = (~stage1_fire) & base_gate & (Kstar >= 1) & stable_proj

    # ----- Route: stage1 -> sim_amp; stage2 -> sim_proj; else -> sim_r
    sim_out = sim_r.copy()
    sim_out = np.where(stage1_fire[:, None], sim_amp, sim_out)
    sim_out = np.where(stage2_fire[:, None], sim_proj, sim_out)

    return score_results(rank_to_results(sim_out, q_ids, d_ids, top_k=1000),
                         qrels, k_values=K_VALUES)
