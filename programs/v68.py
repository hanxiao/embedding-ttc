"""
Generation 73 programs. Following gen-72 META-FINDING:

  "THE NANO-SC L2-MIX FAILURE IS AN AMP-DIRECTION PROBLEM, NOT A GATE
   PROBLEM. Gen 72 proved 3 ways (chunk sub-gate no-op, rank-clip no-op,
   intersection over-restricts). The remaining lever is to change the
   AMP DIRECTION on the l2-mix substrate."

Gen 73 follows the gen-72 steer:

  - Steer #1: P215_l2mix_firstsent_anchor_qd_top1_weight_K3_gate.
    Replace the AMP DIRECTION of P210 from d_top1 (full doc embedding)
    to d_fs_top1 (first-sentence extract). Same weight (clip(qd_top1, 0))
    and same gate (concentration AND K=3 gap-confident). Structurally
    midway between P104 (anchor with clip(q.anchor, 0) weight) and P210
    (full-doc l2-mix with clip(qd_top1, 0) weight). If d_top1 contains
    corpus-prior-contaminated directions on nano-Sc that d_fs_top1
    avoids, the qd_top1-weighted first-sentence mix should preserve
    P210's avg gain (+0.0236) AND fix the nano-Sc -0.0030 blocker.
    Cost 2x. 0 hp. SUBSTRATE: weight-decoupled l2-mix with FIRST-SENTENCE
    target instead of full-doc target (NEW direction-decoupled l2-mix).

  - Steer #2: P216_l2mix_adaptive_anchor_direction. PER-QUERY binary
    sign selector for the amp DIRECTION. alpha = 1.0 if cos(q, d_fs_top1)
    > cos(q, d_top1) (first-sentence is MORE aligned with q than full
    doc, suggesting full doc has irrelevant noise), else alpha = 0.0.
    q' = l2norm(q + clip(qd_top1, 0) * (alpha * d_fs_top1 + (1-alpha)
    * d_top1)). Sign-derived per-query selector picks the more aligned
    target. Cost 2x. 0 hp. SUBSTRATE: per-query adaptive amp-direction
    selector between first-sentence and full-doc on l2-mix substrate
    (NEW; categorically distinct from P215 which always uses fs and
    P210 which always uses full).

  - Steer #3: P217_cascade_p104_then_p210_disjoint. Two-stage cascade
    on DISJOINT query subsets. Stage-1: P104 anchor-amp fires on
    (concentrated AND gap_confident k=10). Stage-2: for queries where
    stage-1 did NOT fire BUT pass P210's K=3 gap-confident gate,
    apply P210's l2-mix. The two stages serve different query
    populations (no double-amp); P210 picks up confidence signal from
    queries that fail the looser k=10 gate but pass the sharper local
    K=3 gate. Cost 3x. 0 hp. SUBSTRATE: disjoint-subset cascade routing
    (P104 + P210) (NEW; categorically distinct from P201 which cascades
    P104+P196 with different gating).

All three programs:
- 0 hp
- cost <= 3x (within ceiling of 6x)
- No banned archetypes:
  * K >= 100 anti-amp consensus: NO. None.
  * 4+ LoRA fusion: NO. All use 1 LoRA (retrieval).
  * PRF beyond 3 iterations: NO. P217 is two-stage on disjoint sets.
  * ngram pseudo-doc / cluster centroid: NO.
  * Sentence-level max-pool: NO.
- Each has a per-query gate (Principle 1).
- Each explores a NEW substrate / composition.

Principles cited:
- P215: Principle 1 (per-query K=3 gap-confident sign gate),
        Principle 2 (first-sentence anchor weighted by qd_top1),
        Principle 6 (cost 2x).
- P216: Principle 1 (per-query binary sign selector for amp-direction),
        Principle 2 (adaptive between two anchor sources),
        Principle 6 (cost 2x).
- P217: Principle 1 (disjoint cascade gating),
        Principle 2 (P104's first-sentence anchor on stage-1 pop),
        Principle 6 (cost 3x).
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
from .v34 import _concentration_gate
from .v6 import _gap_confident
from .v64 import _k3_gap_confident_gate


# ===========================================================================
# P215 : L2-MIX WITH FIRST-SENTENCE ANCHOR + qd_top1 WEIGHT + K=3 GATE
# ===========================================================================
#
# Lineage: P210 (gen-71, +0.0236 avg @ 2x, nano-Sc -0.0030)
#        + P104 (universal @ 2x +0.0236, uses d_fs_top1 anchor)
#
# P210 uses full d_top1 as the mix target; P104 uses d_fs_top1. P210
# matched P104 avg but failed nano-Sc; gen-72 META concluded the issue
# is the AMP DIRECTION (d_top1 contains irrelevant noise that d_fs_top1
# does not). P215 swaps the mix target while keeping P210's weight rule
# (clip(qd_top1, 0)) and gate (K=3 + concentration). This isolates the
# direction lever from the weight/gate levers.
#
# Distinct from P104:
#   - P104: q' = l2norm(q + clip(<q, anchor>, 0) * anchor)  (anchor.q weight)
#   - P215: q' = l2norm(q + clip(qd_top1, 0)   * anchor)  (qd_top1 weight)
#   The weight signal differs: P104's weight is the cosine of q and the
#   FIRST-SENTENCE extract (sub-doc alignment); P215's weight is the
#   cosine of q and the FULL doc (broader semantic match). qd_top1 is
#   typically larger than <q, d_fs_top1> so the amp magnitude is
#   structurally stronger in P215.
#
# Distinct from P210:
#   - P210: amp direction = d_top1 (full doc embedding)
#   - P215: amp direction = d_fs_top1 (first-sentence extract)
#
# Cost: 2x = sim_r + sim_proj. 0 hp.

@register_program(
    name="P215_l2mix_firstsent_anchor_qd_top1_weight_K3_gate",
    motivation=(
        "Gen-72 steer #1: P210 ties P104 avg (+0.0236) at 2x but fails "
        "universality on nano-Sc -0.0030; gen-72 META concluded the "
        "failure is in the AMP DIRECTION, not the gate. P210 mixes q "
        "with the FULL doc embedding d_top1; P104 mixes q with the "
        "first-sentence extract d_fs_top1. On nano-Sc, d_top1 contains "
        "corpus-prior-contaminated directions (rest of the doc that "
        "isn't the actual evidence) that d_fs_top1 strips out. P215 "
        "isolates the direction lever: keeps P210's qd_top1 weight and "
        "K=3 gate, but swaps mix target to d_fs_top1. If avg holds at "
        "P210/P104 ceiling (+0.0236) AND nano-Sc lifts to >=0, P215 "
        "becomes a NEW universal at 2x with stronger amp magnitude than "
        "P104 (qd_top1 weight > <q, anchor> weight on confident queries). "
        "If avg drops below P104 +0.0236, the qd_top1 weight is "
        "incompatible with the first-sentence target. 0 hp. Cost 2x. "
        "Embodies Principle 1 (per-query K=3 gap-confident sign gate), "
        "Principle 2 (first-sentence ANCHOR is a CONCENTRATED anchor, "
        "weighted by absolute confidence qd_top1), Principle 6. "
        "SUBSTRATE: weight-decoupled l2-mix with FIRST-SENTENCE target "
        "(NEW direction-decoupled l2-mix; categorically distinct from "
        "P210 full-doc target and P104 anchor.q weight)."
    ),
    parent="P210_l2mix_qd_top1_weight_K3_gate",
    hyperparams=0,
    generation=73,
)
def p215_l2mix_firstsent_anchor_qd_top1_weight_k3_gate(variant: str, task: str) -> dict:
    queries, corpus, qrels = load_mteb_task(task)
    q_r, d_r, q_ids, d_ids = encode_query_doc(
        variant, "retrieval", queries, corpus, task
    )
    fs_texts = first_sentence_texts(corpus, d_ids, cap_chars=500)
    d_fs = encode_texts(
        variant, "retrieval", fs_texts,
        cache_tag=f"{task}-D-firstsent", role="D"
    )

    q_r = l2norm(q_r)
    d_r = l2norm(d_r)
    d_fs = l2norm(d_fs)

    sim_r = pair_sim(q_r, d_r)  # 1x
    Nq, Nd = sim_r.shape

    top1_idx = np.argmax(sim_r, axis=1)
    qd_top1 = sim_r[np.arange(Nq), top1_idx]  # absolute top-1 confidence
    anchor = d_fs[top1_idx]  # FIRST-SENTENCE target

    # Weight = clip(qd_top1, 0) (decoupled from gate signal); apply to anchor.
    w = np.clip(qd_top1, 0, None)[:, None]
    q_mix = l2norm(q_r + w * anchor)
    sim_proj = pair_sim(q_mix, d_r)  # 1x -- total 2x

    # Gate (P210's): concentration AND K=3 gap-confident
    concentrated, _ = _concentration_gate(sim_r)
    k3_gate = _k3_gap_confident_gate(sim_r)
    gate = concentrated & k3_gate

    sim_out = np.where(gate[:, None], sim_proj, sim_r)
    return score_results(
        rank_to_results(sim_out, q_ids, d_ids, top_k=1000),
        qrels, k_values=K_VALUES,
    )


# ===========================================================================
# P216 : L2-MIX WITH PER-QUERY ADAPTIVE AMP-DIRECTION (FS vs FULL)
# ===========================================================================
#
# Lineage: P210 (full-doc target) + P215 (first-sentence target).
#
# Per-query binary sign selector picks the amp DIRECTION based on which
# target is MORE ALIGNED with q. If <q, d_fs_top1> > <q, d_top1>, the
# first-sentence extract is the cleaner alignment (less noise in the
# rest of the doc) -> use d_fs_top1. Otherwise, the full doc IS the
# alignment (first sentence is uninformative or generic) -> use d_top1.
#
# This is sign-derived per-query, no magic threshold. It adaptively
# routes per-query to the better of the two amp directions.
#
# Cost: 2x = sim_r + sim_proj. 0 hp.

@register_program(
    name="P216_l2mix_adaptive_anchor_direction",
    motivation=(
        "Gen-72 steer #2: P210 (full-doc target) and P215 (first-sentence "
        "target) each have different failure profiles -- P210 fails on "
        "nano-Sc where d_top1 has corpus-prior noise; P215 may underperform "
        "on queries where the first sentence is generic boilerplate. "
        "Per-query alpha = 1 if <q, d_fs_top1> > <q, d_top1> (first-sentence "
        "is more aligned, suggesting rest of doc is noisy) else alpha = 0 "
        "(full doc is the clean alignment). Sign-derived binary selector, "
        "no magic threshold. q' = l2norm(q + clip(qd_top1, 0) * "
        "(alpha * d_fs_top1 + (1-alpha) * d_top1)). Adaptive routing should "
        "match-or-exceed both P210 and P215 cell-by-cell on the cells where "
        "each excels, and should specifically protect nano-Sc by routing "
        "noisy-doc queries to the first-sentence target. 0 hp. Cost 2x. "
        "Embodies Principle 1 (per-query binary sign selector), Principle 2 "
        "(adaptive concentrated anchor source), Principle 6. SUBSTRATE: "
        "per-query adaptive amp-direction selector between first-sentence "
        "and full-doc on l2-mix substrate (NEW; categorically distinct "
        "from P210 fixed-full and P215 fixed-fs)."
    ),
    parent="P210_l2mix_qd_top1_weight_K3_gate",
    hyperparams=0,
    generation=73,
)
def p216_l2mix_adaptive_anchor_direction(variant: str, task: str) -> dict:
    queries, corpus, qrels = load_mteb_task(task)
    q_r, d_r, q_ids, d_ids = encode_query_doc(
        variant, "retrieval", queries, corpus, task
    )
    fs_texts = first_sentence_texts(corpus, d_ids, cap_chars=500)
    d_fs = encode_texts(
        variant, "retrieval", fs_texts,
        cache_tag=f"{task}-D-firstsent", role="D"
    )

    q_r = l2norm(q_r)
    d_r = l2norm(d_r)
    d_fs = l2norm(d_fs)

    sim_r = pair_sim(q_r, d_r)  # 1x
    Nq, Nd = sim_r.shape

    top1_idx = np.argmax(sim_r, axis=1)
    qd_top1 = sim_r[np.arange(Nq), top1_idx]
    d_top1 = d_r[top1_idx]
    d_fs_top1 = d_fs[top1_idx]

    # Per-query alignment scores for the two candidate amp targets.
    align_fs = (q_r * d_fs_top1).sum(axis=1)
    align_full = qd_top1
    # Sign-derived binary selector: alpha=1 -> use first-sentence extract.
    use_fs = align_fs > align_full
    alpha = use_fs.astype(np.float32)[:, None]

    target = alpha * d_fs_top1 + (1.0 - alpha) * d_top1  # not l2-normed
    # Re-normalize the blended target (could be a tied pair so blend = single).
    target = l2norm(target)

    w = np.clip(qd_top1, 0, None)[:, None]
    q_mix = l2norm(q_r + w * target)
    sim_proj = pair_sim(q_mix, d_r)  # 1x -- total 2x

    # Same gate as P210/P215: concentration AND K=3 gap-confident
    concentrated, _ = _concentration_gate(sim_r)
    k3_gate = _k3_gap_confident_gate(sim_r)
    gate = concentrated & k3_gate

    sim_out = np.where(gate[:, None], sim_proj, sim_r)
    return score_results(
        rank_to_results(sim_out, q_ids, d_ids, top_k=1000),
        qrels, k_values=K_VALUES,
    )


# ===========================================================================
# P217 : DISJOINT CASCADE - P104 (k=10 gap_conf) THEN P210 (K=3) ON LEFTOVERS
# ===========================================================================
#
# Lineage: P104 (universal avg champion @ 2x +0.0236, fires on
#                concentrated AND gap_conf_k10)
#        + P210 (matches avg @ 2x +0.0236, fails nano-Sc, fires on
#                concentrated AND k3_gap_confident)
#
# Stage routing logic:
#   fire_p104 = concentrated AND gap_conf_k10
#   fire_p217_stage2 = (NOT fire_p104) AND concentrated AND k3_gap_confident
#
# The two stages are by construction DISJOINT (no double-amp). Stage-2
# captures queries where the BROADER k=10 gap test fails (top-1 doesn't
# stand out from top-10 tail) but the LOCAL K=3 sharpness test passes
# (top-1 stands out from top-3 -- a sharp local cluster but not isolated
# from rank 4-10). On these "locally sharp" queries, the l2-mix may
# productively pull q into the local cluster while the broader noise
# avoids polluting because P104's anchor-amp is no longer running on
# these queries.
#
# This is NOT intersection (P214 already proved intersection over-
# restricts at 3x cost). It is disjoint routing -- each substrate gets
# its NATIVE pass set, no cross-substrate veto. The Sc-protection is
# inherited from each substrate's own gate behavior on its own pass set.
#
# Cost: 3x = sim_r (1) + sim_amp (1, P104) + sim_proj (1, P210). 0 hp.

@register_program(
    name="P217_cascade_p104_then_p210_disjoint",
    motivation=(
        "Gen-72 steer #3: instead of intersection (P214 over-restricted "
        "to +0.0200 avg at 3x), route queries to the BETTER substrate "
        "per query on DISJOINT subsets. Stage-1 = P104 fires on "
        "(concentrated AND gap_conf_k10). Stage-2 = P210 l2-mix fires "
        "ONLY on queries where stage-1 did NOT fire BUT pass "
        "(concentrated AND K=3 gap-confident). Disjoint by construction. "
        "Stage-2 captures 'locally sharp' queries (sharp top-1 vs top-3, "
        "fuzzy top-1 vs top-10) where l2-mix may productively concentrate "
        "into the local cluster. P210's known nano-Sc failures on its "
        "FULL pass set may not appear on the smaller stage-2-only subset "
        "(those queries are precisely the ones P104 already handled "
        "successfully and removed from stage-2). 0 hp. Cost 3x. Embodies "
        "Principle 1 (disjoint cascade gating: stage-2 fires only when "
        "stage-1 did NOT), Principle 2 (P104 first-sentence anchor on "
        "stage-1 pop, P210 full-doc l2-mix on stage-2 pop), Principle 6 "
        "(cost 3x). SUBSTRATE: disjoint-subset cascade routing (P104 + "
        "P210) (NEW; categorically distinct from P214 intersection at "
        "3x and from P201 cascade with P196)."
    ),
    parent="P104_p102_AND_gap_confident",
    hyperparams=0,
    generation=73,
)
def p217_cascade_p104_then_p210_disjoint(variant: str, task: str) -> dict:
    queries, corpus, qrels = load_mteb_task(task)
    q_r, d_r, q_ids, d_ids = encode_query_doc(
        variant, "retrieval", queries, corpus, task
    )
    fs_texts = first_sentence_texts(corpus, d_ids, cap_chars=500)
    d_fs = encode_texts(
        variant, "retrieval", fs_texts,
        cache_tag=f"{task}-D-firstsent", role="D"
    )

    q_r = l2norm(q_r)
    d_r = l2norm(d_r)
    d_fs = l2norm(d_fs)

    sim_r = pair_sim(q_r, d_r)  # 1x
    Nq, Nd = sim_r.shape

    # ---- Shared upstream signal ----
    concentrated, top1_idx = _concentration_gate(sim_r)
    confident_k10, _, _ = _gap_confident(sim_r, k=10)
    k3_gate = _k3_gap_confident_gate(sim_r)

    fire_p104 = concentrated & confident_k10
    fire_p217_stage2 = (~fire_p104) & concentrated & k3_gate

    # ---- Stage 1: P104 anchor amp ----
    anchor = d_fs[top1_idx]
    w_amp = (q_r * anchor).sum(axis=1).clip(min=0.0)[:, None]
    q_amp = l2norm(q_r + w_amp * anchor)
    sim_amp = pair_sim(q_amp, d_r)  # 1x -- total 2x

    # ---- Stage 2: P210 l2-mix (qd_top1 weight) ----
    qd_top1 = sim_r[np.arange(Nq), top1_idx]
    d_top1 = d_r[top1_idx]
    w_mix = np.clip(qd_top1, 0, None)[:, None]
    q_mix = l2norm(q_r + w_mix * d_top1)
    sim_proj = pair_sim(q_mix, d_r)  # 1x -- total 3x

    # ---- Disjoint routing ----
    sim_out = sim_r.copy()
    sim_out[fire_p104] = sim_amp[fire_p104]
    sim_out[fire_p217_stage2] = sim_proj[fire_p217_stage2]

    return score_results(
        rank_to_results(sim_out, q_ids, d_ids, top_k=1000),
        qrels, k_values=K_VALUES,
    )
