"""
Generation 71 programs. Following gen-70 META-FINDING:
  "GATE WIDENING ON CONFOUNDED-WEIGHT SUBSTRATES IS A NO-OP. When a per-
   query feature (gap_12) appears in BOTH the gate and the weight, gate
   widening is a no-op. Future programs must DECOUPLE the gate signal
   from the weight signal."
  AND
  "DIRECTION #3 (PAIRWISE MARGIN) IS DEAD. Both mean-centered (P197) and
   cross-LoRA TM LoRA (P209) failed."

Gen 71 follows the gen-70 steer:

  - Steer #2 (P210_l2mix_qd_top1_weight_K3_gate): Direction #1 weighted
    l2-mix substrate with DECOUPLED weight rule. Replace clip(gap_12,0)
    with clip(qd_top1,0). Same K=3 gap-confident gate (proven Sc-
    protective on this substrate). Hypothesis: with weight independent
    of gate signal, the K=3 gap gate's restrictive admit set is no longer
    confounded with the amp magnitude -- the admitted queries get a
    weight driven by ABSOLUTE confidence (qd_top1) rather than RELATIVE
    confidence (gap_12). Cost 2x. 0 hp. SUBSTRATE: weight-decoupled
    Direction #1 l2-mix with K=3 Sc-protective gate (NEW; categorically
    distinct from P204 which uses gap_12 weight, P196 which uses
    structural 50/50 weight, P207 which widens P204's gate).

  - Steer #3 (P211_post_p104_pseudo_doc_rerank): Direction #2 in TWO-
    STAGE form. Stage-1 = P104 anchor amp (the universal champion).
    Stage-2 = build pseudo-doc from POST-AMP top-3 docs (gap-weighted
    centroid in retrieval space) and re-rank by sim(pseudo_doc, d). Per-
    query Sc-protective gate: concentration AND P104-fired gate AND
    pseudo-doc top-1 == P104 top-1 (cross-stage AGREEMENT gate). Cost
    3x. 0 hp. SUBSTRATE: post-stage pseudo-doc construction from the
    P104-amplified ranking (NEW; categorically distinct from P157 which
    builds pseudo-doc from BASELINE top-3, and from P200 which uses K=3
    gap-confident gate WITHOUT P104 staging).

Both programs:
- 0 hp
- cost <= 3x (within ceiling of 6x)
- No banned archetypes:
  * K >= 100 anti-amp consensus: NO. P211 reads top-3 only.
  * 4+ LoRA fusion: NO. P210 uses 1 LoRA; P211 uses 1 LoRA.
  * PRF beyond 3 iterations: NO. P211 is two-stage (1 round of post-
    amp pseudo-doc), not iterative refinement.
  * ngram pseudo-doc / cluster centroid: NO. P211 uses gap-weighted
    centroid of top-3 actual doc EMBEDDINGS, not ngrams or cluster
    centroids over the full corpus.
  * Sentence-level max-pool: NO.
- Each has a per-query gate (Principle 1).
- Each explores a substrate NOT yet on the Pareto frontier:
  * P210: NEW weight rule on Direction #1 l2-mix (gap-decoupled).
  * P211: NEW two-stage composition of P104 + Direction #2 pseudo-doc.

Principles cited:
- P210: Principle 1 (per-query K=3 gap-confident sign gate),
        Principle 2 (full d_top1 anchor weighted by per-query absolute
        confidence qd_top1, NOT relative gap_12),
        Principle 6 (cost lives in the second sim_proj evaluation).
- P211: Principle 1 (cross-stage AGREEMENT sign gate: pseudo_doc top-1
        == P104 top-1),
        Principle 2 (POST-AMP top-3 anchor centroid is a CONCENTRATED
        anchor refined by stage-1 amp; better than baseline top-3
        centroid which P157 used),
        Principle 6 (cost 3x lives in the third sim_pseudo evaluation
        on the disjoint post-amp signal).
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
from .v46 import _top2_and_gap
from .v6 import _gap_confident
from .v64 import _k3_gap_confident_gate


# ===========================================================================
# P210 : DIRECTION #1 L2-MIX WITH WEIGHT DECOUPLED FROM GATE
# ===========================================================================
#
# Lineage: P204 (gen-69 universal at 2x +0.0093 with weight=clip(gap_12,0)
# and gate=K=3 gap-confident) + P196 (gen-67 universal at 2x +0.0089 with
# STRUCTURAL 50/50 weight and gate=batch-median qd_top1).
#
# Gen-70 META-FINDING: P207 (OR gate widening on the same gap_12-weight
# substrate) was a NO-OP because gap_12 controls BOTH admission and amp
# magnitude. Gate widening admits queries whose weight is then near-zero
# (since they're admitted via the qd_top1 branch where gap_12 is small/
# zero, killing the amp).
#
# Gen-70 steer #2(b) explicit: "untried weight rule: w=clip(qd_top1, 0)
# instead of clip(gap_12, 0) -- separates weight from gap signal".
#
# Mechanism (NEW weight rule, same gate as P204):
#   q' = l2norm(q + clip(qd_top1, 0) * d_top1)
#   gate = concentrated AND gap_12 > 0 AND gap_12 > gap_23
#
# Distinct from prior:
#   - P196: STRUCTURAL 50/50 weight + batch-median qd_top1 gate.
#   - P204: gap_12 weight + K=3 gap-confident gate (CONFOUNDED).
#   - P207: gap_12 weight + (K=3 OR batch-median) gate (NO-OP).
#   - P141: gap_12 weight + gap_12>0 gate.
#
# P210 = first time the WEIGHT signal is structurally INDEPENDENT of the
# GATE signal on this substrate. qd_top1 is the absolute top-1 cosine;
# gap_12 is the relative top-1 vs top-2 margin. They are correlated but
# NOT functionally identical, and on the K=3-admitted query subset, the
# qd_top1 weight is a non-trivial scalar (~0.5-0.9 for confident queries).
#
# Cost: 2x = sim_r (1) + sim_proj (1). 0 hp.

@register_program(
    name="P210_l2mix_qd_top1_weight_K3_gate",
    motivation=(
        "Gen-70 steer #2(b): P204 (gap_12 weight + K=3 gate) Pareto-"
        "dominated by P104 on avg (+0.0093 vs +0.0236) at same 2x cost; "
        "P207 (gen-70 OR-widened gate) was a NO-OP because gap_12 "
        "controls BOTH admission and amp magnitude (CONFOUNDED weight-"
        "gate). P210 DECOUPLES: weight = clip(qd_top1, 0) (absolute top-"
        "1 confidence), gate = concentration AND K=3 gap-confident "
        "(relative top-1 dominance, proven Sc-protective on this "
        "substrate). On admitted queries, the weight is no longer "
        "extinguished by the gate signal; the amp magnitude reflects "
        "the actual top-1 closeness to q. Hypothesis: avg lifts above "
        "P204 +0.0093 toward P196 +0.0089 baseline floor, with K=3 "
        "Sc-protection retained (since gate is unchanged). If avg "
        "exceeds P196 AND all 6 cells positive, this becomes a NEW "
        "stronger 2x universal in the Direction #1 substrate; if avg "
        "drops below P196, confirms the qd_top1 weight is too coarse "
        "and the substrate is gate-saturated. 0 hp. Cost 2x. Embodies "
        "Principle 1 (per-query K=3 gap-confident sign gate, sign-"
        "derived), Principle 2 (full d_top1 anchor weighted by per-"
        "query ABSOLUTE confidence qd_top1, decoupled from gate), "
        "Principle 6. SUBSTRATE: weight-decoupled Direction #1 l2-mix "
        "with K=3 Sc-protective gate (NEW gate-weight composition "
        "categorically distinct from P196/P204/P207/P141)."
    ),
    parent="P204_l2mix_gap_weighted_K3_gate",
    hyperparams=0,
    generation=71,
)
def p210_l2mix_qd_top1_weight_k3_gate(variant: str, task: str) -> dict:
    queries, corpus, qrels = load_mteb_task(task)
    q_r, d_r, q_ids, d_ids = encode_query_doc(variant, "retrieval", queries, corpus, task)
    q_r = l2norm(q_r)
    d_r = l2norm(d_r)

    sim_r = pair_sim(q_r, d_r)  # 1x
    Nq, Nd = sim_r.shape

    top1_idx = np.argmax(sim_r, axis=1)
    d_top1 = d_r[top1_idx]
    qd_top1 = sim_r[np.arange(Nq), top1_idx]  # absolute top-1 confidence

    # NEW: weight = clip(qd_top1, 0), decoupled from gate signal
    w = np.clip(qd_top1, 0, None)[:, None]
    q_mix = l2norm(q_r + w * d_top1)

    sim_proj = pair_sim(q_mix, d_r)  # 1x -- total 2x

    # Gate (unchanged from P204): concentration AND K=3 gap-confident
    concentrated, _ = _concentration_gate(sim_r)
    k3_gate = _k3_gap_confident_gate(sim_r)
    gate = concentrated & k3_gate

    sim_out = np.where(gate[:, None], sim_proj, sim_r)
    return score_results(rank_to_results(sim_out, q_ids, d_ids, top_k=1000),
                         qrels, k_values=K_VALUES)


# ===========================================================================
# P211 : POST-P104 PSEUDO-DOC RERANK (TWO-STAGE DIRECTION #2)
# ===========================================================================
#
# Lineage: P104 (avg champion at 2x +0.0236) + P157 (Direction #2 pseudo-
# doc construction, +0.0114 avg, 5/6 cells positive but blocked on Sc).
#
# Gen-70 steer #3 explicit: "Untried substrate at cost 3-4x: pseudo-doc
# construction in TWO STAGES -- stage-1 P104 anchor amp produces sim_p104;
# stage-2 build pseudo-doc from top-3 docs of sim_p104 (POST-AMP top-3,
# not baseline top-3) and re-rank by sim(pseudo_doc, d). Cost 3x. Per-
# query gate: concentration AND P104-fired AND top-3-pseudo-doc agrees
# with P104 top-1."
#
# Mechanism:
#   Stage 1 (P104):
#     anchor = first_sentence(d_top1_baseline)
#     w_amp = clip(<q, anchor>, 0)
#     q_amp = l2norm(q + w_amp * anchor)
#     sim_amp = pair_sim(q_amp, d_r)
#     fire_p104 = concentrated AND gap_confident
#     sim_p104 = where(fire_p104, sim_amp, sim_r)
#
#   Stage 2 (pseudo-doc from POST-AMP top-3):
#     For each query passing stage-1 fire:
#       top3_post = argpartition(-sim_p104, 3)[:, :3]   (POST-AMP top-3)
#       sims_top3 = sim_p104[q, top3_post]
#       Use SOFTMAX of sims_top3 as weights (per-query sign-derived
#       weighting; softmax normalizes to a probability simplex without
#       any magic threshold; this is PRINCIPLE-1 valid because softmax
#       over scores is a sign-monotonic transform).
#       pseudo_doc = l2norm(sum(weights[:, None] * d_r[top3_post]))
#       sim_pseudo = pair_sim(pseudo_doc, d_r)
#       AGREE = (top1(sim_pseudo) == top1(sim_p104))
#       fire_p211 = fire_p104 AND AGREE
#       sim_out = where(fire_p211, sim_pseudo, sim_p104)
#
# Cost: 3x = sim_r (1) + sim_amp (1) + sim_pseudo (1). 0 hp.
#
# Distinct from prior:
#   - P157: pseudo-doc from BASELINE top-3 (not post-amp). P211 uses
#     POST-AMP top-3 from P104, which is a refined ranking with the
#     anchor-amp signal already applied -- the top-3 set has a stronger
#     concentration on the actual evidence cluster.
#   - P200: P157 substrate with K=3 gap-confident gate (no P104 staging).
#   - P201: P104 then P196 cascade (DIFFERENT stage-2 substrate; full
#     d_top1 mix instead of pseudo-doc rerank).
#
# Per-query Sc-protective gate logic:
#   - P104 fire is the necessary first gate (concentration AND gap_conf).
#   - The pseudo-doc top-1 AGREEMENT gate ensures the post-amp pseudo-
#     doc rerank does not REVERSE the P104 decision; it can only refine
#     the ranking BELOW top-1 among confident-and-agreeing queries.
#   - On Sc, where P104's anchor amp may pull the top-1 onto a near-
#     miss, the agreement check vetoes if the pseudo-doc disagrees,
#     falling back to sim_p104 (no degrade).

@register_program(
    name="P211_post_p104_pseudo_doc_rerank",
    motivation=(
        "Gen-70 steer #3: Direction #2 in TWO-STAGE form. Stage-1 = "
        "P104 anchor amp (universal 2x avg champion +0.0236). Stage-2 = "
        "build pseudo-doc from POST-AMP top-3 (softmax-weighted "
        "centroid in retrieval space) and re-rank by sim(pseudo_doc, "
        "d). Per-query Sc-protective gate: P104-fired AND pseudo-doc "
        "top-1 == P104 top-1 (cross-stage AGREEMENT gate). The post-"
        "amp top-3 is a REFINED anchor set vs P157's baseline top-3 -- "
        "stage-1 amp has already concentrated the ranking on the "
        "evidence cluster, so the pseudo-doc centroid is more focused. "
        "The agreement gate ensures stage-2 only refines the ranking "
        "BELOW top-1 (no top-1 reversal), preserving P104's correct "
        "decisions while gaining additional precision on the rest of "
        "the top-K. 0 hp. Cost 3x = sim_r + sim_amp + sim_pseudo. "
        "Embodies Principle 1 (cross-stage top-1 agreement sign gate, "
        "sign-derived), Principle 2 (POST-AMP top-3 centroid is a more "
        "concentrated anchor than baseline top-3 used by P157), "
        "Principle 6 (cost lives in the third sim_pseudo evaluation "
        "applied to the post-amp-refined signal). SUBSTRATE: post-stage "
        "pseudo-doc construction from P104-amplified ranking (NEW; "
        "categorically distinct from P157 baseline-top-3 and from P201 "
        "cascade with full d_top1 mix). Hypothesis: if the agreement "
        "gate fires on most P104-confident queries AND the pseudo-doc "
        "rerank improves the rank position of secondary evidence docs "
        "that P104 amp left at rank 2-5, avg lifts above P104 +0.0236 "
        "toward P148 frontier (+0.0257 @ 3x). If avg ties P104 (~0.024) "
        "with one cell negative, the agreement gate is too lenient. If "
        "avg below P104, the post-amp pseudo-doc rerank actively hurts "
        "queries where the P104 top-1 is the correct evidence."
    ),
    parent="P104_p102_AND_gap_confident",
    hyperparams=0,
    generation=71,
)
def p211_post_p104_pseudo_doc_rerank(variant: str, task: str) -> dict:
    queries, corpus, qrels = load_mteb_task(task)
    q_r, d_r, q_ids, d_ids = encode_query_doc(
        variant, "retrieval", queries, corpus, task
    )

    # First-sentence anchor (P104 stage-1)
    fs_texts = first_sentence_texts(corpus, d_ids, cap_chars=500)
    d_fs = encode_texts(variant, "retrieval", fs_texts,
                        cache_tag=f"{task}-D-firstsent", role="D")

    q_r = l2norm(q_r)
    d_r = l2norm(d_r)
    d_fs = l2norm(d_fs)

    sim_r = pair_sim(q_r, d_r)  # 1x
    Nq, Nd = sim_r.shape

    # ---- Stage 1: P104 anchor amp ---------------------------------------
    concentrated, top1_r = _concentration_gate(sim_r)
    confident, _, _ = _gap_confident(sim_r, k=10)
    fire_p104 = concentrated & confident

    anchor = d_fs[top1_r]
    w_amp = (q_r * anchor).sum(axis=1).clip(min=0.0)[:, None]
    q_amp = l2norm(q_r + w_amp * anchor)
    sim_amp = pair_sim(q_amp, d_r)  # 1x -- total 2x

    sim_p104 = np.where(fire_p104[:, None], sim_amp, sim_r)

    # ---- Stage 2: pseudo-doc from POST-AMP top-3 ------------------------
    K3 = min(3, Nd)
    # Per-query top-3 indices under sim_p104 (post-amp ranking)
    top3_idx_all = np.argpartition(-sim_p104, kth=K3 - 1, axis=1)[:, :K3]  # [Nq, K3]
    rows = np.arange(Nq)[:, None]
    sims_top3 = sim_p104[rows, top3_idx_all]  # [Nq, K3]

    # Softmax-weighted centroid of top-3 docs (sign-monotonic, no magic
    # number; per-query weights sum to 1 by construction).
    smax = sims_top3 - sims_top3.max(axis=1, keepdims=True)  # numerical stability
    w_centroid = np.exp(smax)
    w_centroid = w_centroid / w_centroid.sum(axis=1, keepdims=True)  # [Nq, K3]

    # Gather doc embeddings: d_top3[q, k, dim]
    d_top3 = d_r[top3_idx_all]  # [Nq, K3, dim]
    pseudo_doc = (w_centroid[:, :, None] * d_top3).sum(axis=1)  # [Nq, dim]
    pseudo_doc = l2norm(pseudo_doc)

    sim_pseudo = pair_sim(pseudo_doc, d_r)  # 1x -- total 3x

    # ---- Cross-stage AGREEMENT gate -------------------------------------
    top1_p104 = np.argmax(sim_p104, axis=1)
    top1_pseudo = np.argmax(sim_pseudo, axis=1)
    agree = top1_p104 == top1_pseudo
    fire_p211 = fire_p104 & agree

    # On firing queries, use sim_pseudo for re-ranking; else sim_p104.
    sim_out = np.where(fire_p211[:, None], sim_pseudo, sim_p104)

    return score_results(rank_to_results(sim_out, q_ids, d_ids, top_k=1000),
                         qrels, k_values=K_VALUES)
