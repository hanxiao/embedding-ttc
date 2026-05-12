"""
Generation 69 programs. Following gen-68 META-FINDING:
  "Future programs must CENTER SciFact protection -- new substrate alone is
  not enough; the gate must explicitly veto the SciFact-borderline queries."

Gen-68 confirmed:
  - P201 cascade (P104 -> P196) was 5/6 positive at +0.0247 avg, blocked
    by small-Sc -0.0008 (1bp shy of universal). Disjoint-gate union admits
    1 borderline query that hurts small-Sc.
  - P202 entropy router FAILED on Sc (-0.0035 / -0.0098).
  - P203 per-query lambda FAILED on Sc (-0.0108 / -0.0107).

Gen 69 = Sc-PROTECTIVE substrate variants. Three programs, all 2-3x cost,
all with Sc-protective per-query gates derived from sign signals (gap
ordering, top-1 agreement across projections):

  - P204_l2mix_gap_weighted_K3_gate: Direction #1 weighted variant.
    Replaces P196's STRUCTURAL 50/50 mix with gap-weighted scalar
    (q' = l2norm(q + gap_12 * d_top1)) AND tightens the gate from
    batch-median qd_top1 to K=3 gap-confident (gap_12 > gap_23) -- the
    same Sc-protective gate that made P200 universal at +0.0114. Cost 2x.
    SUBSTRATE: Direction #1 with PER-QUERY scalar weight + K=3 gap-
    confident Sc-protective gate (NEW vs P196 + NEW vs P200 weighted).

  - P205_corpus_centered_l2mix_stability: Doc-side corpus-prior
    subtraction (Direction #6) used as PRE-PROCESSING for an l2-mix
    (Direction #1) substrate. Mean-center docs first; pick top-1 in the
    centered subspace; mix q with the prior-purified d_top1. Per-query
    gate: top-1 agreement between sim_r and sim_centered (Sc-protective:
    SciFact's borderline queries flip top-1 under prior subtraction).
    Cost 3x. SUBSTRATE: corpus-prior-purified anchor mix with cross-
    projection top-1 agreement gate (NEW; categorically distinct from
    standalone P194 prior subtraction and from P196's raw d_top1 mix).

  - P206_p104_p196_cascade_K3_residual_gate: Closure attempt for P201.
    Same cascade shape (P104 stage-1 then P196 on residual) but the
    stage-2 P196 gate is TIGHTENED from batch-median qd_top1 to the K=3
    gap-confident Sc-protective gate (gap_12 > gap_23). This explicitly
    vetoes the small-Sc borderline query that blocked P201 universality.
    Cost 3x. SUBSTRATE: P201 cascade variant with K=3 gap-confident
    stage-2 gate (NEW gate combination on existing cascade shape).

All 3 programs:
- 0 hp
- cost <= 3x
- No banned archetypes (no K>=100 anti-amp, no 4+ LoRA fusion, no PRF
  iteration, no ngram pseudo-doc, no sentence-level max-pool)
- Each has a per-query gate (Principle 1)
- Each centers Sc protection via sign-derived structural gates (gen-68
  META-FINDING)

Banned archetype check:
- K >= 100 anti-amp: NO. P206 cascade uses just two gated stages; P205
  uses top-1 from each projection (single doc per query).
- 4+ LoRA fusion: NO. All three programs use retrieval LoRA only.
- PRF beyond 3 iters: NO. Zero iteration.
- ngram pseudo-doc / cluster centroid: NO. P204/P206 use full d_top1
  embedding directly; P205 uses corpus mean of all docs (one global
  vector, not per-query cluster centroid).
- Sentence-level max-pool: NO.

Principles cited:
- P204: Principle 1 (per-query K=3 gap-confident sign gate),
        Principle 2 (full d_top1 embedding is anchor, weighted by gap_12
        per-query confidence magnitude),
        Principle 6 (cost lives only in the projection where amp is
        applied).
- P205: Principle 1 (per-query top-1-agreement sign gate across two
        projections),
        Principle 4-spirit (corpus-mean subspace as INDEPENDENT
        VOTER for top-1 stability, NOT score-fused),
        Principle 6.
- P206: Principle 1 (two independent per-query sign gates, P104 first
        then P196 K=3 gap-confident on the residual),
        Principle 6 (cost lives only on the substrate each query is
        routed to).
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


# ===========================================================================
# Helper: K=3 gap-confident gate (gap_12 > gap_23)
# ===========================================================================

def _k3_gap_confident_gate(sim_r: np.ndarray) -> np.ndarray:
    """Return mask: gap_12 > 0 AND gap_12 > gap_23. Sign-derived per query."""
    Nq, Nd = sim_r.shape
    K = 3
    if Nd < K + 1:
        # Degenerate; fall back to gap_12 > 0
        _, gap_12 = _top2_and_gap(sim_r)
        return gap_12 > 0
    topk1_idx = np.argpartition(-sim_r, kth=K, axis=1)[:, :K + 1]
    rows = np.arange(Nq)[:, None]
    topk1_sims = sim_r[rows, topk1_idx]
    order = np.argsort(-topk1_sims, axis=1)
    topk1_sims = topk1_sims[rows, order]
    gap_12 = topk1_sims[:, 0] - topk1_sims[:, 1]
    gap_23 = topk1_sims[:, 1] - topk1_sims[:, 2]
    return (gap_12 > 0) & (gap_12 > gap_23)


# ===========================================================================
# P204 : DIRECTION #1 L2-MIX WITH GAP-WEIGHTED SCALAR + K=3 GATE
# ===========================================================================
#
# Lineage: P196 (gen-67 NEW universal at 2x +0.0089, structural 50/50
# mix, batch-median qd_top1 gate) + P200 (interpolation with K=3 gap-
# confident gate, universal at 2x +0.011 avg).
#
# Han Direction #1 (2026-05-01) explicit: "l2-mix with top-1 doc
# embedding at varying weights". P196 used STRUCTURAL 50/50 weight (no
# per-query scalar). P204 fills the gap by using PER-QUERY gap_12 as the
# mix scalar AND tightens the Sc-protective gate.
#
# Mechanism:
#   q' = l2norm(q + clip(gap_12, 0) * d_top1)
#
# Per-query gate:
#   concentrated AND gap_12 > 0 AND gap_12 > gap_23
#
# Distinct from prior:
#   - P196: STRUCTURAL 50/50 mix with batch-median qd_top1 gate.
#     P204 uses PER-QUERY gap_12 weight + STRUCTURAL K=3 gap gate.
#   - P141: same gap-weighted mix but used gate = gap_12 > 0 only
#     (per gen-67 v62 P196 docstring: "P141 used q_interp = l2norm(q
#     + clip(gap_12,0)*d_top1) ... gap_12 > 0 only"). P204 tightens
#     the gate to K=3 gap-confident -- the Sc-protective gate.
#   - P200: pseudo-doc INTERPOLATION (top-3 centroid as anchor) with
#     K=3 gap gate. P204 uses RAW d_top1 (single doc) instead of
#     centroid -- categorically different anchor (per Principle 2:
#     concentrated anchor > smeared centroid on confident queries).
#
# Cost: 2x = sim_r (1) + sim_proj (1). 0 hp.

@register_program(
    name="P204_l2mix_gap_weighted_K3_gate",
    motivation=(
        "Gen-68 META: Sc protection requires a structural sign gate, not "
        "more substrates. Direction #1 explicit gap-weighted variant: "
        "q' = l2norm(q + clip(gap_12,0) * d_top1). PER-QUERY gap_12 "
        "scalar (vs P196 STRUCTURAL 50/50). K=3 gap-confident gate "
        "(concentrated AND gap_12 > 0 AND gap_12 > gap_23) -- the same "
        "Sc-protective gate that made P200 universal. Distinct from "
        "P141 (which used same weight but loose gate gap_12 > 0 only) "
        "and P200 (which used top-3 centroid anchor, not d_top1). 0 hp. "
        "Cost 2x. Embodies Principle 1 (per-query K=3 gap-confident "
        "sign gate), Principle 2 (full d_top1 anchor weighted by "
        "per-query confidence magnitude), Principle 6. SUBSTRATE: "
        "Direction #1 weighted l2-mix + K=3 Sc-protective gate (NEW "
        "combination). Hypothesis: Sc protection lifts P196's nano-Sc "
        "+0.0014 to >+0.002 by filtering the borderline-confident "
        "queries; if avg holds at P196-level (+0.009+) with all 6 cells "
        "positive, this becomes a Pareto-non-dominated entry alongside "
        "P104."
    ),
    parent="P196_l2mix_q_dtop1_sign_gated",
    hyperparams=0,
    generation=69,
)
def p204_l2mix_gap_weighted_k3_gate(variant: str, task: str) -> dict:
    queries, corpus, qrels = load_mteb_task(task)
    q_r, d_r, q_ids, d_ids = encode_query_doc(variant, "retrieval", queries, corpus, task)
    q_r = l2norm(q_r)
    d_r = l2norm(d_r)

    sim_r = pair_sim(q_r, d_r)  # 1x
    Nq, Nd = sim_r.shape

    top1 = np.argmax(sim_r, axis=1)
    d_top1 = d_r[top1]

    _, gap_12 = _top2_and_gap(sim_r)
    w = np.clip(gap_12, 0, None)[:, None]
    q_mix = l2norm(q_r + w * d_top1)

    sim_proj = pair_sim(q_mix, d_r)  # 1x -- total 2x

    concentrated, _ = _concentration_gate(sim_r)
    k3_gate = _k3_gap_confident_gate(sim_r)
    gate = concentrated & k3_gate

    sim_out = np.where(gate[:, None], sim_proj, sim_r)
    return score_results(rank_to_results(sim_out, q_ids, d_ids, top_k=1000),
                         qrels, k_values=K_VALUES)


# ===========================================================================
# P205 : CORPUS-PRIOR PURIFIED ANCHOR L2-MIX WITH STABILITY GATE
# ===========================================================================
#
# Direction #6 (corpus prior subtraction) used as PRE-PROCESSING for a
# Direction #1 (l2-mix) substrate. P194 used corpus-prior subtraction
# alone for scoring; P196 used raw d_top1 mix. P205 combines:
#   - Subtract corpus mean from all doc embeddings: d_centered =
#     l2norm(d - mean(d)).
#   - Identify top-1 under sim_r AND sim_centered (= q . d_centered).
#   - If they agree, mix q with the prior-purified d_top1 (centered):
#       q' = l2norm(q + d_centered[top1])
#   - Score with q' against the original d_r (not centered), so
#     downstream ranking is on the original retrieval space.
#
# Per-query gate (Sc-protective):
#   concentrated AND (top1_sim_r == top1_sim_centered)
#
# Rationale for Sc protection: SciFact docs share strong corpus-wide
# scientific-vocabulary bias. Removing the corpus mean reveals the
# distinctive evidence direction. If the top-1 STAYS the same after
# bias removal, the top-1 is ROBUST (its dominance does not depend on
# the corpus prior); this is the structurally safe set to amp.
# Borderline SciFact queries where top-1 changes under bias removal are
# the destructive admits in P201 -- this gate vetoes them.
#
# Cost: 3x = sim_r (1) + sim_centered (1) + sim_proj (1). 0 hp.
#
# Distinct from prior:
#   - P194: corpus prior subtraction alone (no l2-mix, no gate).
#   - P196: raw d_top1 mix (no prior purification, no agreement gate).
#   - P197: pairwise dominance under two projections (different mechanism;
#     P205 mixes the purified d_top1 into q, P197 votes pairwise).

@register_program(
    name="P205_corpus_centered_l2mix_stability",
    motivation=(
        "Gen-68 META Sc-protection: combine Direction #6 (corpus-prior "
        "subtraction) as PRE-PROCESSING with Direction #1 (l2-mix). "
        "Mean-center all docs, identify top-1 under both sim_r and "
        "sim_centered, mix q with the PRIOR-PURIFIED d_top1 (centered) "
        "ONLY if both projections agree on top-1. The agreement gate is "
        "Sc-protective: SciFact docs share strong corpus-wide bias; "
        "queries whose top-1 changes under prior subtraction are "
        "STRUCTURALLY borderline and were the P201 destructive admits. "
        "0 hp. Cost 3x. Embodies Principle 1 (per-query top-1 cross-"
        "projection agreement sign gate), Principle 4-spirit (corpus-"
        "centered subspace as INDEPENDENT VOTER for top-1 stability, "
        "NOT score-fused), Principle 6. SUBSTRATE: corpus-prior-purified "
        "d_top1 anchor mix with cross-projection agreement gate (NEW; "
        "categorically distinct from standalone P194 prior subtraction "
        "and from P196's raw d_top1 mix; the prior-purified anchor is "
        "structurally cleaner on Sc-style claim queries)."
    ),
    parent="P196_l2mix_q_dtop1_sign_gated",
    hyperparams=0,
    generation=69,
)
def p205_corpus_centered_l2mix_stability(variant: str, task: str) -> dict:
    queries, corpus, qrels = load_mteb_task(task)
    q_r, d_r, q_ids, d_ids = encode_query_doc(variant, "retrieval", queries, corpus, task)
    q_r = l2norm(q_r)
    d_r = l2norm(d_r)

    sim_r = pair_sim(q_r, d_r)  # 1x
    Nq, Nd = sim_r.shape

    # Corpus mean direction (one global vector, not per-query centroid)
    d_bar = d_r.mean(axis=0)
    d_centered = l2norm(d_r - d_bar[None, :])

    sim_c = pair_sim(q_r, d_centered)  # 1x -- total 2x

    top1_r = np.argmax(sim_r, axis=1)
    top1_c = np.argmax(sim_c, axis=1)
    agree = top1_r == top1_c

    # Prior-purified d_top1 (use centered embedding of the agreed top-1)
    d_anchor = d_centered[top1_r]
    q_mix = l2norm(q_r + d_anchor)

    sim_proj = pair_sim(q_mix, d_r)  # 1x -- total 3x

    concentrated, _ = _concentration_gate(sim_r)
    gate = concentrated & agree

    sim_out = np.where(gate[:, None], sim_proj, sim_r)
    return score_results(rank_to_results(sim_out, q_ids, d_ids, top_k=1000),
                         qrels, k_values=K_VALUES)


# ===========================================================================
# P206 : P104 -> P196 CASCADE WITH K=3 STAGE-2 GATE (P201 CLOSURE FIX)
# ===========================================================================
#
# Lineage: P201 (gen-68, 5/6 positive at +0.0247 avg, blocked by small-Sc
# -0.0008). The single blocker: P201's stage-2 (P196) gate used batch-
# median qd_top1, which admitted ONE small-Sc borderline query that
# hurt the cell.
#
# Gen-68 META-FINDING fix: replace stage-2 batch-median gate with the
# K=3 gap-confident Sc-protective gate (the same gate that made P200
# universal). The cascade shape and stage-1 gate are unchanged; only
# the stage-2 admission criterion tightens.
#
# Mechanism:
#   - sim_r, sim_p104, sim_p196 (3 sim matrices = 3x).
#   - gate_104 = concentrated AND gap_confident (P104 default).
#   - gate_196_K3 = concentrated AND gap_12>0 AND gap_12 > gap_23
#     (Sc-protective; tightened from P201's batch-median qd_top1).
#   - use sim_p104 if gate_104; else use sim_p196 if gate_196_K3 (and
#     not already P104-gated); else baseline sim_r.
#
# Cost: 3x. 0 hp.
#
# Distinct from P201: stage-2 gate is K=3 gap-confident instead of batch-
# median qd_top1. Same cascade shape, same substrates, tighter gate.

@register_program(
    name="P206_p104_p196_cascade_K3_residual_gate",
    motivation=(
        "P201 closure fix per gen-68 META: P201 cascade was 5/6 positive "
        "at +0.0247 avg, blocked by small-Sc -0.0008 (1bp shy of "
        "universal). Diagnosis: P201's stage-2 P196 gate used batch-"
        "median qd_top1, admitting ONE Sc-borderline query that flipped "
        "small-Sc destructive. P206 replaces stage-2 gate ONLY with the "
        "K=3 gap-confident Sc-protective gate (gap_12 > gap_23) -- the "
        "same gate that made P200 universal. Stage-1 P104 unchanged. "
        "Cost 3x, 0 hp. Embodies Principle 1 (two independent per-query "
        "sign gates with stage-2 explicitly Sc-protective), Principle 6. "
        "SUBSTRATE: P201 cascade variant with K=3 gap-confident stage-2 "
        "Sc-protective gate (NEW gate combination on existing cascade "
        "shape). Hypothesis: Sc-protective stage-2 gate filters the "
        "destructive small-Sc admit; if the rest of the +0.0247 lift is "
        "preserved, P206 becomes a NEW UNIVERSAL at 3x potentially "
        "near or above P148 +0.0257 (current 3x avg champ). If avg "
        "regresses below P148, P206 is dominated but still confirms "
        "the cascade-Sc-protection hypothesis is the right knob."
    ),
    parent="P201_p104_then_p196_cascade",
    hyperparams=0,
    generation=69,
)
def p206_p104_p196_cascade_k3_residual_gate(variant: str, task: str) -> dict:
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

    concentrated, top1_r = _concentration_gate(sim_r)
    confident, _, _ = _gap_confident(sim_r, k=10)
    gate_104 = concentrated & confident

    # P104 amp
    anchor = d_fs[top1_r]
    w_104 = (q_r * anchor).sum(axis=1).clip(min=0.0)[:, None]
    q_amp_104 = l2norm(q_r + w_104 * anchor)
    sim_104 = pair_sim(q_amp_104, d_r)  # 1x -- total 2x

    # P196-substrate l2-mix
    d_top1 = d_r[top1_r]
    q_mix_196 = l2norm(q_r + d_top1)
    sim_196 = pair_sim(q_mix_196, d_r)  # 1x -- total 3x

    # Sc-protective K=3 stage-2 gate (replaces P201's batch-median qd gate)
    k3_gate = _k3_gap_confident_gate(sim_r)
    gate_196_k3 = concentrated & k3_gate

    use_104 = gate_104
    use_196 = (~use_104) & gate_196_k3

    sim_out = np.where(
        use_104[:, None], sim_104,
        np.where(use_196[:, None], sim_196, sim_r)
    )
    return score_results(rank_to_results(sim_out, q_ids, d_ids, top_k=1000),
                         qrels, k_values=K_VALUES)
