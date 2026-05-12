"""
Generation 27 programs.

Steer from gen 26 (per PROGRAM_LOG.md):

  - PIVOT TO P20 LINEAGE. P20 (avg +0.0234, min +0.0011, cost 2x)
    is the silent universal AVG CHAMPION; last 12 generations all
    parented off P32 (the min champion at +0.0019/+0.0193) and
    none surpassed P20 on avg. Updated mental model: P20 = avg
    leader, P32 = min leader. Difference is ENTIRELY the per-query
    weight: P20 weight = clip(q . anchor, 0), P32 weight =
    clip(s_top1 - s_top10, 0). The simpler weight wins on avg.

  - The nano-SciFact ONE-CELL CURSE residual is now ~1 query under
    P61 (-0.00006). Crossing 0 needs either (a) STRICTER cross-LoRA
    veto, or (b) per-doc rather than per-query veto. (a) is simpler.

  - P63 confirmed: high-cost slot was UNFULFILLED in actual cost
    (1103x nominal -> 9x actual because freeze terminates fast).
    Genuine high-cost shapes for now stay tabled until P64-P67
    validate.

PROGRAMS THIS GEN:

- P64_p20_with_top1_agreement_veto: P20 (gate=gap_confident,
  weight=q.anchor, anchor=first-sent of top-1) + STRICTER
  cross-LoRA veto = retrieval top-1 == TM top-1 (exact-top-1
  agreement, P47 gate semantics). Hypothesis: P20's stronger
  avg combined with P47's strictest cross-LoRA filter could
  cure the SciFact residual without sacrificing avg as much as
  P32 lineage variants did. Cost ~3x. Principles 1, 4.

- P65_p20_with_top3_overlap_veto: P20 + LOOSER cross-LoRA veto
  = retrieval top-1 in TM top-3 (P49 gate semantics). Less
  strict than P64; expected to keep more amps active and get
  closer to P20's raw avg. Pair with P64 to triangulate
  whether STRICT or LOOSE veto is the right knob for P20
  lineage. Cost ~3x. Principles 1, 4.

- P67_p61_with_classification_isolation_veto: P61 (cascade with
  baseline-feature gates + TM isolation veto) + CL-LoRA
  isolation veto = stage 1 fires iff gap_confident AND retrieval
  top-1 in TM top-3 AND retrieval top-1 in CL top-3.
  Hypothesis: the residual nano-SciFact failure is due to ~1-2
  queries where TM agrees with retrieval but classification
  disagrees -- requiring agreement from a SECOND independent
  LoRA may catch them. Cost ~9x. Principles 1, 2, 4.
"""
from __future__ import annotations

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
    first_n_sentence_texts,
    K_VALUES,
)
from .v6 import _gap_confident


# ---------------------------------------------------------------------------
# P64 : p20_with_top1_agreement_veto
# ---------------------------------------------------------------------------

@register_program(
    name="P64_p20_with_top1_agreement_veto",
    motivation=(
        "Gen-26 PIVOT TO P20 LINEAGE prescription #1. P20 is the "
        "silent universal AVG champion (avg +0.0234, min +0.0011); "
        "P32 wins min but loses avg by 21% relative. Adopt P20 "
        "(weight = clip(q . anchor, 0), anchor = first-sent of "
        "top-1, gate = gap_confident) and add STRICTEST cross-LoRA "
        "veto = retrieval top-1 == TM top-1 (P47 exact-top-1 gate "
        "semantics). The strictest veto kills the most amps but "
        "should kill exactly the wrong ones (confidently-isolated "
        "top-1s). Pair with P65 (looser top-3 overlap) to "
        "triangulate strictness vs avg tradeoff for P20 lineage. "
        "0 hyperparams. Cost = 1x retrieval + 1x TM + amp on "
        "passing queries ~= 3x. Embodies Principles 1 (every "
        "additional step gated baseline-side), 4 (multi-LoRA as "
        "gate not as score)."
    ),
    parent="P20_gap_gated_firstsent_amp",
    hyperparams=0,
    generation=27,
)
def p64_p20_with_top1_agreement_veto(variant: str, task: str) -> dict:
    queries, corpus, qrels = load_mteb_task(task)
    q_r, d_r, q_ids, d_ids = encode_query_doc(variant, "retrieval", queries, corpus, task)
    q_m, d_m, _, _ = encode_query_doc(variant, "text-matching", queries, corpus, task)
    fs_texts = first_sentence_texts(corpus, d_ids, cap_chars=500)
    d_fs = encode_texts(variant, "retrieval", fs_texts,
                        cache_tag=f"{task}-D-firstsent", role="D")

    q_r = l2norm(q_r); d_r = l2norm(d_r); d_fs = l2norm(d_fs)
    q_m = l2norm(q_m); d_m = l2norm(d_m)

    sim_r = pair_sim(q_r, d_r)
    sim_m = pair_sim(q_m, d_m)

    # P20 gate.
    confident, top1_r, _ = _gap_confident(sim_r, k=10)
    # STRICTEST cross-LoRA veto: top-1 must match exactly across LoRAs.
    top1_m = np.argmax(sim_m, axis=1)
    cross_lora_agree = (top1_r == top1_m)

    do_amp = confident & cross_lora_agree

    # P20 anchor + weight.
    anchor = d_fs[top1_r]
    w = (q_r * anchor).sum(axis=1).clip(min=0.0)[:, None]
    q_amp = l2norm(q_r + w * anchor)
    sim_amp = pair_sim(q_amp, d_r)

    sim_out = np.where(do_amp[:, None], sim_amp, sim_r)
    return score_results(rank_to_results(sim_out, q_ids, d_ids, top_k=1000),
                         qrels, k_values=K_VALUES)


# ---------------------------------------------------------------------------
# P65 : p20_with_top3_overlap_veto
# ---------------------------------------------------------------------------

@register_program(
    name="P65_p20_with_top3_overlap_veto",
    motivation=(
        "Gen-26 PIVOT TO P20 LINEAGE prescription #2. P20 base + "
        "P49's looser top-3 overlap cross-LoRA gate: amp fires iff "
        "gap_confident AND retrieval top-1 in TM top-3. Looser than "
        "P64 (which requires exact top-1 agreement). Hypothesis: "
        "P20's avg champion status comes from amping MORE queries; "
        "the looser veto preserves more of those amps while still "
        "filtering the truly isolated false-confident top-1s. "
        "Triangulates with P64 to find the P20-lineage strictness "
        "sweet spot. 0 hyperparams (K=3 reused from P49 structural). "
        "Cost ~3x. Principles 1, 4."
    ),
    parent="P20_gap_gated_firstsent_amp",
    hyperparams=0,
    generation=27,
)
def p65_p20_with_top3_overlap_veto(variant: str, task: str) -> dict:
    queries, corpus, qrels = load_mteb_task(task)
    q_r, d_r, q_ids, d_ids = encode_query_doc(variant, "retrieval", queries, corpus, task)
    q_m, d_m, _, _ = encode_query_doc(variant, "text-matching", queries, corpus, task)
    fs_texts = first_sentence_texts(corpus, d_ids, cap_chars=500)
    d_fs = encode_texts(variant, "retrieval", fs_texts,
                        cache_tag=f"{task}-D-firstsent", role="D")

    q_r = l2norm(q_r); d_r = l2norm(d_r); d_fs = l2norm(d_fs)
    q_m = l2norm(q_m); d_m = l2norm(d_m)

    sim_r = pair_sim(q_r, d_r)
    sim_m = pair_sim(q_m, d_m)

    Nq, Nd = sim_r.shape
    K3 = min(3, Nd)

    # P20 gate.
    confident, top1_r, _ = _gap_confident(sim_r, k=10)
    # LOOSER cross-LoRA veto: top-1 in TM top-3.
    tm_top3 = np.argpartition(-sim_m, kth=K3 - 1, axis=1)[:, :K3]
    cross_lora_overlap = np.any(tm_top3 == top1_r[:, None], axis=1)

    do_amp = confident & cross_lora_overlap

    # P20 anchor + weight.
    anchor = d_fs[top1_r]
    w = (q_r * anchor).sum(axis=1).clip(min=0.0)[:, None]
    q_amp = l2norm(q_r + w * anchor)
    sim_amp = pair_sim(q_amp, d_r)

    sim_out = np.where(do_amp[:, None], sim_amp, sim_r)
    return score_results(rank_to_results(sim_out, q_ids, d_ids, top_k=1000),
                         qrels, k_values=K_VALUES)


# ---------------------------------------------------------------------------
# P67 : p61_with_classification_isolation_veto
# ---------------------------------------------------------------------------

@register_program(
    name="P67_p61_with_classification_isolation_veto",
    motivation=(
        "Gen-26 #2: tighten P61's stage-1 gate by adding CL-LoRA "
        "isolation veto. P61 is the closest universal miss in "
        "history (avg +0.0205, min -0.00006 on nano-SciFact -- "
        "essentially baseline-tied). Stage-1 fires iff gap_confident "
        "AND retrieval top-1 IN TM top-3. NEW: also require "
        "retrieval top-1 IN CL top-3. Conjunction of two independent "
        "LoRA agreements should kill the residual ~1 SciFact query "
        "where TM agrees but the doc still confidently-wrong. P61's "
        "cascade architecture (stage-2 = first-2-sent baseline gap, "
        "stage-3 = centered subspace gap) unchanged. Cross-cell "
        "trade risk: the stricter stage-1 may drop a few easy small-"
        "NF amps (P62 confirmed CL gate hurts small-NF). Net "
        "expectation: tiny avg drop, min crosses 0 -> NEW UNIVERSAL "
        "champion by avg if it lands. 0 hyperparams (K=3 reused "
        "from P61 structural). Cost = P61's 8x + 1 CL baseline = "
        "~9x. Embodies Principles 1, 2, 4. All gates baseline-side."
    ),
    parent="P61_p59_with_cross_lora_isolation_veto",
    hyperparams=0,
    generation=27,
)
def p67_p61_with_classification_isolation_veto(variant: str, task: str) -> dict:
    queries, corpus, qrels = load_mteb_task(task)
    q_r, d_r, q_ids, d_ids = encode_query_doc(variant, "retrieval", queries, corpus, task)
    q_m, d_m, _, _ = encode_query_doc(variant, "text-matching", queries, corpus, task)
    q_l, d_l, _, _ = encode_query_doc(variant, "classification", queries, corpus, task)

    fs1_texts = first_sentence_texts(corpus, d_ids, cap_chars=500)
    d_fs1 = encode_texts(variant, "retrieval", fs1_texts,
                         cache_tag=f"{task}-D-firstsent", role="D")
    fs2_texts = first_n_sentence_texts(corpus, d_ids, n_sents=2, cap_chars=1000)
    d_fs2 = encode_texts(variant, "retrieval", fs2_texts,
                         cache_tag=f"{task}-D-firsttwo", role="D")

    q_r = l2norm(q_r); d_r = l2norm(d_r)
    q_m = l2norm(q_m); d_m = l2norm(d_m)
    q_l = l2norm(q_l); d_l = l2norm(d_l)
    d_fs1 = l2norm(d_fs1); d_fs2 = l2norm(d_fs2)

    Nq, Nd = q_r.shape[0], d_r.shape[0]
    K10 = min(10, Nd)
    row = np.arange(Nq)[:, None]

    sim_full = pair_sim(q_r, d_r)
    sim_m = pair_sim(q_m, d_m)
    sim_l = pair_sim(q_l, d_l)
    sim_fs1 = pair_sim(q_r, d_fs1)
    sim_fs2 = pair_sim(q_r, d_fs2)

    K3 = min(3, Nd)
    tm_top3 = np.argpartition(-sim_m, kth=K3 - 1, axis=1)[:, :K3]
    cl_top3 = np.argpartition(-sim_l, kth=K3 - 1, axis=1)[:, :K3]

    confident1, top1, s_top1 = _gap_confident(sim_full, k=10)
    part = np.argpartition(-sim_full, kth=K10 - 1, axis=1)[:, :K10]
    s_top10 = np.sort(sim_full[row, part], axis=1)[:, 0]
    w = np.clip(s_top1 - s_top10, 0.0, None)[:, None]

    # NEW: cross-LoRA non-isolation -- top1 in TM top-3 AND CL top-3.
    in_tm = np.any(tm_top3 == top1[:, None], axis=1)
    in_cl = np.any(cl_top3 == top1[:, None], axis=1)
    cross_lora_ok = in_tm & in_cl

    sel1 = confident1 & cross_lora_ok

    # Stage-2 / Stage-3 baseline-side gates (P61 unchanged).
    def _shortlist_gap(sim, idx):
        s1 = sim[np.arange(Nq), idx[:, 0]]
        sk = sim[np.arange(Nq), idx[:, -1]]
        return s1 - sk
    fs1_gap = _shortlist_gap(sim_fs1,
                             np.argpartition(-sim_fs1, kth=K10 - 1, axis=1)[:, :K10])
    fs2_gap = _shortlist_gap(sim_fs2,
                             np.argpartition(-sim_fs2, kth=K10 - 1, axis=1)[:, :K10])
    stage2_gate = (fs2_gap > fs1_gap)

    mu = d_r.mean(axis=0, keepdims=True)
    q_c = l2norm(q_r - mu); d_c = l2norm(d_r - mu)
    sim_c = pair_sim(q_c, d_c)
    raw_gap = s_top1 - s_top10
    cpart = np.argpartition(-sim_c, kth=K10 - 1, axis=1)[:, :K10]
    cgap = _shortlist_gap(sim_c, cpart)
    stage3_gate = (cgap > raw_gap)

    q_amp1 = l2norm(q_r + w * d_fs1[top1])
    sim_amp1 = pair_sim(q_amp1, d_r)

    q_amp2 = l2norm(q_r + w * d_fs2[top1])
    sim_amp2 = pair_sim(q_amp2, d_r)

    confident_c, top1_c, s_top1_c = _gap_confident(sim_c, k=10)
    s_top10_c = np.sort(sim_c[row, cpart], axis=1)[:, 0]
    w_c = np.clip(s_top1_c - s_top10_c, 0.0, None)[:, None]
    d_fs1_c = l2norm(d_fs1 - mu)
    q_amp3 = l2norm(q_c + w_c * d_fs1_c[top1_c])
    sim_amp3 = pair_sim(q_amp3, d_c)

    sel2 = (~sel1) & stage2_gate
    sel3 = (~sel1) & (~sel2) & stage3_gate

    sim_emit = np.where(sel1[:, None], sim_amp1,
                np.where(sel2[:, None], sim_amp2,
                np.where(sel3[:, None], sim_amp3, sim_full)))

    return score_results(rank_to_results(sim_emit, q_ids, d_ids, top_k=1000),
                         qrels, k_values=K_VALUES)
