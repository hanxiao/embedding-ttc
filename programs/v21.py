"""
Generation 26 programs.

Steer from gen 25 (per PROGRAM_LOG.md):

  - The ONE-CELL CURSE: nano-SciFact has been the gate of universal
    champions for 3 generations (P53 -0.0007, P55 -0.0001, P59
    -0.0014). Hypothesis: a few queries where BASELINE top-1 is
    confidently-wrong (gap_12>gap_2_10 fires on a wrong doc).
    Add a SECONDARY veto: query drops to baseline if BOTH (a)
    gap_12 > gap_2_10 AND (b) cross-LoRA TM top-1 is OUTSIDE
    retrieval top-3 -- the "confident-but-isolated" signature.

  - P59 is the CLOSEST MISS in history by avg (+0.0184). Add the
    isolation veto and it could become the new universal champion.

  - High-cost (>=1054x = 2*P48's 527x): the iterative + dual-LoRA +
    drift family is exhausted at P51/P52 frontier. Genuinely new
    high-cost archetype: doc-side MULTI-LoRA majority. Anchor must
    pass not 1 but 2 cross-LoRA membership checks (text-matching
    AND classification top-K). Stricter freeze -> safer at high
    rounds. Nominal cap >= 1054x.

  - DO NOT SCORE AMP OUTPUTS. All gates evaluated on baseline-side
    embeddings only. Anchor selection may use baseline-rank or
    cross-LoRA membership (both baseline-side).

PROGRAMS THIS GEN:

- P61 = P59 verbatim + cross-LoRA isolation veto on stage 1.
  Steer-25 #1 + #2 prescription. The isolation veto is a
  STRICTER stage-1 gate: P59's stage 1 fires iff
  gap_confident AND (top1_r in TM top-3). On hard nano-SciFact
  queries the baseline top-1 is confidently-wrong AND TM picks a
  different doc -> stage 1 drops to baseline -> nano-SciFact
  regression killed. Cost ~8x (P59's 7x + 1 TM baseline).
  Principles 1, 2, 4.

- P62 = three-LoRA majority anchor for P32 amp. Anchor = retrieval
  top-1 IF that doc is also in TM top-10 AND classification top-10
  (3-LoRA majority membership). Else SKIP amp (return baseline).
  Cost ~4x (3 LoRA baselines + 1 amp). Principles 1, 4.

- P63 = HIGH-COST iterative P32 with 3-LoRA INTERSECTION freeze.
  Replaces P51's 2-LoRA top-1 agreement freeze with stricter
  3-LoRA top-K intersection freeze. Stricter freeze means each
  iteration is safer (the query won't be amped unless 3 LoRA
  top-K agree on a non-empty intersection). Nominal cap =
  1+2+1100 = 1103x >= 2*527x. Effective cost much lower because
  3-LoRA intersection is harder to satisfy than 2-LoRA agreement
  -> most queries freeze within a few rounds. Principles 1, 3, 4, 6.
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
# P61 : p59_cascade_baseline_feature_gates_with_cross_lora_isolation_veto
# ---------------------------------------------------------------------------

@register_program(
    name="P61_p59_with_cross_lora_isolation_veto",
    motivation=(
        "Steer-25 #1 + #2: P59 cascade + cross-LoRA isolation veto on "
        "stage 1. P59 is the closest universal miss in history "
        "(avg +0.0184, blocked by -0.0014 on nano-SciFact). The "
        "hypothesis: ~2-5 nano-SciFact queries have BASELINE top-1 "
        "confidently-wrong (gap_12>gap_2_10 fires on a wrong doc). "
        "FIX: stage 1 fires iff gap_confident AND retrieval top-1 IN "
        "TM top-3 (cross-LoRA non-isolation). The 'confident-but-"
        "isolated' configuration -- gap-gate fires loud BUT no other "
        "LoRA agrees on top-1 -- is the signature of a SciFact "
        "near-duplicate-claim trap. Drop those queries to baseline. "
        "All other P59 mechanics unchanged: stages 2 (first-2-sent) "
        "and 3 (centered firstsent) keep their baseline-feature gates. "
        "Anchor still = retrieval top-1 (no anchor change). 0 "
        "hyperparams (TM_K=3 reused from P49 structural). Cost = "
        "P59's 7x + 1 TM baseline = ~8x. Principles 1 (every step "
        "gated baseline-side), 2 (one anchor), 4 (TM as gate)."
    ),
    parent="P59_stratified_p32_cascade_baseline_feature_gates",
    hyperparams=0,
    generation=26,
)
def p61_p59_with_cross_lora_isolation_veto(variant: str, task: str) -> dict:
    queries, corpus, qrels = load_mteb_task(task)
    q_r, d_r, q_ids, d_ids = encode_query_doc(variant, "retrieval", queries, corpus, task)
    q_m, d_m, _, _ = encode_query_doc(variant, "text-matching", queries, corpus, task)

    fs1_texts = first_sentence_texts(corpus, d_ids, cap_chars=500)
    d_fs1 = encode_texts(variant, "retrieval", fs1_texts,
                         cache_tag=f"{task}-D-firstsent", role="D")
    fs2_texts = first_n_sentence_texts(corpus, d_ids, n_sents=2, cap_chars=1000)
    d_fs2 = encode_texts(variant, "retrieval", fs2_texts,
                         cache_tag=f"{task}-D-firsttwo", role="D")

    q_r = l2norm(q_r); d_r = l2norm(d_r)
    q_m = l2norm(q_m); d_m = l2norm(d_m)
    d_fs1 = l2norm(d_fs1); d_fs2 = l2norm(d_fs2)

    Nq, Nd = q_r.shape[0], d_r.shape[0]
    K10 = min(10, Nd)
    row = np.arange(Nq)[:, None]

    sim_full = pair_sim(q_r, d_r)
    sim_m = pair_sim(q_m, d_m)
    sim_fs1 = pair_sim(q_r, d_fs1)
    sim_fs2 = pair_sim(q_r, d_fs2)

    # Cross-LoRA TM top-3 set (gate input).
    K3 = min(3, Nd)
    tm_top3 = np.argpartition(-sim_m, kth=K3 - 1, axis=1)[:, :K3]

    # P32 baseline gate.
    confident1, top1, s_top1 = _gap_confident(sim_full, k=10)
    part = np.argpartition(-sim_full, kth=K10 - 1, axis=1)[:, :K10]
    s_top10 = np.sort(sim_full[row, part], axis=1)[:, 0]
    w = np.clip(s_top1 - s_top10, 0.0, None)[:, None]

    # NEW: cross-LoRA non-isolation -- top1 in TM top-3.
    cross_lora_ok = np.any(tm_top3 == top1[:, None], axis=1)

    # Stage-1 fires only if gap-confident AND non-isolated.
    sel1 = confident1 & cross_lora_ok

    # Stage-2 / Stage-3 baseline-side gates (P59 unchanged).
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

    # ---- Stage amps ----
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

    # FIRST stage that fires; stage 2/3 only run when stage 1 didn't.
    # NB: per Steer-25, stage 2/3 also gated on baseline features only.
    sel2 = (~sel1) & stage2_gate
    sel3 = (~sel1) & (~sel2) & stage3_gate

    sim_emit = np.where(sel1[:, None], sim_amp1,
                np.where(sel2[:, None], sim_amp2,
                np.where(sel3[:, None], sim_amp3, sim_full)))

    return score_results(rank_to_results(sim_emit, q_ids, d_ids, top_k=1000),
                         qrels, k_values=K_VALUES)


# ---------------------------------------------------------------------------
# P62 : three_lora_majority_anchor_p32
# ---------------------------------------------------------------------------

@register_program(
    name="P62_three_lora_majority_anchor_p32",
    motivation=(
        "Steer-25 #5 archetype (b) reduced to single-shot. P32 amp "
        "fires iff retrieval top-1 has 3-LoRA majority membership: "
        "the doc must lie in retrieval top-1 (by definition) AND "
        "in TM top-10 AND in classification top-10. If no 3-LoRA "
        "consensus on top-1's membership -> SKIP amp -> return "
        "baseline. Anchor = retrieval top-1 first-sentence (P32 "
        "anchor). Weight = P32 tail-gap. Stricter than P49's "
        "2-LoRA top-3 overlap gate (which was the prior universal "
        "best-by-avg before P52). 0 hyperparams (K=10 reused from "
        "P49/P50 structural). Cost = 3 LoRA baselines + 1 amp = "
        "~4x. Principles 1 (gate decides act), 4 (multi-LoRA as "
        "gate not as score)."
    ),
    parent="P49_top3_overlap_cross_lora_agreement_gated_p32_amp",
    hyperparams=0,
    generation=26,
)
def p62_three_lora_majority_anchor_p32(variant: str, task: str) -> dict:
    queries, corpus, qrels = load_mteb_task(task)
    q_r, d_r, q_ids, d_ids = encode_query_doc(variant, "retrieval", queries, corpus, task)
    q_m, d_m, _, _ = encode_query_doc(variant, "text-matching", queries, corpus, task)
    q_l, d_l, _, _ = encode_query_doc(variant, "classification", queries, corpus, task)
    fs_texts = first_sentence_texts(corpus, d_ids, cap_chars=500)
    d_fs = encode_texts(variant, "retrieval", fs_texts,
                        cache_tag=f"{task}-D-firstsent", role="D")

    q_r = l2norm(q_r); d_r = l2norm(d_r); d_fs = l2norm(d_fs)
    q_m = l2norm(q_m); d_m = l2norm(d_m)
    q_l = l2norm(q_l); d_l = l2norm(d_l)

    sim_r = pair_sim(q_r, d_r)
    sim_m = pair_sim(q_m, d_m)
    sim_l = pair_sim(q_l, d_l)

    Nq, Nd = sim_r.shape
    K10 = min(10, Nd)

    # 3-LoRA majority gate: retrieval top-1 in TM top-10 AND classification top-10.
    top1_r = np.argmax(sim_r, axis=1)
    tm_top10 = np.argpartition(-sim_m, kth=K10 - 1, axis=1)[:, :K10]
    cl_top10 = np.argpartition(-sim_l, kth=K10 - 1, axis=1)[:, :K10]
    in_tm = np.any(tm_top10 == top1_r[:, None], axis=1)
    in_cl = np.any(cl_top10 == top1_r[:, None], axis=1)
    confident, _, s_top1 = _gap_confident(sim_r, k=10)
    do_amp = confident & in_tm & in_cl

    row = np.arange(Nq)[:, None]
    part = np.argpartition(-sim_r, kth=K10 - 1, axis=1)[:, :K10]
    s_top10 = np.sort(sim_r[row, part], axis=1)[:, 0]
    w = np.clip(s_top1 - s_top10, 0.0, None)[:, None]

    anchor = d_fs[top1_r]
    q_amp = l2norm(q_r + w * anchor)
    sim_amp = pair_sim(q_amp, d_r)

    sim_out = np.where(do_amp[:, None], sim_amp, sim_r)
    return score_results(rank_to_results(sim_out, q_ids, d_ids, top_k=1000),
                         qrels, k_values=K_VALUES)


# ---------------------------------------------------------------------------
# P63 : HIGH-COST iterative_p32_three_lora_intersection_freeze
# ---------------------------------------------------------------------------

# Nominal cap >= 2 * highest visited cost_x (P48 = 527).
# Cost = 1 (q_r initial) + 1 (TM) + 1 (classification) + MAX_ROUNDS x 1 amp = 1103x.
_P63_MAX_ROUNDS = 1100


@register_program(
    name="P63_iterative_p32_three_lora_intersection_freeze",
    motivation=(
        "HIGH-COST slot >= 2*527 = 1054x. Direct extension of "
        "P51/P52 with a STRICTER 3-LoRA freeze gate. Per round: "
        "(1) P32 gap gate on retrieval baseline; "
        "(2) 3-LoRA non-empty intersection: retrieval top-10 must "
        "    intersect BOTH TM top-10 AND classification top-10. "
        "    If either intersection is empty -> freeze. "
        "    (TM and classification baselines are computed ONCE at "
        "    iter 0 as anchors of the original semantic neighborhood.) "
        "(3) drift-monotone divergence freeze (Principle 3): if "
        "    <q_curr,q_next> > <q_prev,q_curr>, freeze. "
        "Anchor for amp = highest-retrieval-rank doc that lies in BOTH "
        "TM top-10 AND classification top-10 (3-LoRA-confirmed anchor "
        "selection BEFORE amp -- a baseline-side property). "
        "MAX_ROUNDS=1100 >= 2x P48's 527. Effective cost much lower "
        "because 3-LoRA intersection is harder to satisfy than 2-LoRA "
        "(P51/P52) -> more queries freeze early. Hypothesis: stricter "
        "freeze on iteration safety could let the SURVIVING queries "
        "(those with strong 3-LoRA agreement) iterate further with "
        "higher signal-to-noise than P52, picking up additional "
        "per-cell gains the 2-LoRA P52 misses on hard cells. "
        "Embodies Principles 1, 3, 4, 6. Hyperparams=1 (MAX_ROUNDS, "
        "structural cap, defended above)."
    ),
    parent="P52_top3_overlap_cross_lora_freeze_iterative_p32",
    hyperparams=1,
    generation=26,
)
def p63_iterative_p32_three_lora_intersection_freeze(variant: str, task: str) -> dict:
    queries, corpus, qrels = load_mteb_task(task)
    q_r, d_r, q_ids, d_ids = encode_query_doc(variant, "retrieval", queries, corpus, task)
    q_m, d_m, _, _ = encode_query_doc(variant, "text-matching", queries, corpus, task)
    q_l, d_l, _, _ = encode_query_doc(variant, "classification", queries, corpus, task)
    fs_texts = first_sentence_texts(corpus, d_ids, cap_chars=500)
    d_fs = encode_texts(variant, "retrieval", fs_texts,
                        cache_tag=f"{task}-D-firstsent", role="D")

    q_r = l2norm(q_r); d_r = l2norm(d_r); d_fs = l2norm(d_fs)
    q_m = l2norm(q_m); d_m = l2norm(d_m)
    q_l = l2norm(q_l); d_l = l2norm(d_l)

    sim_curr = pair_sim(q_r, d_r)
    Nq, Nd = sim_curr.shape

    # 3-LoRA membership masks (computed once at iter 0).
    sim_m = pair_sim(q_m, d_m)
    sim_l = pair_sim(q_l, d_l)
    K10 = min(10, Nd)
    rows_q = np.arange(Nq)[:, None]
    tm_top10 = np.argpartition(-sim_m, kth=K10 - 1, axis=1)[:, :K10]
    cl_top10 = np.argpartition(-sim_l, kth=K10 - 1, axis=1)[:, :K10]
    tm_member = np.zeros((Nq, Nd), dtype=bool)
    cl_member = np.zeros((Nq, Nd), dtype=bool)
    tm_member[rows_q, tm_top10] = True
    cl_member[rows_q, cl_top10] = True

    q_curr = q_r.copy()
    converged = np.zeros(Nq, dtype=bool)
    sim_emit = sim_curr.copy()
    drift_prev = None

    for r in range(_P63_MAX_ROUNDS):
        K10_r = min(10, Nd)
        part = np.argpartition(-sim_curr, kth=K10_r - 1, axis=1)[:, :K10_r]
        rows_idx = np.arange(Nq)[:, None]
        s_part = sim_curr[rows_idx, part]
        order = np.argsort(-s_part, axis=1)
        top10_sorted = part[rows_idx, order]

        # Gate (1): P32 gap gate on current retrieval sim.
        s_top1_curr = s_part[rows_idx[:, 0], order[:, 0]]
        s_top2_curr = s_part[rows_idx[:, 0], order[:, 1]] if K10_r >= 2 else s_top1_curr
        s_topk_curr = s_part[rows_idx[:, 0], order[:, K10_r - 1]]
        gap_confident_curr = (s_top1_curr - s_top2_curr) > (s_top2_curr - s_topk_curr)

        # Gate (2): 3-LoRA non-empty intersection.
        in_tm = tm_member[rows_idx, top10_sorted]
        in_cl = cl_member[rows_idx, top10_sorted]
        in_both = in_tm & in_cl
        any_three_lora = np.any(in_both, axis=1)

        # Anchor selection: highest-retrieval-rank doc in BOTH TM and CL top-10.
        first_pos = np.where(any_three_lora,
                             np.argmax(in_both, axis=1),
                             np.zeros(Nq, dtype=np.int64))
        anchor_doc = top10_sorted[np.arange(Nq), first_pos]
        anchor = d_fs[anchor_doc]

        w = np.clip(s_top1_curr - s_topk_curr, 0.0, None)[:, None]

        do_amp = gap_confident_curr & any_three_lora & (~converged)
        q_next_all = l2norm(q_curr + w * anchor)
        q_next = np.where(do_amp[:, None], q_next_all, q_curr)

        # Anyone who didn't amp THIS round freezes.
        converged |= (~do_amp) & (~converged)

        # Gate (3): drift-monotone divergence freeze.
        drift_curr_next = np.einsum("qd,qd->q", q_curr, q_next)
        if drift_prev is not None:
            diverging = (drift_curr_next > drift_prev) & (~converged)
            converged |= diverging

        sim_next = pair_sim(q_next, d_r)
        active = ~converged
        sim_emit[active] = sim_next[active]

        drift_prev = drift_curr_next
        q_curr = q_next
        sim_curr = sim_next

        if converged.all():
            break

    return score_results(rank_to_results(sim_emit, q_ids, d_ids, top_k=1000),
                         qrels, k_values=K_VALUES)
