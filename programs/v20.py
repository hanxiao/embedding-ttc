"""
Generation 25 programs.

Steer from gen 24 (per PROGRAM_LOG.md):

  P55 (own-gate cascade), P56 (tail-gap cascade), P57 (tail-gap
  anchor-search) all MISSED. The lesson, confirmed 3x in one cycle:
  selectors that score AMP OUTPUTS pick the amp that LOOKS most
  confident, not the amp that IS most correct. Reliable gates must
  be on BASELINE (input) representation -- this is why P32 wins.

  Steer-23/24 #4: P38 (D2D-centrality anchor) + cross-LoRA freeze
  remains UNTRIED. Both ingredients work in isolation; combining
  them is a baseline-side enrichment with a baseline-side gate.

  Steer-24 #2: cascade architecture is salvageable IF stage gates
  are evaluated on BASELINE-side properties (not on amp output).

  Steer-24 #5 + cron-rule: HIGH-COST slot must target >= 2 *
  highest visited (P48 = 527x). Use the ONE iterative shape that
  has stayed positive (P51/P52 family: deep iterative P32 with
  cross-LoRA freeze), and elaborate the per-iter anchor selection
  with a dual-LoRA MAJORITY rule (anchor = highest-retrieval-rank
  doc that is ALSO inside TM top-K). Anchor selection is a baseline-
  side property at iter 0 and a gate-side property thereafter; no
  amp-output is ever scored.

PROGRAMS THIS GEN:

- P58 = D2D-centrality hub anchor (P38) + cross-LoRA top-3 overlap
  freeze (P49). Cost ~5x. Principles 1 (gate), 4 (TM as gate).

- P59 = stratified P32 cascade with BASELINE-FEATURE stage gates
  (Steer-24 #2). 3 stages, each gated by a sign comparison of
  baseline-side q-d quantities (no amp outputs scored). Cost ~6x.
  Principles 1, 2.

- P60 = HIGH-COST iterative P32 with DUAL-LoRA MAJORITY anchor +
  drift-monotone freeze + cross-LoRA freeze. MAX_ROUNDS=2108
  (>= 2 * highest visited cost_x = 527 = P48 cap). Per round the
  anchor for amp is the highest-retrieval-rank doc that is also
  inside the TM top-10 set computed once at iter 0. This forces
  every iteration's anchor to be cross-LoRA-confirmed BEFORE amp.
  Effective cost is bounded above by 2110x and below by ~10x once
  most queries freeze. Principles 1, 3, 4, 6.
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
# helpers
# ---------------------------------------------------------------------------

_SHORTLIST_K = 100  # P38 D2D shortlist depth (structural, not tuned)
_TM_TOPK = 10        # P49/P52 cross-LoRA top-K for overlap (structural)


def _topk_sorted(sim: np.ndarray, K: int):
    Nq, Nd = sim.shape
    K = min(K, Nd)
    topk_idx = np.argpartition(-sim, kth=K - 1, axis=1)[:, :K]
    rows = np.arange(Nq)[:, None]
    return topk_idx[rows, np.argsort(-sim[rows, topk_idx], axis=1)], rows


# ---------------------------------------------------------------------------
# P58 : d2d_centrality_anchor_cross_lora_gated
# ---------------------------------------------------------------------------

@register_program(
    name="P58_d2d_centrality_anchor_cross_lora_gated",
    motivation=(
        "Combine P38's D2D shortlist centrality hub anchor with P49's "
        "cross-LoRA top-3 overlap freeze. P38 alone was marginal; "
        "P38 + cross-LoRA gate is the explicit Steer-23/24 #4 "
        "untried hybrid. For each query: take baseline retrieval "
        "top-100 shortlist, compute K x K d2d sim within shortlist, "
        "find the topical-hub doc (argmax of mean off-diag d2d). "
        "Use that hub doc's first-sentence embedding as P32 amp "
        "anchor. AMP only fires when (a) baseline gap_12 > gap_2_10 "
        "(P32 gate) AND (b) retrieval top-1 is in TM top-3 set "
        "(cross-LoRA agreement, P49 relaxation). Both gates are "
        "BASELINE-side embedding properties (no amp output scored). "
        "Hub argmax is over a confidence-derived centrality vector, "
        "not over an output value, so Principle-1-valid. Cost ~5x: "
        "1 baseline + 1 TM baseline + 1 d2d-shortlist + 1 amp + "
        "1 cached firstsent. 0 hyperparams (K=100 and TM_K=3 are "
        "structural reused from P38 / P49)."
    ),
    parent="P38_d2d_shortlist_centrality_anchor_amp",
    hyperparams=0,
    generation=25,
)
def p58_d2d_centrality_anchor_cross_lora_gated(variant: str, task: str) -> dict:
    queries, corpus, qrels = load_mteb_task(task)
    q_r, d_r, q_ids, d_ids = encode_query_doc(variant, "retrieval", queries, corpus, task)
    q_m, d_m, _, _ = encode_query_doc(variant, "text-matching", queries, corpus, task)
    fs_texts = first_sentence_texts(corpus, d_ids, cap_chars=500)
    d_fs = encode_texts(variant, "retrieval", fs_texts,
                        cache_tag=f"{task}-D-firstsent", role="D")

    q_r = l2norm(q_r); d_r = l2norm(d_r)
    q_m = l2norm(q_m); d_m = l2norm(d_m)
    d_fs = l2norm(d_fs)

    sim_full = pair_sim(q_r, d_r)
    Nq, Nd = sim_full.shape

    # Cross-LoRA TM top-3 set (gate input).
    sim_m = pair_sim(q_m, d_m)
    K3 = min(3, Nd)
    tm_top3 = np.argpartition(-sim_m, kth=K3 - 1, axis=1)[:, :K3]

    # P32 gap gate on retrieval baseline.
    gap_confident, top1_r, _ = _gap_confident(sim_full, k=10)
    cross_lora_ok = np.any(tm_top3 == top1_r[:, None], axis=1)
    fire = gap_confident & cross_lora_ok

    # D2D centrality hub on retrieval shortlist.
    K = min(_SHORTLIST_K, Nd)
    topk_sorted, rows = _topk_sorted(sim_full, K)
    short_emb = d_r[topk_sorted]                         # (Q, K, dim)
    d2d = np.einsum("qkd,qjd->qkj", short_emb, short_emb)  # (Q, K, K)
    from . import _PAIR_EVAL_COUNTER
    _PAIR_EVAL_COUNTER[0] += int(Nq) * int(K) * int(K)
    diag_mask = np.eye(K, dtype=bool)
    d2d[:, diag_mask] = 0.0
    centrality = d2d.sum(axis=2) / max(1, K - 1)         # (Q, K)
    hub_local = np.argmax(centrality, axis=1)            # (Q,)
    hub_doc = topk_sorted[np.arange(Nq), hub_local]      # (Q,)
    anchor = d_fs[hub_doc]                               # firstsent of hub

    # P32 tail-gap weight (clipped non-negative scalar per query).
    K10 = min(10, Nd)
    part = np.argpartition(-sim_full, kth=K10 - 1, axis=1)[:, :K10]
    s_top1 = sim_full[np.arange(Nq), top1_r]
    s_top10 = np.sort(sim_full[rows[:, 0:1], part], axis=1)[:, 0]
    w_full = np.clip(s_top1 - s_top10, 0.0, None)
    w = np.where(fire, w_full, 0.0)[:, None]             # gate fold-in

    q_amp = l2norm(q_r + w * anchor)
    sim_emit = pair_sim(q_amp, d_r)
    return score_results(rank_to_results(sim_emit, q_ids, d_ids, top_k=1000),
                         qrels, k_values=K_VALUES)


# ---------------------------------------------------------------------------
# P59 : stratified_p32_cascade_baseline_feature_gates
# ---------------------------------------------------------------------------

@register_program(
    name="P59_stratified_p32_cascade_baseline_feature_gates",
    motivation=(
        "Steer-24 #2 prescription: resurrect P53 cascade with stage "
        "gates evaluated on BASELINE-side q-d sim properties only "
        "(not on amp output, which broke P55/P56). Three stages: "
        "(1) firstsent anchor in raw retrieval space; "
        "(2) first-2-sentence anchor in raw retrieval space; "
        "(3) firstsent anchor in corpus-mean-centered space. "
        "Per-stage gate is a sign comparison of two BASELINE q-d "
        "quantities, never of an amped quantity: "
        "  Stage 1 fires if gap_12 > gap_2_10 in raw (P32 gate). "
        "  Stage 2 fires if shortlist gap on first-2-sent baseline "
        "    cos(q, d_fs2) exceeds shortlist gap on firstsent "
        "    baseline cos(q, d_fs1) (i.e. the longer anchor "
        "    discriminates better on raw inputs). "
        "  Stage 3 fires if shortlist gap in centered space "
        "    exceeds shortlist gap in raw space (centering helps). "
        "Per query: pick the FIRST stage whose baseline-side gate "
        "passes; else baseline. ONE anchor per query (Principle 2), "
        "every stage gate is a baseline-side embedding sign "
        "comparison (Principle 1). 0 hyperparams (all K=10 reuse "
        "P32 structural). Cost = 1 baseline + 2 anchor-baseline "
        "sims (firstsent and first-2-sent) + 1 centered-baseline "
        "sim + 3 amp sims = ~7x worst case but most queries pick "
        "stage 1 or none."
    ),
    parent="P53_stratified_p32_cascade",
    hyperparams=0,
    generation=25,
)
def p59_stratified_p32_cascade_baseline_feature_gates(variant: str, task: str) -> dict:
    queries, corpus, qrels = load_mteb_task(task)
    q_r, d_r, q_ids, d_ids = encode_query_doc(variant, "retrieval", queries, corpus, task)

    fs1_texts = first_sentence_texts(corpus, d_ids, cap_chars=500)
    d_fs1 = encode_texts(variant, "retrieval", fs1_texts,
                         cache_tag=f"{task}-D-firstsent", role="D")
    fs2_texts = first_n_sentence_texts(corpus, d_ids, n_sents=2, cap_chars=1000)
    d_fs2 = encode_texts(variant, "retrieval", fs2_texts,
                         cache_tag=f"{task}-D-firsttwo", role="D")

    q_r = l2norm(q_r); d_r = l2norm(d_r)
    d_fs1 = l2norm(d_fs1); d_fs2 = l2norm(d_fs2)

    Nq, Nd = q_r.shape[0], d_r.shape[0]
    K10 = min(10, Nd)
    row = np.arange(Nq)[:, None]

    # ---- Baselines (used for stage gates and amp anchors) ----
    sim_full = pair_sim(q_r, d_r)                    # 1x retrieval baseline
    sim_fs1  = pair_sim(q_r, d_fs1)                  # 1x: q vs firstsent
    sim_fs2  = pair_sim(q_r, d_fs2)                  # 1x: q vs first-2-sent

    # P32 gate (Stage 1 baseline-side).
    confident1, top1, s_top1 = _gap_confident(sim_full, k=10)
    part = np.argpartition(-sim_full, kth=K10 - 1, axis=1)[:, :K10]
    s_top10 = np.sort(sim_full[row, part], axis=1)[:, 0]
    w = np.clip(s_top1 - s_top10, 0.0, None)[:, None]

    # Stage-2 baseline-side gate: shortlist-gap on first-2-sent-baseline
    # is bigger than shortlist-gap on firstsent-baseline.
    def _shortlist_gap(sim, idx):
        s1 = sim[np.arange(Nq), idx[:, 0]]
        sk = sim[np.arange(Nq), idx[:, -1]]
        return s1 - sk
    # Use SAME shortlist set (top-10 from main retrieval baseline).
    fs1_gap = _shortlist_gap(sim_fs1, np.argpartition(-sim_fs1, kth=K10 - 1, axis=1)[:, :K10])
    fs2_gap = _shortlist_gap(sim_fs2, np.argpartition(-sim_fs2, kth=K10 - 1, axis=1)[:, :K10])
    stage2_gate = (fs2_gap > fs1_gap)

    # Stage-3 baseline-side gate: centered-space shortlist gap > raw shortlist gap.
    mu = d_r.mean(axis=0, keepdims=True)
    q_c = l2norm(q_r - mu); d_c = l2norm(d_r - mu)
    sim_c = pair_sim(q_c, d_c)                       # 1x centered baseline
    raw_gap = s_top1 - s_top10
    cpart = np.argpartition(-sim_c, kth=K10 - 1, axis=1)[:, :K10]
    cgap = _shortlist_gap(sim_c, cpart)
    stage3_gate = (cgap > raw_gap)

    # ---- Stage amps (computed; one is selected per query) ----
    q_amp1 = l2norm(q_r + w * d_fs1[top1])
    sim_amp1 = pair_sim(q_amp1, d_r)                 # 1x amp 1

    q_amp2 = l2norm(q_r + w * d_fs2[top1])
    sim_amp2 = pair_sim(q_amp2, d_r)                 # 1x amp 2

    # Stage 3 amp uses centered-space top-1 + centered firstsent anchor.
    confident_c, top1_c, s_top1_c = _gap_confident(sim_c, k=10)
    s_top10_c = np.sort(sim_c[row, cpart], axis=1)[:, 0]
    w_c = np.clip(s_top1_c - s_top10_c, 0.0, None)[:, None]
    d_fs1_c = l2norm(d_fs1 - mu)
    q_amp3 = l2norm(q_c + w_c * d_fs1_c[top1_c])
    sim_amp3 = pair_sim(q_amp3, d_c)                 # 1x amp 3

    # ---- Per-query stage selection (FIRST gate that fires) ----
    sel1 = confident1                                # Stage 1
    sel2 = (~sel1) & stage2_gate                     # Stage 2
    sel3 = (~sel1) & (~sel2) & stage3_gate           # Stage 3
    sel_baseline = (~sel1) & (~sel2) & (~sel3)

    sim_emit = np.where(sel1[:, None], sim_amp1,
                np.where(sel2[:, None], sim_amp2,
                np.where(sel3[:, None], sim_amp3, sim_full)))

    return score_results(rank_to_results(sim_emit, q_ids, d_ids, top_k=1000),
                         qrels, k_values=K_VALUES)


# ---------------------------------------------------------------------------
# P60 : iterative_p32_dual_lora_majority_anchor   (HIGH-COST slot)
# ---------------------------------------------------------------------------

# Nominal cap >= 2 * highest visited cost_x (P48 = 527). Effective cost
# bounded by per-query freeze (most queries terminate within a handful
# of rounds because EITHER gap-gate fails OR cross-LoRA disagreement
# OR drift inversion freezes them).
_P60_MAX_ROUNDS = 2108


@register_program(
    name="P60_iterative_p32_dual_lora_majority_anchor",
    motivation=(
        "HIGH-COST slot >= 2 * highest visited cost_x (P48 = 527). "
        "P51/P52 are the only iterative shapes that have stayed "
        "universally positive; this program ELABORATES P52's "
        "anchor selection rule. Per round the amp anchor is NOT "
        "the current retrieval top-1, but the highest-retrieval-rank "
        "doc that is ALSO inside the TM top-10 set computed once at "
        "iter 0. This is a baseline-side dual-LoRA majority rule: "
        "anchor must be cross-LoRA-confirmed BEFORE amp (Principle 4 "
        "TM-as-gate, applied to anchor selection rather than to a "
        "binary fire/skip). Three freeze gates run every round: "
        "(1) P32 gap gate on the round's retrieval sim (gap_12 > "
        "gap_2_10) -- baseline-side; "
        "(2) cross-LoRA non-empty intersection gate: if no doc in "
        "retrieval top-10 lies in TM top-10, freeze (cross-LoRA "
        "disagreement); "
        "(3) drift-monotone divergence freeze (Principle 3): if "
        "<q_curr, q_next> > <q_prev, q_curr>, freeze (q is starting "
        "to wobble back, sign of diverging trajectory). "
        "MAX_ROUNDS=2108. Effective cost is much lower because most "
        "queries freeze within 5-10 rounds. Embodies Principles "
        "1, 3, 4, 6. NOTE: anchor selection uses argmax of "
        "RETRIEVAL RANK (a property of the input ordering), NOT "
        "argmax of an amp output, so the autopsy lesson is honored."
    ),
    parent="P52_top3_overlap_cross_lora_freeze_iterative_p32",
    hyperparams=1,  # MAX_ROUNDS structural cap, defended above
    generation=25,
)
def p60_iterative_p32_dual_lora_majority_anchor(variant: str, task: str) -> dict:
    queries, corpus, qrels = load_mteb_task(task)
    q_r, d_r, q_ids, d_ids = encode_query_doc(variant, "retrieval", queries, corpus, task)
    q_m, d_m, _, _ = encode_query_doc(variant, "text-matching", queries, corpus, task)
    fs_texts = first_sentence_texts(corpus, d_ids, cap_chars=500)
    d_fs = encode_texts(variant, "retrieval", fs_texts,
                        cache_tag=f"{task}-D-firstsent", role="D")

    q_r = l2norm(q_r); d_r = l2norm(d_r); d_fs = l2norm(d_fs)
    q_m = l2norm(q_m); d_m = l2norm(d_m)

    sim_curr = pair_sim(q_r, d_r)              # 1x retrieval baseline
    Nq, Nd = sim_curr.shape

    sim_m = pair_sim(q_m, d_m)                 # 1x TM baseline (once)
    K10 = min(_TM_TOPK, Nd)
    tm_top10 = np.argpartition(-sim_m, kth=K10 - 1, axis=1)[:, :K10]
    # Build a (Nq, Nd) bool mask: True if doc is in TM top-10 of that query.
    tm_member = np.zeros((Nq, Nd), dtype=bool)
    rows_q = np.arange(Nq)[:, None]
    tm_member[rows_q, tm_top10] = True

    q_curr = q_r.copy()
    converged = np.zeros(Nq, dtype=bool)
    sim_emit = sim_curr.copy()
    drift_prev = None

    for r in range(_P60_MAX_ROUNDS):
        # ---- Build current retrieval top-10 shortlist ----
        K10_r = min(10, Nd)
        part = np.argpartition(-sim_curr, kth=K10_r - 1, axis=1)[:, :K10_r]
        rows_idx = np.arange(Nq)[:, None]
        s_part = sim_curr[rows_idx, part]
        order = np.argsort(-s_part, axis=1)
        top10_sorted = part[rows_idx, order]                    # (Nq, K10_r)

        # ---- Gate (1): P32 gap gate ----
        s_top1_curr = s_part[rows_idx[:, 0], order[:, 0]]
        s_top2_curr = s_part[rows_idx[:, 0], order[:, 1]] if K10_r >= 2 else s_top1_curr
        s_topk_curr = s_part[rows_idx[:, 0], order[:, K10_r - 1]]
        gap_confident_curr = (s_top1_curr - s_top2_curr) > (s_top2_curr - s_topk_curr)

        # ---- Gate (2): cross-LoRA non-empty intersection ----
        in_tm = tm_member[rows_idx, top10_sorted]               # (Nq, K10_r) bool
        any_overlap = np.any(in_tm, axis=1)

        # ---- Anchor selection: highest-retrieval-rank doc in TM top-10 ----
        # If no overlap, anchor doesn't matter (won't fire). Use top-1 fallback.
        first_overlap_pos = np.where(any_overlap,
                                     np.argmax(in_tm, axis=1),  # first True idx
                                     np.zeros(Nq, dtype=np.int64))
        anchor_doc = top10_sorted[np.arange(Nq), first_overlap_pos]
        anchor = d_fs[anchor_doc]

        # Amp weight: P32 tail-gap on current sim.
        w = np.clip(s_top1_curr - s_topk_curr, 0.0, None)[:, None]

        # Decide who amps this round.
        do_amp = gap_confident_curr & any_overlap & (~converged)
        q_next_all = l2norm(q_curr + w * anchor)
        q_next = np.where(do_amp[:, None], q_next_all, q_curr)

        # Anyone who didn't amp THIS round freezes (no further updates).
        converged |= (~do_amp) & (~converged)

        # ---- Gate (3): drift-monotone divergence freeze ----
        drift_curr_next = np.einsum("qd,qd->q", q_curr, q_next)
        if drift_prev is not None:
            diverging = (drift_curr_next > drift_prev) & (~converged)
            converged |= diverging

        sim_next = pair_sim(q_next, d_r)                        # 1x amp re-rank
        active = ~converged
        sim_emit[active] = sim_next[active]

        drift_prev = drift_curr_next
        q_curr = q_next
        sim_curr = sim_next

        if converged.all():
            break

    return score_results(rank_to_results(sim_emit, q_ids, d_ids, top_k=1000),
                         qrels, k_values=K_VALUES)
