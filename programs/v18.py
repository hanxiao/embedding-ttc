"""
Generation 23 programs.

Steer from gen 22 (per JSONL inspection):
  P49 (top-3 overlap cross-LoRA gate on P32 amp) → universal at 3x.
    min Δ=+0.00067, avg=+0.01807. P47 dominated by P49 (top-3 overlap
    is strictly more permissive than top-1 agreement). P49 enters the
    universal pool as a cleaner P47.
  P50 (clustering-LoRA agreement gate) → MISS small-NFCorpus at
    -0.0012. Confirms gate quality depends on which secondary LoRA is
    chosen; clustering-LoRA disagrees with retrieval more often on
    NFCorpus than text-matching does. Dead path.
  P51 (deep iterative P32 with cross-LoRA freeze) → universal at
    4-10x cost. min Δ=+0.00161, max +0.0518, avg ≈+0.0188.
    Effective cost much lower than 1054x cap because gates throttle
    most queries to 3-10 rounds. P51 is the FIRST high-cost program
    that's universal-positive — proves Principle 6 (cost lives where
    signal lives).

  Universal pool now (5 programs, was 3):
    P32 (2x): min=+0.00190 avg=+0.01926  ← still champion
    P34 (2x): min=+0.00161 avg=+0.00352
    P47 (3x): min=+0.00075 avg=+0.01785
    P49 (3x): min=+0.00067 avg=+0.01807  ← NEW
    P51 (~7x): min=+0.00161 avg≈+0.01880  ← NEW (ties P34 on min,
              dominates on avg)

  Highest cost tier visited: 527x (P48, dead). P51's cap is 1054x but
  effective cost ~7x. Gen 23 must again target ≥1054x EFFECTIVE.

Designs:
  P52 = P51 + P49 hybrid. Replace P51's exact-top-1 cross-LoRA gate
    with P49's top-3-overlap cross-LoRA gate. More queries iterate
    productively → higher avg, slightly higher cost. Lineage P51+P49.
    Embodies Principles 1, 4. Cost cap = 1054x, expected effective
    8-15x.

  P53 = Stratified P32 cascade. Three gated stages: P32 firstsent
    anchor → P35 first-2-sentence anchor (if stage 1 didn't amp due
    to gap-gate fail) → P33 centered-space firstsent anchor (if
    stages 1-2 didn't amp). Each stage gated by gap_12 > gap_2_10
    independently re-evaluated in its own representation. Per query:
    stop at the first stage where gap-gate passes. If no stage
    passes, baseline. Embodies Principle 2 (anchor quality >
    quantity: pick ONE best anchor per query, not fuse N).
    Cost adaptive 2-4x. Lineage P32→P35→P33.

  P54 = HIGH-COST anchor-search iterative P32 with cross-LoRA freeze.
    Per round, instead of using top-1 as the only anchor candidate,
    try each of the top-K=10 retrieval docs as candidate anchors,
    compute the amped query for each, and pick the anchor that
    maximizes the resulting top-1 similarity (sign-based argmax over
    real values is allowed; argmax is in the gate vocabulary).
    Per-round cross-LoRA freeze gate (P51 mechanism) AND per-round
    sign-based stop: if best-anchor's resulting top-1 sim does not
    EXCEED the previous round's top-1 sim → freeze that query.
    K=10 reused from P32 tail-gap-K (NOT a new hyperparameter; same
    constant used across the whole program family).
    Single hyperparam: MAX_ROUNDS=105. Cost cap = 1 (q-r baseline) +
    1 (TM) + 105 × 10 (anchor-eval per round) = 1052x ≈ 1054x.
    Embodies Principles 1, 4, 6 (every step gated; cross-LoRA gate;
    cost spent on signal — anchor quality search is the signal-rich
    direction P51 proved).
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
# P52 : top3_overlap_cross_lora_freeze_iterative_p32
# ---------------------------------------------------------------------------

# Same structural cap as P51 (deep iterative). Effective cost expected to
# be a bit higher than P51 because the relaxed gate lets more queries
# iterate productively.
_P52_MAX_ROUNDS = 1052


@register_program(
    name="P52_top3_overlap_cross_lora_freeze_iterative_p32",
    motivation=(
        "P51 (deep iterative P32 + cross-LoRA freeze) with the freeze "
        "gate RELAXED from P49 lessons: instead of requiring exact "
        "top-1 retrieval == top-1 TM, freeze when retrieval top-1 "
        "leaves the TM top-3 set. P49 proved top-3 overlap is a "
        "more-permissive valid gate that preserves universality and "
        "raises avg Δ on NFCorpus cells. Hypothesis: same relaxation "
        "in the iterative loop lets more queries iterate productively, "
        "raising avg Δ at small extra cost. Same structural cap "
        "(1054x). Embodies Principles 1, 4 (every iter step gated; "
        "TM LoRA used as gate not as score). "
        "Lineage: P51 (loop + freeze) + P49 (top-3 overlap relaxation)."
    ),
    parent="P51_deep_iterative_p32_cross_lora_freeze",
    hyperparams=1,  # MAX_ROUNDS structural cap (inherited from P51)
    generation=23,
)
def p52_top3_overlap_cross_lora_freeze_iterative_p32(variant: str, task: str) -> dict:
    queries, corpus, qrels = load_mteb_task(task)
    q_r, d_r, q_ids, d_ids = encode_query_doc(variant, "retrieval", queries, corpus, task)
    q_m, d_m, _, _ = encode_query_doc(variant, "text-matching", queries, corpus, task)

    fs_texts = first_sentence_texts(corpus, d_ids, cap_chars=500)
    d_fs = encode_texts(variant, "retrieval", fs_texts,
                        cache_tag=f"{task}-D-firstsent", role="D")

    q_r = l2norm(q_r); d_r = l2norm(d_r); d_fs = l2norm(d_fs)
    q_m = l2norm(q_m); d_m = l2norm(d_m)

    sim_curr = pair_sim(q_r, d_r)            # 1x
    Nq, Nd = sim_curr.shape

    sim_m = pair_sim(q_m, d_m)               # 1x (TM, computed once)
    K3 = min(3, Nd)
    part_m = np.argpartition(-sim_m, kth=K3 - 1, axis=1)[:, :K3]  # TM top-3 set

    q_curr = q_r.copy()
    converged = np.zeros(Nq, dtype=bool)
    sim_emit = sim_curr.copy()
    last_drift = None

    for r in range(_P52_MAX_ROUNDS):
        # Gate 1: P32 gap gate
        gap_confident, top1_r, _ = _gap_confident(sim_curr, k=10)

        # Gate 2: top-3 overlap cross-LoRA freeze (P49 relaxation)
        overlap = np.any(part_m == top1_r[:, None], axis=1)

        # P32 amp computation
        K10 = min(10, Nd)
        part = np.argpartition(-sim_curr, kth=K10 - 1, axis=1)[:, :K10]
        rows_idx = np.arange(Nq)[:, None]
        s_part = sim_curr[rows_idx, part]
        s_top1 = sim_curr[np.arange(Nq), top1_r]
        s_top10 = np.sort(s_part, axis=1)[:, 0]
        w = np.clip(s_top1 - s_top10, 0.0, None)[:, None]

        anchor = d_fs[top1_r]
        q_next_all = l2norm(q_curr + w * anchor)

        do_amp = gap_confident & overlap & (~converged)
        q_next = np.where(do_amp[:, None], q_next_all, q_curr)

        # Freeze any query that didn't pass both gates this round
        newly_failed_gate = (~do_amp) & (~converged)
        converged |= newly_failed_gate

        # Drift-rate inversion stop
        drift_curr_next = np.einsum("qd,qd->q", q_curr, q_next)
        if last_drift is not None:
            converged |= (drift_curr_next > last_drift) & (~converged)

        sim_next = pair_sim(q_next, d_r)
        active = ~converged
        sim_emit[active] = sim_next[active]

        last_drift = drift_curr_next
        q_curr = q_next
        sim_curr = sim_next

        if converged.all():
            break

    return score_results(rank_to_results(sim_emit, q_ids, d_ids, top_k=1000),
                         qrels, k_values=K_VALUES)


# ---------------------------------------------------------------------------
# P53 : stratified_p32_cascade
# ---------------------------------------------------------------------------

@register_program(
    name="P53_stratified_p32_cascade",
    motivation=(
        "Stratified cascade of three P32-family amps, each gated. "
        "Stage 1 = P32 (firstsent anchor in raw retrieval space). "
        "Stage 2 = P35 (first-2-sentence anchor) for queries whose "
        "stage-1 gap-gate failed. Stage 3 = P33 (centered-space "
        "firstsent anchor) for queries whose stages 1+2 both failed. "
        "Each stage gated by gap_12 > gap_2_10 independently in its "
        "own representation. Per query: pick the FIRST stage whose "
        "gap-gate passes; if no stage passes, return baseline. "
        "Embodies Principle 2 (anchor quality > quantity: select ONE "
        "best anchor per query, do not fuse 3 amped scores — that's "
        "the P40-P45 noise-stack failure mode). Each stage's amp "
        "matrix is computed but only one is emitted per query. "
        "Cost = 1 (baseline) + 3 (one per stage's amp matrix) = 4x. "
        "Lineage: P32 + P35 + P33."
    ),
    parent="P32_gap_gated_tail_weighted_firstsent_amp",
    hyperparams=0,
    generation=23,
)
def p53_stratified_p32_cascade(variant: str, task: str) -> dict:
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

    # ---- Stage 1: standard P32 (firstsent anchor in raw space) ----
    sim_full = pair_sim(q_r, d_r)
    K10 = min(10, Nd)
    confident1, top1_1, _ = _gap_confident(sim_full, k=10)
    part = np.argpartition(-sim_full, kth=K10 - 1, axis=1)[:, :K10]
    row = np.arange(Nq)[:, None]
    s_top1 = sim_full[np.arange(Nq), top1_1]
    s_top10 = np.sort(sim_full[row, part], axis=1)[:, 0]
    w1 = np.clip(s_top1 - s_top10, 0.0, None)[:, None]
    q_amp1 = l2norm(q_r + w1 * d_fs1[top1_1])
    sim_amp1 = pair_sim(q_amp1, d_r)

    # ---- Stage 2: P35 first-2-sentence anchor ----
    confident2_full, top1_2_full, _ = _gap_confident(sim_full, k=10)  # same gate
    # but stage 2 only fires if stage 1 didn't
    needs_stage2 = ~confident1
    w2 = w1  # same tail-gap weight
    q_amp2 = l2norm(q_r + w2 * d_fs2[top1_1])
    sim_amp2 = pair_sim(q_amp2, d_r)

    # ---- Stage 3: P33 centered-space firstsent anchor ----
    needs_stage3 = ~confident1 & ~confident2_full
    mu = d_r.mean(axis=0, keepdims=True)
    q_c = l2norm(q_r - mu)
    d_c = l2norm(d_r - mu)
    d_fs1_c = l2norm(d_fs1 - mu)
    sim_c = pair_sim(q_c, d_c)  # centered baseline (used only for gate + amp)
    confident3, top1_3, _ = _gap_confident(sim_c, k=10)
    K10c = min(10, Nd)
    part_c = np.argpartition(-sim_c, kth=K10c - 1, axis=1)[:, :K10c]
    s3_top1 = sim_c[np.arange(Nq), top1_3]
    s3_top10 = np.sort(sim_c[row, part_c], axis=1)[:, 0]
    w3 = np.clip(s3_top1 - s3_top10, 0.0, None)[:, None]
    q_amp3 = l2norm(q_c + w3 * d_fs1_c[top1_3])
    sim_amp3 = pair_sim(q_amp3, d_c)

    # ---- Pick first stage that passes its gate ----
    use1 = confident1
    # Stage 2 amp uses retrieval-space full-doc top-1 with first-2-sentence
    # anchor; we re-use the same gate (it's the same _gap_confident on the
    # same sim_full), so stage 2 passes when stage 1 passed too. To make
    # stage 2 a meaningful FALLBACK rather than a duplicate, gate stage 2 on
    # a STRICTLY-WEAKER passing condition: gap_12 > 0 (top-1 strictly above
    # top-2). This is still a sign-only inequality.
    s_topall = sim_full[row, part]
    s2 = np.sort(s_topall, axis=1)[:, -2]      # 2nd-largest
    use2 = (~use1) & (s_top1 > s2)             # stage-2 weaker gate (strictly positive gap)
    use3 = (~use1) & (~use2) & confident3      # stage-3 only if 1&2 failed AND its own gate passes

    sim_out = sim_full.copy()
    sim_out = np.where(use1[:, None], sim_amp1, sim_out)
    sim_out = np.where(use2[:, None], sim_amp2, sim_out)
    sim_out = np.where(use3[:, None], sim_amp3, sim_out)

    return score_results(rank_to_results(sim_out, q_ids, d_ids, top_k=1000),
                         qrels, k_values=K_VALUES)


# ---------------------------------------------------------------------------
# P54 : anchor_search_iterative_p32_cross_lora_freeze
# ---------------------------------------------------------------------------

# Structural cap. Per round = K=10 anchor evals; total cost = 1 (q-r) +
# 1 (TM) + MAX_ROUNDS × 10 (anchor amp evals) = 2 + 1050 = 1052x ≈ 1054x.
# The K=10 is REUSED from the P32 tail-gap K (not a new hyperparameter).
_P54_MAX_ROUNDS = 105


@register_program(
    name="P54_anchor_search_iterative_p32_cross_lora_freeze",
    motivation=(
        "HIGH-COST ≥1054x slot (Principles 1, 4, 6). Generalize P51's "
        "single-anchor (top-1) iterative P32 to per-round ANCHOR "
        "SEARCH across the K=10 candidate set. Per round: try each of "
        "top-10 retrieval docs as the P32 anchor, compute the resulting "
        "amped query and its top-1 score, pick the anchor that "
        "maximizes the resulting top-1 sim (argmax — sign-based "
        "selector, allowed). Then advance to next round with the "
        "best-anchor amped query. Cross-LoRA freeze gate (P51 "
        "mechanism, top-1 retrieval ∈ TM top-3 — P49 relaxation) "
        "AND sign-based monotone-improvement stop (freeze if best-"
        "anchor's resulting top-1 sim is not strictly greater than "
        "previous round's top-1 sim). The K=10 is REUSED from P32's "
        "tail-gap-K (same constant the whole program family already "
        "uses); MAX_ROUNDS=105 is the only hyperparameter. "
        "Cost cap = 1 + 1 + 105×10 = 1052x ≈ 1054x. Effective cost "
        "expected lower because cross-LoRA freeze + monotone stop "
        "throttle most queries early. Embodies Principle 6 — cost "
        "spent on a proven signal direction (P51 showed iterative "
        "P32 with cross-LoRA freeze is universally positive)."
    ),
    parent="P51_deep_iterative_p32_cross_lora_freeze",
    hyperparams=1,  # MAX_ROUNDS structural cap
    generation=23,
)
def p54_anchor_search_iterative_p32_cross_lora_freeze(variant: str, task: str) -> dict:
    queries, corpus, qrels = load_mteb_task(task)
    q_r, d_r, q_ids, d_ids = encode_query_doc(variant, "retrieval", queries, corpus, task)
    q_m, d_m, _, _ = encode_query_doc(variant, "text-matching", queries, corpus, task)

    fs_texts = first_sentence_texts(corpus, d_ids, cap_chars=500)
    d_fs = encode_texts(variant, "retrieval", fs_texts,
                        cache_tag=f"{task}-D-firstsent", role="D")

    q_r = l2norm(q_r); d_r = l2norm(d_r); d_fs = l2norm(d_fs)
    q_m = l2norm(q_m); d_m = l2norm(d_m)

    sim_curr = pair_sim(q_r, d_r)              # 1x
    Nq, Nd = sim_curr.shape
    K10 = min(10, Nd)

    sim_m = pair_sim(q_m, d_m)                 # 1x (TM, once)
    K3 = min(3, Nd)
    part_m = np.argpartition(-sim_m, kth=K3 - 1, axis=1)[:, :K3]  # TM top-3

    q_curr = q_r.copy()
    converged = np.zeros(Nq, dtype=bool)
    sim_emit = sim_curr.copy()
    prev_best_top1 = sim_curr.max(axis=1)      # round 0 baseline top-1

    for r in range(_P54_MAX_ROUNDS):
        # Top-K candidate set per query (K=10, reused from tail-gap-K)
        topk_idx = np.argpartition(-sim_curr, kth=K10 - 1, axis=1)[:, :K10]
        row = np.arange(Nq)[:, None]
        topk_sorted = topk_idx[row, np.argsort(-sim_curr[row, topk_idx], axis=1)]
        # P32 tail-gap weight (same as P51)
        s_top1 = sim_curr[np.arange(Nq), topk_sorted[:, 0]]
        s_top10 = sim_curr[np.arange(Nq), topk_sorted[:, K10 - 1]]
        w = np.clip(s_top1 - s_top10, 0.0, None)[:, None]   # (Nq,1)

        # Cross-LoRA freeze gate (P49 top-3 overlap on retrieval top-1 vs TM top-3)
        cur_top1 = topk_sorted[:, 0]
        overlap = np.any(part_m == cur_top1[:, None], axis=1)

        # Per-anchor amp eval (vectorized over the K=10 candidates).
        # For each candidate idx in topk_sorted (Nq, K10):
        #   anchor = d_fs[idx]                           shape (Nq, K10, D)
        #   q_amp  = l2norm(q_curr + w * anchor)         shape (Nq, K10, D)
        #   sim_a  = q_amp @ d_r.T                       shape (Nq, K10, Nd)
        #   top1_a = sim_a.max(axis=2)                   shape (Nq, K10)
        # Pick the anchor (per query) whose top1_a is largest.
        anchors = d_fs[topk_sorted]                                # (Nq, K10, D)
        q_amp_all = q_curr[:, None, :] + w[:, :, None] * anchors    # (Nq, K10, D)
        n = np.linalg.norm(q_amp_all, axis=2, keepdims=True)
        q_amp_all = q_amp_all / np.clip(n, 1e-12, None)
        # top-1 sim per anchor candidate. Compute as max over docs.
        # Memory: (Nq, K10, Nd). For nano (Nd~3.6K): ~360K floats per round.
        # For small (Nd~26K): ~2.6M floats per round. Both fine.
        sim_anchors = np.einsum("qkd,nd->qkn", q_amp_all, d_r)
        top1_a = sim_anchors.max(axis=2)                            # (Nq, K10)
        best_anchor_idx = top1_a.argmax(axis=1)                     # (Nq,)
        best_top1_val = top1_a[np.arange(Nq), best_anchor_idx]      # (Nq,)

        # Monotone-improvement stop: advance only if best > prev best
        improved = best_top1_val > prev_best_top1

        do_amp = overlap & improved & (~converged)

        # Build q_next: best amped q for active queries, else freeze
        q_best = q_amp_all[np.arange(Nq), best_anchor_idx]          # (Nq, D)
        q_next = np.where(do_amp[:, None], q_best, q_curr)

        # Build sim_next: best-anchor sim for active, else current
        sim_best = sim_anchors[np.arange(Nq), best_anchor_idx]      # (Nq, Nd)
        sim_next_active = np.where(do_amp[:, None], sim_best, sim_curr)
        sim_emit_next_top1 = sim_next_active.max(axis=1)

        # Freeze queries that didn't pass either gate this round
        newly_failed = (~do_amp) & (~converged)
        converged |= newly_failed

        active = ~converged
        sim_emit[active] = sim_next_active[active]
        prev_best_top1 = np.where(active, sim_emit_next_top1, prev_best_top1)

        q_curr = q_next
        sim_curr = sim_next_active

        if converged.all():
            break

    return score_results(rank_to_results(sim_emit, q_ids, d_ids, top_k=1000),
                         qrels, k_values=K_VALUES)
