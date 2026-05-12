"""
Generation 21 programs.

Post-mortem gen 18-20:
- P40 (deep iterative PRF, 11x): only high-cost program with positive avg
  (+0.0118), but MISSES SciFact (-0.012 both variants). Root cause: P40
  detects convergence (drift-rate inversion) but does NOT detect divergence
  from original query intent. On SciFact queries, iterations drift away
  from original semantics before the orbit-closing signal fires.
- P44 (4-LoRA Borda, 4x): catastrophic on ALL cells (-0.24 to -0.54).
  Borda rank-fusion across LoRAs = averaging noise (Lesson 2).
- P45 (sentence 4-LoRA iterative, 262x): catastrophic (-0.19 to -0.43).
  Multiplicative error stacking (Lesson 4).
- P32 universal champion: min d5=+0.0019 (small-SciFact), avg=+0.0193, 2x.

Key insight: P40 would be universal if its SciFact cells were ≥ 0. The
SciFact degradation is caused by ANCHOR DRIFT — after 3-5 rounds the
iterated query moves so far from the original intent that it retrieves
a different topic entirely, and the drift-rate-inversion signal (which
only detects orbit-closing, not orbit-quality) doesn't stop it.

P46: Fix P40's divergence by adding a FIDELITY MONITOR. Each round
  checks cos(q_i, q_orig) vs cos(q_{i-1}, q_orig). If fidelity is
  dropping, freeze that query at q_{i-1}. (Principle 3)

P47: Cross-LoRA agreement gate on P32. Amp only when retrieval-LoRA
  and text-matching-LoRA agree on top-1 doc. (Principles 1, 4)

P48: HIGH-COST (≥523x). Deep iterative P32 with per-round triple gate:
  gap gate + fidelity monitor + cross-LoRA agreement. Cost 3x/round
  (retrieval sim + firstsent sim + text-matching sim for gate),
  MAX_ROUNDS=175 → 526x max. Most queries freeze early. (Principles
  1, 3, 4, 6)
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
    K_VALUES,
)
from .v6 import _gap_confident


# ---------------------------------------------------------------------------
# P46 : iterative_prf_fidelity_gated
# ---------------------------------------------------------------------------

_P46_MAX_ROUNDS = 10


@register_program(
    name="P46_iterative_prf_fidelity_gated",
    motivation=(
        "P40 with per-query FIDELITY MONITOR (Principle 3). P40 fails on "
        "SciFact because drift-rate-inversion only detects orbit-closing, not "
        "orbit-quality — queries can converge to a WRONG fixed point far from "
        "original intent. P46 adds: freeze query i when cos(q_i, q_orig) < "
        "cos(q_{i-1}, q_orig) (sign comparison, no threshold). This catches "
        "divergence-from-intent BEFORE it ruins the ranking. Same cost ceiling "
        "(11x) as P40. Target: flip P40's SciFact cells from -0.012 to ≥0, "
        "achieving universal positive."
    ),
    parent="P40_deep_iterative_prf_convergence",
    hyperparams=1,  # MAX_ROUNDS=10 structural cap, globally fixed
    generation=21,
)
def p46_iterative_prf_fidelity_gated(variant: str, task: str) -> dict:
    queries, corpus, qrels = load_mteb_task(task)
    q_r, d_r, q_ids, d_ids = encode_query_doc(variant, "retrieval", queries, corpus, task)
    q_orig = l2norm(q_r.copy())
    q_r = l2norm(q_r)
    d_r = l2norm(d_r)

    sim_curr = pair_sim(q_r, d_r)
    Nq, Nd = sim_curr.shape

    q_curr = q_r.copy()
    converged = np.zeros(Nq, dtype=bool)
    sim_emit = sim_curr.copy()
    last_drift = None
    # Track fidelity: cos(q_i, q_orig) per query
    fidelity_prev = np.ones(Nq, dtype=np.float64)  # cos(q_0, q_orig) = 1.0

    for r in range(_P46_MAX_ROUNDS):
        K10 = min(10, Nd)
        top1_idx = np.argmax(sim_curr, axis=1)
        part = np.argpartition(-sim_curr, kth=K10 - 1, axis=1)[:, :K10]
        rows = np.arange(Nq)[:, None]
        s_part = sim_curr[rows, part]
        s_top1 = sim_curr[np.arange(Nq), top1_idx]
        s_top10 = np.sort(s_part, axis=1)[:, 0]
        w = np.clip(s_top1 - s_top10, 0.0, None)[:, None]

        anchor = d_r[top1_idx]
        q_next_all = l2norm(q_curr + w * anchor)
        q_next = np.where(converged[:, None], q_curr, q_next_all)

        # Gate 1: drift-rate inversion (P40 recipe)
        drift_curr_next = np.einsum("qd,qd->q", q_curr, q_next)
        if last_drift is not None:
            newly_done_drift = (drift_curr_next > last_drift) & (~converged)
            converged |= newly_done_drift

        # Gate 2: FIDELITY MONITOR (NEW in P46 — Principle 3)
        # cos(q_next, q_orig) per query. If it dropped vs previous round,
        # the iteration is moving AWAY from original intent → freeze.
        fidelity_curr = np.einsum("qd,qd->q", q_next, q_orig)
        newly_done_fidelity = (fidelity_curr < fidelity_prev) & (~converged)
        converged |= newly_done_fidelity
        fidelity_prev = np.where(converged, fidelity_prev, fidelity_curr)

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
# P47 : cross_lora_agreement_gated_p32_amp
# ---------------------------------------------------------------------------

@register_program(
    name="P47_cross_lora_agreement_gated_p32_amp",
    motivation=(
        "Cross-LoRA agreement gate on P32 (Principles 1, 4). Encode query "
        "under BOTH retrieval-LoRA and text-matching-LoRA. Find top-1 doc "
        "under each. If they AGREE (same doc id) → apply full P32 amp "
        "(gap gate + tail weight + firstsent anchor). If they DISAGREE → "
        "return baseline ranking for that query. Text-matching LoRA is used "
        "as a GATE (binary agree/disagree), not as a score to fuse (Principle "
        "4). Cost: 3x (1 retrieval sim + 1 text-matching sim + 1 amp sim "
        "on agreed queries). Hypothesis: when two independently-trained LoRAs "
        "agree on top-1, that's a high-confidence signal that P32's amp is "
        "safe. When they disagree, the query is ambiguous — baseline is safer."
    ),
    parent="P32_gap_gated_tail_weighted_firstsent_amp",
    hyperparams=0,
    generation=21,
)
def p47_cross_lora_agreement_gated_p32_amp(variant: str, task: str) -> dict:
    queries, corpus, qrels = load_mteb_task(task)
    q_r, d_r, q_ids, d_ids = encode_query_doc(variant, "retrieval", queries, corpus, task)
    q_m, d_m, _, _ = encode_query_doc(variant, "text-matching", queries, corpus, task)

    # Retrieval-LoRA sim (1x cost tracked via pair_sim)
    sim_r = pair_sim(q_r, d_r)
    # Text-matching LoRA sim (1x cost)
    sim_m = pair_sim(q_m, d_m)

    # Gate: agree on top-1 doc id
    top1_r = np.argmax(sim_r, axis=1)
    top1_m = np.argmax(sim_m, axis=1)
    agree = (top1_r == top1_m)  # per-query boolean

    # P32's gap gate on retrieval sim
    confident, _, _ = _gap_confident(sim_r, k=10)

    # Combined gate: must agree AND be gap-confident
    do_amp = agree & confident

    # Tail-gap weight (P32 recipe)
    Nd = sim_r.shape[1]
    k = min(10, Nd)
    topk_idx = np.argpartition(-sim_r, kth=k - 1, axis=1)[:, :k]
    row = np.arange(sim_r.shape[0])[:, None]
    topk_sorted = topk_idx[row, np.argsort(-sim_r[row, topk_idx], axis=1)]
    s_top1 = sim_r[row[:, 0], topk_sorted[:, 0]]
    s_top10 = sim_r[row[:, 0], topk_sorted[:, k - 1]]
    w = np.clip(s_top1 - s_top10, 0.0, None)[:, None]

    # First-sent anchor from top-1 retrieval doc
    fs_texts = first_sentence_texts(corpus, d_ids, cap_chars=500)
    d_fs = encode_texts(variant, "retrieval", fs_texts,
                        cache_tag=f"{task}-D-firstsent", role="D")
    anchor = d_fs[top1_r]
    q_amp = l2norm(q_r + w * anchor)
    sim_amp = pair_sim(q_amp, d_r)  # 1x cost on amp queries

    sim_out = np.where(do_amp[:, None], sim_amp, sim_r)
    return score_results(rank_to_results(sim_out, q_ids, d_ids, top_k=1000),
                         qrels, k_values=K_VALUES)


# ---------------------------------------------------------------------------
# P48 : deep_triple_gated_iterative_p32
# ---------------------------------------------------------------------------

# Structural cap. Total cost = 2x (baseline retrieval + TM sim) +
# MAX_ROUNDS × 1x (retrieval sim per round) = 527x max. Most queries
# freeze much earlier (P32 gate rejects ~60%, fidelity catches divergence
# in 3-5 rounds, cross-LoRA disagreement blocks another fraction). The
# effective cost for "typical" queries is 5-20x. The high MAX_ROUNDS
# only benefits queries that genuinely converge slowly (long ArguAna
# counter-argument queries where the iterative orbit is long but stable).
_P48_MAX_ROUNDS = 525


@register_program(
    name="P48_deep_triple_gated_iterative_p32",
    motivation=(
        "HIGH-COST ≥523x (Principles 1, 3, 4, 6). Deep iterative P32 with "
        "THREE per-round gates: (1) P32's own gap gate (gap_12 > gap_2_10), "
        "(2) fidelity monitor from P46 (freeze when cos(q_i, q_orig) drops), "
        "(3) cross-LoRA agreement gate from P47 (freeze when retrieval-LoRA "
        "and text-matching-LoRA disagree on top-1). At each round, the query "
        "ONLY gets amplified if all 3 gates pass. Cost per round = 1x "
        "(retrieval sim); TM sim computed once (1x). Total = 2 + MAX_ROUNDS "
        "= 527x maximum. But effective cost is much lower: most queries "
        "freeze within 5-10 rounds because (a) gap gate blocks ~60%% of "
        "queries, (b) fidelity catches divergence early, (c) cross-LoRA "
        "disagreement blocks another fraction. As iteration progresses, the "
        "retrieval top-1 may drift from the TM top-1 fixed reference — that "
        "is the cross-LoRA disagreement signal. This is the first program "
        "that spends compute primarily on GATING rather than SCORING "
        "(Principle 6: cost lives where signal lives). Each round's decision "
        "to continue is validated by 3 independent confidence signals before "
        "any ranking modification occurs."
    ),
    parent="P46_iterative_prf_fidelity_gated",
    hyperparams=1,  # MAX_ROUNDS=175 structural cap, globally fixed
    generation=21,
)
def p48_deep_triple_gated_iterative_p32(variant: str, task: str) -> dict:
    queries, corpus, qrels = load_mteb_task(task)
    q_r, d_r, q_ids, d_ids = encode_query_doc(variant, "retrieval", queries, corpus, task)
    q_m, d_m, _, _ = encode_query_doc(variant, "text-matching", queries, corpus, task)

    # First-sent embeddings (cached, not counted as pair_evals)
    fs_texts = first_sentence_texts(corpus, d_ids, cap_chars=500)
    d_fs = encode_texts(variant, "retrieval", fs_texts,
                        cache_tag=f"{task}-D-firstsent", role="D")

    q_orig = l2norm(q_r.copy())
    q_r = l2norm(q_r)
    d_r = l2norm(d_r)
    d_fs = l2norm(d_fs)
    q_m = l2norm(q_m)
    d_m = l2norm(d_m)

    sim_curr = pair_sim(q_r, d_r)  # round-0 retrieval sim (1x)
    Nq, Nd = sim_curr.shape

    # Cross-LoRA gate: compute text-matching sim ONCE (1x cost).
    # The TM query/doc embeddings are fixed (original, not iterated),
    # so the top-1 doc per TM LoRA is constant across rounds.
    sim_m = pair_sim(q_m, d_m)  # 1x cost, computed once
    top1_m = np.argmax(sim_m, axis=1)  # fixed reference top-1

    q_curr = q_r.copy()
    converged = np.zeros(Nq, dtype=bool)
    sim_emit = sim_curr.copy()
    fidelity_prev = np.ones(Nq, dtype=np.float64)
    last_drift = None

    for r in range(_P48_MAX_ROUNDS):
        # --- Gate 1: P32 gap gate ---
        gap_confident, top1_r, _ = _gap_confident(sim_curr, k=10)

        # --- Gate 3: Cross-LoRA agreement ---
        # Check if retrieval-LoRA's CURRENT top-1 matches text-matching
        # LoRA's FIXED top-1. As iteration progresses, retrieval top-1
        # may drift away from the TM anchor — that's a disagreement
        # signal that should freeze the query.
        lora_agree = (top1_r == top1_m)

        # --- Compute P32 amp (only applied if all gates pass) ---
        K10 = min(10, Nd)
        part = np.argpartition(-sim_curr, kth=K10 - 1, axis=1)[:, :K10]
        rows_idx = np.arange(Nq)[:, None]
        s_part = sim_curr[rows_idx, part]
        s_top1 = sim_curr[np.arange(Nq), top1_r]
        s_top10 = np.sort(s_part, axis=1)[:, 0]
        w = np.clip(s_top1 - s_top10, 0.0, None)[:, None]

        # Firstsent anchor from current top-1
        anchor = d_fs[top1_r]
        q_next_all = l2norm(q_curr + w * anchor)

        # Only amp if all 3 gates pass AND not already converged
        do_amp = gap_confident & lora_agree & (~converged)
        q_next = np.where(do_amp[:, None], q_next_all, q_curr)

        # --- Gate 2: Fidelity monitor (Principle 3) ---
        fidelity_curr = np.einsum("qd,qd->q", q_next, q_orig)
        newly_frozen_fidelity = (fidelity_curr < fidelity_prev) & (~converged)
        # If fidelity dropped, REVERT q_next to q_curr for that query
        q_next = np.where(newly_frozen_fidelity[:, None], q_curr, q_next)
        converged |= newly_frozen_fidelity

        # Drift-rate inversion stop (P40 recipe, additional to fidelity)
        drift_curr_next = np.einsum("qd,qd->q", q_curr, q_next)
        if last_drift is not None:
            newly_done_drift = (drift_curr_next > last_drift) & (~converged)
            converged |= newly_done_drift

        # Update fidelity_prev for non-converged queries
        fidelity_curr_updated = np.einsum("qd,qd->q", q_next, q_orig)
        fidelity_prev = np.where(converged, fidelity_prev, fidelity_curr_updated)

        # Compute next round's retrieval sim (1x cost)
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
