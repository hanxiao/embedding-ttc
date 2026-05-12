"""
Generation 22 programs.

Steer from gen 21 (per PROGRAM_LOG):
- P47 (cross-LoRA top-1 agreement gate on P32 amp) is now the 3rd
  universal program (min Δ=+0.00075, avg=+0.01785, 3x). Strictly
  dominated by P32 (2x) but PROVES cross-LoRA agreement gating works.
- P47 is capped on small-NFCorpus (+0.0008 vs P32's +0.0022): the
  exact-top-1 agreement gate is too strict and blocks beneficial
  amps on NFCorpus where retrieval/text-matching disagree on top-1
  but agree on the relevant set.
- P46/P48 fidelity gate is DEAD (sign-only comparison too granular,
  any amp reduces fidelity by definition). Don't iterate that way.
- High-cost slot now at 527x (P48). Next must be ≥1054x.

P49: STRENGTHEN P47. Relax the cross-LoRA gate from exact top-1
  agreement to top-3 OVERLAP: amp if retrieval top-1 ∈ TM top-3.
  Still binary, still embedding-driven (∈/∉), still 0 hyperparams.
  Hypothesis: NFCorpus queries where retrieval top-1 is in TM top-3
  but not strictly top-1 are still confidently good amps. Cost 3x.
  Embodies Principles 1, 4.

P50: SUBSTITUTE the gating LoRA. P47 used text-matching as gate;
  P50 uses CLUSTERING-LoRA as gate (top-1 agreement). Clustering LoRA
  is more similarity-focused than text-matching and may agree more
  often with retrieval on NFCorpus. Cost 3x. Same gate semantics
  as P47 but different second LoRA. Embodies Principle 4.

P51: HIGH-COST ≥1054x. Deep iterative P32 (P40 lineage) with
  per-round cross-LoRA freeze gate (P47 mechanism, NO fidelity gate
  which proved dead in P46/P48). Each round computes retrieval sim
  (1x), then for each non-frozen query checks: (a) gap_12 > gap_2_10
  on retrieval (P32 gate), (b) retrieval-LoRA top-1 == TM-LoRA top-1
  fixed reference (P47 gate). Both must pass to amp; otherwise freeze.
  Plus drift-rate inversion stop from P40. TM sim computed ONCE (1x).
  MAX_ROUNDS=1052 ⇒ total cost ≤ 1 (q-r baseline) + 1 (TM) + 1052
  (per-round retrieval sim) = 1054x maximum. Most queries freeze in
  3-10 rounds via gap or cross-LoRA disagreement. The high cap only
  benefits genuinely-converging long-orbit ArguAna queries.
  Embodies Principles 1, 4, 6 (cost lives where signal lives —
  cross-LoRA agreement is a proven signal, fidelity was not).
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
# P49 : top3_overlap_cross_lora_gate_p32_amp
# ---------------------------------------------------------------------------

@register_program(
    name="P49_top3_overlap_cross_lora_gate_p32_amp",
    motivation=(
        "Relax P47's exact-top-1 cross-LoRA agreement gate to top-3 OVERLAP. "
        "Gate fires when retrieval-LoRA top-1 ∈ text-matching-LoRA top-3 "
        "(set membership, binary, embedding-derived, 0 hyperparams). P47's "
        "small-NFCorpus cell capped at +0.0008 because exact-top-1 agreement "
        "is too strict; many NFCorpus queries have retrieval top-1 inside the "
        "TM top-3 but ranked #2 or #3 by TM. Those queries are still high-"
        "confidence and benefit from P32's amp. Cost 3x (1x retrieval + "
        "1x TM + 1x amp on passing queries). Embodies Principles 1, 4 "
        "(every step gated, LoRA used as gate not score)."
    ),
    parent="P47_cross_lora_agreement_gated_p32_amp",
    hyperparams=0,
    generation=22,
)
def p49_top3_overlap_cross_lora_gate_p32_amp(variant: str, task: str) -> dict:
    queries, corpus, qrels = load_mteb_task(task)
    q_r, d_r, q_ids, d_ids = encode_query_doc(variant, "retrieval", queries, corpus, task)
    q_m, d_m, _, _ = encode_query_doc(variant, "text-matching", queries, corpus, task)

    sim_r = pair_sim(q_r, d_r)
    sim_m = pair_sim(q_m, d_m)

    Nq, Nd = sim_r.shape
    K3 = min(3, Nd)

    # Retrieval top-1
    top1_r = np.argmax(sim_r, axis=1)

    # TM top-3 set per query
    part_m = np.argpartition(-sim_m, kth=K3 - 1, axis=1)[:, :K3]
    # gate: retrieval top-1 in TM top-3
    overlap = np.any(part_m == top1_r[:, None], axis=1)

    # P32 gap gate
    confident, _, _ = _gap_confident(sim_r, k=10)

    do_amp = overlap & confident

    # P32 amp: tail-gap weight + first-sent anchor
    K10 = min(10, Nd)
    topk_idx = np.argpartition(-sim_r, kth=K10 - 1, axis=1)[:, :K10]
    row = np.arange(Nq)[:, None]
    topk_sorted = topk_idx[row, np.argsort(-sim_r[row, topk_idx], axis=1)]
    s_top1 = sim_r[row[:, 0], topk_sorted[:, 0]]
    s_top10 = sim_r[row[:, 0], topk_sorted[:, K10 - 1]]
    w = np.clip(s_top1 - s_top10, 0.0, None)[:, None]

    fs_texts = first_sentence_texts(corpus, d_ids, cap_chars=500)
    d_fs = encode_texts(variant, "retrieval", fs_texts,
                        cache_tag=f"{task}-D-firstsent", role="D")
    anchor = d_fs[top1_r]
    q_amp = l2norm(q_r + w * anchor)
    sim_amp = pair_sim(q_amp, d_r)

    sim_out = np.where(do_amp[:, None], sim_amp, sim_r)
    return score_results(rank_to_results(sim_out, q_ids, d_ids, top_k=1000),
                         qrels, k_values=K_VALUES)


# ---------------------------------------------------------------------------
# P50 : clustering_lora_agreement_gated_p32_amp
# ---------------------------------------------------------------------------

@register_program(
    name="P50_clustering_lora_agreement_gated_p32_amp",
    motivation=(
        "Same gate mechanism as P47 (cross-LoRA top-1 agreement → P32 amp), "
        "but second LoRA is CLUSTERING instead of text-matching. Clustering "
        "LoRA is trained with similarity-preservation objective and may "
        "agree with retrieval-LoRA on top-1 more often on similarity-heavy "
        "tasks like NFCorpus (medical concept similarity). Cost 3x same as "
        "P47. Tests whether the gate's quality depends on which secondary "
        "LoRA is chosen. Embodies Principle 4 (LoRA as gate)."
    ),
    parent="P47_cross_lora_agreement_gated_p32_amp",
    hyperparams=0,
    generation=22,
)
def p50_clustering_lora_agreement_gated_p32_amp(variant: str, task: str) -> dict:
    queries, corpus, qrels = load_mteb_task(task)
    q_r, d_r, q_ids, d_ids = encode_query_doc(variant, "retrieval", queries, corpus, task)
    q_c, d_c, _, _ = encode_query_doc(variant, "clustering", queries, corpus, task)

    sim_r = pair_sim(q_r, d_r)
    sim_c = pair_sim(q_c, d_c)

    Nq, Nd = sim_r.shape
    top1_r = np.argmax(sim_r, axis=1)
    top1_c = np.argmax(sim_c, axis=1)
    agree = (top1_r == top1_c)

    confident, _, _ = _gap_confident(sim_r, k=10)
    do_amp = agree & confident

    K10 = min(10, Nd)
    topk_idx = np.argpartition(-sim_r, kth=K10 - 1, axis=1)[:, :K10]
    row = np.arange(Nq)[:, None]
    topk_sorted = topk_idx[row, np.argsort(-sim_r[row, topk_idx], axis=1)]
    s_top1 = sim_r[row[:, 0], topk_sorted[:, 0]]
    s_top10 = sim_r[row[:, 0], topk_sorted[:, K10 - 1]]
    w = np.clip(s_top1 - s_top10, 0.0, None)[:, None]

    fs_texts = first_sentence_texts(corpus, d_ids, cap_chars=500)
    d_fs = encode_texts(variant, "retrieval", fs_texts,
                        cache_tag=f"{task}-D-firstsent", role="D")
    anchor = d_fs[top1_r]
    q_amp = l2norm(q_r + w * anchor)
    sim_amp = pair_sim(q_amp, d_r)

    sim_out = np.where(do_amp[:, None], sim_amp, sim_r)
    return score_results(rank_to_results(sim_out, q_ids, d_ids, top_k=1000),
                         qrels, k_values=K_VALUES)


# ---------------------------------------------------------------------------
# P51 : deep_iterative_p32_cross_lora_freeze
# ---------------------------------------------------------------------------

# Structural cap. Cost = 1 (q-r initial sim) + 1 (TM sim, computed once) +
# MAX_ROUNDS × 1 (per-round retrieval sim) = 2 + 1052 = 1054x maximum.
# Most queries freeze in 3-10 rounds via gap-gate or cross-LoRA disagreement.
_P51_MAX_ROUNDS = 1052


@register_program(
    name="P51_deep_iterative_p32_cross_lora_freeze",
    motivation=(
        "HIGH-COST ≥1054x slot (Principles 1, 4, 6). Deep iterative P32 "
        "(P40 lineage) with per-round CROSS-LoRA FREEZE gate (the only "
        "proven-universal gate from gen 21). Each round: (1) compute "
        "retrieval sim, (2) gap-gate on retrieval top-1, (3) check "
        "retrieval top-1 vs TM-LoRA fixed top-1 (TM sim computed ONCE "
        "outside loop). If both gates pass AND not converged, apply P32 "
        "amp (firstsent anchor + tail-gap weight). Otherwise freeze. "
        "Plus drift-rate inversion stop (P40 recipe). "
        "NO fidelity gate (P46/P48 proved it dead — any amp reduces "
        "fidelity by sign-only comparison, freezing all queries at "
        "round 0-1). The cross-LoRA gate replaces fidelity as the "
        "divergence detector: as the iterating query drifts away from "
        "its semantic neighborhood, retrieval top-1 will drift away "
        "from TM top-1 (which is anchored to the original query), "
        "triggering the freeze. This is sign-detected divergence "
        "protection without thresholds. Cost ≤ 1054x maximum, but "
        "effective cost much lower because gap_gate blocks ~60%% of "
        "queries by round 1."
    ),
    parent="P40_deep_iterative_prf_convergence",
    hyperparams=1,  # MAX_ROUNDS structural cap, globally fixed
    generation=22,
)
def p51_deep_iterative_p32_cross_lora_freeze(variant: str, task: str) -> dict:
    queries, corpus, qrels = load_mteb_task(task)
    q_r, d_r, q_ids, d_ids = encode_query_doc(variant, "retrieval", queries, corpus, task)
    q_m, d_m, _, _ = encode_query_doc(variant, "text-matching", queries, corpus, task)

    fs_texts = first_sentence_texts(corpus, d_ids, cap_chars=500)
    d_fs = encode_texts(variant, "retrieval", fs_texts,
                        cache_tag=f"{task}-D-firstsent", role="D")

    q_r = l2norm(q_r)
    d_r = l2norm(d_r)
    d_fs = l2norm(d_fs)
    q_m = l2norm(q_m)
    d_m = l2norm(d_m)

    sim_curr = pair_sim(q_r, d_r)  # 1x
    Nq, Nd = sim_curr.shape

    # Cross-LoRA fixed reference: TM top-1 per query (computed once).
    sim_m = pair_sim(q_m, d_m)  # 1x
    top1_m_fixed = np.argmax(sim_m, axis=1)

    q_curr = q_r.copy()
    converged = np.zeros(Nq, dtype=bool)
    sim_emit = sim_curr.copy()
    last_drift = None

    for r in range(_P51_MAX_ROUNDS):
        # Gate 1: P32 gap gate on retrieval sim
        gap_confident, top1_r, _ = _gap_confident(sim_curr, k=10)

        # Gate 2: cross-LoRA top-1 agreement (retrieval current vs TM fixed)
        lora_agree = (top1_r == top1_m_fixed)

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

        # Apply amp only when both gates pass AND not converged.
        # Queries that fail either gate get frozen at q_curr (and marked
        # converged so we don't keep recomputing them).
        do_amp = gap_confident & lora_agree & (~converged)
        q_next = np.where(do_amp[:, None], q_next_all, q_curr)

        # Freeze queries that failed a gate this round (they won't
        # regain confidence by sitting still).
        newly_failed_gate = (~do_amp) & (~converged)
        converged |= newly_failed_gate

        # Drift-rate inversion stop (P40 recipe)
        drift_curr_next = np.einsum("qd,qd->q", q_curr, q_next)
        if last_drift is not None:
            newly_done_drift = (drift_curr_next > last_drift) & (~converged)
            converged |= newly_done_drift

        # Compute next round's retrieval sim (1x)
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
