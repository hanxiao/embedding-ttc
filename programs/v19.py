"""
Generation 24 programs.

Steer from gen 23 (per PROGRAM_LOG.md):

  P52 (top3-overlap iter freeze) → NEW UNIVERSAL #6.
    avg=+0.0190, min=+0.0015. The P32-iterative-with-freeze family
    is now SATURATED — five members all in ~+0.018-0.019 avg band.
    Diminishing returns on this mechanism.

  P53 (stratified P32 cascade) → MISS by 1 cell at -0.0007 on
    nano-SciFact, but avg=+0.0223 (best of any program ever).
    Only ONE cell from a major champion. Fix prescribed: stage-2
    gate is too eager (`s_top1 > s2` strictly-positive gap fires
    on most queries); should be REPLACED with each-stage's-OWN
    gap_12>gap_2_10 evaluated ON THAT STAGE'S AMPED RANKING.

  P54 (anchor-search iter freeze) → MISS on 3 cells.
    Argmax-over-real-values for anchor selection is dangerous
    when the oracle (resulting top-1 sim) is itself noisy. Fix
    prescribed: pick anchor by a CONFIDENCE score (tail-gap of
    resulting amped ranking), not by output value.

PROGRAMS THIS GEN:
  - P55 = P53 fixed: each stage gated on its OWN amped ranking's
    gap_12>gap_2_10. (Principle 1: every step gated; Principle 2:
    one best anchor per query.)
  - P56 = stratified cascade with TAIL-GAP MAGNITUDE selector:
    same 3 stages as P53; per query emit the stage whose amped
    ranking has the LARGEST tail-gap (s_top1 - s_top10). Tail-gap
    is a confidence score (Principle 1 valid: argmax over confidence,
    not over output values — directly addresses P54 failure mode).
  - P57 = HIGH-COST anchor-search iterative P32, anchor selected by
    TAIL-GAP CONFIDENCE (fix to P54). Per round: K=10 candidates,
    pick by argmax of resulting ranking's tail-gap (NOT resulting
    top-1 sim). Cross-LoRA top-3 overlap freeze. Monotone-tail-gap
    stop (freeze when best tail-gap stops growing). MAX_ROUNDS=20 →
    nominal cap = 1+1+20×10 = 202x, ≥ 2× the highest visited
    effective tier (~10x). Embodies Principles 1, 4, 6.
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

def _gap_and_tailgap(sim: np.ndarray, k: int = 10):
    """Return (confident_mask, top1_idx, s_top1, tail_gap)."""
    Nq, Nd = sim.shape
    k = min(k, Nd)
    topk_idx = np.argpartition(-sim, kth=k - 1, axis=1)[:, :k]
    row = np.arange(Nq)[:, None]
    topk_sorted = topk_idx[row, np.argsort(-sim[row, topk_idx], axis=1)]
    s1 = sim[row[:, 0], topk_sorted[:, 0]]
    s2 = sim[row[:, 0], topk_sorted[:, 1]] if k >= 2 else s1
    sk = sim[row[:, 0], topk_sorted[:, k - 1]]
    confident = (s1 - s2) > (s2 - sk)
    tail_gap = s1 - sk
    return confident, topk_sorted[:, 0], s1, tail_gap


# ---------------------------------------------------------------------------
# P55 : stratified_p32_cascade_own_gate
# ---------------------------------------------------------------------------

@register_program(
    name="P55_stratified_p32_cascade_own_gate",
    motivation=(
        "Fix to P53 cascade. P53 stage-2 gate (`s_top1 > s2` "
        "strictly-positive gap) was too eager — fired on ~all queries "
        "stage-1 didn't gate, regressing nano-SciFact by -0.0007. "
        "P55 replaces stage-2 (and stage-3) gates with the SAME "
        "gap_12 > gap_2_10 confidence test, but evaluated ON THAT "
        "STAGE'S OWN AMPED RANKING (not on baseline). Per query: "
        "compute amped sim under each of the 3 stages; emit the FIRST "
        "stage whose own amped ranking is gap-confident; if none, "
        "return baseline. This is exactly Principle 1 (every step "
        "gets a per-query embedding-derived gate IN ITS OWN "
        "REPRESENTATION) + Principle 2 (one best anchor per query, "
        "no fusion). P53 had the right architecture; P55 has the "
        "right gate semantics. Cost = 1 (baseline) + 3 (one per "
        "stage's amped sim) + 1 (centered subspace built once) ≈ 4-5x."
    ),
    parent="P53_stratified_p32_cascade",
    hyperparams=0,
    generation=24,
)
def p55_stratified_p32_cascade_own_gate(variant: str, task: str) -> dict:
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

    # ---- baseline (also used by all stages for top-1 / tail-gap weight) ----
    sim_full = pair_sim(q_r, d_r)
    _, top1, _ = _gap_confident(sim_full, k=10)
    part = np.argpartition(-sim_full, kth=K10 - 1, axis=1)[:, :K10]
    s_top1 = sim_full[np.arange(Nq), top1]
    s_top10 = np.sort(sim_full[row, part], axis=1)[:, 0]
    w = np.clip(s_top1 - s_top10, 0.0, None)[:, None]

    # ---- Stage 1: P32 = firstsent anchor in raw retrieval space ----
    q_amp1 = l2norm(q_r + w * d_fs1[top1])
    sim_amp1 = pair_sim(q_amp1, d_r)
    confident1, _, _ = _gap_confident(sim_amp1, k=10)

    # ---- Stage 2: first-2-sentence anchor (P35 style) ----
    q_amp2 = l2norm(q_r + w * d_fs2[top1])
    sim_amp2 = pair_sim(q_amp2, d_r)
    confident2, _, _ = _gap_confident(sim_amp2, k=10)

    # ---- Stage 3: centered-space firstsent anchor (P33 style) ----
    mu = d_r.mean(axis=0, keepdims=True)
    q_c = l2norm(q_r - mu)
    d_c = l2norm(d_r - mu)
    d_fs1_c = l2norm(d_fs1 - mu)
    sim_c = pair_sim(q_c, d_c)
    _, top1_c, _ = _gap_confident(sim_c, k=10)
    part_c = np.argpartition(-sim_c, kth=K10 - 1, axis=1)[:, :K10]
    s_top1_c = sim_c[np.arange(Nq), top1_c]
    s_top10_c = np.sort(sim_c[row, part_c], axis=1)[:, 0]
    w_c = np.clip(s_top1_c - s_top10_c, 0.0, None)[:, None]
    q_amp3 = l2norm(q_c + w_c * d_fs1_c[top1_c])
    sim_amp3 = pair_sim(q_amp3, d_c)
    confident3, _, _ = _gap_confident(sim_amp3, k=10)

    # ---- Per query: pick FIRST stage whose OWN amped ranking is gap-confident ----
    use1 = confident1
    use2 = (~use1) & confident2
    use3 = (~use1) & (~use2) & confident3

    sim_out = sim_full.copy()
    sim_out = np.where(use1[:, None], sim_amp1, sim_out)
    sim_out = np.where(use2[:, None], sim_amp2, sim_out)
    sim_out = np.where(use3[:, None], sim_amp3, sim_out)

    return score_results(rank_to_results(sim_out, q_ids, d_ids, top_k=1000),
                         qrels, k_values=K_VALUES)


# ---------------------------------------------------------------------------
# P56 : tailgap_pareto_p32_cascade
# ---------------------------------------------------------------------------

@register_program(
    name="P56_tailgap_pareto_p32_cascade",
    motivation=(
        "Pareto-optimal cascade. Same 3 stages as P53/P55 (P32, P35, "
        "P33). Per query: compute the tail-gap (s_top1 - s_top10) of "
        "EACH stage's amped ranking, plus baseline. Emit the candidate "
        "(baseline | stage1 | stage2 | stage3) with the LARGEST "
        "tail-gap. This is argmax over a CONFIDENCE SCORE (tail-gap "
        "is exactly P32's confidence proxy), NOT argmax over output "
        "values — directly addresses P54's failure mode where the "
        "argmax oracle was the very value being selected. "
        "Embodies Principle 1 (sign/argmax over confidence) and "
        "Principle 2 (one best anchor per query). Includes baseline "
        "as a 4th candidate so hard queries naturally fall back when "
        "no amp creates separation. Cost = same as P55, ~5x."
    ),
    parent="P53_stratified_p32_cascade",
    hyperparams=0,
    generation=24,
)
def p56_tailgap_pareto_p32_cascade(variant: str, task: str) -> dict:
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

    sim_full = pair_sim(q_r, d_r)
    _, top1, _, tg_base = _gap_and_tailgap(sim_full, k=10)
    part = np.argpartition(-sim_full, kth=K10 - 1, axis=1)[:, :K10]
    s_top1 = sim_full[np.arange(Nq), top1]
    s_top10 = np.sort(sim_full[row, part], axis=1)[:, 0]
    w = np.clip(s_top1 - s_top10, 0.0, None)[:, None]

    # Stage 1
    q_amp1 = l2norm(q_r + w * d_fs1[top1])
    sim_amp1 = pair_sim(q_amp1, d_r)
    _, _, _, tg1 = _gap_and_tailgap(sim_amp1, k=10)

    # Stage 2
    q_amp2 = l2norm(q_r + w * d_fs2[top1])
    sim_amp2 = pair_sim(q_amp2, d_r)
    _, _, _, tg2 = _gap_and_tailgap(sim_amp2, k=10)

    # Stage 3 (centered)
    mu = d_r.mean(axis=0, keepdims=True)
    q_c = l2norm(q_r - mu)
    d_c = l2norm(d_r - mu)
    d_fs1_c = l2norm(d_fs1 - mu)
    sim_c = pair_sim(q_c, d_c)
    _, top1_c, _, _ = _gap_and_tailgap(sim_c, k=10)
    part_c = np.argpartition(-sim_c, kth=K10 - 1, axis=1)[:, :K10]
    s_top1_c = sim_c[np.arange(Nq), top1_c]
    s_top10_c = np.sort(sim_c[row, part_c], axis=1)[:, 0]
    w_c = np.clip(s_top1_c - s_top10_c, 0.0, None)[:, None]
    q_amp3 = l2norm(q_c + w_c * d_fs1_c[top1_c])
    sim_amp3 = pair_sim(q_amp3, d_c)
    _, _, _, tg3 = _gap_and_tailgap(sim_amp3, k=10)

    # Per-query argmax over CONFIDENCE (tail-gap), 4 candidates
    tg_stack = np.stack([tg_base, tg1, tg2, tg3], axis=1)  # (Nq, 4)
    pick = np.argmax(tg_stack, axis=1)                     # (Nq,)

    sim_out = np.where(
        (pick == 0)[:, None], sim_full,
        np.where(
            (pick == 1)[:, None], sim_amp1,
            np.where(
                (pick == 2)[:, None], sim_amp2,
                sim_amp3,
            ),
        ),
    )

    return score_results(rank_to_results(sim_out, q_ids, d_ids, top_k=1000),
                         qrels, k_values=K_VALUES)


# ---------------------------------------------------------------------------
# P57 : tailgap_anchor_search_iterative_p32_cross_lora_freeze (HIGH-COST slot)
# ---------------------------------------------------------------------------

# Single hyperparam: MAX_ROUNDS. Per-round cost = K=10 anchor evals
# (K reused from P32 tail-gap-K). Cap = 1 (q-r) + 1 (TM) + 20*10 = 202x.
# >= 2 × the highest effective cost visited (~10x for P51/P52/P53).
_P57_MAX_ROUNDS = 20


@register_program(
    name="P57_tailgap_anchor_search_iterative_p32_cross_lora_freeze",
    motivation=(
        "HIGH-COST slot (cap 202x ≥ 2 × prior max effective ~10x). "
        "Direct fix to P54. P54 ran K=10 anchor search per round but "
        "picked the anchor by argmax of resulting top-1 sim (the very "
        "OUTPUT being scored — autopsy Principle-6 violation: argmax "
        "over noise). P57 keeps the same K=10 anchor search but picks "
        "by argmax of resulting ranking's TAIL-GAP (s_top1 - s_top10), "
        "which is a CONFIDENCE score (the same one P32 already uses "
        "to gate). Cross-LoRA top-3 overlap freeze (P49/P51/P52 "
        "mechanism, proven universal). Sign-based monotone-improvement "
        "stop ON TAIL-GAP (not on top-1 sim): freeze a query when "
        "best-anchor's resulting tail-gap does not exceed the "
        "previous round's tail-gap. K=10 reused from P32 family "
        "(NOT a new hyperparameter). Embodies Principles 1 (every "
        "step gated), 4 (TM LoRA = gate not score), 6 (cost lives "
        "where signal lives — confidence-driven anchor search "
        "is the principled high-cost shape that P54 missed)."
    ),
    parent="P54_anchor_search_iterative_p32_cross_lora_freeze",
    hyperparams=1,  # MAX_ROUNDS
    generation=24,
)
def p57_tailgap_anchor_search_iterative_p32_cross_lora_freeze(variant: str, task: str) -> dict:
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
    part_m = np.argpartition(-sim_m, kth=K3 - 1, axis=1)[:, :K3]   # TM top-3 set

    K = min(10, Nd)
    q_curr = q_r.copy()
    sim_emit = sim_curr.copy()
    converged = np.zeros(Nq, dtype=bool)

    # initial confidence
    _, _, _, tg_curr = _gap_and_tailgap(sim_curr, k=10)
    prev_best_tg = tg_curr.copy()

    for r in range(_P57_MAX_ROUNDS):
        # Cross-LoRA freeze gate (top-3 overlap, P49 relaxation)
        topk_idx = np.argpartition(-sim_curr, kth=K - 1, axis=1)[:, :K]   # (Nq, K)
        row = np.arange(Nq)[:, None]
        topk_sorted = topk_idx[row, np.argsort(-sim_curr[row, topk_idx], axis=1)]
        top1_r = topk_sorted[:, 0]
        overlap = np.any(part_m == top1_r[:, None], axis=1)

        # P32 tail-gap weight
        s1 = sim_curr[np.arange(Nq), top1_r]
        sk = sim_curr[np.arange(Nq), topk_sorted[:, K - 1]]
        w = np.clip(s1 - sk, 0.0, None)[:, None]

        # K-anchor-search: try each of top-K docs as P32 anchor.
        # Build (Nq, K, D) stack of amped queries, score each.
        anchor_idxs = topk_sorted                 # (Nq, K)
        anchors = d_fs[anchor_idxs]               # (Nq, K, D)
        # q_amp_kc = l2norm(q_curr + w * anchors[:,k]); compute via einsum
        q_amp_all = q_curr[:, None, :] + w[:, None, :] * anchors    # (Nq, K, D)
        # l2-normalize across last axis
        norms = np.linalg.norm(q_amp_all, axis=-1, keepdims=True)
        q_amp_all = q_amp_all / np.clip(norms, 1e-12, None)

        # similarity (Nq, K, Nd) = q_amp_all · d_r^T
        sim_anchors = np.einsum("qkd,nd->qkn", q_amp_all, d_r)

        # Per-(q,k) tail-gap = top1 - top-K sorted desc
        # cheap: top1_v = max along axis=2; top-K sort partial.
        K_for_tail = min(10, Nd)
        # full sort along last axis is acceptable (Nd ~ 5-50K small/nano).
        sim_sorted = np.sort(sim_anchors, axis=-1)[:, :, ::-1]
        top1_v = sim_sorted[:, :, 0]                           # (Nq, K)
        topK_v = sim_sorted[:, :, K_for_tail - 1]              # (Nq, K)
        tail_gap_qk = top1_v - topK_v                          # (Nq, K)

        # Pick anchor by argmax of CONFIDENCE (tail-gap) — NOT of top1 sim.
        best_anchor_idx = np.argmax(tail_gap_qk, axis=1)       # (Nq,)
        best_tg = tail_gap_qk[np.arange(Nq), best_anchor_idx]  # (Nq,)

        # Monotone-tail-gap stop: advance only if best > prev best
        improved = best_tg > prev_best_tg

        do_amp = overlap & improved & (~converged)

        q_best = q_amp_all[np.arange(Nq), best_anchor_idx]      # (Nq, D)
        q_next = np.where(do_amp[:, None], q_best, q_curr)

        sim_best = sim_anchors[np.arange(Nq), best_anchor_idx]  # (Nq, Nd)
        sim_next_active = np.where(do_amp[:, None], sim_best, sim_curr)

        # freeze any query that didn't pass either gate this round
        newly_failed = (~do_amp) & (~converged)
        converged |= newly_failed

        active = ~converged
        sim_emit[active] = sim_next_active[active]
        prev_best_tg = np.where(active, best_tg, prev_best_tg)

        q_curr = q_next
        sim_curr = sim_next_active

        if converged.all():
            break

    return score_results(rank_to_results(sim_emit, q_ids, d_ids, top_k=1000),
                         qrels, k_values=K_VALUES)
