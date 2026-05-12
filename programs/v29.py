"""
Generation 34 programs.

Steer from gen 33 (per PROGRAM_LOG.md):

  - **P88 = NEW HIGH-COST UNIVERSAL @ 41.30x (+0.0001 / +0.0214)**
    -- first universal in cost_x >= 22x tier since P51.
  - **Principle 7 confirmed**: OR-composition over orthogonal LoRA gates
    lifts avg by 7bp and small-NF by 48bp vs P85's AND-composition AT
    IDENTICAL cost. Codified into design compass.
  - **K-doubling axis tested but NOT saturated**: P85 K=20 AND failed,
    P87 K=20 OR failed (-0.0004 nano-Sc), P88 K=40 OR universal
    (+0.0001 nano-Sc). Marginal nano-Sc lift came from doubled K. Need
    P89 K=80 to test whether K-doubling has positive marginal returns.
  - **Recovery-on-skipped-queries lever DEAD**: P83 fails ArguAna,
    P86 fails SciFact, mutually exclusive failure modes. STOP probing.
  - **Gen-34 high-cost MUST target cost_x >= 82x** (= 2 * P88 41.30x).
  - **P77 still UNIVERSAL AVG CHAMP @ 2x (+0.0236).**
    **P76 still UNIVERSAL MIN CHAMP @ 2x (+0.0029).**
    **P69 still ALL-COST MIN CHAMP (+0.0031).**
  - **HIGH-COST PARETO**: P88 owns the rightmost universal corner @ 41x
    +0.0214. To Pareto-dominate it on (cost, avg) at >=22x, need a
    program that lifts avg above +0.0214 at <=41x cost (or above the
    P77 2x corner at any cost).

PROGRAMS THIS GEN:

- **P89_K80_preservation_OR_dual_lora** (parent: P88, hyperparams=1: K=80).
  HIGH-COST SLOT. SAME OR-composition as P88, SAME two LoRAs (retrieval +
  text-matching), SAME canonical P20 amp emission -- K doubles 40 -> 80
  per gen-33's "next high-cost = 2x previous high-cost" directive
  (previous high-cost = P88 at 41.30x; doubling K doubles per-query amp
  count, projecting ~80-85x mean cost). Tests whether K-doubling has
  positive marginal returns past K=40, OR whether the OR-union pass
  rate has saturated. If P89's nano-Sc lifts cleanly above +0.001 with
  no other-cell regression, K-doubling is still working and K=160 is
  the next probe; if nano-Sc plateaus at ~+0.0001 +/- 1bp, the K-axis
  is exhausted and the next high-cost lever must come from a structurally
  different mechanism (e.g. LoRA-count, P90). Embodies Principles 1
  (per-query OR gate), 4 (multi-LoRA as conjoined binary gates, not
  fused scores), 5 (K=80 >> K=2 minimum), 6 (cost spent on parallel
  amps consumed as 2 OR-binary gates, not 160 scores fused), and
  Principle 7 (OR-composition).

- **P90_K20_preservation_OR_triple_lora** (parent: P87, hyperparams=1: K=20).
  STRUCTURAL ALTERNATIVE TO K-DOUBLING. SAME K=20 (cheaper than P88
  K=40), SAME OR-composition, but THREE LoRAs:
  retrieval + text-matching + classification. Adds classification as a
  third orthogonal substrate. Per-query preservation count K_keep_C
  computed under classification-LoRA (using the canonical first-sent
  anchor texts encoded under classification-LoRA), AMP fires when ANY
  of the three majority counts pass:
      do_amp = pre_confident & (pass_R | pass_M | pass_C)
  Projected cost: 3 baselines + 3 * 20 amps on ~50% confident queries
  ~= 3 + 30 = ~33x. BELOW the 82x high-cost target but counts as a
  STRUCTURALLY DIFFERENT high-cost decision (Principle 7 broadened
  from dual to triple). If P90's avg climbs above P88 +0.0214 at
  ~33x cost, LoRA-count beats K-count as the high-cost lever (and P90
  Pareto-dominates P88). Embodies Principles 1, 4, 6, 7 (broadened to
  three substrates).

- **P91_K20_preservation_OR_quad_lora** (parent: P90, hyperparams=1: K=20).
  HIGH-COST SLOT (alternative path to P89's K-doubling). SAME K=20,
  SAME OR-composition, FOUR LoRAs:
  retrieval + text-matching + classification + clustering. Brings the
  full jina-v5 LoRA family to bear under OR composition. Per-query
  preservation count K_keep_L for L in {R, M, C, Cl}, AMP fires when
  ANY of the four passes majority:
      do_amp = pre_confident & (pass_R | pass_M | pass_C | pass_Cl)
  Projected cost: 4 baselines + 4 * 20 amps on ~50% confident
  ~= 4 + 40 = ~44x. CLOSE to P88's 41x cost but with K=20 (not K=40)
  and FOUR substrates (not 2). Direct A/B vs P88: cost matched, K
  smaller but LoRA breadth doubled. If P91 beats P88 on avg AND has
  >=0 min, the LoRA-count axis Pareto-dominates the K-axis at ~41x
  cost tier. If P91 ties or regresses P88, LoRA-count saturates at 3
  substrates and Principle 7 has a width limit. Together with P90,
  P91 maps the LoRA-count saturation curve.

Note on hyperparams: each of P89/P90/P91 has 1 hyperparam (K). The
LoRA list is FIXED PER PROGRAM (not a hyperparam) -- we are exhaustively
walking the substrate-count axis via separate programs, not tuning a
substrate-count knob in one program.

Memory notes: encoding under multiple LoRAs sequentially is the OOM
risk. The runner loads one model at a time and unloads between
encode_query_doc / encode_texts calls. P91 touches 4 LoRAs but only
once each per (variant, task) cell; first-sent texts are tiny (cap_chars
500), so the additional D_fs encodings are negligible RAM.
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


# ===========================================================================
# Shared helper: OR-preservation gate over an arbitrary list of LoRA names.
# ===========================================================================

def _preservation_or_multi_lora(
    variant: str,
    task: str,
    K_target: int,
    lora_list: list[str],
) -> dict:
    """OR-composition preservation gate across N LoRAs.

    For each LoRA L in lora_list:
      - Encode q,d under L.
      - Encode first-sent doc anchor texts under L.
      - For each gap_confident query, compute K-anchor preservation
        count K_keep_L (= number of top-K retrieval-LoRA anchors whose
        amp under L preserves the retrieval-LoRA top-1 doc identity).
      - pass_L := K_keep_L >= ceil(K/2).

    AMP fires when (pre_confident from retrieval-LoRA gap) AND OR(pass_L).
    Final amp emission is the canonical P20 form under retrieval-LoRA
    (first-sent anchor of retrieval-LoRA top-1).
    """
    queries, corpus, qrels = load_mteb_task(task)

    # 1. Retrieval-LoRA: canonical substrate (top-1, gap, anchor selection).
    q_r, d_r, q_ids, d_ids = encode_query_doc(variant, "retrieval", queries, corpus, task)
    q_r = l2norm(q_r); d_r = l2norm(d_r)

    sim_r = pair_sim(q_r, d_r)                                        # 1x retrieval baseline
    Nq, Nd = sim_r.shape
    K = min(K_target, Nd)
    majority = (K + 1) // 2

    pre_confident, top1_r, _ = _gap_confident(sim_r, k=10)

    # Top-K candidate anchors per query (chosen under retrieval-LoRA).
    topK_idx = np.argpartition(-sim_r, kth=K - 1, axis=1)[:, :K]
    row = np.arange(Nq)[:, None]
    topK_sorted = topK_idx[row, np.argsort(-sim_r[row, topK_idx], axis=1)]

    fs_texts = first_sentence_texts(corpus, d_ids, cap_chars=500)
    d_fs_r = l2norm(
        encode_texts(variant, "retrieval", fs_texts,
                     cache_tag=f"{task}-D-firstsent", role="D")
    )

    active_q = np.where(pre_confident)[0]
    Nactive = len(active_q)

    # Per-LoRA pass arrays.
    pass_per_lora: dict[str, np.ndarray] = {}
    pass_per_lora["retrieval"] = np.zeros(Nq, dtype=bool)

    # Run preservation count under retrieval-LoRA first (uses already-loaded q_r, d_r).
    if Nactive > 0:
        q_sub = q_r[active_q]
        topK_sub = topK_sorted[active_q]
        top1_sub = top1_r[active_q]

        keep = np.zeros(Nactive, dtype=np.int32)
        for k in range(K):
            anchor = d_fs_r[topK_sub[:, k]]
            w = (q_sub * anchor).sum(axis=1).clip(min=0.0)[:, None]
            q_amp = l2norm(q_sub + w * anchor)
            sim_amp = pair_sim(q_amp, d_r)
            new_top1 = np.argmax(sim_amp, axis=1)
            keep += (new_top1 == top1_sub).astype(np.int32)

        pass_per_lora["retrieval"][active_q] = keep >= majority

    # Now iterate over the OTHER LoRAs (text-matching, classification, clustering).
    # Each LoRA is loaded ONCE: encode q,d + first-sent + run preservation count.
    # No two LoRAs are held in memory simultaneously beyond the retrieval anchors.
    other_loras = [L for L in lora_list if L != "retrieval"]

    for L in other_loras:
        q_L, d_L, _, _ = encode_query_doc(variant, L, queries, corpus, task)
        q_L = l2norm(q_L); d_L = l2norm(d_L)
        d_fs_L = l2norm(
            encode_texts(variant, L, fs_texts,
                         cache_tag=f"{task}-D-firstsent-{L}", role="D")
        )

        _ = pair_sim(q_L, d_L)                                        # 1x baseline under L

        pass_arr = np.zeros(Nq, dtype=bool)
        if Nactive > 0:
            q_sub_L = q_L[active_q]
            top1_sub = top1_r[active_q]
            topK_sub = topK_sorted[active_q]

            keep_L = np.zeros(Nactive, dtype=np.int32)
            for k in range(K):
                anchor_L = d_fs_L[topK_sub[:, k]]
                w_L = (q_sub_L * anchor_L).sum(axis=1).clip(min=0.0)[:, None]
                q_amp_L = l2norm(q_sub_L + w_L * anchor_L)
                sim_amp_L = pair_sim(q_amp_L, d_L)
                new_top1_L = np.argmax(sim_amp_L, axis=1)
                keep_L += (new_top1_L == top1_sub).astype(np.int32)

            pass_arr[active_q] = keep_L >= majority

        pass_per_lora[L] = pass_arr

        # Drop this LoRA's tensors so memory does not balloon over 4 LoRAs.
        del q_L, d_L, d_fs_L

    # OR-composition over all LoRA passes.
    pass_any = np.zeros(Nq, dtype=bool)
    for L in lora_list:
        pass_any = pass_any | pass_per_lora[L]

    do_amp = pre_confident & pass_any

    # Final canonical amp emission under retrieval-LoRA (P20 form).
    anchor_final = d_fs_r[top1_r]
    w_final = (q_r * anchor_final).sum(axis=1).clip(min=0.0)[:, None]
    q_amp_final = l2norm(q_r + w_final * anchor_final)
    sim_amp_final = pair_sim(q_amp_final, d_r)                        # 1x

    sim_out = np.where(do_amp[:, None], sim_amp_final, sim_r)
    return score_results(rank_to_results(sim_out, q_ids, d_ids, top_k=1000),
                         qrels, k_values=K_VALUES)


# ===========================================================================
# P89 : K=80 OR dual-LoRA (HIGH-COST, K-doubled from P88)
# ===========================================================================

_P89_K = 80


@register_program(
    name="P89_K80_preservation_OR_dual_lora",
    motivation=(
        "HIGH-COST SLOT for gen 34. SAME OR-composition as P88, SAME two "
        "LoRAs (retrieval + text-matching), SAME canonical P20 amp -- K "
        "doubles from 40 to 80 per gen-33's high-cost doubling directive "
        "(previous high-cost = P88 at 41.30x, projecting ~80-85x mean). "
        "Tests whether K-doubling has positive marginal returns past "
        "K=40 OR whether OR-union pass rate has saturated. If nano-Sc "
        "lifts cleanly above +0.001, K=160 is next; if it plateaus at "
        "~+0.0001, K-axis is exhausted and LoRA-count (P90/P91) takes "
        "over. Embodies Principles 1, 4, 5, 6, 7."
    ),
    parent="P88_K40_preservation_OR_dual_lora",
    hyperparams=1,
    generation=34,
)
def p89_K80_preservation_OR_dual_lora(variant: str, task: str) -> dict:
    return _preservation_or_multi_lora(
        variant, task, K_target=_P89_K,
        lora_list=["retrieval", "text-matching"],
    )


# ===========================================================================
# P90 : K=20 OR triple-LoRA (LoRA-count axis, ~33x cost)
# ===========================================================================

_P90_K = 20


@register_program(
    name="P90_K20_preservation_OR_triple_lora",
    motivation=(
        "STRUCTURAL ALTERNATIVE TO K-DOUBLING. SAME K=20 (cheaper than "
        "P88 K=40), SAME OR-composition, but THREE LoRAs: retrieval + "
        "text-matching + classification. Per-query preservation count "
        "computed under classification-LoRA as a third orthogonal "
        "substrate, AMP fires when ANY of the three majority counts "
        "pass. Projected ~33x cost (3 baselines + 3*20 amps on ~50% "
        "confident). Tests whether LoRA-count beats K-count as the "
        "high-cost lever. If avg climbs above P88 +0.0214 at lower "
        "cost, P90 Pareto-dominates P88. Embodies Principles 1, 4, 6, "
        "and 7 broadened from dual to triple substrate."
    ),
    parent="P87_K20_preservation_OR_dual_lora",
    hyperparams=1,
    generation=34,
)
def p90_K20_preservation_OR_triple_lora(variant: str, task: str) -> dict:
    return _preservation_or_multi_lora(
        variant, task, K_target=_P90_K,
        lora_list=["retrieval", "text-matching", "classification"],
    )


# ===========================================================================
# P91 : K=20 OR quad-LoRA (HIGH-COST alternative to P89 K-doubling)
# ===========================================================================

_P91_K = 20


@register_program(
    name="P91_K20_preservation_OR_quad_lora",
    motivation=(
        "HIGH-COST SLOT (alternative path to P89's K-doubling). SAME "
        "K=20, SAME OR-composition, FOUR LoRAs: retrieval + "
        "text-matching + classification + clustering. Brings full "
        "jina-v5 LoRA family under OR. Projected ~44x cost, close to "
        "P88's 41x but with K=20 (not K=40) and FOUR substrates (not "
        "two). Direct A/B vs P88 at matched cost. If P91 beats P88 on "
        "avg AND retains >=0 min, LoRA-count Pareto-dominates K-count "
        "at ~41x. If P91 regresses P88, LoRA-count saturates at three "
        "substrates and Principle 7 has a width limit. Together with "
        "P90, P91 maps the LoRA-count saturation curve. Embodies "
        "Principles 1, 4, 6, and 7 broadened to four substrates."
    ),
    parent="P90_K20_preservation_OR_triple_lora",
    hyperparams=1,
    generation=34,
)
def p91_K20_preservation_OR_quad_lora(variant: str, task: str) -> dict:
    return _preservation_or_multi_lora(
        variant, task, K_target=_P91_K,
        lora_list=["retrieval", "text-matching", "classification", "clustering"],
    )
