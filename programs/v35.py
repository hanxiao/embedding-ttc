"""
Generation 40 programs.

Steer from gen 39:

  - P106 = NEW UNIVERSAL AVG CHAMPION at 12x (+0.0278). First high-cost
    universal Pareto win in 39 generations. Mechanism = LIBERAL gate
    (concentration) + STRICT gate (K=10 anti-amp self-stability vote).
    nano-Ar +0.0795, small-Ar +0.0745 = NEW HIGHS for universal programs.
  - The K-anti-amp axis is now the live frontier. K=10 worked; K-axis
    bracketing is the natural next probe to find the cost-quality knee.
  - Directive: "next program MUST target cost_x >= 2 x highest seen".
    Highest visited so far = P93 @ 156x. So 1 program this gen must
    target ~312x or higher.

PROGRAMS THIS GEN:

- **P107_p102_K20_anti_amp_consensus** (parent: P106, hyperparams=1: K=20).
  Probe: more anchor evidence => stricter consensus => maybe higher min.
  Threshold = ceil(K/2) = 10/20 (same majority rule as P106). Cost ~22x.
  Embodies Principles 1, 4, 5, 6.

- **P108_p102_K5_anti_amp_consensus** (parent: P106, hyperparams=1: K=5).
  Probe: less anchor evidence => cheaper => maybe captures most of the gain.
  Threshold = 3/5 (same majority rule as P106). Cost ~7x. Brackets P106
  from below to locate the K-saturation knee. Embodies Principles 1, 4, 5, 6.

- **P111_p102_K320_anti_amp_consensus** (HIGH-COST SLOT, parent: P106,
  hyperparams=1: K=320). Directive-mandated: target >= 2 x P93's 156x = 312x.
  K=320 anti-amp consensus on concentration-passing queries. Threshold =
  160/320. Hypothesis: the anti-amp consensus signal may be qualitatively
  different from the OR-dual signal (which was provably dead at K=160).
  OR-dual asks "do K anchors agree on top-1?" (which saturates as K grows
  because more anchors = more disagreement). Anti-amp asks "does amp with
  each of K anchors keep top-1 stable?" (which is a self-consistency vote
  that may saturate at much larger K because the underlying property -- top-1
  geometric stability under amp perturbations -- is well-defined). Cost
  ~322x. Embodies Principles 1 (double gate), 4 (consensus as gate not
  score), 5 (K>=160/320 structural redundancy), 6 (cost where signal lives,
  per the gen-39 finding that anti-amp added +18bp avg vs +0bp from K-dbl).
  This is also the last K-axis probe: if K=320 saturates (no lift over K=20)
  the K-anti-amp axis is officially closed; if K=320 lifts further, gen-41
  will probe the iterative or cross-LoRA pairing on top.
"""
from __future__ import annotations

import gc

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


# ---------------------------------------------------------------------------
# Shared kernel : concentration gate + K-anti-amp self-stability vote
# ---------------------------------------------------------------------------

def _k_anti_amp_consensus_amp(variant: str, task: str, K: int) -> dict:
    """Concentration gate + K-anti-amp self-stability consensus.

    For queries passing concentration: take top-K candidate anchors
    (their first-sent embs). For each anchor, compute amped query and check
    if top1_r STAYS top-1. AMP fires (canonical first-sent of top1_r) ONLY
    if K_keep >= ceil(K/2). Cost ~ K + 2 pair_evals per query.
    """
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

    K_eff = min(K, Nd)
    topK_idx = np.argpartition(-sim_r, kth=K_eff - 1, axis=1)[:, :K_eff]
    row = np.arange(Nq)[:, None]
    topK_sorted = topK_idx[row, np.argsort(-sim_r[row, topK_idx], axis=1)]

    # Anti-amp self-stability vote
    keep_count = np.zeros(Nq, dtype=np.int32)
    for ki in range(K_eff):
        anchor_k = d_fs[topK_sorted[:, ki]]
        w_k = (q_r * anchor_k).sum(axis=1).clip(min=0.0)[:, None]
        q_amp_k = l2norm(q_r + w_k * anchor_k)
        sim_amp_k = pair_sim(q_amp_k, d_r)  # 1x each
        new_top1_k = np.argmax(sim_amp_k, axis=1)
        keep_count += (new_top1_k == top1_r).astype(np.int32)
        # Drop intermediates eagerly to keep RSS low at large K
        del anchor_k, w_k, q_amp_k, sim_amp_k, new_top1_k
        if (ki + 1) % 32 == 0:
            gc.collect()

    threshold = (K_eff // 2) + (K_eff % 2)  # ceil(K/2)
    stability_pass = keep_count >= threshold
    do_amp = concentrated & stability_pass

    anchor_final = d_fs[top1_r]
    w_final = (q_r * anchor_final).sum(axis=1).clip(min=0.0)[:, None]
    q_amp_final = l2norm(q_r + w_final * anchor_final)
    sim_amp_final = pair_sim(q_amp_final, d_r)  # 1x

    sim_out = np.where(do_amp[:, None], sim_amp_final, sim_r)
    return score_results(rank_to_results(sim_out, q_ids, d_ids, top_k=1000),
                         qrels, k_values=K_VALUES)


# ===========================================================================
# P107 : K=20 anti-amp consensus on concentration-passing queries
# ===========================================================================

_P107_K = 20


@register_program(
    name="P107_p102_K20_anti_amp_consensus",
    motivation=(
        "Direct K-axis push of P106 (the new gen-39 12x champion at "
        "+0.0278 avg). Doubles K from 10 to 20 with same majority rule "
        "(threshold = 10/20). Hypothesis: more anchor evidence => stricter "
        "stability check => fewer false-confident concentration cases pass "
        "=> higher min. Cost ~22x (1 base + 20 stability sims + 1 final). "
        "Hyperparam=1 (K=20 fixed: natural doubling of P106's K=10). "
        "Embodies Principles 1 (double gate: concentration AND self-"
        "stability), 4 (consensus as gate not score), 5 (K>=10/20 structural "
        "redundancy), 6 (cost where signal lives -- gen-39 proved anti-amp "
        "consensus is the high-ROI axis)."
    ),
    parent="P106_p102_K10_anti_amp_consensus",
    hyperparams=1,
    generation=40,
)
def p107_p102_K20_anti_amp_consensus(variant: str, task: str) -> dict:
    return _k_anti_amp_consensus_amp(variant, task, _P107_K)


# ===========================================================================
# P108 : K=5 anti-amp consensus on concentration-passing queries
# ===========================================================================

_P108_K = 5


@register_program(
    name="P108_p102_K5_anti_amp_consensus",
    motivation=(
        "Lower-bracket K probe of P106. Halves K from 10 to 5 with same "
        "majority rule (threshold = 3/5). Hypothesis: less anchor evidence "
        "=> cheaper => maybe captures most of the gain at lower cost. "
        "Brackets P106 from below to locate the K-saturation knee. If P108 "
        "achieves >=80%% of P106's avg lift at <60%% cost, it dominates "
        "P106 on the (cost, avg) frontier and reveals the anti-amp "
        "consensus axis is highly cost-elastic. Cost ~7x (1 base + 5 "
        "stability + 1 final). Hyperparam=1 (K=5 fixed: smallest K giving "
        "a meaningful >=3 majority and structural Principle-5 redundancy). "
        "Embodies Principles 1, 4, 5, 6."
    ),
    parent="P106_p102_K10_anti_amp_consensus",
    hyperparams=1,
    generation=40,
)
def p108_p102_K5_anti_amp_consensus(variant: str, task: str) -> dict:
    return _k_anti_amp_consensus_amp(variant, task, _P108_K)


# ===========================================================================
# P111 : K=320 anti-amp consensus -- HIGH-COST SLOT (>= 2x P93 @ 156x)
# ===========================================================================

_P111_K = 320


@register_program(
    name="P111_p102_K320_anti_amp_consensus",
    motivation=(
        "HIGH-COST SLOT for gen 40, directive-mandated to target cost_x "
        ">= 2 x highest visited (P93 @ 156x => >= 312x). K=320 anti-amp "
        "consensus on concentration-passing queries with threshold 160/320. "
        "Hypothesis: anti-amp consensus is qualitatively different from "
        "OR-dual K-axis (which was provably dead past K=80 per gen-35 P93): "
        "OR-dual asks 'do K anchors agree on identity of top-1?' (saturates "
        "fast because adding more anchors = more disagreement). Anti-amp "
        "asks 'does amp with each of K anchors KEEP top-1 stable?' (a "
        "self-consistency vote on a well-defined geometric property -- "
        "may saturate at much larger K). If K=320 lifts avg above K=20, "
        "the K-anti-amp axis is alive and gen-41 should iterate it. If "
        "K=320 saturates (no lift over K=20) or regresses (more noise), "
        "the K-anti-amp axis is closed at K=20. Either outcome is "
        "informative. Cost ~322x. Hyperparam=1 (K=320 fixed: 2x doubling "
        "of P93's 156x to satisfy directive). Embodies Principles 1 "
        "(double gate), 4 (consensus as gate not score), 5 (K>=160/320 "
        "structural redundancy), 6 (cost where signal lives -- gen-39 "
        "proved anti-amp added +18bp avg vs +0bp from OR-K-doubling)."
    ),
    parent="P106_p102_K10_anti_amp_consensus",
    hyperparams=1,
    generation=40,
)
def p111_p102_K320_anti_amp_consensus(variant: str, task: str) -> dict:
    return _k_anti_amp_consensus_amp(variant, task, _P111_K)
