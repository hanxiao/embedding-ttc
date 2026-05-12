"""
Generation 39 programs.

Steer from gen 38:

  - P102 (topK concentration gate) is a NEW POWERFUL GATE FAMILY: avg ~+0.026,
    NEW per-cell champion small-NF (+0.0049 -> wait actual: +0.0049, near P20),
    nano-Ar +0.0802 (NEW HIGH ever vs P19 +0.075), nano-NF +0.0057.
    BUT nano-SciFact -0.0116 KILLS UNIVERSALITY.
  - Mechanism: macroscopic 30-point structural gate (top-10 vs 11-20 vs 21-30)
    fires liberally. On NF/Ar this captures more confident queries than gap_12
    (+P20). On SciFact, it fires on near-miss claim clusters where gap_12 would
    correctly veto.
  - Conclusion: pair the LIBERAL concentration gate with a CONSERVATIVE second
    gate targeting SciFact false positives.
  - P101 centroid anchor failed -> centroid-of-many is dead.
  - P103 had init bug -> divergence freeze still untested cleanly.

PROGRAMS THIS GEN:

- **P104_p102_AND_gap_confident**: Intersection gate. AMP only if BOTH
  concentration_gate AND gap_confident fire. Two independent embedding-derived
  sign gates AND'd together. Should preserve P102's NF/Ar headroom (where both
  gates often agree) while killing SciFact false positives (where gap_12
  correctly vetoes the near-miss cluster). Cost 2x. 0 hyperparams.
  Embodies Principle 1 (double independent sign gate).

- **P105_p102_with_chunk_K2_redundancy**: P102 concentration gate + P77's
  doc-side chunk K>=2 redundancy gate. Concentration fires liberally;
  chunk K>=2 redundancy vetoes top-1 docs where only ONE chunk is on-topic
  (the canonical SciFact false-positive signature: a long claim doc has one
  sentence matching the query but the rest is unrelated). Cost 2x pair_evals
  (~6-7x wall time with chunk encoding). 1 hyperparam (K_chunks=4 fixed,
  same as P77). Embodies Principles 1 (median-sign gate), 5 (K>=2 redundancy),
  6 (cost-where-signal-is).

- **P106_p102_K10_anti_amp_consensus** (HIGH-COST): P102 concentration gate +
  P75-style K=10 anti-amp self-stability vote. For queries that pass
  concentration: take top-K=10 retrieval candidate anchors; for each, compute
  the amped query and check if the original top-1 STAYS top-1. AMP fires
  (canonical first-sent anchor) ONLY if K_keep >= 5. Detects
  false-confident concentration cases where amp direction unsettles the very
  doc the gate trusted. Cost ~12x. 1 hyperparam (K=10 fixed). Embodies
  Principles 1 (double gate), 4 (consensus as gate not score), 5
  (K>=5/10 structural redundancy), 6.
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
from .v25 import _doc_chunk_texts


# ---------------------------------------------------------------------------
# Shared: P102 concentration gate
# ---------------------------------------------------------------------------

def _concentration_gate(sim_r: np.ndarray):
    """Returns (concentrated_mask, top1_idx).

    Gate fires when (sum_top1..10 - sum_top11..20) > (sum_top11..20 - sum_top21..30).
    """
    Nq, Nd = sim_r.shape
    k30 = min(30, Nd)
    topK_idx = np.argpartition(-sim_r, kth=k30 - 1, axis=1)[:, :k30]
    row = np.arange(Nq)[:, None]
    topK_sorted = topK_idx[row, np.argsort(-sim_r[row, topK_idx], axis=1)]
    topK_sims = sim_r[row, topK_sorted]  # [Nq, 30] sorted desc

    band_1_10 = topK_sims[:, :10].sum(axis=1)
    band_11_20 = topK_sims[:, 10:20].sum(axis=1)
    band_21_30 = topK_sims[:, 20:30].sum(axis=1)
    drop_1 = band_1_10 - band_11_20
    drop_2 = band_11_20 - band_21_30
    concentrated = drop_1 > drop_2
    return concentrated, topK_sorted[:, 0]


# ===========================================================================
# P104 : concentration AND gap_confident (intersection gate)
# ===========================================================================

@register_program(
    name="P104_p102_AND_gap_confident",
    motivation=(
        "P102's concentration gate (macroscopic top-10 vs 11-20 vs 21-30 "
        "decay sign comparison) fires liberally and lifted nano-Ar to "
        "+0.0802 (NEW HIGH) but failed on nano-Sc (-0.0116) where it fires "
        "on near-miss claim clusters. P104 AND's it with gap_confident "
        "(microscopic top-2 vs top-2..10 sign gate, P20's gate). Both must "
        "fire for AMP. Preserves NF/Ar where both gates agree, kills SciFact "
        "false positives where gap_confident correctly vetoes the near-miss "
        "cluster. Two INDEPENDENT embedding-derived sign gates AND'd "
        "together. Cost 2x. 0 hyperparams. Embodies Principle 1 (double "
        "independent sign gate)."
    ),
    parent="P102_topK_concentration_gate",
    hyperparams=0,
    generation=39,
)
def p104_p102_AND_gap_confident(variant: str, task: str) -> dict:
    queries, corpus, qrels = load_mteb_task(task)
    q_r, d_r, q_ids, d_ids = encode_query_doc(variant, "retrieval", queries, corpus, task)

    fs_texts = first_sentence_texts(corpus, d_ids, cap_chars=500)
    d_fs = encode_texts(variant, "retrieval", fs_texts,
                        cache_tag=f"{task}-D-firstsent", role="D")

    q_r = l2norm(q_r)
    d_r = l2norm(d_r)
    d_fs = l2norm(d_fs)

    sim_r = pair_sim(q_r, d_r)  # 1x
    concentrated, top1_r = _concentration_gate(sim_r)
    confident, top1_g, _ = _gap_confident(sim_r, k=10)

    # Both gates use the same top-1 (consistent), but compute independently
    do_amp = concentrated & confident

    anchor = d_fs[top1_r]
    w = (q_r * anchor).sum(axis=1).clip(min=0.0)[:, None]
    q_amp = l2norm(q_r + w * anchor)
    sim_amp = pair_sim(q_amp, d_r)  # 1x

    sim_out = np.where(do_amp[:, None], sim_amp, sim_r)
    return score_results(rank_to_results(sim_out, q_ids, d_ids, top_k=1000),
                         qrels, k_values=K_VALUES)


# ===========================================================================
# P105 : concentration + chunk K>=2 redundancy gate
# ===========================================================================

_P105_N_CHUNKS = 4


@register_program(
    name="P105_p102_with_chunk_K2_redundancy",
    motivation=(
        "P102 concentration gate + P77's doc-side chunk K>=2 redundancy "
        "gate. Concentration fires liberally on macroscopic 30-point decay "
        "structure; chunk K>=2 redundancy vetoes top-1 docs where only ONE "
        "of 4 disjoint chunks is on-topic (the canonical SciFact false-positive "
        "signature: a long claim doc with one matching sentence, rest "
        "unrelated). Two structurally different gates AND'd: gate-1 is "
        "query-side (ranking-decay); gate-2 is doc-side (chunk redundancy). "
        "Cost 2x pair_evals (chunk dot products are scalar per query; ~6-7x "
        "wall time with 4 chunk encodings). Hyperparam=1 (K_chunks=4, fixed "
        "as in P77). Embodies Principles 1 (median-sign gate), 5 (K>=2 "
        "structural redundancy), 6 (cost where signal lives)."
    ),
    parent="P102_topK_concentration_gate",
    hyperparams=1,
    generation=39,
)
def p105_p102_with_chunk_K2_redundancy(variant: str, task: str) -> dict:
    queries, corpus, qrels = load_mteb_task(task)
    q_r, d_r, q_ids, d_ids = encode_query_doc(variant, "retrieval", queries, corpus, task)

    fs_texts = first_sentence_texts(corpus, d_ids, cap_chars=500)
    d_fs = encode_texts(variant, "retrieval", fs_texts,
                        cache_tag=f"{task}-D-firstsent", role="D")

    chunk_texts_per_chunk = _doc_chunk_texts(corpus, d_ids,
                                              n_chunks=_P105_N_CHUNKS,
                                              cap_chars=800)
    d_chunks = []
    for ci in range(_P105_N_CHUNKS):
        d_ci = encode_texts(variant, "retrieval", chunk_texts_per_chunk[ci],
                            cache_tag=f"{task}-D-chunk{ci+1}of{_P105_N_CHUNKS}",
                            role="D")
        d_chunks.append(l2norm(d_ci))

    q_r = l2norm(q_r)
    d_r = l2norm(d_r)
    d_fs = l2norm(d_fs)

    sim_r = pair_sim(q_r, d_r)  # 1x
    Nq, Nd = sim_r.shape
    concentrated, top1_r = _concentration_gate(sim_r)

    # Per-query top-100 median (embedding-derived per-query threshold)
    top_n = min(100, Nd)
    topN_idx = np.argpartition(-sim_r, kth=top_n - 1, axis=1)[:, :top_n]
    row = np.arange(Nq)[:, None]
    topN_vals = sim_r[row, topN_idx]
    median_per_q = np.median(topN_vals, axis=1)

    # Count chunks of top-1 above per-query median
    k_red = np.zeros(Nq, dtype=np.int32)
    for ci in range(_P105_N_CHUNKS):
        chunk_emb_top1 = d_chunks[ci][top1_r]
        chunk_cos_top1 = (q_r * chunk_emb_top1).sum(axis=1)
        k_red += (chunk_cos_top1 > median_per_q).astype(np.int32)

    redundancy_pass = k_red >= 2
    do_amp = concentrated & redundancy_pass

    anchor = d_fs[top1_r]
    w = (q_r * anchor).sum(axis=1).clip(min=0.0)[:, None]
    q_amp = l2norm(q_r + w * anchor)
    sim_amp = pair_sim(q_amp, d_r)  # 1x

    sim_out = np.where(do_amp[:, None], sim_amp, sim_r)
    return score_results(rank_to_results(sim_out, q_ids, d_ids, top_k=1000),
                         qrels, k_values=K_VALUES)


# ===========================================================================
# P106 : HIGH-COST -- concentration + K=10 anti-amp self-stability consensus
# ===========================================================================

_P106_K = 10


@register_program(
    name="P106_p102_K10_anti_amp_consensus",
    motivation=(
        "HIGH-COST GATED: P102 concentration gate + K=10 anti-amp "
        "self-stability vote (P75-style). For queries passing concentration: "
        "take top-K=10 retrieval candidate anchors (their first-sent embs). "
        "For each anchor, compute the amped query and check if the original "
        "top-1 STAYS top-1 in the amped ranking. AMP fires (canonical "
        "first-sent anchor of top-1) ONLY if K_keep >= 5/10. Detects "
        "false-confident concentration cases where amp direction unsettles "
        "the very doc the gate trusted (the SciFact failure mode). "
        "Cost ~12x (1 base sim + 10 amp sims for stability + 1 final amp = "
        "~12 pair_evals). Hyperparam=1 (K=10 fixed: smallest K giving "
        "meaningful >=5 majority). Embodies Principles 1 (double gate: "
        "concentration AND self-stability), 4 (consensus as gate not score), "
        "5 (K>=5/10 structural redundancy), 6."
    ),
    parent="P102_topK_concentration_gate",
    hyperparams=1,
    generation=39,
)
def p106_p102_K10_anti_amp_consensus(variant: str, task: str) -> dict:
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

    # Get top-K candidate anchor indices (per query)
    K = min(_P106_K, Nd)
    topK_idx = np.argpartition(-sim_r, kth=K - 1, axis=1)[:, :K]
    row = np.arange(Nq)[:, None]
    topK_sorted = topK_idx[row, np.argsort(-sim_r[row, topK_idx], axis=1)]  # [Nq, K] desc

    # Anti-amp self-stability vote: for each of K candidate anchors,
    # amp with its first-sent and check if top1_r stays top-1.
    keep_count = np.zeros(Nq, dtype=np.int32)
    for ki in range(K):
        anchor_k = d_fs[topK_sorted[:, ki]]
        w_k = (q_r * anchor_k).sum(axis=1).clip(min=0.0)[:, None]
        q_amp_k = l2norm(q_r + w_k * anchor_k)
        sim_amp_k = pair_sim(q_amp_k, d_r)  # 1x each
        new_top1_k = np.argmax(sim_amp_k, axis=1)
        keep_count += (new_top1_k == top1_r).astype(np.int32)

    stability_pass = keep_count >= (K // 2 + (K % 2))  # ceil(K/2) = 5 for K=10
    do_amp = concentrated & stability_pass

    anchor_final = d_fs[top1_r]
    w_final = (q_r * anchor_final).sum(axis=1).clip(min=0.0)[:, None]
    q_amp_final = l2norm(q_r + w_final * anchor_final)
    sim_amp_final = pair_sim(q_amp_final, d_r)  # 1x

    sim_out = np.where(do_amp[:, None], sim_amp_final, sim_r)
    return score_results(rank_to_results(sim_out, q_ids, d_ids, top_k=1000),
                         qrels, k_values=K_VALUES)
