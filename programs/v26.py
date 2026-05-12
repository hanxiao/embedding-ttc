"""
Generation 31 programs.

Steer from gen 30 (per PROGRAM_LOG.md):

  - **P77 = NEW UNIVERSAL AVG CHAMPION at 2x (+0.0236)**, breaks the
    long-standing P20 +0.0234 ceiling held since gen 7. Mechanism:
    doc-side chunk K>=2 redundancy gate kills false-confident amps.
    Cost reported as 2x (pair_eval convention) but wall-time ~6x due to
    extra doc-side encoding.

  - **P76 = NEW UNIVERSAL with strongest 2x min (+0.0029)**. Per-query
    argmax anchor selector (sign comparison of cos(q, fs1/fs2/fs3)).
    Pareto-non-dominated vs P77 (better min, worse avg).

  - **P75 = NEW UNIVERSAL but DOMINATED.** Anti-amp self-stability
    K=10 vote keeps queries "safe" but at 6.79x cost; chunk redundancy
    is a cheaper achiever of similar safety.

  - The avg ceiling sits at +0.0236 (P77). The high-cost slot (>=11x)
    remains UNFILLED with a Pareto-non-dominated entry.

Gen-30 steer prescribes specifically (numbered):
  1. Probe whether chunk-redundancy is robust to chunk count (P78/P79).
  2. Combine P76 anchor selector + P77 chunk gate (P80) -> new champion?
  3. Cheaper anti-amp self-stability via 2-call double gap gate (P81).
  4. HIGH-COST: chunk-redundancy meets identity consensus voting (P82).

We pick THREE programs this cycle, prioritizing the highest-EV bets:
  * P78 (probe chunk-count robustness, cheapest test of P77's robustness)
  * P80 (combo P76 + P77 -- the "best 2x min + best 2x avg" stacked --
    most likely path to a new joint champion)
  * P82 (high-cost slot -- chunk-redundancy + K=10 identity consensus
    voting; only way to make a high-cost program Pareto-non-dominated)

PROGRAMS THIS GEN:

- **P78_chunk_K2_n3** (parent: P77, hyperparams=1: K_chunks=3 globally
  fixed; same gate structure -- K_red >= 2). Tightens chunk-redundancy
  pass criterion from 2/4=50% to 2/3=67% by reducing the chunk count.
  Tests whether the chunk gate is robust to under-segmentation.
  Hypothesis: if 2/3 already wins (still >= +0.0236 avg), the chunk
  gate is robust and the optimal is bracketed near n=3-4. Cost: same
  pair_eval as P77 (2x) plus 3 chunk-doc encodings (cheaper wall-time
  than P77's 4x). Embodies Principles 1, 5, 6.

- **P80_p76_argmax_with_p77_chunk_gate** (parent: P76 + P77,
  hyperparams=1: K_chunks=4 inherited from P77). Two-stage per-query
  filter: chunk-redundancy gate (P77) decides WHETHER to amp; per-query
  argmax anchor selector (P76) decides WHICH anchor (fs1/fs2/fs3) to
  amp with. Each gate is independent and embedding-driven (Principle 1
  and 2 stack). The hypothesis: P77's chunk gate kills false positives
  on queries where P76 was at risk of selecting a wrong anchor; P76's
  per-query anchor selection picks the optimal anchor on queries that
  P77 lets through. Cost: 1 retrieval + 4 chunk-doc encodings (cached
  with P77's tags) + 3 fs-doc encodings (cached with P76's tags) +
  4 chunk sims + 1 amp = ~2x pair_eval (chunk-cosines and argmax are
  scalar-per-query). Embodies Principles 1, 2, 5, 6.

- **P82_chunk_redundancy_meta_consensus** (parent: P77 + P74,
  hyperparams=1: K=10). HIGH-COST SLOT. Two-stage gate: chunk-redundancy
  gate (P77) AND identity consensus gate (P74). For each query that
  passes P77's chunk-redundancy K>=2 gate, take top-K=10 retrieval
  anchors, run P77's amp with each, and count how many amped rankings
  preserve the original top-1 doc as the new top-1 (this is the
  P75-style preservation signal, which gen-30 found to be more
  discriminative than P74's identity-mode signal). AMP fires only if
  K_keep >= 5 AND chunk-redundancy passed. The two gates target
  ORTHOGONAL failure modes: chunk-redundancy kills false-confident amps
  on lexically-misleading docs (the doc itself isn't broadly on-topic);
  consensus-preservation kills false-confident amps where the amp
  direction is unstable across nearby anchors (the amp itself swings
  the top-1). Cost: 1 base + 4 chunks + ~10 amps on chunk-pass queries
  + 1 final = ~12-15x effective. Embodies Principles 1, 4, 5, 6.

Note on hyperparams: K=10 in P82 is structural (matches P74/P75 K=10,
which is the smallest K with a well-defined ceil(K/2) majority). K_chunks=4
in P80/P82 is inherited from P77 (already justified as smallest K with
meaningful K>=2 majority on a K-set).
"""
from __future__ import annotations

import re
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
from .v25 import _doc_chunk_texts


# ---------------------------------------------------------------------------
# P78 : doc_chunk_K2_redundancy_gate, n_chunks=3
# ---------------------------------------------------------------------------

_P78_N_CHUNKS = 3


@register_program(
    name="P78_chunk_K2_n3",
    motivation=(
        "Robustness probe of P77's chunk-redundancy gate. Same gate "
        "structure (K_red >= 2 chunks above per-query top-100 median) "
        "but K_chunks=3 instead of 4 (pass criterion tightens from "
        "2/4=50% to 2/3=67%). Tests whether the chunk-redundancy gate "
        "is robust to under-segmentation: if P78 still beats P20 "
        "(+0.0234), the gate is robust and optimal n_chunks is bracketed "
        "near 3-4. Cost: same pair_eval as P77 (2x) plus 3 doc-side "
        "chunk encodings (cheaper wall-time). Hyperparams=1 (K_chunks=3, "
        "fixed). Embodies Principles 1 (median-sign gate), 5 (K>=2 "
        "structural redundancy), 6 (cost on doc-side gate, not score)."
    ),
    parent="P77_doc_chunk_K2_redundancy_gate",
    hyperparams=1,
    generation=31,
)
def p78_chunk_K2_n3(variant: str, task: str) -> dict:
    queries, corpus, qrels = load_mteb_task(task)
    q_r, d_r, q_ids, d_ids = encode_query_doc(variant, "retrieval", queries, corpus, task)

    fs_texts = first_sentence_texts(corpus, d_ids, cap_chars=500)
    d_fs = encode_texts(variant, "retrieval", fs_texts,
                        cache_tag=f"{task}-D-firstsent", role="D")

    chunk_texts_per_chunk = _doc_chunk_texts(corpus, d_ids,
                                              n_chunks=_P78_N_CHUNKS,
                                              cap_chars=800)
    d_chunks = []
    for ci in range(_P78_N_CHUNKS):
        d_ci = encode_texts(variant, "retrieval", chunk_texts_per_chunk[ci],
                            cache_tag=f"{task}-D-chunk{ci+1}of{_P78_N_CHUNKS}",
                            role="D")
        d_chunks.append(l2norm(d_ci))

    q_r = l2norm(q_r); d_r = l2norm(d_r); d_fs = l2norm(d_fs)

    sim_r = pair_sim(q_r, d_r)                                        # 1x
    Nq, Nd = sim_r.shape
    confident, top1_r, _ = _gap_confident(sim_r, k=10)

    top_n = min(100, Nd)
    topN_idx = np.argpartition(-sim_r, kth=top_n - 1, axis=1)[:, :top_n]
    row = np.arange(Nq)[:, None]
    topN_vals = sim_r[row, topN_idx]
    median_per_q = np.median(topN_vals, axis=1)

    k_red = np.zeros(Nq, dtype=np.int32)
    for ci in range(_P78_N_CHUNKS):
        chunk_emb_top1 = d_chunks[ci][top1_r]
        chunk_cos_top1 = (q_r * chunk_emb_top1).sum(axis=1)
        k_red += (chunk_cos_top1 > median_per_q).astype(np.int32)

    redundancy_pass = k_red >= 2

    do_amp = confident & redundancy_pass

    anchor_final = d_fs[top1_r]
    w_final = (q_r * anchor_final).sum(axis=1).clip(min=0.0)[:, None]
    q_amp_final = l2norm(q_r + w_final * anchor_final)
    sim_amp_final = pair_sim(q_amp_final, d_r)                        # 1x

    sim_out = np.where(do_amp[:, None], sim_amp_final, sim_r)
    return score_results(rank_to_results(sim_out, q_ids, d_ids, top_k=1000),
                         qrels, k_values=K_VALUES)


# ---------------------------------------------------------------------------
# P80 : per_query_anchor_argmax + doc_chunk_K2_redundancy_gate
# ---------------------------------------------------------------------------

_P80_N_CHUNKS = 4


@register_program(
    name="P80_p76_argmax_with_p77_chunk_gate",
    motivation=(
        "Two-stage per-query filter combining the new gen-30 universals: "
        "P77's chunk-redundancy gate (decides WHETHER to amp) AND P76's "
        "per-query anchor argmax selector (decides WHICH of fs1/fs2/fs3 "
        "to amp with). Each gate is independent, embedding-driven, and "
        "addresses an orthogonal failure mode: chunk redundancy kills "
        "false-confident amps where the doc is only narrowly on-topic; "
        "argmax anchor selector picks the right anchor length per query "
        "(short for terse queries, longer for claim-style queries). "
        "Hypothesis: stacks gen-30's two new universals' wins. P77 "
        "currently has the best avg (+0.0236) at 2x; P76 has the best "
        "min (+0.0029) at 2x. Cost: same as P77 (2x pair_eval) plus 3 "
        "fs-doc encodings (already cached from P76 run) plus scalar "
        "anchor-cos selection per-query. Hyperparams=1 (K_chunks=4 "
        "inherited from P77, no new hyperparam introduced). Embodies "
        "Principles 1 (per-query gate), 2 (single best anchor per "
        "query), 5 (chunk K>=2 redundancy), 6 (cost on gates, not "
        "score fusion)."
    ),
    parent="P77_doc_chunk_K2_redundancy_gate",
    hyperparams=1,
    generation=31,
)
def p80_p76_argmax_with_p77_chunk_gate(variant: str, task: str) -> dict:
    queries, corpus, qrels = load_mteb_task(task)
    q_r, d_r, q_ids, d_ids = encode_query_doc(variant, "retrieval", queries, corpus, task)

    fs1_texts = first_sentence_texts(corpus, d_ids, cap_chars=500)
    fs2_texts = first_n_sentence_texts(corpus, d_ids, n_sents=2, cap_chars=1000)
    fs3_texts = first_n_sentence_texts(corpus, d_ids, n_sents=3, cap_chars=1500)

    d_fs1 = encode_texts(variant, "retrieval", fs1_texts,
                         cache_tag=f"{task}-D-firstsent", role="D")
    d_fs2 = encode_texts(variant, "retrieval", fs2_texts,
                         cache_tag=f"{task}-D-firsttwo", role="D")
    d_fs3 = encode_texts(variant, "retrieval", fs3_texts,
                         cache_tag=f"{task}-D-firstthree", role="D")

    chunk_texts_per_chunk = _doc_chunk_texts(corpus, d_ids,
                                              n_chunks=_P80_N_CHUNKS,
                                              cap_chars=800)
    d_chunks = []
    for ci in range(_P80_N_CHUNKS):
        d_ci = encode_texts(variant, "retrieval", chunk_texts_per_chunk[ci],
                            cache_tag=f"{task}-D-chunk{ci+1}of{_P80_N_CHUNKS}",
                            role="D")
        d_chunks.append(l2norm(d_ci))

    q_r = l2norm(q_r); d_r = l2norm(d_r)
    d_fs1 = l2norm(d_fs1); d_fs2 = l2norm(d_fs2); d_fs3 = l2norm(d_fs3)

    sim_r = pair_sim(q_r, d_r)                                        # 1x
    Nq, Nd = sim_r.shape
    confident, top1_r, _ = _gap_confident(sim_r, k=10)

    # ----- Stage A: chunk-redundancy gate (P77) -----
    top_n = min(100, Nd)
    topN_idx = np.argpartition(-sim_r, kth=top_n - 1, axis=1)[:, :top_n]
    row = np.arange(Nq)[:, None]
    topN_vals = sim_r[row, topN_idx]
    median_per_q = np.median(topN_vals, axis=1)

    k_red = np.zeros(Nq, dtype=np.int32)
    for ci in range(_P80_N_CHUNKS):
        chunk_emb_top1 = d_chunks[ci][top1_r]
        chunk_cos_top1 = (q_r * chunk_emb_top1).sum(axis=1)
        k_red += (chunk_cos_top1 > median_per_q).astype(np.int32)
    redundancy_pass = k_red >= 2

    do_amp = confident & redundancy_pass

    # ----- Stage B: per-query argmax anchor selector (P76) -----
    a1 = d_fs1[top1_r]
    a2 = d_fs2[top1_r]
    a3 = d_fs3[top1_r]
    cos1 = (q_r * a1).sum(axis=1)
    cos2 = (q_r * a2).sum(axis=1)
    cos3 = (q_r * a3).sum(axis=1)
    cos_stack = np.stack([cos1, cos2, cos3], axis=1)
    pick = np.argmax(cos_stack, axis=1)
    anchor_stack = np.stack([a1, a2, a3], axis=1)
    anchor = anchor_stack[np.arange(Nq), pick]

    w = (q_r * anchor).sum(axis=1).clip(min=0.0)[:, None]
    q_amp = l2norm(q_r + w * anchor)
    sim_amp = pair_sim(q_amp, d_r)                                    # 1x

    sim_out = np.where(do_amp[:, None], sim_amp, sim_r)
    return score_results(rank_to_results(sim_out, q_ids, d_ids, top_k=1000),
                         qrels, k_values=K_VALUES)


# ---------------------------------------------------------------------------
# P82 : chunk-redundancy + identity (preservation) consensus -- HIGH-COST
# ---------------------------------------------------------------------------

_P82_N_CHUNKS = 4
_P82_K = 10


@register_program(
    name="P82_chunk_redundancy_meta_consensus",
    motivation=(
        "HIGH-COST SLOT for gen 31. Two orthogonal gates conjoined: "
        "P77's chunk-redundancy gate (Stage A) and P75-style "
        "preservation-consensus gate (Stage B). Stage A kills "
        "false-confident amps where the top-1 doc is only narrowly "
        "on-topic (chunk-level structural redundancy K>=2). Stage B "
        "kills false-confident amps where the amp direction is unstable "
        "across nearby anchors: take top-K=10 retrieval anchors, compute "
        "the amped query for each, count how many preserve the original "
        "top-1 doc as new top-1; require K_keep >= 5. Both gates must "
        "fire to AMP (canonical first-sent anchor). Cost: 1 base + 4 "
        "chunk-doc encodings + ~K amps on chunk-passing queries + 1 "
        "final amp = ~10-13x effective. Hyperparams=1 (K=10 structural; "
        "K_chunks=4 inherited). Embodies Principles 1 (two embedding-"
        "driven sign gates), 4 (preservation as binary gate, not "
        "score), 5 (K>=2 chunk redundancy + K/2 anchor-preservation "
        "redundancy), 6 (high cost spent on parallel gates, not fused "
        "scores)."
    ),
    parent="P77_doc_chunk_K2_redundancy_gate",
    hyperparams=1,
    generation=31,
)
def p82_chunk_redundancy_meta_consensus(variant: str, task: str) -> dict:
    queries, corpus, qrels = load_mteb_task(task)
    q_r, d_r, q_ids, d_ids = encode_query_doc(variant, "retrieval", queries, corpus, task)

    fs_texts = first_sentence_texts(corpus, d_ids, cap_chars=500)
    d_fs = encode_texts(variant, "retrieval", fs_texts,
                        cache_tag=f"{task}-D-firstsent", role="D")

    chunk_texts_per_chunk = _doc_chunk_texts(corpus, d_ids,
                                              n_chunks=_P82_N_CHUNKS,
                                              cap_chars=800)
    d_chunks = []
    for ci in range(_P82_N_CHUNKS):
        d_ci = encode_texts(variant, "retrieval", chunk_texts_per_chunk[ci],
                            cache_tag=f"{task}-D-chunk{ci+1}of{_P82_N_CHUNKS}",
                            role="D")
        d_chunks.append(l2norm(d_ci))

    q_r = l2norm(q_r); d_r = l2norm(d_r); d_fs = l2norm(d_fs)

    sim_r = pair_sim(q_r, d_r)                                        # 1x
    Nq, Nd = sim_r.shape
    K = min(_P82_K, Nd)
    majority = (K + 1) // 2

    confident, top1_r, _ = _gap_confident(sim_r, k=10)

    # ----- Stage A: chunk-redundancy gate -----
    top_n = min(100, Nd)
    topN_idx = np.argpartition(-sim_r, kth=top_n - 1, axis=1)[:, :top_n]
    row = np.arange(Nq)[:, None]
    topN_vals = sim_r[row, topN_idx]
    median_per_q = np.median(topN_vals, axis=1)

    k_red = np.zeros(Nq, dtype=np.int32)
    for ci in range(_P82_N_CHUNKS):
        chunk_emb_top1 = d_chunks[ci][top1_r]
        chunk_cos_top1 = (q_r * chunk_emb_top1).sum(axis=1)
        k_red += (chunk_cos_top1 > median_per_q).astype(np.int32)
    chunk_pass = k_red >= 2

    stage_a_pass = confident & chunk_pass

    # ----- Stage B: preservation-consensus gate (only for stage-A passers) -----
    topK_idx = np.argpartition(-sim_r, kth=K - 1, axis=1)[:, :K]
    topK_sorted = topK_idx[row, np.argsort(-sim_r[row, topK_idx], axis=1)]

    active_q = np.where(stage_a_pass)[0]
    consensus_pass = np.zeros(Nq, dtype=bool)

    if len(active_q) > 0:
        q_r_sub = q_r[active_q]
        topK_sub = topK_sorted[active_q]
        top1_sub = top1_r[active_q]
        Nactive = len(active_q)

        keep_count = np.zeros(Nactive, dtype=np.int32)
        for k in range(K):
            anchor_k = d_fs[topK_sub[:, k]]
            w_k = (q_r_sub * anchor_k).sum(axis=1).clip(min=0.0)[:, None]
            q_amp_k = l2norm(q_r_sub + w_k * anchor_k)
            sim_amp_k = pair_sim(q_amp_k, d_r)                       # K x Nactive sims
            new_top1 = np.argmax(sim_amp_k, axis=1)
            keep_count += (new_top1 == top1_sub).astype(np.int32)

        consensus_pass[active_q] = keep_count >= majority

    do_amp = stage_a_pass & consensus_pass

    # ----- Final canonical amp emission -----
    anchor_final = d_fs[top1_r]
    w_final = (q_r * anchor_final).sum(axis=1).clip(min=0.0)[:, None]
    q_amp_final = l2norm(q_r + w_final * anchor_final)
    sim_amp_final = pair_sim(q_amp_final, d_r)                        # 1x

    sim_out = np.where(do_amp[:, None], sim_amp_final, sim_r)
    return score_results(rank_to_results(sim_out, q_ids, d_ids, top_k=1000),
                         qrels, k_values=K_VALUES)
