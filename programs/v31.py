"""
Generation 36 programs.

Steer from gen 35:

  - THE +0.0236 P77 CEILING IS STRUCTURAL. All current gates filter on
    top-1 doc structural quality. The next lever must amp DIFFERENTLY
    (different anchor, different score combination).
  - PRIORITY: anchor-diversity on P77-passed queries (P95).
  - PRIORITY: P77 + P76 union (P96).
  - ABANDON HIGH-COST ABOVE 80x. K-axis exhausted.
  - DO NOT PROBE MORE OR-COMPOSITION.

PROGRAMS THIS GEN:

- **P95_p77_chunk_with_first2sent_anchor**: P77 chunk-K2 gate + first-2-sent
  anchor. Tests if chunk-gated stable-top-1 queries benefit from richer anchor.
  Cost ~2x. Embodies Principles 1, 2, 5.

- **P96_union_p77_p76**: Union gate of P77 (chunk-redundancy) and P76 (argmax
  anchor selector). Per-query: if P77 fires, emit P77-style amp (first-sent);
  if P77 misses but P76 fires, emit P76-style amp (argmax-selected anchor).
  Tests whether the two gates cover COMPLEMENTARY query subsets. Cost ~4x.
  Embodies Principles 1, 2, 5, 6.

- **P97_p77_chunk_with_neighbor_anchor**: P77 chunk-K2 gate + doc-neighbor
  blended anchor. Anchor = l2norm(fs_top1 + fs_top2) when cos(fs_top1, fs_top2)
  > 0 (sign gate: same hemisphere = directional agreement). Otherwise fallback
  to fs_top1 alone. A structurally different anchor that leverages doc-doc
  agreement signal without averaging noise (Principle 2: single best anchor
  with quality check). Cost ~2x. Embodies Principles 1, 2.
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
from .v25 import _doc_chunk_texts


# ===========================================================================
# Shared: chunk-redundancy pass (reused from v30, inlined to avoid deep import)
# ===========================================================================

def _chunk_redundancy_pass_v31(
    variant: str,
    task: str,
    corpus: dict,
    d_ids: list[str],
    q_r: np.ndarray,
    d_r: np.ndarray,
    sim_r: np.ndarray,
    top1_r: np.ndarray,
    n_chunks: int = 4,
    k_red_threshold: int = 2,
    top_n_for_median: int = 100,
) -> np.ndarray:
    """Chunk-redundancy boolean per query (P77 mechanism)."""
    chunk_texts_per_chunk = _doc_chunk_texts(corpus, d_ids,
                                              n_chunks=n_chunks,
                                              cap_chars=800)
    d_chunks = []
    for ci in range(n_chunks):
        d_ci = encode_texts(variant, "retrieval", chunk_texts_per_chunk[ci],
                            cache_tag=f"{task}-D-chunk{ci+1}of{n_chunks}",
                            role="D")
        d_chunks.append(l2norm(d_ci))

    Nq, Nd = sim_r.shape
    top_n = min(top_n_for_median, Nd)
    topN_idx = np.argpartition(-sim_r, kth=top_n - 1, axis=1)[:, :top_n]
    row = np.arange(Nq)[:, None]
    topN_vals = sim_r[row, topN_idx]
    median_per_q = np.median(topN_vals, axis=1)

    k_red = np.zeros(Nq, dtype=np.int32)
    for ci in range(n_chunks):
        chunk_emb_top1 = d_chunks[ci][top1_r]
        chunk_cos_top1 = (q_r * chunk_emb_top1).sum(axis=1)
        k_red += (chunk_cos_top1 > median_per_q).astype(np.int32)

    return k_red >= k_red_threshold


# ===========================================================================
# P95 : P77 chunk gate + first-2-sent anchor
# ===========================================================================

@register_program(
    name="P95_p77_chunk_with_first2sent_anchor",
    motivation=(
        "P77 substrate (chunk-K2 redundancy gate) with first-2-sent anchor "
        "instead of first-sent. P77 passes ~30% of gap-confident queries — "
        "these have structurally stable top-1 docs. Hypothesis: the chunk- "
        "validated queries CAN tolerate a richer/longer anchor because the "
        "doc IS on-topic (K>=2 chunks confirm). First-2-sent captures the "
        "thesis statement more fully than first-sent alone. Per gen-28, "
        "first-2-sent lifted nano-Sc from +0.0011 to +0.0014 on P20 "
        "substrate (P68). If the same lift applies under P77's tighter gate, "
        "nano-Sc may reach +0.002-0.003 (P76-class min) while avg stays "
        "near +0.0236. Cost ~2x (4 chunk encodings cached, 1 first-2-sent "
        "encoding cached, 1 amp sim). 0 hyperparams. Embodies Principles "
        "1 (chunk gate), 2 (single best anchor quality > quantity), "
        "5 (K>=2 chunk redundancy)."
    ),
    parent="P77_doc_chunk_K2_redundancy_gate",
    hyperparams=0,
    generation=36,
)
def p95_p77_chunk_with_first2sent_anchor(variant: str, task: str) -> dict:
    queries, corpus, qrels = load_mteb_task(task)
    q_r, d_r, q_ids, d_ids = encode_query_doc(variant, "retrieval", queries, corpus, task)

    # First-2-sentence anchor embeddings
    fs2_texts = first_n_sentence_texts(corpus, d_ids, n_sents=2, cap_chars=1000)
    d_fs2 = encode_texts(variant, "retrieval", fs2_texts,
                         cache_tag=f"{task}-D-firsttwo", role="D")

    q_r = l2norm(q_r); d_r = l2norm(d_r); d_fs2 = l2norm(d_fs2)

    sim_r = pair_sim(q_r, d_r)  # 1x
    Nq, Nd = sim_r.shape
    confident, top1_r, _ = _gap_confident(sim_r, k=10)

    # P77 chunk-redundancy gate
    chunk_pass = _chunk_redundancy_pass_v31(
        variant, task, corpus, d_ids,
        q_r, d_r, sim_r, top1_r,
        n_chunks=4, k_red_threshold=2, top_n_for_median=100,
    )
    do_amp = confident & chunk_pass

    # Amp with first-2-sent anchor (instead of first-sent)
    anchor = d_fs2[top1_r]
    w = (q_r * anchor).sum(axis=1).clip(min=0.0)[:, None]
    q_amp = l2norm(q_r + w * anchor)
    sim_amp = pair_sim(q_amp, d_r)  # 1x

    sim_out = np.where(do_amp[:, None], sim_amp, sim_r)
    return score_results(rank_to_results(sim_out, q_ids, d_ids, top_k=1000),
                         qrels, k_values=K_VALUES)


# ===========================================================================
# P96 : Union of P77 (chunk-redundancy) and P76 (argmax-anchor-selector)
# ===========================================================================

@register_program(
    name="P96_union_p77_p76",
    motivation=(
        "Union gate: P77 (chunk-K2 redundancy, avg champ +0.0236) OR P76 "
        "(argmax anchor selector, min champ +0.0029). Per-query: if P77 "
        "fires, emit P77-style amp (first-sent anchor). If P77 misses but "
        "P76 fires, emit P76-style amp (argmax-selected anchor among "
        "first-1/2/3-sent). Tests whether P77 and P76 have COMPLEMENTARY "
        "pass sets. P76's argmax anchor selector fires on queries where "
        "the query-anchor cosine is high enough that gap_confident passes, "
        "which is a DIFFERENT gate than P77's doc-side chunk structure. "
        "If the pass-set union is larger than either alone, avg may rise. "
        "If P76 catches queries P77 vetoes on nano-Sc (P76 has +0.0029 vs "
        "P77 +0.0011), min should lift toward P76-class. Cost ~4x (chunk "
        "encodings + 3 anchor encodings, all cached; 2 amp sims worst case). "
        "0 hyperparams. Embodies Principles 1 (both gates embedding-derived), "
        "2 (P76 selects single best anchor per query), 5 (P77 chunk K>=2), "
        "6 (cost spent on two independent decision paths)."
    ),
    parent="P77_doc_chunk_K2_redundancy_gate",
    hyperparams=0,
    generation=36,
)
def p96_union_p77_p76(variant: str, task: str) -> dict:
    queries, corpus, qrels = load_mteb_task(task)
    q_r, d_r, q_ids, d_ids = encode_query_doc(variant, "retrieval", queries, corpus, task)

    # Encode all anchor variants
    fs1_texts = first_sentence_texts(corpus, d_ids, cap_chars=500)
    fs2_texts = first_n_sentence_texts(corpus, d_ids, n_sents=2, cap_chars=1000)
    fs3_texts = first_n_sentence_texts(corpus, d_ids, n_sents=3, cap_chars=1500)

    d_fs1 = encode_texts(variant, "retrieval", fs1_texts,
                         cache_tag=f"{task}-D-firstsent", role="D")
    d_fs2 = encode_texts(variant, "retrieval", fs2_texts,
                         cache_tag=f"{task}-D-firsttwo", role="D")
    d_fs3 = encode_texts(variant, "retrieval", fs3_texts,
                         cache_tag=f"{task}-D-firstthree", role="D")

    q_r = l2norm(q_r); d_r = l2norm(d_r)
    d_fs1 = l2norm(d_fs1); d_fs2 = l2norm(d_fs2); d_fs3 = l2norm(d_fs3)

    sim_r = pair_sim(q_r, d_r)  # 1x
    Nq, Nd = sim_r.shape
    confident, top1_r, _ = _gap_confident(sim_r, k=10)

    # ----- P77 gate: chunk-redundancy -----
    chunk_pass = _chunk_redundancy_pass_v31(
        variant, task, corpus, d_ids,
        q_r, d_r, sim_r, top1_r,
        n_chunks=4, k_red_threshold=2, top_n_for_median=100,
    )
    p77_amp = confident & chunk_pass

    # P77 amp output: first-sent anchor
    anchor_p77 = d_fs1[top1_r]
    w_p77 = (q_r * anchor_p77).sum(axis=1).clip(min=0.0)[:, None]
    q_amp_p77 = l2norm(q_r + w_p77 * anchor_p77)
    sim_amp_p77 = pair_sim(q_amp_p77, d_r)  # 1x

    # ----- P76 gate: argmax anchor selector (on P77-MISSED queries only) -----
    # P76 fires for all gap_confident queries (its gate IS gap_confident).
    # Here we restrict to queries that P77 missed, so stage-2 is disjoint.
    p76_eligible = confident & (~chunk_pass)

    # Per-query argmax anchor selection among 3 candidates
    a1 = d_fs1[top1_r]; a2 = d_fs2[top1_r]; a3 = d_fs3[top1_r]
    cos1 = (q_r * a1).sum(axis=1)
    cos2 = (q_r * a2).sum(axis=1)
    cos3 = (q_r * a3).sum(axis=1)
    cos_stack = np.stack([cos1, cos2, cos3], axis=1)  # [Nq, 3]
    pick = np.argmax(cos_stack, axis=1)               # [Nq]
    anchor_stack = np.stack([a1, a2, a3], axis=1)     # [Nq, 3, D]
    anchor_p76 = anchor_stack[np.arange(Nq), pick]    # [Nq, D]

    w_p76 = (q_r * anchor_p76).sum(axis=1).clip(min=0.0)[:, None]
    q_amp_p76 = l2norm(q_r + w_p76 * anchor_p76)
    sim_amp_p76 = pair_sim(q_amp_p76, d_r)  # 1x

    # Union: P77 wins if it fires; P76 catches the rest
    sim_out = sim_r.copy()
    sim_out[p77_amp] = sim_amp_p77[p77_amp]
    sim_out[p76_eligible] = sim_amp_p76[p76_eligible]

    return score_results(rank_to_results(sim_out, q_ids, d_ids, top_k=1000),
                         qrels, k_values=K_VALUES)


# ===========================================================================
# P97 : P77 chunk gate + doc-neighbor blended anchor
# ===========================================================================

@register_program(
    name="P97_p77_chunk_with_neighbor_anchor",
    motivation=(
        "P77 substrate (chunk-K2 gate) with a STRUCTURALLY DIFFERENT anchor: "
        "blend top-1 and top-2 doc first-sentences when they agree directionally. "
        "Per-query: anchor = l2norm(fs_top1 + fs_top2) when cos(fs_top1, fs_top2) > 0 "
        "(sign gate: same hemisphere = directional agreement, Principle 1 valid). "
        "Otherwise fallback to fs_top1 alone. Rationale: if top-2 doc agrees with "
        "top-1 topically (positive cosine between their first sentences), their "
        "average is a more robust topic anchor that reduces the idiosyncratic "
        "noise of a single doc's first sentence. This is NOT multi-anchor fusion "
        "(Principle 2 violation) because the quality check (sign-gated directional "
        "agreement) ensures we only blend when there IS agreement — it's a "
        "single refined anchor with a quality check. Cost ~2x (chunk encodings "
        "cached, 1 amp sim). 0 hyperparams. Embodies Principles 1 (chunk gate + "
        "sign gate on anchor blend), 2 (single best anchor with quality check)."
    ),
    parent="P77_doc_chunk_K2_redundancy_gate",
    hyperparams=0,
    generation=36,
)
def p97_p77_chunk_with_neighbor_anchor(variant: str, task: str) -> dict:
    queries, corpus, qrels = load_mteb_task(task)
    q_r, d_r, q_ids, d_ids = encode_query_doc(variant, "retrieval", queries, corpus, task)

    fs_texts = first_sentence_texts(corpus, d_ids, cap_chars=500)
    d_fs = encode_texts(variant, "retrieval", fs_texts,
                        cache_tag=f"{task}-D-firstsent", role="D")

    q_r = l2norm(q_r); d_r = l2norm(d_r); d_fs = l2norm(d_fs)

    sim_r = pair_sim(q_r, d_r)  # 1x
    Nq, Nd = sim_r.shape
    confident, top1_r, _ = _gap_confident(sim_r, k=10)

    # P77 chunk-redundancy gate
    chunk_pass = _chunk_redundancy_pass_v31(
        variant, task, corpus, d_ids,
        q_r, d_r, sim_r, top1_r,
        n_chunks=4, k_red_threshold=2, top_n_for_median=100,
    )
    do_amp = confident & chunk_pass

    # Get top-2 doc index
    if Nd >= 2:
        top2_idx = np.argpartition(-sim_r, kth=1, axis=1)[:, :2]
        row_idx = np.arange(Nq)[:, None]
        top2_sorted = top2_idx[row_idx, np.argsort(-sim_r[row_idx, top2_idx], axis=1)]
        top2_r = top2_sorted[:, 1]  # second-best doc
    else:
        top2_r = top1_r  # degenerate case

    # First-sent embeddings of top-1 and top-2
    fs_top1 = d_fs[top1_r]  # [Nq, D]
    fs_top2 = d_fs[top2_r]  # [Nq, D]

    # Sign gate: cos(fs_top1, fs_top2) > 0 means same hemisphere
    cos_12 = (fs_top1 * fs_top2).sum(axis=1)  # [Nq]
    agree = cos_12 > 0  # boolean

    # Blended anchor when agree, fallback to fs_top1 when disagree
    blended = l2norm(fs_top1 + fs_top2)
    anchor = np.where(agree[:, None], blended, fs_top1)

    # Canonical amp
    w = (q_r * anchor).sum(axis=1).clip(min=0.0)[:, None]
    q_amp = l2norm(q_r + w * anchor)
    sim_amp = pair_sim(q_amp, d_r)  # 1x

    sim_out = np.where(do_amp[:, None], sim_amp, sim_r)
    return score_results(rank_to_results(sim_out, q_ids, d_ids, top_k=1000),
                         qrels, k_values=K_VALUES)
