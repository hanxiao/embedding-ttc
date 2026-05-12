"""
Generation 30 programs.

Steer from gen 29 (per PROGRAM_LOG.md):

  - **Anchor-length saturated at first-2-sent.** Gen-29's P71 (first-3-sent
    on P20) and P72 (first-3-sent on P65) both confirmed: longer anchor
    past first-2-sent stops helping AND starts hurting small-ArguAna.
    Officially close anchor-length axis at first-2-sent.

  - **K-anchor identity consensus voting (P74) was low-ROI.** At the gap
    +TM gate fire point, top-K anchor amps mostly converge on the same
    top-1 doc, so the consensus check rarely vetoes. The "WHICH doc"
    consensus is redundant with the gap gate.

  - **P20 (cost 2x, avg +0.0234) still owns the long-cell-avg crown** —
    the only programs above it on min are at >= 3x cost. Avg ceiling has
    not moved past P70's +0.0225 in 6 cells. To break, need either a
    structurally new gate or a high-cost gated program that lifts a
    specific cell without sinking another.

  - Steer for gen 30 prescribes specifically:
    1. Probe the OTHER consensus shape: anti-amp self-stability check
       (does top-1 STAY top-1 after K parallel amps?). The K=10 vote is
       on a binary "preservation" signal, complementary to P74's
       identity-mode signal. Detects false-confident amps where the amp
       direction unsettles the very doc the gate trusted.
    2. Per-query anchor selector: argmax cos(q, anchor) over the 3
       candidate anchors {first-1-sent, first-2-sent, first-3-sent}.
       Picks single best anchor per query (Principle 2), embedding-driven
       selection (sign comparison of cosines), no fusion.
    3. HIGH-COST SLOT: doc-side chunk-level K>=2 redundancy gate
       (Principle 5). Encode each doc as 4 disjoint sentence-chunks. For
       each gap_confident query, count how many of top-1 doc's chunks
       have cos(q, chunk) above the per-query median over baseline-top-100
       full-doc cosines. Only AMP if at least K_red=2 chunks survive
       (structural redundancy).

PROGRAMS THIS GEN:

- **P75_anti_amp_self_stability_consensus** (parent: P65, hyperparams=1: K=10).
  HIGH-COST GATED. For each query passing gap_confident gate, take top-K=10
  retrieval-LoRA candidate anchors. For each candidate anchor: compute the
  amped query (q + clip(q.anchor)*anchor), normalize, and compute the new
  top-1 against d_r. Count how many of the K amped rankings preserve the
  original top-1 doc as the new top-1. AMP fires (with canonical first-sent
  top-1 anchor) ONLY if K_keep >= ceil(K/2) = 5. Self-stability check.
  Distinct from P74 (which vote on WHICH doc all anchors agree on); P75
  votes on WHETHER top-1 is preserved -- a different signal. K=10 fixed
  for symmetry with P74 (smallest K with well-defined ceil(K/2)
  majority threshold). Cost: 1 base sim + K*amped sims on passing queries
  + 1 final amp ~= 8-12x effective. Embodies Principles 1 (per-query
  consensus gate), 4 (binary preservation signal as gate, not score), 5
  (K>=2 redundancy: requires K/2 anchors agreeing top-1 is preserved),
  6 (cost on K parallel amps used as a single binary gate, not K scores
  fused).

- **P76_per_query_anchor_argmax_selector** (parent: P20+P68+P71,
  hyperparams=0). Per query that passes gap_confident gate: compute
  cos(q, fs1_top1), cos(q, fs2_top1), cos(q, fs3_top1) for the top-1
  doc's three anchor variants (first-1-sent, first-2-sent, first-3-sent).
  Pick anchor with argmax cos (sign-comparison embedding-driven gate).
  Amp with the selected anchor. Embodies Principle 2 (single best anchor
  per query, no fusion). The selector lets short queries pick short
  anchor (avoids over-amp) and long queries pick long anchor (avoids
  under-amp). Cost: 1 retrieval + 3 doc encodings (cached after first
  task) + amp ~= 4x. 0 hyperparams.

- **P77_doc_chunk_K2_redundancy_gate** (parent: P32/P20, hyperparams=1:
  K_chunks=4 globally fixed). HIGH-COST SLOT for gen 30. For each doc,
  produce 4 disjoint sentence-window chunks (split by sentence boundaries
  into 4 roughly-equal groups). Encode each chunk separately under
  retrieval-LoRA -> 4 chunk embedding sets. For each query: compute
  baseline top-100 docs and their median cos(q, full_doc) value (a
  per-query reference threshold, embedding-derived). Then for the top-1
  doc, count how many of its 4 chunks have cos(q, chunk_i) > median
  (binary sign comparison). AMP fires (with canonical first-sent anchor)
  ONLY if (gap_confident) AND (K_red >= 2). K_chunks=4 fixed:
  smallest K giving meaningful K>=2 majority on a 4-set; smaller (2)
  trivializes the redundancy check; larger (>=8) over-segments short
  docs. Cost: 1 base sim + 4 chunk-doc encodings + 4 chunk sim
  computations + 1 amp = ~7x. Embodies Principles 1 (median-comparison
  sign gate), 5 (K>=2 chunk redundancy: structural agreement kills
  false-positive amps where only one part of doc is on-topic), 6 (cost
  lives where signal lives: 4x doc-side compute as a single gate, NOT
  fused into a score).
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


_SENT_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")


def _doc_chunk_texts(corpus: dict, d_ids: list[str], n_chunks: int = 4,
                      cap_chars: int = 800) -> list[list[str]]:
    """Split each doc into n_chunks roughly-equal disjoint sentence windows.

    Returns list of n_chunks-length lists (per doc). For docs with fewer
    sentences than n_chunks, missing chunks repeat the doc's full text
    (so cos similarity stays defined and the chunk is "always above" the
    full-doc median, which is the correct conservative behaviour: a
    short doc is fully on-topic everywhere).
    """
    out_per_chunk: list[list[str]] = [[] for _ in range(n_chunks)]
    for did in d_ids:
        text = corpus[did] or ""
        sents = [s.strip() for s in _SENT_SPLIT_RE.split(text) if s.strip()]
        if len(sents) == 0:
            sents = [text or " "]
        # Distribute sentences round-robin into n_chunks groups, then
        # join. Round-robin gives more semantic spread per chunk than
        # contiguous slicing for short docs while preserving disjointness.
        groups: list[list[str]] = [[] for _ in range(n_chunks)]
        for i, s in enumerate(sents):
            groups[i % n_chunks].append(s)
        for ci in range(n_chunks):
            chunk_text = " ".join(groups[ci])[:cap_chars] or (text[:cap_chars] or " ")
            out_per_chunk[ci].append(chunk_text)
    return out_per_chunk


# ---------------------------------------------------------------------------
# P75 : anti_amp_self_stability_consensus
# ---------------------------------------------------------------------------

_P75_K = 10


@register_program(
    name="P75_anti_amp_self_stability_consensus",
    motivation=(
        "HIGH-COST GATED. Distinct from P74 (which voted on WHICH doc all "
        "K amped versions agree is top-1). P75 votes on WHETHER the "
        "original top-1 STAYS top-1 after each of K parallel amps. For "
        "each gap_confident query, take top-K=10 retrieval anchors, "
        "compute the amped query for each anchor, get its new top-1; "
        "count how many preserve the original top-1. AMP fires (with the "
        "canonical first-sent top-1 anchor) ONLY if K_keep >= 5. A "
        "binary self-stability check that detects false-confident amps "
        "where amp direction unsettles the very doc the gate trusted. "
        "Hyperparam=1 (K=10 globally fixed; same justification as P74: "
        "smallest K with well-defined ceil(K/2) majority threshold). "
        "Embodies Principles 1 (per-query consensus gate), 4 (preservation "
        "as gate, not score), 5 (K>=2 redundancy), 6 (K parallel amps "
        "consumed as a single binary gate)."
    ),
    parent="P65_p20_with_top3_overlap_veto",
    hyperparams=1,
    generation=30,
)
def p75_anti_amp_self_stability_consensus(variant: str, task: str) -> dict:
    queries, corpus, qrels = load_mteb_task(task)
    q_r, d_r, q_ids, d_ids = encode_query_doc(variant, "retrieval", queries, corpus, task)
    fs_texts = first_sentence_texts(corpus, d_ids, cap_chars=500)
    d_fs = encode_texts(variant, "retrieval", fs_texts,
                        cache_tag=f"{task}-D-firstsent", role="D")

    q_r = l2norm(q_r); d_r = l2norm(d_r); d_fs = l2norm(d_fs)

    sim_r = pair_sim(q_r, d_r)            # 1x
    Nq, Nd = sim_r.shape
    K = min(_P75_K, Nd)
    majority = (K + 1) // 2

    gap_confident, top1_r, _ = _gap_confident(sim_r, k=10)

    # Top-K candidate anchors per query
    topK_idx = np.argpartition(-sim_r, kth=K - 1, axis=1)[:, :K]
    row = np.arange(Nq)[:, None]
    topK_sorted = topK_idx[row, np.argsort(-sim_r[row, topK_idx], axis=1)]

    active_q = np.where(gap_confident)[0]
    consensus_pass = np.zeros(Nq, dtype=bool)

    if len(active_q) > 0:
        q_r_sub = q_r[active_q]
        topK_sub = topK_sorted[active_q]
        top1_sub = top1_r[active_q]
        Nactive = len(active_q)

        keep_count = np.zeros(Nactive, dtype=np.int32)
        for k in range(K):
            anchor_k = d_fs[topK_sub[:, k]]                         # [Nactive, D]
            w_k = (q_r_sub * anchor_k).sum(axis=1).clip(min=0.0)[:, None]
            q_amp_k = l2norm(q_r_sub + w_k * anchor_k)
            sim_amp_k = pair_sim(q_amp_k, d_r)                      # [Nactive, Nd]
            new_top1 = np.argmax(sim_amp_k, axis=1)
            keep_count += (new_top1 == top1_sub).astype(np.int32)

        consensus_pass[active_q] = keep_count >= majority

    do_amp = gap_confident & consensus_pass

    # Final canonical amp emission with first-sent top-1 anchor
    anchor_final = d_fs[top1_r]
    w_final = (q_r * anchor_final).sum(axis=1).clip(min=0.0)[:, None]
    q_amp_final = l2norm(q_r + w_final * anchor_final)
    sim_amp_final = pair_sim(q_amp_final, d_r)                       # 1x

    sim_out = np.where(do_amp[:, None], sim_amp_final, sim_r)
    return score_results(rank_to_results(sim_out, q_ids, d_ids, top_k=1000),
                         qrels, k_values=K_VALUES)


# ---------------------------------------------------------------------------
# P76 : per_query_anchor_argmax_selector
# ---------------------------------------------------------------------------

@register_program(
    name="P76_per_query_anchor_argmax_selector",
    motivation=(
        "Per-query anchor selector. For each gap_confident query, compute "
        "cos(q, fs1_top1), cos(q, fs2_top1), cos(q, fs3_top1) for the "
        "top-1 doc's three first-N-sentence anchor variants. Pick anchor "
        "with argmax cos (a sign-comparison embedding-driven gate, "
        "Principle 1 valid). Amp with the selected anchor. Lets short "
        "queries pick short anchor (avoids over-amp on small-Ar pro/con "
        "statements) and long queries pick long anchor (boosts nano-Sc "
        "claim-style queries). 0 hyperparams. Cost ~4x: 1 retrieval + 3 "
        "doc encodings (cached) + 1 amp. Embodies Principle 2 (single "
        "best anchor per query, NO fusion across anchors)."
    ),
    parent="P20_gap_gated_firstsent_amp",
    hyperparams=0,
    generation=30,
)
def p76_per_query_anchor_argmax_selector(variant: str, task: str) -> dict:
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

    q_r = l2norm(q_r); d_r = l2norm(d_r)
    d_fs1 = l2norm(d_fs1); d_fs2 = l2norm(d_fs2); d_fs3 = l2norm(d_fs3)

    sim_r = pair_sim(q_r, d_r)                                       # 1x
    Nq, Nd = sim_r.shape
    confident, top1_r, _ = _gap_confident(sim_r, k=10)

    # Per-query: cos(q, anchor) for the 3 candidate anchors of top-1 doc.
    a1 = d_fs1[top1_r]                                                # [Nq, D]
    a2 = d_fs2[top1_r]
    a3 = d_fs3[top1_r]

    cos1 = (q_r * a1).sum(axis=1)
    cos2 = (q_r * a2).sum(axis=1)
    cos3 = (q_r * a3).sum(axis=1)

    cos_stack = np.stack([cos1, cos2, cos3], axis=1)                 # [Nq, 3]
    pick = np.argmax(cos_stack, axis=1)                               # [Nq]

    anchor_stack = np.stack([a1, a2, a3], axis=1)                    # [Nq, 3, D]
    anchor = anchor_stack[np.arange(Nq), pick]                        # [Nq, D]

    w = (q_r * anchor).sum(axis=1).clip(min=0.0)[:, None]
    q_amp = l2norm(q_r + w * anchor)
    sim_amp = pair_sim(q_amp, d_r)                                    # 1x

    sim_out = np.where(confident[:, None], sim_amp, sim_r)
    return score_results(rank_to_results(sim_out, q_ids, d_ids, top_k=1000),
                         qrels, k_values=K_VALUES)


# ---------------------------------------------------------------------------
# P77 : doc_chunk_K2_redundancy_gate
# ---------------------------------------------------------------------------

_P77_N_CHUNKS = 4


@register_program(
    name="P77_doc_chunk_K2_redundancy_gate",
    motivation=(
        "HIGH-COST SLOT for gen 30. Doc-side chunk redundancy gate. For "
        "each doc, produce 4 disjoint sentence-window chunks (round-robin "
        "to spread sentences across chunks) and encode each separately. "
        "For each gap_confident query: compute baseline top-100 docs and "
        "the per-query MEDIAN of cos(q, full_doc) over those top-100 (an "
        "embedding-derived per-query reference threshold). Then for the "
        "top-1 doc, count how many of its 4 chunks have cos(q, chunk) > "
        "median (a sign comparison, Principle 1 valid). AMP fires (with "
        "canonical first-sent anchor) ONLY if (gap_confident) AND "
        "(K_red >= 2 chunks above median). Hyperparam=1 (K_chunks=4, "
        "globally fixed: smallest K giving meaningful K>=2 majority on a "
        "4-set; smaller trivializes, larger over-segments short docs). "
        "Cost: 1 base sim + 4 chunk-doc encodings + 4 chunk sim "
        "computations + 1 amp = ~7x. Embodies Principles 1 (median-sign "
        "gate, embedding-derived), 5 (K>=2 chunk redundancy: at least 2 "
        "of 4 disjoint doc parts must be on-topic, structural agreement "
        "kills false-positive amps where only one segment of a long doc "
        "happens to lexically match the query), 6 (cost lives where "
        "signal lives: 4x doc-side compute as a single gate, NOT fused "
        "into a score)."
    ),
    parent="P20_gap_gated_firstsent_amp",
    hyperparams=1,
    generation=30,
)
def p77_doc_chunk_K2_redundancy_gate(variant: str, task: str) -> dict:
    queries, corpus, qrels = load_mteb_task(task)
    q_r, d_r, q_ids, d_ids = encode_query_doc(variant, "retrieval", queries, corpus, task)

    fs_texts = first_sentence_texts(corpus, d_ids, cap_chars=500)
    d_fs = encode_texts(variant, "retrieval", fs_texts,
                        cache_tag=f"{task}-D-firstsent", role="D")

    chunk_texts_per_chunk = _doc_chunk_texts(corpus, d_ids,
                                              n_chunks=_P77_N_CHUNKS,
                                              cap_chars=800)
    d_chunks = []
    for ci in range(_P77_N_CHUNKS):
        d_ci = encode_texts(variant, "retrieval", chunk_texts_per_chunk[ci],
                            cache_tag=f"{task}-D-chunk{ci+1}of{_P77_N_CHUNKS}",
                            role="D")
        d_chunks.append(l2norm(d_ci))

    q_r = l2norm(q_r); d_r = l2norm(d_r); d_fs = l2norm(d_fs)

    sim_r = pair_sim(q_r, d_r)                                        # 1x
    Nq, Nd = sim_r.shape
    confident, top1_r, _ = _gap_confident(sim_r, k=10)

    # Per-query top-100 baseline median cos (embedding-derived threshold)
    top_n = min(100, Nd)
    topN_idx = np.argpartition(-sim_r, kth=top_n - 1, axis=1)[:, :top_n]
    row = np.arange(Nq)[:, None]
    topN_vals = sim_r[row, topN_idx]                                  # [Nq, top_n]
    median_per_q = np.median(topN_vals, axis=1)                       # [Nq]

    # Per-query top-1 doc's K chunk cosines vs median
    k_red = np.zeros(Nq, dtype=np.int32)
    for ci in range(_P77_N_CHUNKS):
        chunk_emb_top1 = d_chunks[ci][top1_r]                         # [Nq, D]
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
