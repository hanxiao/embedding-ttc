"""
Generation 29 programs.

Steer from gen 28 (per PROGRAM_LOG.md):

  - **P68 dethroned P20 at 2x** (avg +0.0213 vs P20 +0.0193, both
    universal). **P69 took the universal-min crown at 3x**
    (min=+0.0031 vs P65's +0.0027). **P70 took the universal-avg
    crown by 1bp at 5.5x** (avg +0.0225). The first-2-sent anchor
    swap is a free lift on P20 substrate.

  - Steer for gen 29 prescribes:
    1. **Push anchor length further**: first-3-sent on both P20
       (P71) and P65 (P72) substrates. Diminishing returns expected
       past first-2-sent, but if first-3-sent gains nano-SciFact
       further without regressing small-Ar, new champion.
    2. Iterative shape officially exhausted as low-ROI (P70 at +83%
       cost over P65 lifted avg by 1bp). Don't probe more iteration.
    3. **High-cost slot still UNFULFILLED in actual cost** — gen-28
       proposed K-anchor consensus voting on doc identity (Princ-1
       valid: equality-based gate, not score-fusion). Untried slot.

PROGRAMS THIS GEN:

- **P71_p20_with_first3sent_anchor** (parent: P20, 0 hyperparams).
  Anchor-length probe past first-2-sent. P20 substrate
  (gate=gap_confident, weight=clip(q.anchor, 0)) with anchor =
  first-3-sent emb of top-1. If first-3-sent monotonically helps
  past first-2-sent, becomes the new 2x champion. If it overshoots
  (over-amps short ArguAna pro/cons), the +/- pattern relative to
  P68 quantifies the optimal anchor-length point. Cost = 1
  retrieval + 1 first-3-sent doc emb + amp on passing queries
  ~= 2x. Embodies Principle 2 (single longer anchor per query).

- **P72_p65_with_first3sent_anchor** (parent: P65, 0 hyperparams).
  Same anchor swap on P65 substrate. P65 (gate=gap_confident +
  TM top-3 overlap veto, weight=clip(q.anchor, 0)) with anchor =
  first-3-sent of top-1. If first-3-sent helps in isolation (P71
  beats P68) but over-amps where TM disagrees, the TM veto
  preserves only the safe gains. Cost = 1 retrieval + 1 TM + 1
  first-3-sent doc emb + amp ~= 3x. Embodies Principles 1, 2, 4.

- **P74_p65_consensus_voting_anchor_topK_identity** (parent: P65,
  hyperparams=1: K=10 globally fixed. Justification: smallest K
  giving meaningful mode statistics with strict majority threshold
  ceil(K/2)=5; matches the standard consensus-voting K used in
  ensemble retrieval baselines like RRF). HIGH-COST SLOT for
  gen 29. For each query passing P65's gap+TM gates, take K=10
  retrieval-top-K candidate anchors. For each anchor, compute the
  amped ranking and extract its top-1 doc id. Mode-vote on the K
  top-1's. AMP fires (with the canonical top-1 anchor) ONLY if
  mode-frequency >= ceil(K/2) — i.e. consensus on which doc the K
  amped representations all rank first. The vote is on DISCRETE
  DOC IDENTITY (Principle 1: equality-based sign gate, NOT a
  real-valued score fusion). Embodies Principles 1 (per-query
  consensus gate), 2 (anchor-quality probe across K substrates),
  4 (TM as gate not score), 5 (K>=2 redundancy: requires K/2
  agreement on the same top-1 doc, kills false-positive amps),
  6 (cost lives where signal lives: K parallel P65 amps gated by
  identity-consensus, not K scores fused).

  Cost: 1 baseline retrieval + 1 TM + K=10 candidate amped
  rankings on queries passing the base gate + 1 final amped
  ranking. Nominal ~13x. Effective much lower because the K loop
  only runs on queries passing base gate (P65 base pass rate
  empirically ~30-50%); expected 5-8x effective.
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
# P71 : p20_with_first3sent_anchor
# ---------------------------------------------------------------------------

@register_program(
    name="P71_p20_with_first3sent_anchor",
    motivation=(
        "Anchor-length probe past first-2-sent. P20 substrate "
        "(gate=gap_confident, weight=clip(q.anchor, 0)) with "
        "anchor = first-3-sent emb of top-1 (one step longer than "
        "P68's first-2-sent). If P68 beat P20 because longer anchor "
        "supplies more signal, does the trend continue? Or do "
        "diminishing returns / over-amping kick in past 2 sents? "
        "0 hyperparams. Cost ~2x. Embodies Principle 2 (single "
        "longer anchor per query, no fusion)."
    ),
    parent="P20_gap_gated_firstsent_amp",
    hyperparams=0,
    generation=29,
)
def p71_p20_with_first3sent_anchor(variant: str, task: str) -> dict:
    queries, corpus, qrels = load_mteb_task(task)
    q_r, d_r, q_ids, d_ids = encode_query_doc(variant, "retrieval", queries, corpus, task)
    fs3_texts = first_n_sentence_texts(corpus, d_ids, n_sents=3, cap_chars=1500)
    d_fs3 = encode_texts(variant, "retrieval", fs3_texts,
                         cache_tag=f"{task}-D-firstthree", role="D")

    q_r = l2norm(q_r); d_r = l2norm(d_r); d_fs3 = l2norm(d_fs3)

    sim_r = pair_sim(q_r, d_r)
    confident, top1_r, _ = _gap_confident(sim_r, k=10)

    anchor = d_fs3[top1_r]
    w = (q_r * anchor).sum(axis=1).clip(min=0.0)[:, None]
    q_amp = l2norm(q_r + w * anchor)
    sim_amp = pair_sim(q_amp, d_r)

    sim_out = np.where(confident[:, None], sim_amp, sim_r)
    return score_results(rank_to_results(sim_out, q_ids, d_ids, top_k=1000),
                         qrels, k_values=K_VALUES)


# ---------------------------------------------------------------------------
# P72 : p65_with_first3sent_anchor
# ---------------------------------------------------------------------------

@register_program(
    name="P72_p65_with_first3sent_anchor",
    motivation=(
        "Same anchor swap on P65 substrate. P65 (gate=gap_confident "
        "+ TM top-3 overlap veto, weight=clip(q.anchor, 0)) with "
        "anchor = first-3-sent of top-1. If P71 beats P68 in "
        "isolation, the TM veto layer in P65 should preserve those "
        "gains while still filtering false-confident amps. If P71 "
        "regresses vs P68 due to over-amping on short-doc tasks, "
        "the TM veto might rescue the regression by blocking the "
        "specific over-amp queries. 0 hyperparams. Cost ~3x. "
        "Embodies Principles 1 (gated step), 2 (single longer "
        "anchor per query), 4 (TM as gate not score)."
    ),
    parent="P65_p20_with_top3_overlap_veto",
    hyperparams=0,
    generation=29,
)
def p72_p65_with_first3sent_anchor(variant: str, task: str) -> dict:
    queries, corpus, qrels = load_mteb_task(task)
    q_r, d_r, q_ids, d_ids = encode_query_doc(variant, "retrieval", queries, corpus, task)
    q_m, d_m, _, _ = encode_query_doc(variant, "text-matching", queries, corpus, task)
    fs3_texts = first_n_sentence_texts(corpus, d_ids, n_sents=3, cap_chars=1500)
    d_fs3 = encode_texts(variant, "retrieval", fs3_texts,
                         cache_tag=f"{task}-D-firstthree", role="D")

    q_r = l2norm(q_r); d_r = l2norm(d_r); d_fs3 = l2norm(d_fs3)
    q_m = l2norm(q_m); d_m = l2norm(d_m)

    sim_r = pair_sim(q_r, d_r)
    sim_m = pair_sim(q_m, d_m)

    Nd = d_r.shape[0]
    K3 = min(3, Nd)

    confident, top1_r, _ = _gap_confident(sim_r, k=10)
    tm_top3 = np.argpartition(-sim_m, kth=K3 - 1, axis=1)[:, :K3]
    cross_lora_overlap = np.any(tm_top3 == top1_r[:, None], axis=1)

    do_amp = confident & cross_lora_overlap

    anchor = d_fs3[top1_r]
    w = (q_r * anchor).sum(axis=1).clip(min=0.0)[:, None]
    q_amp = l2norm(q_r + w * anchor)
    sim_amp = pair_sim(q_amp, d_r)

    sim_out = np.where(do_amp[:, None], sim_amp, sim_r)
    return score_results(rank_to_results(sim_out, q_ids, d_ids, top_k=1000),
                         qrels, k_values=K_VALUES)


# ---------------------------------------------------------------------------
# P74 : p65_consensus_voting_anchor_topK_identity
# ---------------------------------------------------------------------------

# K=10 is the smallest K that gives meaningful mode statistics with
# a strict-majority threshold (>= ceil(K/2) = 5). Globally fixed.
_P74_K = 10


@register_program(
    name="P74_p65_consensus_voting_anchor_topK_identity",
    motivation=(
        "HIGH-COST SLOT for gen 29 (P70 actual ~5.5x; this targets "
        "~5-13x). For each query passing P65's gap + TM gates, "
        "take K=10 retrieval-top-K candidate anchors. For each "
        "anchor, compute amped ranking and extract its top-1 doc "
        "id. Mode-vote on the K top-1's. AMP fires (with canonical "
        "top-1 anchor) ONLY if mode-frequency >= ceil(K/2)=5 -- "
        "consensus on WHICH DOC the K amped representations all "
        "agree is best. Vote is on DISCRETE DOC IDENTITY: a "
        "Principle-1 sign/equality gate, NOT score fusion. "
        "Hyperparam=1 (K=10 globally fixed; smallest K with "
        "well-defined ceil(K/2) majority threshold). Embodies "
        "Principle 1 (consensus identity gate), 2 (probe K "
        "anchors but emit ONE), 4 (TM gate not score), 5 (K>=2 "
        "redundancy: requires K/2 anchors agreeing on the same "
        "top-1 doc, structural agreement kills false positives), "
        "6 (cost lives where signal lives: K parallel P65 amps "
        "gated by identity-consensus, not K scores averaged). "
        "Effective cost bounded by base-gate pass rate (P65 base "
        "passes ~30-50% of queries); ~5-8x effective."
    ),
    parent="P65_p20_with_top3_overlap_veto",
    hyperparams=1,
    generation=29,
)
def p74_p65_consensus_voting_anchor_topK_identity(variant: str, task: str) -> dict:
    queries, corpus, qrels = load_mteb_task(task)
    q_r, d_r, q_ids, d_ids = encode_query_doc(variant, "retrieval", queries, corpus, task)
    q_m, d_m, _, _ = encode_query_doc(variant, "text-matching", queries, corpus, task)

    fs_texts = first_sentence_texts(corpus, d_ids, cap_chars=500)
    d_fs = encode_texts(variant, "retrieval", fs_texts,
                        cache_tag=f"{task}-D-firstsent", role="D")

    q_r = l2norm(q_r); d_r = l2norm(d_r); d_fs = l2norm(d_fs)
    q_m = l2norm(q_m); d_m = l2norm(d_m)

    sim_r = pair_sim(q_r, d_r)        # 1x
    sim_m = pair_sim(q_m, d_m)        # 1x

    Nq, Nd = sim_r.shape
    K = min(_P74_K, Nd)
    K3 = min(3, Nd)
    majority_threshold = (K + 1) // 2  # ceil(K/2)

    # P65 base gate
    gap_confident, top1_r, _ = _gap_confident(sim_r, k=10)
    tm_top3 = np.argpartition(-sim_m, kth=K3 - 1, axis=1)[:, :K3]
    cross_lora_overlap = np.any(tm_top3 == top1_r[:, None], axis=1)
    base_pass = gap_confident & cross_lora_overlap

    # Top-K candidate anchors (sorted by descending sim_r)
    topK_idx = np.argpartition(-sim_r, kth=K - 1, axis=1)[:, :K]
    row = np.arange(Nq)[:, None]
    topK_sorted = topK_idx[row, np.argsort(-sim_r[row, topK_idx], axis=1)]

    # Subset to active queries to bound cost by gate
    active_q = np.where(base_pass)[0]
    consensus_pass = np.zeros(Nq, dtype=bool)

    if len(active_q) > 0:
        q_r_sub = q_r[active_q]
        topK_sub = topK_sorted[active_q]            # [Nactive, K]
        Nactive = len(active_q)

        vote_top1_sub = np.zeros((Nactive, K), dtype=np.int64)
        for k in range(K):
            anchor_k = d_fs[topK_sub[:, k]]                          # [Nactive, D]
            w_k = (q_r_sub * anchor_k).sum(axis=1).clip(min=0.0)[:, None]
            q_amp_k = l2norm(q_r_sub + w_k * anchor_k)
            sim_amp_k = pair_sim(q_amp_k, d_r)                       # [Nactive, Nd]
            vote_top1_sub[:, k] = np.argmax(sim_amp_k, axis=1)

        # Mode + freq per active query (Principle-1 equality gate)
        for i, q in enumerate(active_q):
            v, c = np.unique(vote_top1_sub[i], return_counts=True)
            if c.max() >= majority_threshold:
                consensus_pass[q] = True

    do_amp = base_pass & consensus_pass

    # Final emit: amp with canonical top-1 anchor (the same anchor P65 uses)
    anchor_final = d_fs[top1_r]
    w_final = (q_r * anchor_final).sum(axis=1).clip(min=0.0)[:, None]
    q_amp_final = l2norm(q_r + w_final * anchor_final)
    sim_amp_final = pair_sim(q_amp_final, d_r)                       # 1x

    sim_out = np.where(do_amp[:, None], sim_amp_final, sim_r)
    return score_results(rank_to_results(sim_out, q_ids, d_ids, top_k=1000),
                         qrels, k_values=K_VALUES)
