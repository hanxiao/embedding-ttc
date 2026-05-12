"""
Generation 46 programs.

Steer from gen 45:

  - P107 (22x, +0.0281 avg, +0.0023 min) defended as universal AVG champion.
  - P108 (7x, +0.0279 avg, +0.0021 min) defended as efficiency champion.
  - P125 (24x, +0.0253 avg, +0.0029 min) entered (cost, min) Pareto frontier.
  - P127 (12301x, -0.0196 avg) catastrophic; iterative anti-amp axis closed
    in BOTH K=20 and K=2048 forms.
  - Anchor swap on anti-amp substrate (P124, P118) structurally incompatible:
    longer-anchor amp pushes q in different direction than first-sent anti-amp
    consensus validates. Axis CLOSED.
  - Highest cost ever visited = P127 12301x; directive says next program must
    target cost_x >= 24602x. Wall-time and corpus-size constrain this hard:
    K=N_corpus is the natural ceiling per-anchor; multi-anchor multiplies it.
    K=corpus_max + quad anchor (4 distinct anchor types, no chunk gate) gives
    per-cell cost_x:
      NFCorpus 3633 -> 1 + 4*3634 = 14537
      SciFact  5183 -> 1 + 4*5184 = 20737
      ArguAna  8674 -> 1 + 4*8675 = 34701  (>= 2 * 12301 = 24602 satisfied)
    Per-cell directive met on the largest cell; mean ~22692x. Wall time
    estimated ~25-30 min total runner; cron will resume mid-batch if needed.

  - Steer item 2: per-query argmax over {fs, f2s, f3s, doc-centroid} on
    P107 substrate. Item 4: tail-gap weight rule on P107 substrate. Both
    moderate-cost (~22-28x) and per-Principle-1/2/4.

PROGRAMS THIS GEN:

- **P128_p107_with_4way_argmax_anchor** (parent: P107, hyperparams=1: K=20).
  Per-query argmax over FOUR anchor variants {first-sent, first-2-sent,
  first-3-sent, doc-centroid (mean of 4-chunk embeddings)}. The argmax is
  per (query, doc) — for each candidate anchor doc, pick the variant whose
  cos(q, anchor_variant) is highest. Embedding-driven sign comparison
  (Principle 1 valid). K=20 anti-amp uses the per-query-best anchor for
  each top-K doc; final amp uses the per-query-best anchor for top1_r.
  P125 already showed 2-way argmax {fs, f2s} adds +6bp min over P107 at
  -28bp avg cost; the question is whether 4-way argmax broadens the min
  lift further by giving Sc-style queries access to doc-centroid or f3s
  anchors that match conceptually-spread documents better than the
  first-sentence-density-favouring fs/f2s pair. Cost ~28x (1 base + 20
  K-stability + 4 q-anchor sims for argmax + 1 final = 26 + 4 chunk
  encodings amortized to scalar dot product per q). Hyperparam=1 (K=20
  fixed = P107's). Embodies Principles 1 (TRIPLE sign gate: concentration
  + K-anti-amp + per-query argmax), 2 (per-query best anchor among 4
  structurally distinct types), 4 (consensus as gate not score), 5
  (K>=10/20 redundancy), 6.

- **P129_p107_with_tail_gap_weight** (parent: P107, hyperparams=1: K=20).
  WEIGHT-RULE SWAP on P107 substrate. Replaces the standard
  `w = clip(q.anchor, 0)` (which scales by lexical-sim magnitude) with
  `w = tail_gap = s_top1 - s_top10` (per-query magnitude of how much the
  top-1 stands above the broader baseline tail). Tail-gap is embedding-
  derived from the same baseline sim_r matrix; no magic threshold; 0
  hyperparams added (K=20 still the only one). Hypothesis: queries where
  top-1 is razor-sharp above the tail get a strong amp; queries where
  top-1 barely beats the tail (semi-confident) get a weaker amp even if
  K=20 anti-amp passes. This dose-modulates the amp magnitude per-query
  rather than per-doc. Combines P32's tail-gap-weight insight with
  P107's anti-amp consensus gate. Cost ~22x (same as P107: tail-gap is
  scalar per query, costs no extra sims). Hyperparam=1 (K=20 fixed).
  Embodies Principles 1 (double sign gate: concentration + K-anti-amp,
  with magnitude-aware dose), 4, 5, 6.

- **P130_K_corpus_quad_anchor_anti_amp** (HIGH-COST SLOT, parent: P120,
  hyperparams=1: K=corpus_max). DIRECTIVE-COMPLIANT high-cost program:
  per-cell cost_x for ArguAna 8674 docs = 34701 = 2.82 * P127's 12301
  ceiling. Mean cost ~22692x. Mechanism: K=N_corpus (no top-K filtering
  of anchor pool) anti-amp consensus run independently FOUR times, one
  per anchor type {first-sent, first-2-sent, first-3-sent, doc-centroid
  (mean of 4-chunk embs L2-normalised)}. AMP fires iff (concentration
  AND ALL 4 anti-amp gates pass). Final amp uses first-sent anchor (P107
  default; P124 showed swapping final anchor to first-2-sent fails on
  anti-amp substrate). Removes P120's chunk-K=2 redundancy gate (P119
  showed it's a no-op when K-anti-amp is selective enough) to keep the
  cost focused on the K-axis push. Hypothesis A (most likely):
  full-corpus K saturates the anti-amp consensus signal; quad-anchor
  vetoes the same SciFact false positives that P120 K=4096 triple-anchor
  already vetoed; result is identical to P120 (same +0.067 nano-Ar avg,
  same Sc near-zero) but at 1.85x P120's cost — a DOMINATED entry that
  closes the K-axis at K_corpus and the anchor-axis at 4 simultaneously.
  Hypothesis B (worth checking): quad-anchor AND'd consensus is so
  selective that AMP fires only on top-confidence queries, lifting min
  on Sc cells by suppressing false positives more aggressively than the
  triple-anchor P120 — making P130 the new min champion at ~30x cost.
  Hypothesis C (unlikely): full-corpus K detects amp-instability on
  some now-confident queries that K=4096 missed, yielding a higher avg
  than P107. Either of A or B closes a major design axis. Hyperparam=1
  (K=corpus_max via min(huge, Nd) so K_eff = Nd; equivalent to a
  parameterless "use all candidates" choice; doc-centroid uses 4 chunks
  per P120's convention). Embodies Principles 1 (FIVE sign gates AND'd:
  concentration + 4x anti-amp), 2 (4 structurally distinct anchor types
  enumerated), 4 (no LoRA score fusion, retrieval-only), 5 (TWO
  orthogonal redundancy axes: K=corpus_max anchor-rank AND 4-fold
  anchor-type), 6 (cost where signal lives — the highest-K + most-
  diverse-anchor anti-amp gate without abandoning the hard rules).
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
    first_n_sentence_texts,
    K_VALUES,
)
from .v34 import _concentration_gate
from .v25 import _doc_chunk_texts
from .v19 import _gap_and_tailgap


# ===========================================================================
# Shared helper : encode + L2-normalise the canonical 4 anchor banks
# ===========================================================================

def _encode_4_anchor_banks(variant: str, task: str, corpus, d_ids):
    """Returns (d_fs1, d_fs2, d_fs3, d_centroid) all L2-normalised."""
    fs1_texts = first_sentence_texts(corpus, d_ids, cap_chars=500)
    fs2_texts = first_n_sentence_texts(corpus, d_ids, n_sents=2, cap_chars=1000)
    fs3_texts = first_n_sentence_texts(corpus, d_ids, n_sents=3, cap_chars=1500)
    d_fs1 = encode_texts(variant, "retrieval", fs1_texts,
                         cache_tag=f"{task}-D-firstsent", role="D")
    d_fs2 = encode_texts(variant, "retrieval", fs2_texts,
                         cache_tag=f"{task}-D-firsttwo", role="D")
    d_fs3 = encode_texts(variant, "retrieval", fs3_texts,
                         cache_tag=f"{task}-D-firstthree", role="D")
    # 4th anchor: doc-centroid via mean of 4 disjoint chunk embeddings
    chunk_texts = _doc_chunk_texts(corpus, d_ids, n_chunks=4, cap_chars=800)
    d_chunks = []
    for ci in range(4):
        d_ci = encode_texts(variant, "retrieval", chunk_texts[ci],
                            cache_tag=f"{task}-D-chunk{ci+1}of4",
                            role="D")
        d_chunks.append(l2norm(d_ci))
    d_centroid = l2norm(np.mean(np.stack(d_chunks, axis=0), axis=0))
    del d_chunks
    gc.collect()
    return l2norm(d_fs1), l2norm(d_fs2), l2norm(d_fs3), d_centroid


# ===========================================================================
# P128 : P107 substrate + per-query 4-way argmax anchor selector
# ===========================================================================

_P128_K = 20


@register_program(
    name="P128_p107_with_4way_argmax_anchor",
    motivation=(
        "PER-QUERY 4-WAY ARGMAX ANCHOR SELECTOR on P107 substrate. For "
        "each (query, doc), pick anchor variant in {first-sent, first-2-"
        "sent, first-3-sent, doc-centroid (mean of 4 chunks)} with the "
        "highest cos(q, anchor_variant) — sign-comparison embedding-"
        "driven (Principle 1). K=20 anti-amp uses per-query-best anchor "
        "per top-K doc; final amp uses per-query-best anchor for top1_r. "
        "Generalises P125's 2-way argmax {fs, f2s}. Cost ~28x. Hyperparam"
        "=1 (K=20 fixed = P107's). Embodies Principles 1 (TRIPLE sign "
        "gate), 2 (per-query best anchor among 4 distinct types), 4, 5, 6."
    ),
    parent="P107_p102_K20_anti_amp_consensus",
    hyperparams=1,
    generation=46,
)
def p128_p107_with_4way_argmax_anchor(variant: str, task: str) -> dict:
    queries, corpus, qrels = load_mteb_task(task)
    q_r, d_r, q_ids, d_ids = encode_query_doc(variant, "retrieval", queries, corpus, task)

    d_fs1, d_fs2, d_fs3, d_centroid = _encode_4_anchor_banks(variant, task, corpus, d_ids)
    q_r = l2norm(q_r)
    d_r = l2norm(d_r)

    sim_r = pair_sim(q_r, d_r)  # 1x
    Nq, Nd = sim_r.shape
    concentrated, top1_r = _concentration_gate(sim_r)

    # Per (q, doc) anchor argmax via 4 q-vs-anchor sim matrices.
    sim_q_a1 = pair_sim(q_r, d_fs1)        # 1x
    sim_q_a2 = pair_sim(q_r, d_fs2)        # 1x
    sim_q_a3 = pair_sim(q_r, d_fs3)        # 1x
    sim_q_a4 = pair_sim(q_r, d_centroid)   # 1x
    stacked = np.stack([sim_q_a1, sim_q_a2, sim_q_a3, sim_q_a4], axis=0)  # [4, Nq, Nd]
    best_anchor_id = np.argmax(stacked, axis=0)  # [Nq, Nd] in {0,1,2,3}
    del sim_q_a1, sim_q_a2, sim_q_a3, sim_q_a4, stacked
    gc.collect()

    K_eff = min(_P128_K, Nd)
    topK_idx = np.argpartition(-sim_r, kth=K_eff - 1, axis=1)[:, :K_eff]
    row = np.arange(Nq)[:, None]
    topK_sorted = topK_idx[row, np.argsort(-sim_r[row, topK_idx], axis=1)]

    # Helper: pick per-row anchor embedding given doc_idx and best_anchor_id
    def _pick_anchor(doc_idx_per_q):
        """Returns anchor_emb [Nq, dim] with per-row best variant."""
        bid = best_anchor_id[np.arange(Nq), doc_idx_per_q]  # [Nq]
        a1 = d_fs1[doc_idx_per_q]
        a2 = d_fs2[doc_idx_per_q]
        a3 = d_fs3[doc_idx_per_q]
        a4 = d_centroid[doc_idx_per_q]
        out = np.where((bid == 0)[:, None], a1,
              np.where((bid == 1)[:, None], a2,
              np.where((bid == 2)[:, None], a3, a4)))
        return out

    keep_count = np.zeros(Nq, dtype=np.int32)
    for ki in range(K_eff):
        doc_idx_k = topK_sorted[:, ki]
        anchor_k = _pick_anchor(doc_idx_k)
        w_k = (q_r * anchor_k).sum(axis=1).clip(min=0.0)[:, None]
        q_amp_k = l2norm(q_r + w_k * anchor_k)
        sim_amp_k = pair_sim(q_amp_k, d_r)  # 1x
        new_top1_k = np.argmax(sim_amp_k, axis=1)
        keep_count += (new_top1_k == top1_r).astype(np.int32)
        del anchor_k, w_k, q_amp_k, sim_amp_k, new_top1_k
        if (ki + 1) % 64 == 0:
            gc.collect()

    threshold = (K_eff // 2) + (K_eff % 2)
    stability_pass = keep_count >= threshold
    do_amp = concentrated & stability_pass

    anchor_final = _pick_anchor(top1_r)
    w_final = (q_r * anchor_final).sum(axis=1).clip(min=0.0)[:, None]
    q_amp_final = l2norm(q_r + w_final * anchor_final)
    sim_amp_final = pair_sim(q_amp_final, d_r)  # 1x

    sim_out = np.where(do_amp[:, None], sim_amp_final, sim_r)
    return score_results(rank_to_results(sim_out, q_ids, d_ids, top_k=1000),
                         qrels, k_values=K_VALUES)


# ===========================================================================
# P129 : P107 substrate + tail-gap weight rule (P32-style dose-modulation)
# ===========================================================================

_P129_K = 20


@register_program(
    name="P129_p107_with_tail_gap_weight",
    motivation=(
        "WEIGHT-RULE SWAP on P107 substrate: replace clip(q.anchor, 0) "
        "with w = tail_gap = s_top1 - s_top10 (per-query magnitude). "
        "Tail-gap is embedding-derived from baseline sim_r; no magic "
        "threshold. Dose-modulates amp per-query: razor-sharp top-1 "
        "queries get strong amp, semi-confident queries get weak amp "
        "even if K=20 anti-amp passes. Combines P32's tail-gap insight "
        "with P107's anti-amp consensus gate. Cost ~22x. Hyperparam=1 "
        "(K=20 fixed). Embodies Principles 1 (double sign gate + "
        "magnitude-aware dose), 4 (consensus as gate not score), 5, 6."
    ),
    parent="P107_p102_K20_anti_amp_consensus",
    hyperparams=1,
    generation=46,
)
def p129_p107_with_tail_gap_weight(variant: str, task: str) -> dict:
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

    # Per-query tail_gap = s_top1 - s_top10 (k=10 default tail).
    _, _, s_top1, tail_gap = _gap_and_tailgap(sim_r, k=10)
    tail_gap = np.clip(tail_gap, 0.0, None)  # ensure non-negative weight

    K_eff = min(_P129_K, Nd)
    topK_idx = np.argpartition(-sim_r, kth=K_eff - 1, axis=1)[:, :K_eff]
    row = np.arange(Nq)[:, None]
    topK_sorted = topK_idx[row, np.argsort(-sim_r[row, topK_idx], axis=1)]

    # Anti-amp self-stability vote — uses TAIL-GAP as scalar weight.
    w_tailgap = tail_gap[:, None]
    keep_count = np.zeros(Nq, dtype=np.int32)
    for ki in range(K_eff):
        anchor_k = d_fs[topK_sorted[:, ki]]
        q_amp_k = l2norm(q_r + w_tailgap * anchor_k)
        sim_amp_k = pair_sim(q_amp_k, d_r)  # 1x
        new_top1_k = np.argmax(sim_amp_k, axis=1)
        keep_count += (new_top1_k == top1_r).astype(np.int32)
        del anchor_k, q_amp_k, sim_amp_k, new_top1_k
        if (ki + 1) % 64 == 0:
            gc.collect()

    threshold = (K_eff // 2) + (K_eff % 2)
    stability_pass = keep_count >= threshold
    do_amp = concentrated & stability_pass

    anchor_final = d_fs[top1_r]
    q_amp_final = l2norm(q_r + w_tailgap * anchor_final)
    sim_amp_final = pair_sim(q_amp_final, d_r)  # 1x

    sim_out = np.where(do_amp[:, None], sim_amp_final, sim_r)
    return score_results(rank_to_results(sim_out, q_ids, d_ids, top_k=1000),
                         qrels, k_values=K_VALUES)


# ===========================================================================
# P130 : HIGH-COST SLOT — K=corpus_max quad-anchor anti-amp consensus
#        (per-cell cost ArguAna 34701x = 2.82 * P127 ceiling)
# ===========================================================================

_P130_K = 1_000_000  # effectively K=N_corpus per cell via min(K, Nd)


@register_program(
    name="P130_K_corpus_quad_anchor_anti_amp",
    motivation=(
        "HIGH-COST SLOT for gen 46 (per-cell ArguAna cost_x ~ 34701 = "
        "2.82 * P127 ceiling 12301). K=N_corpus (no top-K filter on "
        "anchor pool) anti-amp consensus run FOUR times, one per anchor "
        "{first-sent, first-2-sent, first-3-sent, doc-centroid (mean of "
        "4-chunk embs)}. AMP fires iff (concentration AND ALL 4 anti-amp "
        "gates pass). Drops P120's chunk-K=2 redundancy gate (P119 "
        "showed it's a no-op when K-anti-amp already selective). Final "
        "amp anchor = first-sent (P107 default; P124 showed swap fails). "
        "Mechanism is the highest-K + most-anchor-diverse anti-amp gate "
        "achievable on this corpus without iteration (which axis is "
        "closed). Hyperparam=1 (K=corpus_max via min(huge, Nd)). "
        "Embodies Principles 1 (FIVE sign gates AND'd), 2 (4 distinct "
        "anchor types enumerated), 4 (no LoRA-score fusion), 5 (TWO "
        "orthogonal redundancy axes), 6 (cost where signal lives)."
    ),
    parent="P120_p119_K4096_triple_anchor_anti_amp",
    hyperparams=1,
    generation=46,
)
def p130_K_corpus_quad_anchor_anti_amp(variant: str, task: str) -> dict:
    queries, corpus, qrels = load_mteb_task(task)
    q_r, d_r, q_ids, d_ids = encode_query_doc(variant, "retrieval", queries, corpus, task)

    d_fs1, d_fs2, d_fs3, d_centroid = _encode_4_anchor_banks(variant, task, corpus, d_ids)
    q_r = l2norm(q_r)
    d_r = l2norm(d_r)

    sim_r = pair_sim(q_r, d_r)  # 1x
    Nq, Nd = sim_r.shape
    concentrated, top1_r = _concentration_gate(sim_r)
    row = np.arange(Nq)[:, None]

    K_eff = min(_P130_K, Nd)
    topK_idx = np.argpartition(-sim_r, kth=K_eff - 1, axis=1)[:, :K_eff]
    topK_sorted = topK_idx[row, np.argsort(-sim_r[row, topK_idx], axis=1)]
    threshold = (K_eff // 2) + (K_eff % 2)

    # Quadruple anti-amp consensus, one per anchor type.
    anchor_banks = [d_fs1, d_fs2, d_fs3, d_centroid]
    quad_pass = np.ones(Nq, dtype=bool)
    for bank_idx, d_bank in enumerate(anchor_banks):
        keep_count = np.zeros(Nq, dtype=np.int32)
        for ki in range(K_eff):
            anchor_k = d_bank[topK_sorted[:, ki]]
            w_k = (q_r * anchor_k).sum(axis=1).clip(min=0.0)[:, None]
            q_amp_k = l2norm(q_r + w_k * anchor_k)
            sim_amp_k = pair_sim(q_amp_k, d_r)  # 1x per inner iter
            new_top1_k = np.argmax(sim_amp_k, axis=1)
            keep_count += (new_top1_k == top1_r).astype(np.int32)
            del anchor_k, w_k, q_amp_k, sim_amp_k, new_top1_k
            if (ki + 1) % 64 == 0:
                gc.collect()
        bank_pass = keep_count >= threshold
        quad_pass &= bank_pass
        del keep_count, bank_pass
        gc.collect()

    do_amp = concentrated & quad_pass

    # Final amp uses first-sent anchor (P107 default; P124 swap-failure).
    anchor_final = d_fs1[top1_r]
    w_final = (q_r * anchor_final).sum(axis=1).clip(min=0.0)[:, None]
    q_amp_final = l2norm(q_r + w_final * anchor_final)
    sim_amp_final = pair_sim(q_amp_final, d_r)  # 1x

    sim_out = np.where(do_amp[:, None], sim_amp_final, sim_r)
    return score_results(rank_to_results(sim_out, q_ids, d_ids, top_k=1000),
                         qrels, k_values=K_VALUES)
