"""
Generation 44 programs.

Steer from gen 43:

  - P107 (22x, +0.0281 avg, +0.0023 min) defended as universal AVG champion.
  - P108 (7x, +0.0279 avg, +0.0021 min) defended as efficiency champion.
  - P116's NF records are STRUCTURALLY BRITTLE; don't add more gates.
  - P119 chunk-K=2 + K=2048 set nano-Ar record (+0.0802) but breaks
    universality on nano-Sc (-0.0089). The per-query top-100 median
    threshold is unreliable on small corpora.
  - Triple-anchor anti-amp DEAD (P120: more anchor types = more
    confirmation of WRONG top-1, not less).
  - High-cost directive (>=2x P120's 12290x = ~24580x) structurally
    unachievable. Pivot to qualitative high-cost.

PROGRAMS THIS GEN:

- **P121_p107_with_chunk_K2_redundancy** (parent: P107, hyperparams=1: K=20).
  CLEAN ABLATION: P107 substrate (concentration + K=20 anti-amp consensus)
  + P77/P119's chunk-K=2 doc-side redundancy gate using SAME per-query
  top-100 median threshold as P119. AMP iff (concentrated AND K=20
  anti-amp pass AND chunk_K_red >= 2). Purpose: isolate whether P119's
  nano-Ar +0.0802 record comes from the chunk gate itself or from the
  K=2048 interaction. If P121 hits nano-Ar ~+0.080 -> chunk gate alone
  does it. If nano-Ar regresses to ~+0.075 -> K=2048 was the multiplier.
  Cost ~25x (1 base + 20 stability + 4 chunk sims + 1 final). Hyperparam=1
  (K=20 fixed = P107's K; chunk N=4 is P77-fixed structural reuse).
  Embodies Principles 1 (triple sign gate), 5 (K=2 chunk + K=20 anti-amp
  compounding), 6 (chunk gate where ArguAna signal lives).

- **P122_p107_chunk_fulldoc_threshold** (parent: P107, hyperparams=1: K=20).
  SAME as P121 but chunk gate uses per-doc FULL-DOC EMBEDDING SIMILARITY
  as threshold instead of per-query top-100 median. For top-1 doc: 4 chunks,
  count how many have cos(q, chunk_i) > cos(q, full_doc). This is a per-doc
  signal (Principle 2: doc-internal quality check, not query-conditional).
  Robust to corpus size because the threshold is the doc's OWN full
  embedding -- no dependence on top-100 population statistics. Hypothesis:
  the per-query top-100 median that killed P119 on nano-Sc (-0.0089) will be
  fixed because the per-doc threshold is stable across corpus sizes. For
  genuinely relevant docs, most chunks exceed full-doc similarity (full doc
  includes noise that drags down cos). For false positives where only
  first-sentence matches, most chunks FAIL (below full-doc). Cost ~25x
  (same as P121). Embodies Principles 1 (triple sign gate: concentration +
  anti-amp + chunk-above-fulldoc), 2 (single-doc-internal quality metric),
  5 (K=2 chunk redundancy + K=20 anti-amp), 6.

- **P123_iterative_p107_divergence_freeze** (HIGH-COST SLOT, parent: P107,
  hyperparams=1: MAX_ROUNDS=5). Qualitative high-cost: iterative K=20
  anti-amp with per-round divergence freeze (Principle 3). Each round:
  (a) compute sim(q_current, all_docs), find top-1; (b) extract anchor =
  first-sent(top-1); (c) run K=20 anti-amp self-stability consensus; (d)
  if stability passes AND cos(q_next, q_orig) >= cos(q_current, q_orig):
  advance to q_next; else freeze that query at q_current. Per-query early
  stop means most queries terminate after 1-2 rounds (the confident ones
  from P107 converge fast). Only hard queries burn all 5 rounds. Cost per
  round ~22x, max 110x, typical 30-50x. This is the FIRST iterative
  program on the anti-amp substrate (P70 was iterative P65, different
  mechanism). The anti-amp consensus as an iterative gate is novel: each
  round's K=20 stability check guards against drift that plagued earlier
  iterative programs (P40, P43). Documents structural wall on cost
  directive (110x << 24580x) and pivots to qualitative depth.
  Embodies Principles 1 (per-round gate), 3 (iterative with divergence
  freeze AND anti-amp consensus stop), 5 (K=20 per-round redundancy), 6.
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
from .v25 import _doc_chunk_texts


# ===========================================================================
# P121 : P107 substrate + chunk-K=2 (per-query top-100 median threshold)
# ===========================================================================

_P121_K = 20
_P121_N_CHUNKS = 4


@register_program(
    name="P121_p107_with_chunk_K2_redundancy",
    motivation=(
        "CLEAN ABLATION of P119's chunk gate on P107 substrate. P107 "
        "(concentration + K=20 anti-amp consensus) + P77/P119's chunk-K=2 "
        "doc-side gate with SAME per-query top-100 median threshold. AMP "
        "iff (concentrated AND K=20 anti-amp pass AND chunk_K_red >= 2). "
        "Tests whether P119's nano-Ar +0.0802 record comes from the chunk "
        "gate alone or the K=2048 interaction. If nano-Ar ~+0.080 -> chunk "
        "gate alone does it. If ~+0.075 -> K=2048 was the multiplier. "
        "Cost ~25x. Hyperparam=1 (K=20 = P107's K). "
        "Embodies Principles 1 (triple sign gate), 5 (chunk + anti-amp "
        "compounding), 6."
    ),
    parent="P107_p102_K20_anti_amp_consensus",
    hyperparams=1,
    generation=44,
)
def p121_p107_with_chunk_K2_redundancy(variant: str, task: str) -> dict:
    queries, corpus, qrels = load_mteb_task(task)
    q_r, d_r, q_ids, d_ids = encode_query_doc(variant, "retrieval", queries, corpus, task)
    fs_texts = first_sentence_texts(corpus, d_ids, cap_chars=500)
    d_fs = encode_texts(variant, "retrieval", fs_texts,
                        cache_tag=f"{task}-D-firstsent", role="D")

    chunk_texts_per_chunk = _doc_chunk_texts(corpus, d_ids,
                                              n_chunks=_P121_N_CHUNKS,
                                              cap_chars=800)
    d_chunks = []
    for ci in range(_P121_N_CHUNKS):
        d_ci = encode_texts(variant, "retrieval", chunk_texts_per_chunk[ci],
                            cache_tag=f"{task}-D-chunk{ci+1}of{_P121_N_CHUNKS}",
                            role="D")
        d_chunks.append(l2norm(d_ci))

    q_r = l2norm(q_r)
    d_r = l2norm(d_r)
    d_fs = l2norm(d_fs)

    sim_r = pair_sim(q_r, d_r)
    Nq, Nd = sim_r.shape
    concentrated, top1_r = _concentration_gate(sim_r)

    # -- Chunk-K=2 redundancy gate (per-query top-100 median threshold) --
    top_n = min(100, Nd)
    topN_idx = np.argpartition(-sim_r, kth=top_n - 1, axis=1)[:, :top_n]
    row_q = np.arange(Nq)[:, None]
    topN_vals = sim_r[row_q, topN_idx]
    median_per_q = np.median(topN_vals, axis=1)

    k_red = np.zeros(Nq, dtype=np.int32)
    for ci in range(_P121_N_CHUNKS):
        chunk_emb_top1 = d_chunks[ci][top1_r]
        chunk_cos_top1 = (q_r * chunk_emb_top1).sum(axis=1)
        k_red += (chunk_cos_top1 > median_per_q).astype(np.int32)
    redundancy_pass = k_red >= 2

    del d_chunks
    gc.collect()

    # -- K=20 anti-amp self-stability vote --
    K_eff = min(_P121_K, Nd)
    topK_idx = np.argpartition(-sim_r, kth=K_eff - 1, axis=1)[:, :K_eff]
    row = np.arange(Nq)[:, None]
    topK_sorted = topK_idx[row, np.argsort(-sim_r[row, topK_idx], axis=1)]

    keep_count = np.zeros(Nq, dtype=np.int32)
    for ki in range(K_eff):
        anchor_k = d_fs[topK_sorted[:, ki]]
        w_k = (q_r * anchor_k).sum(axis=1).clip(min=0.0)[:, None]
        q_amp_k = l2norm(q_r + w_k * anchor_k)
        sim_amp_k = pair_sim(q_amp_k, d_r)
        new_top1_k = np.argmax(sim_amp_k, axis=1)
        keep_count += (new_top1_k == top1_r).astype(np.int32)
        del anchor_k, w_k, q_amp_k, sim_amp_k, new_top1_k

    threshold = (K_eff // 2) + (K_eff % 2)
    stability_pass = keep_count >= threshold

    do_amp = concentrated & stability_pass & redundancy_pass

    anchor_final = d_fs[top1_r]
    w_final = (q_r * anchor_final).sum(axis=1).clip(min=0.0)[:, None]
    q_amp_final = l2norm(q_r + w_final * anchor_final)
    sim_amp_final = pair_sim(q_amp_final, d_r)

    sim_out = np.where(do_amp[:, None], sim_amp_final, sim_r)
    return score_results(rank_to_results(sim_out, q_ids, d_ids, top_k=1000),
                         qrels, k_values=K_VALUES)


# ===========================================================================
# P122 : P107 substrate + chunk gate with per-doc full-doc threshold
# ===========================================================================

_P122_K = 20
_P122_N_CHUNKS = 4


@register_program(
    name="P122_p107_chunk_fulldoc_threshold",
    motivation=(
        "P107 substrate + chunk-K=2 gate but with per-doc FULL-DOC "
        "EMBEDDING SIMILARITY as threshold (not per-query top-100 median). "
        "For top-1 doc: 4 chunks, count how many have cos(q, chunk_i) > "
        "cos(q, full_doc). Per-doc signal robust to corpus size (fixes "
        "nano-Sc collapse at -0.0089 from P119's per-query median). "
        "Genuinely relevant docs: most chunks exceed full-doc similarity "
        "(noise in full doc drags down cos). False positives: only "
        "first-sentence matches, most chunks FAIL. Cost ~25x. "
        "Hyperparam=1 (K=20 = P107's K). "
        "Embodies Principles 1 (triple sign gate: concentration + "
        "anti-amp + chunk-above-fulldoc), 2 (doc-internal quality), 5, 6."
    ),
    parent="P107_p102_K20_anti_amp_consensus",
    hyperparams=1,
    generation=44,
)
def p122_p107_chunk_fulldoc_threshold(variant: str, task: str) -> dict:
    queries, corpus, qrels = load_mteb_task(task)
    q_r, d_r, q_ids, d_ids = encode_query_doc(variant, "retrieval", queries, corpus, task)
    fs_texts = first_sentence_texts(corpus, d_ids, cap_chars=500)
    d_fs = encode_texts(variant, "retrieval", fs_texts,
                        cache_tag=f"{task}-D-firstsent", role="D")

    chunk_texts_per_chunk = _doc_chunk_texts(corpus, d_ids,
                                              n_chunks=_P122_N_CHUNKS,
                                              cap_chars=800)
    d_chunks = []
    for ci in range(_P122_N_CHUNKS):
        d_ci = encode_texts(variant, "retrieval", chunk_texts_per_chunk[ci],
                            cache_tag=f"{task}-D-chunk{ci+1}of{_P122_N_CHUNKS}",
                            role="D")
        d_chunks.append(l2norm(d_ci))

    q_r = l2norm(q_r)
    d_r = l2norm(d_r)
    d_fs = l2norm(d_fs)

    sim_r = pair_sim(q_r, d_r)
    Nq, Nd = sim_r.shape
    concentrated, top1_r = _concentration_gate(sim_r)

    # -- Chunk-K=2 gate with per-doc full-doc threshold --
    # cos(q, full_doc) for top-1 doc
    fulldoc_cos = sim_r[np.arange(Nq), top1_r]  # [Nq]

    k_red = np.zeros(Nq, dtype=np.int32)
    for ci in range(_P122_N_CHUNKS):
        chunk_emb_top1 = d_chunks[ci][top1_r]
        chunk_cos_top1 = (q_r * chunk_emb_top1).sum(axis=1)
        k_red += (chunk_cos_top1 > fulldoc_cos).astype(np.int32)
    redundancy_pass = k_red >= 2

    del d_chunks
    gc.collect()

    # -- K=20 anti-amp self-stability vote --
    K_eff = min(_P122_K, Nd)
    topK_idx = np.argpartition(-sim_r, kth=K_eff - 1, axis=1)[:, :K_eff]
    row = np.arange(Nq)[:, None]
    topK_sorted = topK_idx[row, np.argsort(-sim_r[row, topK_idx], axis=1)]

    keep_count = np.zeros(Nq, dtype=np.int32)
    for ki in range(K_eff):
        anchor_k = d_fs[topK_sorted[:, ki]]
        w_k = (q_r * anchor_k).sum(axis=1).clip(min=0.0)[:, None]
        q_amp_k = l2norm(q_r + w_k * anchor_k)
        sim_amp_k = pair_sim(q_amp_k, d_r)
        new_top1_k = np.argmax(sim_amp_k, axis=1)
        keep_count += (new_top1_k == top1_r).astype(np.int32)
        del anchor_k, w_k, q_amp_k, sim_amp_k, new_top1_k

    threshold = (K_eff // 2) + (K_eff % 2)
    stability_pass = keep_count >= threshold

    do_amp = concentrated & stability_pass & redundancy_pass

    anchor_final = d_fs[top1_r]
    w_final = (q_r * anchor_final).sum(axis=1).clip(min=0.0)[:, None]
    q_amp_final = l2norm(q_r + w_final * anchor_final)
    sim_amp_final = pair_sim(q_amp_final, d_r)

    sim_out = np.where(do_amp[:, None], sim_amp_final, sim_r)
    return score_results(rank_to_results(sim_out, q_ids, d_ids, top_k=1000),
                         qrels, k_values=K_VALUES)


# ===========================================================================
# P123 : HIGH-COST -- Iterative K=20 anti-amp with divergence freeze
# ===========================================================================

_P123_K = 20
_P123_MAX_ROUNDS = 5


@register_program(
    name="P123_iterative_p107_divergence_freeze",
    motivation=(
        "HIGH-COST SLOT for gen 44. Qualitative high-cost: iterative K=20 "
        "anti-amp with per-round concentration + stability gate AND "
        "per-query divergence freeze (Principle 3). Each round: (a) sim "
        "with q_current -> top-1; (b) K=20 anti-amp stability consensus; "
        "(c) if stability passes: compute q_amp; (d) divergence check: "
        "cos(q_amp, q_orig) >= cos(q_current, q_orig) -> advance, else "
        "freeze at q_current. Per-query early stop: most confident queries "
        "converge after 1-2 rounds; only hard queries burn all 5. Cost "
        "per round ~22x, max 110x, typical 30-50x. First iterative "
        "program on anti-amp substrate (P70 was iterative P65). The "
        "anti-amp consensus as per-round gate is novel: each round's K=20 "
        "stability check guards against drift that killed P40/P43. "
        "Documents structural wall on cost directive (110x << 24580x). "
        "Hyperparam=1 (MAX_ROUNDS=5 fixed). "
        "Embodies Principles 1 (per-round gate), 3 (iterative with "
        "divergence freeze + anti-amp stop), 5 (K=20 per-round), 6."
    ),
    parent="P107_p102_K20_anti_amp_consensus",
    hyperparams=1,
    generation=44,
)
def p123_iterative_p107_divergence_freeze(variant: str, task: str) -> dict:
    queries, corpus, qrels = load_mteb_task(task)
    q_r, d_r, q_ids, d_ids = encode_query_doc(variant, "retrieval", queries, corpus, task)
    fs_texts = first_sentence_texts(corpus, d_ids, cap_chars=500)
    d_fs = encode_texts(variant, "retrieval", fs_texts,
                        cache_tag=f"{task}-D-firstsent", role="D")

    q_r = l2norm(q_r)
    d_r = l2norm(d_r)
    d_fs = l2norm(d_fs)

    Nq, Nd = q_r.shape[0], d_r.shape[0]
    K_eff = min(_P123_K, Nd)
    threshold = (K_eff // 2) + (K_eff % 2)

    # Track per-query state
    q_orig = q_r.copy()
    q_current = q_r.copy()
    frozen = np.zeros(Nq, dtype=bool)  # True = query frozen at current state

    # sim(q_orig, q_orig) for divergence reference = 1.0 for l2normed
    prev_sim_to_orig = np.ones(Nq, dtype=np.float32)

    # Final similarity matrix starts as baseline
    sim_baseline = pair_sim(q_r, d_r)
    sim_best = sim_baseline.copy()

    for rnd in range(_P123_MAX_ROUNDS):
        if frozen.all():
            break

        # Step (a): sim with q_current -> top-1
        sim_current = pair_sim(q_current, d_r)  # 1x
        concentrated, top1_r = _concentration_gate(sim_current)

        # Step (b): K=20 anti-amp stability consensus
        topK_idx = np.argpartition(-sim_current, kth=K_eff - 1, axis=1)[:, :K_eff]
        row = np.arange(Nq)[:, None]
        topK_sorted = topK_idx[row, np.argsort(-sim_current[row, topK_idx], axis=1)]

        keep_count = np.zeros(Nq, dtype=np.int32)
        for ki in range(K_eff):
            anchor_k = d_fs[topK_sorted[:, ki]]
            w_k = (q_current * anchor_k).sum(axis=1).clip(min=0.0)[:, None]
            q_amp_k = l2norm(q_current + w_k * anchor_k)
            sim_amp_k = pair_sim(q_amp_k, d_r)  # 1x each
            new_top1_k = np.argmax(sim_amp_k, axis=1)
            keep_count += (new_top1_k == top1_r).astype(np.int32)
            del anchor_k, w_k, q_amp_k, sim_amp_k, new_top1_k

        stability_pass = keep_count >= threshold
        round_pass = concentrated & stability_pass & ~frozen

        # Step (c): compute q_amp for passing queries
        anchor_final = d_fs[top1_r]
        w_final = (q_current * anchor_final).sum(axis=1).clip(min=0.0)[:, None]
        q_amp = l2norm(q_current + w_final * anchor_final)

        # Step (d): divergence check: cos(q_amp, q_orig) >= cos(q_current, q_orig)
        sim_amp_to_orig = (q_amp * q_orig).sum(axis=1)
        diverging = sim_amp_to_orig < prev_sim_to_orig

        # Advance only if: round_pass AND NOT diverging
        advance = round_pass & ~diverging

        # Freeze: queries that passed concentration+stability but are
        # diverging -- they hit their best state last round
        newly_frozen = round_pass & diverging
        frozen |= newly_frozen

        # Also freeze queries that FAIL concentration or stability
        # (they can't improve further from this q_current)
        frozen |= (~concentrated & ~frozen)

        # Update q_current and sim_best for advancing queries
        q_current = np.where(advance[:, None], q_amp, q_current)
        sim_amp_full = pair_sim(q_current, d_r)  # 1x (recompute for advancing)
        sim_best = np.where(advance[:, None], sim_amp_full, sim_best)
        prev_sim_to_orig = np.where(advance, sim_amp_to_orig, prev_sim_to_orig)

        del sim_current, sim_amp_full
        gc.collect()

    return score_results(rank_to_results(sim_best, q_ids, d_ids, top_k=1000),
                         qrels, k_values=K_VALUES)
