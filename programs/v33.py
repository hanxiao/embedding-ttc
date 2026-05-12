"""
Generation 38 programs.

Steer from gen 37:

  - Gate axis DEAD (gen 35 proved convergence; gen 36 confirmed from anchor side).
  - First-N-sent anchor family DEAD (P95/P97/P98/P99 all converge to known cells).
  - Chunk-gate family DEAD (adds zero marginal filtering on any anchor variant).
  - K-axis RETIRED (P100 at 1045x ties P77 at 2x).
  - PRIORITY: shift anchor family ENTIRELY (doc cluster centroid, etc.).
  - PRIORITY: shift gate family ENTIRELY (topK concentration, etc.).

PROGRAMS THIS GEN:

- **P101_doc_cluster_centroid_anchor**: NEW ANCHOR FAMILY. For gap_confident
  queries: compute l2norm(mean(top-10 doc embeddings)) as anchor. Quality
  gate: cos(q, centroid) > cos(q, doc_top1) -- centroid must be MORE aligned
  with q than the individual top-1 doc (sign comparison, Principle-1 valid).
  When top-K docs form a consensus cluster around the query direction,
  centroid has higher SNR than any individual doc (noise cancellation). When
  top-1 is an outlier match, centroid is LESS aligned (noise averaging), so
  the quality gate vetoes. Fallback: baseline (NO amp, not even first-sent).
  This is a deliberately conservative choice -- we test the CENTROID SIGNAL
  in isolation without any fallback amp to confound.
  Cost 2x. 0 hyperparams. Embodies Principles 1 (per-query double gate:
  gap_confident + centroid quality check), 2 (single anchor + quality check).

- **P102_topK_concentration_gate**: NEW GATE FAMILY. Gate fires when
  sum(sim_top1..top10) - sum(sim_top11..top20) > sum(sim_top11..top20) -
  sum(sim_top21..top30). This "two-stage decay" sign comparison tests whether
  the ranking has a sharp cliff after top-10 (true for queries with a tight
  relevant cluster) vs. smooth decay (ambiguous queries). Different signal
  than gap_12 vs gap_2_10 (which only examines top-2 internal structure).
  Paired with P20's first-sent anchor (proven best at 2x). Tests whether
  a STRUCTURAL RANKING PROPERTY can gate better than the top-2 gap signal.
  Cost 2x. 0 hyperparams. Embodies Principle 1 (new embedding-derived sign
  comparison gate).

- **P103_iterative_p20_divergence_freeze**: ITERATIVE AMP with per-query
  divergence freeze (Principle 3). Runs P20's gap_confident + first-sent
  amp iteratively up to T=5. Each iteration: (1) compute sim, (2) check
  gap_confident on current sim, (3) if confident: get current top-1's
  first-sent, amp, check if sim(q_new, q_orig) >= sim(q_prev, q_orig);
  if DIVERGENT, freeze that query at previous state. If NOT confident at
  any iteration, freeze (return current ranking). The P40/P43 failure mode
  was unbounded iterative PRF amplifying noise -- P103 adds two per-query
  stops: gap_confident re-check at each iteration AND divergence detection.
  Most queries will freeze at iteration 1 (same as P20). Queries where
  iterative refinement helps will run 2-5 iterations with strictly
  improving query-original alignment.
  Cost variable: 2-6x (1 base + 1-5 amp iters). Hyperparam=1 (T=5
  globally fixed). Embodies Principle 3 (iterative loop with per-query
  stop + sign-detected divergence protection).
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
# P101 : doc cluster centroid anchor (NEW ANCHOR FAMILY)
# ===========================================================================

@register_program(
    name="P101_doc_cluster_centroid_anchor",
    motivation=(
        "NEW ANCHOR FAMILY: centroid of top-10 retrieval doc embeddings. "
        "When the top-K neighborhood forms a consensus cluster around the "
        "query direction, the centroid has higher SNR than any individual "
        "doc (noise cancellation across K docs). Quality gate: cos(q, "
        "centroid) > cos(q, doc_top1) — sign comparison ensures we only "
        "amp when the centroid is demonstrably more query-aligned than the "
        "individual top-1 doc. When top-1 is an idiosyncratic match (high "
        "cos but surrounded by unrelated docs 2-10), the centroid is diluted "
        "and the quality gate vetoes. Fallback: BASELINE (no amp at all, "
        "not even first-sent). Tests centroid anchor signal in isolation. "
        "Cost 2x. 0 hyperparams. Embodies Principles 1 (double gate: "
        "gap_confident + centroid quality), 2 (single anchor + quality check)."
    ),
    parent="P20_gap_gated_firstsent_amp",
    hyperparams=0,
    generation=38,
)
def p101_doc_cluster_centroid_anchor(variant: str, task: str) -> dict:
    queries, corpus, qrels = load_mteb_task(task)
    q_r, d_r, q_ids, d_ids = encode_query_doc(variant, "retrieval", queries, corpus, task)
    q_r = l2norm(q_r)
    d_r = l2norm(d_r)

    sim_r = pair_sim(q_r, d_r)  # 1x
    Nq, Nd = sim_r.shape
    confident, top1_r, _ = _gap_confident(sim_r, k=10)

    # Compute top-10 centroid per query
    k_top = min(10, Nd)
    topK_idx = np.argpartition(-sim_r, kth=k_top - 1, axis=1)[:, :k_top]
    # Centroid = l2norm(mean(top-K doc embeddings))
    topK_docs = d_r[topK_idx]  # (Nq, k_top, dim)
    centroid = l2norm(topK_docs.mean(axis=1))  # (Nq, dim)

    # Quality gate: cos(q, centroid) > cos(q, doc_top1)
    cos_q_centroid = (q_r * centroid).sum(axis=1)
    cos_q_top1 = (q_r * d_r[top1_r]).sum(axis=1)
    quality_pass = cos_q_centroid > cos_q_top1

    do_amp = confident & quality_pass

    # Amp with centroid anchor
    w = cos_q_centroid.clip(min=0.0)[:, None]
    q_amp = l2norm(q_r + w * centroid)
    sim_amp = pair_sim(q_amp, d_r)  # 1x

    sim_out = np.where(do_amp[:, None], sim_amp, sim_r)
    return score_results(rank_to_results(sim_out, q_ids, d_ids, top_k=1000),
                         qrels, k_values=K_VALUES)


# ===========================================================================
# P102 : topK concentration gate (NEW GATE FAMILY)
# ===========================================================================

@register_program(
    name="P102_topK_concentration_gate",
    motivation=(
        "NEW GATE FAMILY: top-K rank concentration. Gate fires when "
        "sum(sim[rank1..10]) - sum(sim[rank11..20]) > sum(sim[rank11..20]) "
        "- sum(sim[rank21..30]). This 'two-stage decay' sign comparison "
        "identifies queries where the ranking has a sharp cliff after top-10 "
        "(genuine relevant cluster) vs. smooth decay (ambiguous query). "
        "Different signal than gap_12 vs gap_2_10 (which only examines "
        "top-2 internal structure — a 2-point signal vs. a 30-point signal). "
        "Paired with P20's first-sent anchor on top-1 (proven best anchor at "
        "2x). Tests whether a STRUCTURAL RANKING PROPERTY (30-point decay "
        "profile) gates better than the microscopic top-2 gap. "
        "Cost 2x. 0 hyperparams. Embodies Principle 1 (new embedding-derived "
        "sign comparison gate)."
    ),
    parent="P20_gap_gated_firstsent_amp",
    hyperparams=0,
    generation=38,
)
def p102_topK_concentration_gate(variant: str, task: str) -> dict:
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

    # Two-stage decay concentration gate
    k30 = min(30, Nd)
    topK_idx = np.argpartition(-sim_r, kth=k30 - 1, axis=1)[:, :k30]
    row = np.arange(Nq)[:, None]
    topK_sorted_idx = topK_idx[row, np.argsort(-sim_r[row, topK_idx], axis=1)]
    topK_sims = sim_r[row, topK_sorted_idx]  # (Nq, 30) sorted desc

    band_1_10 = topK_sims[:, :10].sum(axis=1)
    band_11_20 = topK_sims[:, 10:20].sum(axis=1)
    band_21_30 = topK_sims[:, 20:30].sum(axis=1)

    drop_1 = band_1_10 - band_11_20   # top-10 vs next-10
    drop_2 = band_11_20 - band_21_30  # next-10 vs next-10

    # Gate: first drop steeper than second drop (sharp cliff after top-10)
    concentrated = drop_1 > drop_2

    # Get top-1 for anchor
    top1_r = topK_sorted_idx[:, 0]

    anchor = d_fs[top1_r]
    w = (q_r * anchor).sum(axis=1).clip(min=0.0)[:, None]
    q_amp = l2norm(q_r + w * anchor)
    sim_amp = pair_sim(q_amp, d_r)  # 1x

    sim_out = np.where(concentrated[:, None], sim_amp, sim_r)
    return score_results(rank_to_results(sim_out, q_ids, d_ids, top_k=1000),
                         qrels, k_values=K_VALUES)


# ===========================================================================
# P103 : iterative P20 with divergence freeze (T=5)
# ===========================================================================

_P103_T = 5


@register_program(
    name="P103_iterative_p20_divergence_freeze",
    motivation=(
        "ITERATIVE AMP WITH DIVERGENCE FREEZE (Principle 3). P40/P43 "
        "failed because iterative PRF amplified noise without stopping. "
        "P103 runs P20's gap_confident + first-sent amp iteratively up "
        "to T=5, with TWO per-query stops: (1) gap_confident re-check — "
        "if the CURRENT ranking loses confidence, freeze; (2) divergence "
        "detection — if sim(q_i, q_orig) < sim(q_{i-1}, q_orig), the "
        "query is drifting away from its original meaning and must freeze "
        "at the last-good state. Most queries freeze at iteration 1 "
        "(identical to P20). Queries where the top-1 is genuine but the "
        "initial amp was insufficient may benefit from 2-3 rounds of "
        "progressive refinement. The divergence check ensures the process "
        "is self-stabilizing. Cost 2-6x (variable; 1 base + 1-5 amp iters). "
        "Hyperparam=1 (T=5 globally fixed). Embodies Principle 3 (iterative "
        "loop with per-query stop + sign-detected divergence protection)."
    ),
    parent="P20_gap_gated_firstsent_amp",
    hyperparams=1,
    generation=38,
)
def p103_iterative_p20_divergence_freeze(variant: str, task: str) -> dict:
    queries, corpus, qrels = load_mteb_task(task)
    q_r, d_r, q_ids, d_ids = encode_query_doc(variant, "retrieval", queries, corpus, task)

    fs_texts = first_sentence_texts(corpus, d_ids, cap_chars=500)
    d_fs = encode_texts(variant, "retrieval", fs_texts,
                        cache_tag=f"{task}-D-firstsent", role="D")

    q_r = l2norm(q_r)
    d_r = l2norm(d_r)
    d_fs = l2norm(d_fs)
    q_orig = q_r.copy()

    Nq, Nd = q_r.shape[0], d_r.shape[0]

    # Track per-query state
    sim_best = pair_sim(q_r, d_r)  # 1x: baseline
    q_current = q_r.copy()
    frozen = np.zeros(Nq, dtype=bool)
    # Track similarity of current q to original q
    prev_orig_sim = np.ones(Nq, dtype=np.float64)  # sim(q_0, q_0) = 1.0

    for t in range(_P103_T):
        if frozen.all():
            break

        # Step 1: gap_confident on current sim (only for non-frozen queries)
        confident_t, top1_t, _ = _gap_confident(sim_best, k=10)
        can_amp = confident_t & ~frozen

        if not can_amp.any():
            break

        # Step 2: compute anchor = first-sent of current top-1
        anchor = d_fs[top1_t]

        # Step 3: amp
        w = (q_current * anchor).sum(axis=1).clip(min=0.0)[:, None]
        q_new = l2norm(q_current + w * anchor)

        # Step 4: divergence check — sim(q_new, q_orig) vs prev
        new_orig_sim = (q_new * q_orig).sum(axis=1)
        diverged = new_orig_sim < prev_orig_sim
        # Freeze diverged queries
        freeze_now = can_amp & diverged
        frozen |= freeze_now
        # Also freeze queries that LOST confidence
        frozen |= (~confident_t & ~frozen)

        # Step 5: for non-frozen queries that improved, update state
        improved = can_amp & ~diverged
        if improved.any():
            sim_new = pair_sim(q_new, d_r)  # 1x per iteration (only full matrix)
            sim_best = np.where(improved[:, None], sim_new, sim_best)
            q_current = np.where(improved[:, None], q_new, q_current)
            prev_orig_sim = np.where(improved, new_orig_sim, prev_orig_sim)
        else:
            break  # Nothing improved, stop early

    return score_results(rank_to_results(sim_best, q_ids, d_ids, top_k=1000),
                         qrels, k_values=K_VALUES)
