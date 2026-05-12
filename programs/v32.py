"""
Generation 37 programs.

Steer from gen 36:

  - ANCHOR IS THE ONLY LEVER. Gate diversity is exhausted (gen 35 proved
    gate convergence; gen 36 proved it from the anchor side).
  - PRIORITY: P98 = P77 chunk gate + neighbor blend with TIGHTER agreement
    gate (cos(fs_top1, fs_top2) > cos(q, fs_top2)) -- fix P97's ArguAna
    counter-argument failure.
  - PRIORITY: P99 = P77 chunk gate + P76 argmax anchor selector ON THE
    SAME queries (not disjoint cascade like P96 -- that was zero-signal).
  - HIGH-COST DEFERRED per gen-36, but cron NEW DIRECTIVE forces ≥ 2 ×
    highest-cost-seen (P48 @ 527x → ≥ 1054x). Closure experiment for
    K-axis at quad-LoRA scale.

PROGRAMS THIS GEN:

- **P98_p77_neighbor_tight_gate**: P77 chunk gate + neighbor-blend anchor
  with TIGHT agreement gate. Blend top-1 and top-2 first sentences only
  when cos(fs_top1, fs_top2) > cos(q, fs_top2). The sign-comparison gate
  rejects ArguAna counter-argument pairs (where query is between top-1
  and top-2 stance; cos(q, fs_top2) is high too) but accepts SciFact
  co-relevant pairs (where top-2 is doc-clustered with top-1, query is
  query-side). Cost ~2x. 0 hyperparams. Embodies Principles 1, 2, 5.

- **P99_p77_chunk_with_argmax_anchor**: P77 chunk gate + P76 argmax
  anchor selector on the SAME queries. Hypothesis: combine P77's
  chunk-validated stable-top-1 gate filter (avg champ +0.0236) with
  P76's per-query best anchor selection (min champ +0.0029). Predicted:
  unify avg AND min above current Pareto frontier. Cost ~3x (3 anchor
  encodings + 4 chunk encodings, all cached). 0 hyperparams. Embodies
  Principles 1, 2, 5, 6.

- **P100_K320_preservation_OR_quad_lora** (HIGH-COST CLOSURE): K-doubled
  to K=320 quad-LoRA OR-preservation. Same _preservation_or_multi_lora
  helper as P91/P93. Predicted cost ~1100x (P91 K=20 quad = 70x scaled
  16x). Closes K-axis cleanly at quad-LoRA scale: at K=320 the majority
  threshold = 161 anchors must preserve top-1 — a very tight gate per
  individual LoRA, but the OR across 4 LoRAs may still pass on robust
  queries. If avg ties or beats P77 (+0.0236) we have proof that
  K-scaling at quad-LoRA still has marginal returns; if avg drops below
  P77, K-axis is officially dead at quad scale. Hyperparam=1 (K=320
  globally fixed). Embodies Principles 1, 4, 5, 6.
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
from .v29 import _preservation_or_multi_lora


# ===========================================================================
# Shared: chunk-redundancy pass (mirrors v31, v30; inlined to avoid deep import)
# ===========================================================================

def _chunk_redundancy_pass_v32(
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
# P98 : P77 chunk gate + neighbor-blend anchor with TIGHT agreement gate
# ===========================================================================

@register_program(
    name="P98_p77_neighbor_tight_gate",
    motivation=(
        "Fix P97's ArguAna counter-argument failure with a TIGHTER neighbor-"
        "agreement gate. P97 used cos(fs_top1, fs_top2) > 0 (sign-vs-zero, "
        "too permissive: counter-arguments share topic vector with positive "
        "cosine). P98 uses cos(fs_top1, fs_top2) > cos(q, fs_top2) — i.e. "
        "blend only when top-1 and top-2 are MORE doc-clustered with each "
        "other than top-2 is query-side matched. This sign-comparison gate "
        "(Principle 1 valid: pure embedding-derived inequality) fires for "
        "SciFact-style co-relevant doc pairs (top-2 is structurally the "
        "second-best evidence, query is more similar to top-1 than top-2 "
        "alone) and SUPPRESSES for ArguAna-style counter-argument pairs "
        "(where the query is the BRIDGE between top-1 stance and top-2 "
        "counter-stance, so cos(q, fs_top2) is roughly equal to "
        "cos(fs_top1, fs_top2)). When the gate fires, anchor = "
        "l2norm(fs_top1 + fs_top2); when it vetoes, fallback to fs_top1 "
        "alone (P77 baseline behaviour). Predicted: nano-Sc lifts above "
        "P97's +0.0051 (kept), small-Ar recovers to ~+0.058 (P77 baseline) "
        "from P97's +0.0271. Cost ~2x. 0 hyperparams. Embodies Principles "
        "1 (chunk gate + anchor sign gate), 2 (single refined anchor with "
        "quality check), 5 (K>=2 chunk redundancy)."
    ),
    parent="P97_p77_chunk_with_neighbor_anchor",
    hyperparams=0,
    generation=37,
)
def p98_p77_neighbor_tight_gate(variant: str, task: str) -> dict:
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
    chunk_pass = _chunk_redundancy_pass_v32(
        variant, task, corpus, d_ids,
        q_r, d_r, sim_r, top1_r,
        n_chunks=4, k_red_threshold=2, top_n_for_median=100,
    )
    do_amp = confident & chunk_pass

    # top-2 doc index
    if Nd >= 2:
        top2_idx = np.argpartition(-sim_r, kth=1, axis=1)[:, :2]
        row_idx = np.arange(Nq)[:, None]
        top2_sorted = top2_idx[row_idx, np.argsort(-sim_r[row_idx, top2_idx], axis=1)]
        top2_r = top2_sorted[:, 1]
    else:
        top2_r = top1_r

    fs_top1 = d_fs[top1_r]
    fs_top2 = d_fs[top2_r]

    # TIGHT agreement gate: cos(fs_top1, fs_top2) > cos(q, fs_top2).
    # When TRUE: top-2 is MORE clustered with top-1 (doc-side) than with
    # the query — top-2 is co-relevant evidence, blend safely.
    # When FALSE: top-2 is closer to the query than to top-1 (counter-arg
    # bridging case) — fallback to top-1 alone.
    cos_dd = (fs_top1 * fs_top2).sum(axis=1)
    cos_qd2 = (q_r * fs_top2).sum(axis=1)
    agree = cos_dd > cos_qd2

    blended = l2norm(fs_top1 + fs_top2)
    anchor = np.where(agree[:, None], blended, fs_top1)

    w = (q_r * anchor).sum(axis=1).clip(min=0.0)[:, None]
    q_amp = l2norm(q_r + w * anchor)
    sim_amp = pair_sim(q_amp, d_r)  # 1x

    sim_out = np.where(do_amp[:, None], sim_amp, sim_r)
    return score_results(rank_to_results(sim_out, q_ids, d_ids, top_k=1000),
                         qrels, k_values=K_VALUES)


# ===========================================================================
# P99 : P77 chunk gate + P76 argmax anchor selector (SAME queries)
# ===========================================================================

@register_program(
    name="P99_p77_chunk_with_argmax_anchor",
    motivation=(
        "Combine the avg-champion gate (P77 chunk-K2 redundancy, +0.0236) "
        "with the min-champion anchor (P76 argmax-among-{first1, first2, "
        "first3} sent, +0.0029) on the SAME query subset. P96 tried this "
        "as a DISJOINT cascade (P77 fires first, P76 catches misses) and "
        "got zero signal because P77's chunk-failed queries can't be "
        "rescued by any anchor. P99 uses a single gate (P77 chunk pass) "
        "+ a refined anchor (P76's per-query argmax over {first1, first2, "
        "first3}-sent of top-1). On the chunk-validated queries — where "
        "top-1 is structurally on-topic — the per-query best anchor "
        "selection should give the lift P76 achieves on its broader gap "
        "set, but with P77's tighter pre-filter killing residual false "
        "positives. Predicted: avg ~ +0.0236 (P77 floor) + per-query "
        "anchor lift on SciFact-class queries (where longer anchor wins) "
        "without ArguAna over-amp (where chunk gate vetoes most "
        "argumentative confident-but-noisy queries). May unify "
        "avg-champion and min-champion at a single 3x program. 0 "
        "hyperparams. Embodies Principles 1 (chunk gate), 2 (argmax = "
        "single best anchor per query, no fusion), 5 (K>=2 chunk "
        "redundancy), 6 (cost on shared confident-pass set, single "
        "decision path)."
    ),
    parent="P77_doc_chunk_K2_redundancy_gate",
    hyperparams=0,
    generation=37,
)
def p99_p77_chunk_with_argmax_anchor(variant: str, task: str) -> dict:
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

    sim_r = pair_sim(q_r, d_r)  # 1x
    Nq, Nd = sim_r.shape
    confident, top1_r, _ = _gap_confident(sim_r, k=10)

    chunk_pass = _chunk_redundancy_pass_v32(
        variant, task, corpus, d_ids,
        q_r, d_r, sim_r, top1_r,
        n_chunks=4, k_red_threshold=2, top_n_for_median=100,
    )
    do_amp = confident & chunk_pass

    # P76-style argmax anchor selection on top-1 doc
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
    sim_amp = pair_sim(q_amp, d_r)  # 1x

    sim_out = np.where(do_amp[:, None], sim_amp, sim_r)
    return score_results(rank_to_results(sim_out, q_ids, d_ids, top_k=1000),
                         qrels, k_values=K_VALUES)


# ===========================================================================
# P100 : K=320 quad-LoRA OR-preservation (HIGH-COST CLOSURE, ≥ 2 × P48 527x)
# ===========================================================================

_P100_K = 320


@register_program(
    name="P100_K320_preservation_OR_quad_lora",
    motivation=(
        "HIGH-COST SLOT for gen 37 per cron NEW DIRECTIVE: cost_x ≥ 2 × "
        "highest-seen (P48 @ 527x → ≥ 1054x). K-doubled from P93's K=160 "
        "dual-LoRA (263x) to K=320 quad-LoRA: 4 LoRAs (retrieval, text-"
        "matching, classification, clustering) × K=320 amp evaluations "
        "per gap_confident query, projected cost ~1100x (P91 K=20 quad = "
        "70x scaled 16x). DEFINITIVE K-axis closure at quad-LoRA scale. "
        "At K=320, majority threshold = 161 anchors must preserve top-1 "
        "PER LoRA — a very tight per-LoRA gate. The OR across 4 LoRAs "
        "may still pass on robust queries. THREE OUTCOMES: (a) avg ≥ "
        "P77 +0.0236 cleanly: K-scaling at quad-LoRA still has marginal "
        "returns, K=640 quad next; (b) avg ≈ P91/P93 +0.0231/+0.0234 "
        "(plateau): K-axis fully exhausted at quad scale, retire; (c) "
        "avg < +0.0231: K-axis NEGATIVE marginal at K=320 (majority "
        "threshold becomes structurally infeasible). Each LoRA still "
        "loaded SEQUENTIALLY (no two LoRAs in memory simultaneously per "
        "_preservation_or_multi_lora helper). Hyperparam=1 (K=320 "
        "globally fixed). Embodies Principles 1 (per-query OR gate), 4 "
        "(multi-LoRA as binary gates not fused scores), 5 (K>>2), 6 "
        "(cost on parallel amps consumed as 4 OR-binary gates, NOT "
        "fused), 7 (OR-composition over orthogonal LoRA substrates)."
    ),
    parent="P93_K160_preservation_OR_dual_lora",
    hyperparams=1,
    generation=37,
)
def p100_K320_preservation_OR_quad_lora(variant: str, task: str) -> dict:
    return _preservation_or_multi_lora(
        variant, task, K_target=_P100_K,
        lora_list=["retrieval", "text-matching", "classification", "clustering"],
    )
