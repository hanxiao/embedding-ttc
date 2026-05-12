"""
Generation 12 programs — first foray into D2D-on-shortlist.

Context (delta_ndcg5 view, 2026-04-30):
- Universal leader: P32 (gap-gated tail-weighted firstsent amp, cost 2x).
  min Δ5 +0.00190 across 6 cells (FiQA still pending). Cell capping it:
  small-SciFact +0.00190.
- Per-cell champions are all query-side amp (firstsent-anchor family
  dominates ArguAna +0.077, SciFact tail-weighted +0.003, NFCorpus
  argmax-anchor +0.012). FiQA wall: best Δ5 = +0.00040.
- Pareto: cost=2x dominates every task. 4x level still missing
  (P37 will fill it once it lands).
- ENTIRE PROGRAM POOL TO DATE IS QUERY-SIDE PRF. Doc-side enrichment
  (P36) is the only non-PRF program in queue. D2D structure of the
  shortlist is fully unexplored.

Cron-prompt steer: prioritize D2D-on-shortlist programs. K=100 is a
fixed structural constant (corpus-derived: shortlist depth, not a
tuned hyperparameter — its purpose is to bound D2D cost to K*K=10000
sim ops per query, negligible vs Q*D baseline). Two D2D-shortlist
programs follow:

  P38 = D2D-shortlist-centrality anchor.
        Lineage: P31 (tail-gap weighting) + brand-new D2D centrality
        scoring. Among the top-100 baseline shortlist, the "most
        central" doc (highest mean d2d sim to the other 99) is the
        topical hub. Use IT, not top-1, as the amplification anchor.
        Pure argmax over centrality vector. No new encoding pass —
        anchor is just d_r[hub_doc]. Cost 2x (baseline + 1 re-score).
        0 hyperparam. Hypothesis: top-1 is often a fluke / surface
        match; the hub of the shortlist is more likely to be on-topic.

  P39 = D2D-shortlist-coherence-gated firstsent amp.
        Lineage: P19 (firstsent anchor) + P20 (gating) + brand-new
        D2D coherence signal. For each query, compare mean pairwise
        d2d sim in top-100 shortlist vs mean q-d sim over the same
        top-100. SIGN-ONLY gate: if d2d > q-d, the shortlist is more
        internally coherent than its match to the query (= confidently
        topical), fire firstsent anchor amp. Otherwise (shortlist is
        diverse / noisy), keep baseline. 0 hyperparam, pure sign
        comparison of two means computed from pure embedding sims.

Both programs:
- 0 hyperparameters.
- D2D similarity computed ONLY on top-100 shortlist (per cron-prompt
  clarification). K*K = 10000 ops/query. For Q=648 (FiQA) that's
  ~6.5M extra ops vs Q*D = 37M (baseline) → ~17% overhead, well
  below 1 unit of cost_x. Counted via pair_sim() so it lands in
  pair_evals correctly; the cost_x bin will report ~2.x for both,
  same Pareto cost level as P31/P32.
- Embedding-driven control flow: P38 = argmax over centrality;
  P39 = sign of (mean_d2d - mean_qd).
"""
from __future__ import annotations

import numpy as np

from . import (
    register_program,
    encode_query_doc,
    encode_texts,
    load_mteb_task,
    l2norm,
    rank_to_results,
    score_results,
    pair_sim,
    first_sentence_texts,
    K_VALUES,
)


# Structural constant: shortlist depth for D2D operations.
# Not a hyperparameter — its sole role is to bound D2D cost to K*K
# pairwise sims per query (independent of corpus size D). Same value
# on every cell, every task, every variant.
_D2D_SHORTLIST_K = 100


def _topk_sorted(sim_full: np.ndarray, K: int):
    """Return top-K column indices per row, sorted by descending similarity.

    Shape: (Q, K). Uses argpartition + argsort over the partition to be
    O(D + K log K) per row instead of O(D log D).
    """
    Nq, Nd = sim_full.shape
    K = min(K, Nd)
    topk_idx = np.argpartition(-sim_full, kth=K - 1, axis=1)[:, :K]
    rows = np.arange(Nq)[:, None]
    return topk_idx[rows, np.argsort(-sim_full[rows, topk_idx], axis=1)], rows


# ---------------------------------------------------------------------------
# P38 : d2d_shortlist_centrality_anchor_amp
# ---------------------------------------------------------------------------

@register_program(
    name="P38_d2d_shortlist_centrality_anchor_amp",
    motivation=(
        "First D2D-on-shortlist program. For each query, compute baseline "
        "top-100 shortlist, then compute K x K d2d sim within that shortlist. "
        "Find the 'topical hub' = doc with highest mean d2d sim to the other "
        "99 (= argmax of centrality vector). Use the hub embedding (under "
        "retrieval LoRA) as the amplification anchor instead of top-1. "
        "Re-rank with a P31-style tail-gap weight. Pure argmax control "
        "flow, no thresholds. K=100 is a structural shortlist constant "
        "(bounds D2D cost to ~17%% over 1x baseline, independent of D). "
        "Hypothesis: top-1 is often a surface keyword match; the hub of "
        "the shortlist is the topic the query points to."
    ),
    parent="P31_tail_gap_weighted_firstsent_amp",
    hyperparams=0,
    generation=12,
)
def p38_d2d_shortlist_centrality_anchor_amp(variant: str, task: str) -> dict:
    queries, corpus, qrels = load_mteb_task(task)
    q_r, d_r, q_ids, d_ids = encode_query_doc(variant, "retrieval", queries, corpus, task)
    sim_full = pair_sim(q_r, d_r)
    Nq, Nd = sim_full.shape

    K = min(_D2D_SHORTLIST_K, Nd)
    topk_sorted, rows = _topk_sorted(sim_full, K)

    # Tail-gap weight (P31), reused for amp scaling. Smooth, non-negative.
    K10 = min(10, K)
    s_top1 = sim_full[rows[:, 0], topk_sorted[:, 0]]
    s_top10 = sim_full[rows[:, 0], topk_sorted[:, K10 - 1]]
    w = np.clip(s_top1 - s_top10, 0.0, None)[:, None]

    # Per-query: gather K x dim shortlist embeddings, compute K x K d2d sim,
    # zero diagonal, find argmax of mean over off-diag = centrality argmax.
    # Vectorized: (Q, K, dim) shortlist tensor -> Q independent K x K d2d.
    short_emb = d_r[topk_sorted]                              # (Q, K, dim)
    # K x K d2d sim per query. einsum sums dim -> (Q, K, K).
    d2d = np.einsum("qkd,qjd->qkj", short_emb, short_emb)
    # Increment the pair_sim counter to honor the compute audit:
    # this is Q * K * K extra (q,d) sim evaluations.
    from . import _PAIR_EVAL_COUNTER  # local import; module-private
    _PAIR_EVAL_COUNTER[0] += int(Nq) * int(K) * int(K)
    # Zero diagonal so each doc isn't credited for matching itself.
    diag_mask = np.eye(K, dtype=bool)
    d2d[:, diag_mask] = 0.0
    centrality = d2d.sum(axis=2) / max(1, K - 1)              # (Q, K)
    hub_local = np.argmax(centrality, axis=1)                 # (Q,) in [0, K)
    hub_doc = topk_sorted[np.arange(Nq), hub_local]           # (Q,) corpus idx
    anchor = d_r[hub_doc]                                     # (Q, dim)

    q_amp = l2norm(q_r + w * anchor)
    sim_amp = pair_sim(q_amp, d_r)
    return score_results(rank_to_results(sim_amp, q_ids, d_ids, top_k=1000),
                         qrels, k_values=K_VALUES)


# ---------------------------------------------------------------------------
# P39 : d2d_shortlist_coherence_gated_firstsent_amp
# ---------------------------------------------------------------------------

@register_program(
    name="P39_d2d_shortlist_coherence_gated_firstsent_amp",
    motivation=(
        "Second D2D-on-shortlist program. For each query, compute baseline "
        "top-100 shortlist. Compare mean pairwise d2d sim in the shortlist "
        "(off-diag) vs mean q-d sim over the SAME shortlist. SIGN-ONLY gate: "
        "if mean_d2d > mean_qd, the shortlist is more internally coherent "
        "than its match to the query — = confidently topical — fire "
        "P19-style firstsent-anchor amp toward top-1. Otherwise the shortlist "
        "is diverse/noisy and amp would inject noise: keep baseline. No "
        "thresholds (sign comparison only). K=100 structural shortlist "
        "depth. Cost 2x (baseline + 1 amp re-score, applied to ALL queries; "
        "non-firing queries get q_amp = q_r so the second matmul is still "
        "needed but identical to baseline — kept for code simplicity and "
        "to preserve a fixed cost_x bin for the Pareto plot)."
    ),
    parent="P20_gap_gated_firstsent_amp",
    hyperparams=0,
    generation=12,
)
def p39_d2d_shortlist_coherence_gated_firstsent_amp(variant: str, task: str) -> dict:
    queries, corpus, qrels = load_mteb_task(task)
    q_r, d_r, q_ids, d_ids = encode_query_doc(variant, "retrieval", queries, corpus, task)
    fs_texts = first_sentence_texts(corpus, d_ids, cap_chars=500)
    d_fs = encode_texts(variant, "retrieval", fs_texts,
                        cache_tag=f"{task}-D-firstsent", role="D")
    sim_full = pair_sim(q_r, d_r)
    Nq, Nd = sim_full.shape

    K = min(_D2D_SHORTLIST_K, Nd)
    topk_sorted, rows = _topk_sorted(sim_full, K)

    # Mean q-d sim over the top-K shortlist (per query).
    qd_short = sim_full[rows[:, 0:1], topk_sorted]            # (Q, K)
    mean_qd = qd_short.mean(axis=1)                           # (Q,)

    # K x K d2d sim per query, off-diag mean.
    short_emb = d_r[topk_sorted]                              # (Q, K, dim)
    d2d = np.einsum("qkd,qjd->qkj", short_emb, short_emb)     # (Q, K, K)
    from . import _PAIR_EVAL_COUNTER
    _PAIR_EVAL_COUNTER[0] += int(Nq) * int(K) * int(K)
    diag_mask = np.eye(K, dtype=bool)
    d2d[:, diag_mask] = 0.0
    mean_d2d = d2d.sum(axis=(1, 2)) / max(1, K * (K - 1))     # (Q,)

    # Sign gate: fire amp where shortlist is more coherent than its q-match.
    fire = (mean_d2d > mean_qd)                               # (Q,) bool

    # Tail-gap weight (P31-style) for fired queries. Identical recipe to P38.
    K10 = min(10, K)
    s_top1 = sim_full[rows[:, 0], topk_sorted[:, 0]]
    s_top10 = sim_full[rows[:, 0], topk_sorted[:, K10 - 1]]
    w_full = np.clip(s_top1 - s_top10, 0.0, None)
    w = np.where(fire, w_full, 0.0)[:, None]                  # zero ⇒ no amp

    # Anchor = firstsent emb of top-1 (the P19/P20 anchor).
    top1 = topk_sorted[:, 0]
    anchor = d_fs[top1]
    q_amp = l2norm(q_r + w * anchor)
    sim_amp = pair_sim(q_amp, d_r)
    return score_results(rank_to_results(sim_amp, q_ids, d_ids, top_k=1000),
                         qrels, k_values=K_VALUES)
