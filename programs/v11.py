"""
Generation 11 programs.

Context:
- Top universal-leaning candidate: P32 (gap-gated tail-weighted firstsent amp,
  cost 2x). min Δ +0.0014 across 6 screen cells.
- Cell capping the leader: small-SciFact (+0.00137 for P32). nano-SciFact
  closely behind (+0.00283).
- All current programs cluster at cost_x in {2, 3, 5}. No 4x program exists.
  Pareto frontier on every task is dominated by 2x programs (P31/P32).
- Gen-10 conclusion in PROGRAM_LOG.md: "the missing axis is doc-side per-
  sentence re-encoding (cost > 4x)". Now that compute is the X-axis, that's
  exactly the trade we WANT to make.
- FiQA gating retired this cycle: every new program runs all 8 cells.

This generation explores three distinct shapes:

  P35 = doc-side first-N-sentence anchor (cheap variant).
        Lineage: P31. Same control-flow but anchor uses first-2-sentence text
        (more context than first-sent alone, less noise than full doc).
        Hypothesis: SciFact docs frequently put the load-bearing claim in
        sentence 2, not sentence 1. Cost 2x.

  P36 = doc-side sliding-window sentence chunks, max-pool re-rank of top-K.
        Lineage: P19 (firstsent anchor) + brand-new doc-side strategy.
        For each query, take its top-10 docs from baseline, split each into
        first-N-sentence chunks (N=1, 2, 3) all encoded under retrieval, and
        replace each top-K doc score with max(q . chunk) across chunks. The
        rest of the corpus keeps the baseline score. Cost ~2x but the *kind*
        of compute is new: doc-side rather than query-side.

  P37 = multi-anchor RANK voting (Borda) using firstsent anchors of top-3.
        Lineage: P34 (top-3 centroid) + P31 (firstsent). Instead of fusing
        scores, build M=3 separate re-rankings (each amp'd to one of the
        top-3 firstsent anchors) and combine via rank vote (Borda count).
        Pure rank, no weighted score fusion. Cost 4x = 1 (baseline) + 3
        (one re-score per anchor). Pareto-novel cost level.

All three are 0-hyperparameter (any constant numeric -- N=2 sentences, K=10
top, M=3 anchors -- is a structural parameter of the program shape, not a
tuned scalar; same value on all 8 cells, same value across runs).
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
    first_n_sentence_texts,
    K_VALUES,
)
from .v6 import _gap_confident


# ---------------------------------------------------------------------------
# P35 : firsttwo_sent_tail_weighted_amp
# ---------------------------------------------------------------------------

@register_program(
    name="P35_firsttwo_sent_tail_weighted_amp",
    motivation=(
        "P31 with the doc-anchor switched from first-1 sentence to first-2 "
        "sentences (concat). Hypothesis: SciFact / NFCorpus abstracts often "
        "start with a background sentence; the load-bearing claim is in "
        "sentence 2. Two-sentence anchor preserves P31's smooth tail-gap "
        "weight while broadening the anchor's evidential surface. Same shape, "
        "cost 2x, no new gate."
    ),
    parent="P31_tail_gap_weighted_firstsent_amp",
    hyperparams=0,
    generation=11,
)
def p35_firsttwo_sent_tail_weighted_amp(variant: str, task: str) -> dict:
    queries, corpus, qrels = load_mteb_task(task)
    q_r, d_r, q_ids, d_ids = encode_query_doc(variant, "retrieval", queries, corpus, task)
    fs2_texts = first_n_sentence_texts(corpus, d_ids, n_sents=2, cap_chars=1000)
    d_fs2 = encode_texts(variant, "retrieval", fs2_texts,
                         cache_tag=f"{task}-D-firsttwo", role="D")
    sim_full = pair_sim(q_r, d_r)
    N = sim_full.shape[1]
    k = min(10, N)
    topk_idx = np.argpartition(-sim_full, kth=k - 1, axis=1)[:, :k]
    row = np.arange(sim_full.shape[0])[:, None]
    topk_sorted = topk_idx[row, np.argsort(-sim_full[row, topk_idx], axis=1)]
    s_top1 = sim_full[row[:, 0], topk_sorted[:, 0]]
    s_top10 = sim_full[row[:, 0], topk_sorted[:, k - 1]]
    w = np.clip(s_top1 - s_top10, 0.0, None)[:, None]
    top1 = topk_sorted[:, 0]
    anchor = d_fs2[top1]
    q_amp = l2norm(q_r + w * anchor)
    sim_amp = pair_sim(q_amp, d_r)
    return score_results(rank_to_results(sim_amp, q_ids, d_ids, top_k=1000),
                         qrels, k_values=K_VALUES)


# ---------------------------------------------------------------------------
# P36 : doc_side_chunk_maxpool_topk
# ---------------------------------------------------------------------------

@register_program(
    name="P36_doc_side_chunk_maxpool_topk",
    motivation=(
        "Brand-new axis: doc-side per-sentence enrichment over top-K. For "
        "each query take its top-10 baseline docs, expose 3 length granularities "
        "(first-1-sent, first-2-sent, first-3-sent) re-encoded under retrieval. "
        "Replace each top-K doc's score with MAX similarity across its 3 "
        "granularity views. All non-top-K docs keep baseline score. No "
        "thresholds: max-pool is element-wise. Hypothesis: this is the doc-"
        "side analogue of query-side anchor amp, attacking the SciFact ceiling "
        "the prior 10 generations could not crack. Cost 2x (baseline + 1 amp "
        "matrix over 3-stacked anchor sets, all Q*D shaped because the chunk "
        "embeddings live alongside d_r and we still score q against every doc)."
    ),
    parent="P19_firstsent_anchor_amp",
    hyperparams=0,
    generation=11,
)
def p36_doc_side_chunk_maxpool_topk(variant: str, task: str) -> dict:
    queries, corpus, qrels = load_mteb_task(task)
    q_r, d_r, q_ids, d_ids = encode_query_doc(variant, "retrieval", queries, corpus, task)
    sim_full = pair_sim(q_r, d_r)

    # Encode 3 length granularities for every doc (cached on first call).
    fs1 = first_n_sentence_texts(corpus, d_ids, n_sents=1, cap_chars=500)
    fs2 = first_n_sentence_texts(corpus, d_ids, n_sents=2, cap_chars=1000)
    fs3 = first_n_sentence_texts(corpus, d_ids, n_sents=3, cap_chars=1500)
    d_a = encode_texts(variant, "retrieval", fs1, cache_tag=f"{task}-D-firstsent",  role="D")
    d_b = encode_texts(variant, "retrieval", fs2, cache_tag=f"{task}-D-firsttwo",   role="D")
    d_c = encode_texts(variant, "retrieval", fs3, cache_tag=f"{task}-D-firstthree", role="D")

    # Score all queries against each granularity separately, then take MAX.
    s_a = pair_sim(q_r, d_a)
    s_b = pair_sim(q_r, d_b)
    s_c = pair_sim(q_r, d_c)
    s_chunk_max = np.maximum(np.maximum(s_a, s_b), s_c)

    # Replace only top-K docs per query; keep tail at baseline so non-top-K
    # docs aren't disturbed by chunk noise.
    K = min(10, sim_full.shape[1])
    topk_idx = np.argpartition(-sim_full, kth=K - 1, axis=1)[:, :K]
    sim_out = sim_full.copy()
    rows = np.arange(sim_full.shape[0])[:, None]
    sim_out[rows, topk_idx] = np.maximum(sim_full[rows, topk_idx],
                                         s_chunk_max[rows, topk_idx])

    return score_results(rank_to_results(sim_out, q_ids, d_ids, top_k=1000),
                         qrels, k_values=K_VALUES)


# ---------------------------------------------------------------------------
# P37 : top3_anchor_borda_rank_vote
# ---------------------------------------------------------------------------

@register_program(
    name="P37_top3_anchor_borda_rank_vote",
    motivation=(
        "Pareto-novel 4x program (no 4x programs exist yet). Build M=3 separate "
        "re-rankings, each obtained by amplifying q toward firstsent anchor of "
        "the m-th top-3 baseline doc (with P31's tail-gap weight). Combine the "
        "M re-rankings + the baseline ranking by Borda rank vote (sum of inverse "
        "ranks). PURE rank fusion -- no score-space averaging, no thresholds. "
        "Hypothesis: when top-1 is correct the 3 anchors agree and the vote "
        "concentrates on it; when top-1 is wrong but top-2/top-3 contain the "
        "answer, the rank vote diffuses correctly. Anti-correlated to score "
        "fusion failure modes."
    ),
    parent="P34_gap_gated_top3_centroid_amp",
    hyperparams=0,
    generation=11,
)
def p37_top3_anchor_borda_rank_vote(variant: str, task: str) -> dict:
    queries, corpus, qrels = load_mteb_task(task)
    q_r, d_r, q_ids, d_ids = encode_query_doc(variant, "retrieval", queries, corpus, task)
    fs_texts = first_sentence_texts(corpus, d_ids, cap_chars=500)
    d_fs = encode_texts(variant, "retrieval", fs_texts,
                        cache_tag=f"{task}-D-firstsent", role="D")
    sim_full = pair_sim(q_r, d_r)

    Nq, Nd = sim_full.shape
    K = min(3, Nd)
    topk_idx = np.argpartition(-sim_full, kth=K - 1, axis=1)[:, :K]
    rows = np.arange(Nq)[:, None]
    topk_sorted = topk_idx[rows, np.argsort(-sim_full[rows, topk_idx], axis=1)]

    # Tail-gap weight (smooth, non-negative) reused from P31.
    K10 = min(10, Nd)
    top10_idx = np.argpartition(-sim_full, kth=K10 - 1, axis=1)[:, :K10]
    top10_sorted = top10_idx[rows, np.argsort(-sim_full[rows, top10_idx], axis=1)]
    s_top1 = sim_full[rows[:, 0], top10_sorted[:, 0]]
    s_top10 = sim_full[rows[:, 0], top10_sorted[:, K10 - 1]]
    w = np.clip(s_top1 - s_top10, 0.0, None)[:, None]

    # Helper: convert sim matrix to per-query rank (1 = best).
    def to_rank(sim: np.ndarray) -> np.ndarray:
        order = np.argsort(-sim, axis=1)
        rank = np.empty_like(order)
        rank[rows, order] = np.arange(Nd)[None, :] + 1
        return rank

    # Borda weight = 1 / rank (cap at top-1000 by ignoring beyond is fine,
    # 1/rank decays naturally). Sum across baseline + M anchor re-rankings.
    borda = 1.0 / to_rank(sim_full)

    for m in range(K):
        anchor_idx = topk_sorted[:, m]                  # (Nq,)
        anchor = d_fs[anchor_idx]                       # (Nq, D_emb)
        q_amp = l2norm(q_r + w * anchor)
        sim_m = pair_sim(q_amp, d_r)
        borda = borda + 1.0 / to_rank(sim_m)

    # Borda score is monotone in retrieval quality; use directly as "sim".
    return score_results(rank_to_results(borda, q_ids, d_ids, top_k=1000),
                         qrels, k_values=K_VALUES)
