"""
Generation 49 programs.

Steer from gen 48 (P134 majority-of-8 / P135 majority-of-16 4-LoRA
quad-anchor anti-amp completed):

  - P133/P134/P135 confirm: K-scaling axis exhausted. P135 cost
    138790x for ArguAna gave +0.0590 small-Ar / +0.0719 nano-Ar
    BUT small-NF -0.0014 / nano-Sc +0.0029 -- DOMINATED on Pareto by
    P107 (22x +0.0281 avg) and by P104 (2x +0.0011 min). Spending
    6300x more compute to score worse on every Pareto axis is the
    final word on the 4-LoRA anti-amp branch.

  - HARD PIVOT (Han 2026-05-01 directive): K-SCALING IS DEAD.
    Cost ceiling 6x. Banned: K>=100 anti-amp, 4+ LoRA majority,
    multi-round PRF >3, ngram pseudo-doc, sentence-level max-pool.
    All current frontier programs share ONE substrate (first-sentence
    anchor amp). Remaining alpha in NEW substrates.

PROGRAMS THIS GEN -- 3 NEW SUBSTRATES, all under cost 6x:

- **P136_doc_corpus_prior_projection** (parent: BASELINE, hyperparams=0).
  NEW SUBSTRATE: doc-side bias removal. Precompute d_bar = mean of all
  docs (corpus centroid in retrieval-LoRA space). Project the d_bar
  direction OUT of every doc embedding: d'_i = l2norm(d_i - <d_i,
  d_bar_n> * d_bar_n). Re-rank with sim(q, d'_i) when per-query
  concentration fires, else fall back to baseline. The intuition:
  d_bar is the "popularity / generic-doc" direction; removing it
  amplifies each doc's distinctive content. Per-query gate
  (concentration) keeps the cheap fallback for ambiguous queries.
  Cost = 2x (1x baseline + 1x re-ranked sim). 0 hyperparams.
  Embodies Principles 1 (concentration sign gate), 6 (cost where
  signal lives -- bias-removal is structurally different from
  query-side amp). NEW substrate vs frontier (no first-sentence
  anchor used at all).

- **P137_pseudo_doc_as_query** (parent: BASELINE, hyperparams=0). NEW
  SUBSTRATE: query replacement via top-K weighted centroid (single-
  round PRF reformulated AS the query, NOT as q_amp). For each
  concentration-gated query: K_q = count of docs in top-100 with sim
  > per-query median(top-100) (embedding-derived count, parameter-
  free). pseudo_q = l2norm(sum_{k in top-K_q} sim_q,k * d_k). Final
  score = sim(pseudo_q, d_i) if gate fires, else baseline. Different
  from PRF iterative loops (single round, no q+pseudo mix --
  pseudo_q REPLACES q). Different from cluster centroid (top-K is
  per-query, not corpus-level cluster). Cost 2x (1x baseline + 1x
  pseudo-q sim). 0 hyperparams (K_q is sign-derived per query, no
  global threshold). Embodies Principles 1 (concentration gate),
  5 (K>=2 pass requires median-split count >= 2 implicitly when
  concentration fires), 6.

- **P138_anchor_rejection_bottom_half** (parent: P19/P20 INVERSION,
  hyperparams=0). NEW SUBSTRATE: anchor REJECTION instead of
  amplification. For each query: compute baseline sim_r; find the
  bottom-half (rank > Nd/2) of retrieved docs (parameter-free median
  split); noise_q = l2norm(mean of bottom-half docs). alpha_q =
  clip(<q, noise_q>, 0) -- sign-detected per-query weight. Project
  noise direction OUT of q: q' = l2norm(q - alpha_q * noise_q). Re-
  rank with sim(q', d). Per-query gate: concentration AND alpha_q > 0
  (the noise projection only fires when q IS aligned with noise; if
  q is orthogonal to bottom-half mean, no rejection). Cost 2x
  (1x baseline + 1x rejected sim). 0 hyperparams. Inversion of P19's
  "pull q toward top-1 anchor" -- here we PUSH q AWAY from bottom
  centroid. Embodies Principles 1 (concentration AND sign gate),
  6 (cost where signal lives). NEW substrate (no first-sentence
  anchor; uses doc-side aggregate as a NEGATIVE attractor).
"""

import gc

import numpy as np

from . import (
    register_program,
    encode_query_doc,
    load_mteb_task,
    l2norm,
    pair_sim,
    rank_to_results,
    score_results,
    K_VALUES,
)
from .v34 import _concentration_gate


# ===========================================================================
# P136 : Doc-side corpus prior projection (NEW SUBSTRATE -- doc-side bias)
# ===========================================================================


@register_program(
    name="P136_doc_corpus_prior_projection",
    motivation=(
        "NEW SUBSTRATE: doc-side bias removal (no first-sentence anchor "
        "amp, no LoRA fusion). Precompute d_bar = mean of all docs in "
        "retrieval space. Project d_bar OUT of each doc: d'_i = "
        "l2norm(d_i - <d_i, d_bar_n>*d_bar_n). Per-query concentration "
        "gate decides whether to use the bias-removed ranking or the "
        "baseline ranking. Hypothesis: d_bar captures the 'generic-doc' "
        "direction (corpus popularity bias); removing it amplifies "
        "distinctive content and helps queries whose top-1 is on a "
        "specific cluster (concentration fires) but baseline still wins "
        "on ambiguous queries. Cost 2x (1x baseline + 1x re-ranked sim). "
        "0 hyperparams (d_bar is corpus mean -- structural; per-query "
        "gate is sign-derived). Embodies Principles 1 (concentration "
        "sign gate), 6. NEW substrate vs all current frontier (P19/P20/"
        "P32/P102/P107 etc all use first-sentence anchor query-side "
        "amp); P136 is doc-side, query-untouched."
    ),
    parent=None,
    hyperparams=0,
    generation=49,
)
def p136_doc_corpus_prior_projection(variant: str, task: str) -> dict:
    queries, corpus, qrels = load_mteb_task(task)
    q_r, d_r, q_ids, d_ids = encode_query_doc(variant, "retrieval", queries, corpus, task)

    q_r = l2norm(q_r)
    d_r = l2norm(d_r)

    # Baseline sim
    sim_r = pair_sim(q_r, d_r)  # 1x
    Nq, Nd = sim_r.shape

    # Corpus mean direction (one-time precompute, no pair_sim cost).
    d_bar = d_r.mean(axis=0)
    d_bar_n = d_bar / (np.linalg.norm(d_bar) + 1e-12)

    # Project d_bar out of each doc embedding.
    proj_coeff = d_r @ d_bar_n  # [Nd] -- not pair_sim (single direction)
    d_minus_bar = d_r - proj_coeff[:, None] * d_bar_n[None, :]
    d_proj = l2norm(d_minus_bar)
    del d_minus_bar, proj_coeff
    gc.collect()

    # Re-ranked sim under bias-removed docs.
    sim_proj = pair_sim(q_r, d_proj)  # 1x

    # Per-query gate: concentration on baseline ranking.
    concentrated, _top1 = _concentration_gate(sim_r)

    sim_out = np.where(concentrated[:, None], sim_proj, sim_r)
    return score_results(rank_to_results(sim_out, q_ids, d_ids, top_k=1000),
                         qrels, k_values=K_VALUES)


# ===========================================================================
# P137 : Pseudo-doc as query (single-round PRF as q REPLACEMENT, NEW SUBSTRATE)
# ===========================================================================


@register_program(
    name="P137_pseudo_doc_as_query",
    motivation=(
        "NEW SUBSTRATE: query replacement via top-K weighted centroid. "
        "Single-round PRF reformulated as q REPLACEMENT (not q_amp / not "
        "iterative). For concentration-gated queries: K_q = count of "
        "docs in top-100 with sim > per-query median(top-100) "
        "(embedding-derived per-query count -- parameter-free, no global "
        "threshold). pseudo_q = l2norm(sum_{k in top-K_q} sim_q,k * d_k). "
        "Final score = sim(pseudo_q, d_i) if gate fires, else baseline. "
        "Different from PRF iterative loops (single round, q REPLACED "
        "not mixed, no divergence freeze needed because no iteration). "
        "Different from P101 cluster centroid (P101 was corpus-level "
        "static cluster; here pseudo_q is per-query top-K weighted by "
        "actual sim). Cost 2x. 0 hyperparams (K_q is per-query, "
        "sign-derived). Embodies Principles 1 (concentration gate), "
        "5 (median-split implies K>=2 effective when gate fires), 6. "
        "NEW substrate -- no anchor amp at all."
    ),
    parent=None,
    hyperparams=0,
    generation=49,
)
def p137_pseudo_doc_as_query(variant: str, task: str) -> dict:
    queries, corpus, qrels = load_mteb_task(task)
    q_r, d_r, q_ids, d_ids = encode_query_doc(variant, "retrieval", queries, corpus, task)

    q_r = l2norm(q_r)
    d_r = l2norm(d_r)

    sim_r = pair_sim(q_r, d_r)  # 1x
    Nq, Nd = sim_r.shape

    # Per-query top-100 (or all if Nd < 100).
    k100 = min(100, Nd)
    top100_idx = np.argpartition(-sim_r, kth=k100 - 1, axis=1)[:, :k100]
    row = np.arange(Nq)[:, None]
    top100_sims = sim_r[row, top100_idx]  # [Nq, k100]

    # Per-query median of top-100.
    median_q = np.median(top100_sims, axis=1, keepdims=True)  # [Nq, 1]

    # Boolean mask: which of top-100 are above per-query median.
    above = top100_sims > median_q  # [Nq, k100] -- typically ~50 per query
    # Weights = sim_value * above (zero where below median).
    w = top100_sims * above.astype(np.float32)  # [Nq, k100]

    # Build per-query pseudo_q = sum_k w_k * d_{top100_idx[q,k]}
    # Vectorized: gather d for each (q, k) then weighted sum.
    # d_top100 shape [Nq, k100, dim]
    d_top100 = d_r[top100_idx]  # [Nq, k100, dim]
    pseudo_q = (w[:, :, None] * d_top100).sum(axis=1)  # [Nq, dim]
    del d_top100, w, above, top100_sims, top100_idx
    gc.collect()

    pseudo_q_n = l2norm(pseudo_q)
    del pseudo_q
    gc.collect()

    # Final score under pseudo-q (1x).
    sim_pseudo = pair_sim(pseudo_q_n, d_r)  # 1x

    # Per-query gate: concentration on baseline.
    concentrated, _top1 = _concentration_gate(sim_r)

    sim_out = np.where(concentrated[:, None], sim_pseudo, sim_r)
    return score_results(rank_to_results(sim_out, q_ids, d_ids, top_k=1000),
                         qrels, k_values=K_VALUES)


# ===========================================================================
# P138 : Anchor REJECTION via bottom-half centroid (INVERSION of P19, NEW SUBSTRATE)
# ===========================================================================


@register_program(
    name="P138_anchor_rejection_bottom_half",
    motivation=(
        "NEW SUBSTRATE: anchor REJECTION (push q AWAY from noise direction) "
        "instead of amplification. For each query: noise_q = l2norm(mean "
        "of bottom-half retrieved docs, parameter-free 50% split). "
        "alpha_q = clip(<q, noise_q>, 0) -- sign-detected per-query "
        "weight (zero for queries orthogonal to bottom-half mean = no "
        "rejection). q' = l2norm(q - alpha_q * noise_q). Per-query gate: "
        "concentration AND alpha_q > 0 (only reject when noise direction "
        "is real). Cost 2x (1x baseline + 1x rejected sim). 0 "
        "hyperparams (50% split is parameter-free; clip is sign-derived). "
        "STRUCTURAL INVERSION of P19/P20: P19 PULLS q toward top-1 first-"
        "sent (positive amp); P138 PUSHES q away from bottom-half "
        "centroid (negative amp). Embodies Principles 1 (concentration "
        "AND sign gate), 6. NEW substrate -- doc-side aggregate as a "
        "NEGATIVE attractor (frontier all use top-1 first-sent as a "
        "POSITIVE attractor)."
    ),
    parent=None,
    hyperparams=0,
    generation=49,
)
def p138_anchor_rejection_bottom_half(variant: str, task: str) -> dict:
    queries, corpus, qrels = load_mteb_task(task)
    q_r, d_r, q_ids, d_ids = encode_query_doc(variant, "retrieval", queries, corpus, task)

    q_r = l2norm(q_r)
    d_r = l2norm(d_r)

    sim_r = pair_sim(q_r, d_r)  # 1x
    Nq, Nd = sim_r.shape

    # Per-query bottom-half: rank docs descending by sim, take ranks Nd/2..Nd.
    # Use argpartition to find the median-rank doc, mask all docs with sim
    # below per-query median(sim).
    median_sim_q = np.median(sim_r, axis=1, keepdims=True)  # [Nq, 1]
    bottom_mask = sim_r <= median_sim_q  # [Nq, Nd] -- ~half True per row

    # Per-query mean of bottom-half: use mask.
    counts = bottom_mask.sum(axis=1, keepdims=True).astype(np.float32)  # [Nq, 1]
    counts = np.maximum(counts, 1.0)
    # Weighted (uniform) mean: (mask * d_r) sum / counts. d_r is [Nd, dim].
    # masked_d shape [Nq, Nd, dim] would be huge -> use matmul trick:
    # mean_bottom_q[q] = sum_i mask[q,i] * d_r[i] / counts[q]
    # = (mask @ d_r) / counts
    mean_bottom = (bottom_mask.astype(np.float32) @ d_r) / counts  # [Nq, dim]
    del bottom_mask, counts
    gc.collect()

    noise_q = l2norm(mean_bottom)  # [Nq, dim]
    del mean_bottom
    gc.collect()

    # alpha_q = clip(<q, noise_q>, 0) elementwise per-query.
    alpha_q = (q_r * noise_q).sum(axis=1).clip(min=0.0)  # [Nq]

    # q' = l2norm(q - alpha_q * noise_q) elementwise.
    q_rejected = l2norm(q_r - alpha_q[:, None] * noise_q)
    del noise_q
    gc.collect()

    sim_rej = pair_sim(q_rejected, d_r)  # 1x
    del q_rejected
    gc.collect()

    # Per-query gate: concentration AND alpha_q > 0.
    concentrated, _top1 = _concentration_gate(sim_r)
    do_reject = concentrated & (alpha_q > 0.0)

    sim_out = np.where(do_reject[:, None], sim_rej, sim_r)
    return score_results(rank_to_results(sim_out, q_ids, d_ids, top_k=1000),
                         qrels, k_values=K_VALUES)
