"""
Generation 55 programs. PIVOT TO NEW SUBSTRATES per Han 2026-05-01 directive.

K-scaling is dead. Multi-LoRA fusion is dead. Iterative-PRF beyond 3 is dead.
Sentence max-pool is dead. Cluster centroids are dead.

All current frontier programs (P104, P148, P113) share ONE substrate:
first-sent anchor amp on top-1 doc (P19/P32/P33/P76/P102/P104) plus, in
P148 case, P147's bottom-100 noise-rejection cleaning.

NEW DIRECTION: explore substrates NOT YET on the frontier. Han enumerated
seven directions; this gen probes three of them, all 0 hp, all <= 3x cost.

1. P154 = corpus prior subtraction (Han Direction #6).
   Doc-side bias removal. Subtract sign-detected projection of GLOBAL
   corpus mean direction from each doc embedding. Per-query gate by
   <q, d_bar> sign + concentration. SUBSTRATE: doc-side bias projection.
   First time we touch the doc embeddings post-encode. Cost 2x.

2. P155 = pseudo-doc as query (Han Direction #2).
   Build synthetic 'ideal doc' embedding = gap-weighted centroid of top-K
   docs in retrieval-LoRA space. RE-RANK by sim(pseudo_doc, d) instead of
   sim(q, d). Per-query gate: concentrated AND gap > 0; pseudo-doc only
   replaces sim_r where the gate fires. SUBSTRATE: pseudo-doc-as-query
   (NOT q-amp -- the QUERY itself becomes the centroid). Cost 2x.

3. P156 = entropy-routed dual-substrate amp (Han Direction #5).
   Per-query mode detection by entropy of softmax(top-100). Below-median
   entropy queries (peaky distribution) -> P104 first-sent amp. Above-
   median entropy queries (flat distribution) -> P147 push+pull.
   Otherwise baseline. Tertile bucketing entirely embedding-derived
   (median is a quantile, not a hyperparam). SUBSTRATE: entropy-based
   query mode router (entropy is a NEW signal not used in any frontier
   program; gap_12, concentration, _gap_confident were the only signals
   in the gating zoo until now). Cost 3x.

All three programs:
  - 0 hyperparams (gates and weights derived from sign/quantile of the
    embedding similarity distribution; NO magic threshold)
  - cost_x in [2, 3]
  - per-query gate (Principle 1)
  - explore a substrate NOT in {first-sent anchor amp, K-anti-amp,
    multi-LoRA fusion, iterative-PRF, ngram pseudo-doc, sentence max-pool}
"""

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
from .v6 import _gap_confident
from .v46 import _top2_and_gap
from .v48 import _bottom_noise_dir


# ===========================================================================
# P154 : Doc-side corpus prior subtraction (Han Direction #6)
# ===========================================================================
#
# Lineage: NEW SUBSTRATE. No parent. Inspired by Han direction #6:
# "precompute corpus mean d_bar, replace each doc embedding with
# d_i - alpha * d_bar (alpha = sign-detected). Different from centering:
# removes bias direction, not centroid."
#
# Key insight: every existing frontier program operates on the QUERY side
# (anchor amp, push, pull, rejection on query). The DOC embeddings are
# untouched. d_bar = mean of all d_r in the corpus is a global "bias
# direction" that contaminates every doc score equally; removing its
# projection from each doc disambiguates docs whose only similarity to q
# came from this shared bias.
#
# Per-query gate (Principle 1): we only fire on queries where (a) the
# query is concentrated (top-1 stands out) AND (b) the query itself is
# aligned with d_bar (alpha = +1). Queries that are not aligned with
# d_bar would be HURT by the projection (we'd be subtracting a
# direction the docs already need to match the query).
#
#   alpha = sign(<q, d_bar>)
#   d'_i  = l2norm(d_i - <d_i, d_bar> * d_bar)        # project out bias
#   sim'(q, d_i) = <q, d'_i>                           # rescore
#
# Cost: 1 baseline + 1 rescore = 2x. 0 hyperparams.

@register_program(
    name="P154_corpus_prior_subtraction",
    motivation=(
        "NEW SUBSTRATE per Han direction #6 (doc-side corpus prior "
        "subtraction). Compute global d_bar = l2norm(mean(d_r)) once. "
        "For queries that ARE concentrated AND aligned with the bias "
        "direction (alpha=sign(<q,d_bar>)=+1), rescore using d' = "
        "l2norm(d - <d,d_bar>*d_bar) -- project out the bias direction "
        "from each doc. This disambiguates docs whose similarity to q "
        "came primarily from the shared bias direction. First program "
        "that touches the DOC embeddings post-encode (all prior frontier "
        "programs amp/push/pull only on the query side). Cost 2x. 0 "
        "hyperparams. Per-query gate: concentration + sign(alpha). "
        "Embodies Principle 1 (sign-derived gate + sign-derived alpha), "
        "Principle 6 (cost only on aligned-bias queries). SUBSTRATE: "
        "doc-side global bias projection, NEW."
    ),
    parent=None,
    hyperparams=0,
    generation=55,
)
def p154_corpus_prior_subtraction(variant: str, task: str) -> dict:
    queries, corpus, qrels = load_mteb_task(task)
    q_r, d_r, q_ids, d_ids = encode_query_doc(variant, "retrieval", queries, corpus, task)

    q_r = l2norm(q_r)
    d_r = l2norm(d_r)

    sim_r = pair_sim(q_r, d_r)  # 1x
    Nq, Nd = sim_r.shape

    # Global corpus bias direction (one-time precompute, not per-query)
    d_bar = l2norm(d_r.mean(axis=0, keepdims=True))[0]  # [D]

    # Per-query alignment with bias direction
    q_align = q_r @ d_bar  # [Nq]
    alpha = (q_align > 0).astype(np.float32)  # 1 where aligned, 0 else

    # Per-query concentration gate
    concentrated, _ = _concentration_gate(sim_r)
    gate = concentrated & (alpha > 0)

    # Project bias direction out of every doc (one-time op)
    d_proj = (d_r @ d_bar)  # [Nd], scalar projection per doc
    d_clean = l2norm(d_r - d_proj[:, None] * d_bar[None, :])  # [Nd, D]

    sim_clean = pair_sim(q_r, d_clean)  # 1x -- total = 2x

    sim_out = np.where(gate[:, None], sim_clean, sim_r)
    return score_results(rank_to_results(sim_out, q_ids, d_ids, top_k=1000),
                         qrels, k_values=K_VALUES)


# ===========================================================================
# P155 : Pseudo-doc-as-query (Han Direction #2)
# ===========================================================================
#
# Lineage: NEW SUBSTRATE. No parent. Inspired by Han direction #2:
# "build a synthetic 'ideal doc' embedding by combining top-K retrieved
# doc embeddings weighted by gap-confidence (centroid in retrieval-LoRA
# space), then re-rank by sim(pseudo_doc, d). Different from PRF:
# pseudo-doc is the QUERY now, not q_amp."
#
# Key insight: anchor amp blends q with d_top1 (or first-sent of d_top1).
# Pseudo-doc-as-query REPLACES q entirely with the gap-weighted centroid
# of top-K docs. This is structurally distinct: q is a (typically short)
# query string, pseudo_doc is a (typically rich) doc-space centroid.
# Re-ranking by sim(pseudo_doc, d) finds docs SIMILAR TO the prevailing
# top-K cluster, not docs similar to the (often noisy/short) query.
#
# Weights: w_k = clip(sim_k - sim_{k+1}, 0) for k=0..K-1 (the gap to the
# next-ranked doc, clipped at 0 to drop docs in flat regions). This is a
# per-position gap signal -- docs that are clearly above the next-ranked
# doc carry more weight in the centroid. K=3 fixed (structural, not a
# hyperparam: small enough to stay top-confidence, large enough for a
# meaningful centroid).
#
# Per-query gate: concentrated AND gap_12 > 0. Without this, the centroid
# is averaging arbitrary docs. With it, top-3 are at least directionally
# meaningful.
#
# Cost: 1 baseline + 1 rescore by pseudo_doc-as-query = 2x. 0 hyperparams.

@register_program(
    name="P155_pseudo_doc_as_query",
    motivation=(
        "NEW SUBSTRATE per Han direction #2 (pseudo-doc as query, NOT "
        "as q-amp). Build pseudo_doc = l2norm(sum_k w_k * d_top_k) for "
        "K=3, with w_k = clip(sim_k - sim_{k+1}, 0) (per-position gap). "
        "Re-rank docs by sim(pseudo_doc, d) instead of sim(q, d). "
        "Structurally distinct from anchor amp: pseudo_doc REPLACES q "
        "(typically richer than the original query string). Per-query "
        "gate: concentrated AND gap_12 > 0 (else baseline -- centroid "
        "of arbitrary docs is meaningless). K=3 is structural, not a "
        "hyperparam (small enough to stay top-confidence, large enough "
        "for a non-degenerate centroid). Cost 2x. 0 hyperparams. "
        "Embodies Principle 1 (concentration + per-position gap gate), "
        "Principle 6 (cost only on gated queries), Principle 5-spirit "
        "(K=3 docs must agree -- positive per-position gaps -- for the "
        "centroid to be well-defined). SUBSTRATE: pseudo-doc-as-query, "
        "NEW. NOT q-amp, NOT PRF (single-shot, no iteration)."
    ),
    parent=None,
    hyperparams=0,
    generation=55,
)
def p155_pseudo_doc_as_query(variant: str, task: str) -> dict:
    queries, corpus, qrels = load_mteb_task(task)
    q_r, d_r, q_ids, d_ids = encode_query_doc(variant, "retrieval", queries, corpus, task)

    q_r = l2norm(q_r)
    d_r = l2norm(d_r)

    sim_r = pair_sim(q_r, d_r)  # 1x
    Nq, Nd = sim_r.shape

    # Per-query gate: concentration + gap > 0
    concentrated, _ = _concentration_gate(sim_r)
    top1, gap_12 = _top2_and_gap(sim_r)
    gate = concentrated & (gap_12 > 0)

    # Top-K docs and per-position gaps. K=4 ranks gives K-1=3 gaps -> K=3 docs.
    K = 3
    # Indices of top-(K+1) docs per query, sorted by sim descending.
    topk1_idx = np.argpartition(-sim_r, kth=K, axis=1)[:, :K + 1]
    # Sort within those K+1 by descending sim for clean per-position gaps.
    row_idx = np.arange(Nq)[:, None]
    topk1_sims = sim_r[row_idx, topk1_idx]
    order = np.argsort(-topk1_sims, axis=1)
    topk1_idx = topk1_idx[row_idx, order]
    topk1_sims = topk1_sims[row_idx, order]
    # Per-position gaps: w_k = clip(s_k - s_{k+1}, 0) for k=0..K-1
    gaps = np.clip(topk1_sims[:, :K] - topk1_sims[:, 1:K + 1], 0, None)
    # Avoid all-zero weight (degenerate centroid). When sum=0, fall back to
    # uniform weight on top-K (the gate already requires gap_12 > 0 so this
    # should be rare; the safety is for numerical edges).
    gap_sum = gaps.sum(axis=1, keepdims=True)
    gaps = np.where(gap_sum > 0, gaps, np.ones_like(gaps) / K)

    # Build pseudo_doc per query: weighted centroid of top-K docs in d_r space.
    topk_idx = topk1_idx[:, :K]  # [Nq, K]
    topk_docs = d_r[topk_idx]  # [Nq, K, D]
    pseudo_doc = (gaps[:, :, None] * topk_docs).sum(axis=1)  # [Nq, D]
    pseudo_doc = l2norm(pseudo_doc)

    sim_pseudo = pair_sim(pseudo_doc, d_r)  # 1x -- total = 2x

    sim_out = np.where(gate[:, None], sim_pseudo, sim_r)
    return score_results(rank_to_results(sim_out, q_ids, d_ids, top_k=1000),
                         qrels, k_values=K_VALUES)


# ===========================================================================
# P156 : Entropy-routed dual-substrate amp (Han Direction #5)
# ===========================================================================
#
# Lineage: NEW SUBSTRATE. No parent. Inspired by Han direction #5:
# "classify queries by intrinsic properties (l2 norm of q, entropy of
# top-100 sim distribution, gap_12) into 3 buckets, route each bucket
# through a DIFFERENT one of the 8 frontier programs as a stage-2 step.
# 0 hyperparams (bucketing thresholds are quantiles, embedding-derived)."
#
# Key insight: P153 already routes by gap_confident vs concentration --
# both signals are sign tests on the top of the distribution. ENTROPY
# of softmax(top-100) is a NEW signal: it measures the SPREAD of the
# entire top-100 distribution, not just the gap between top-1 and top-2.
# Two queries can have identical gap_12 but very different entropy if
# the long tail is more or less concentrated.
#
# Mode router:
#   Bucket A (peaky distribution: entropy below median): top-1 is
#     decisive AND tail decays fast -> aggressive first-sent amp (P104
#     mechanism) is safe and beneficial.
#   Bucket B (flat distribution: entropy above median): top-1 is decisive
#     but tail is slow-decaying -> noise direction is well-defined and
#     worth projecting out (P147 mechanism); first-sent amp would over-
#     amp into a mediocre top-1.
#   Bucket C (gate FAILS: not concentrated OR gap_12 <= 0): baseline.
#
# Median is a QUANTILE, not a magic threshold (per Han: "bucketing
# thresholds are quantiles, embedding-derived"). The 2-way split
# (above/below median) on entropy is structural; routing 50% of gated
# queries to each substrate gives both mechanisms a fair shot.
#
# Per-query gates (Principle 1): concentration + gap_12 > 0 (admits to
# routing); entropy < median (route to P104) vs entropy >= median
# (route to P147).
#
# Cost: 1 baseline + 1 P104 substep + 1 P147 substep = 3x.
# 0 hyperparams.

@register_program(
    name="P156_entropy_routed_dual_substrate_amp",
    motivation=(
        "NEW SUBSTRATE per Han direction #5 (per-query mode router with "
        "ENTROPY as a new signal). Compute entropy of softmax(top-100 "
        "sims) per query. For queries that pass the concentration + "
        "gap_12 > 0 gate: route below-median-entropy queries (peaky tail) "
        "to P104 first-sent amp; route above-median-entropy queries (flat "
        "tail) to P147 push+pull rejection. Otherwise baseline. Entropy "
        "is a NEW signal not used in any frontier program (gap_12, "
        "concentration, _gap_confident were the only signals in the "
        "gating zoo until now). Median split is embedding-derived (a "
        "quantile, not a hyperparam). Distinct from P153 (which routes "
        "by gap_confident vs concentration; both are top-of-distribution "
        "sign tests; entropy probes the SHAPE of the entire top-100). "
        "Cost 3x. 0 hyperparams. Embodies Principle 1 (gate + entropy "
        "quantile route), Principle 4-spirit (use mode signal as router, "
        "not as score), Principle 6 (cost on gated queries only). "
        "SUBSTRATE: entropy-based query mode router, NEW signal axis."
    ),
    parent=None,
    hyperparams=0,
    generation=55,
)
def p156_entropy_routed_dual_substrate_amp(variant: str, task: str) -> dict:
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

    # Admission gate: concentration + gap_12 > 0
    concentrated, _ = _concentration_gate(sim_r)
    top1, gap_12 = _top2_and_gap(sim_r)
    admit = concentrated & (gap_12 > 0)

    # Compute entropy of softmax(top-100 sims) per query
    n_top = min(100, Nd)
    top_idx = np.argpartition(-sim_r, kth=n_top - 1, axis=1)[:, :n_top]
    row_idx = np.arange(Nq)[:, None]
    top_sims = sim_r[row_idx, top_idx]  # [Nq, n_top]
    # Numerically stable softmax
    top_sims = top_sims - top_sims.max(axis=1, keepdims=True)
    exp_s = np.exp(top_sims)
    probs = exp_s / exp_s.sum(axis=1, keepdims=True)
    log_probs = np.log(probs + 1e-12)
    entropy = -(probs * log_probs).sum(axis=1)  # [Nq]

    # Median split among admitted queries (the unadmitted go baseline)
    if admit.any():
        ent_admitted = entropy[admit]
        ent_med = float(np.median(ent_admitted))
    else:
        ent_med = float(np.median(entropy))

    route_p104 = admit & (entropy < ent_med)   # peaky -> first-sent amp
    route_p147 = admit & (entropy >= ent_med)  # flat -> push+pull

    # P104 substep: first-sent anchor amp
    anchor = d_fs[top1]
    w_amp = (q_r * anchor).sum(axis=1).clip(min=0.0)
    q_p104 = l2norm(q_r + w_amp[:, None] * anchor)
    sim_p104 = pair_sim(q_p104, d_r)  # 1x

    # P147 substep: push+pull
    noise_dir = _bottom_noise_dir(sim_r, d_r)
    r_push = (q_r * noise_dir).sum(axis=1).clip(min=0.0)
    w_pull = np.clip(gap_12, 0, None)
    d_top1 = d_r[top1]
    q_p147 = l2norm(q_r + w_pull[:, None] * d_top1 - r_push[:, None] * noise_dir)
    sim_p147 = pair_sim(q_p147, d_r)  # 1x -- total = 3x

    sim_out = sim_r.copy()
    sim_out = np.where(route_p104[:, None], sim_p104, sim_out)
    sim_out = np.where(route_p147[:, None], sim_p147, sim_out)

    return score_results(rank_to_results(sim_out, q_ids, d_ids, top_k=1000),
                         qrels, k_values=K_VALUES)
