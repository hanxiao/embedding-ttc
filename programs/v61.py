"""
Generation 66 programs. Following Han's 2026-05-01 PIVOT directive:
K-scaling is dead, multi-LoRA fusion is dead, sentence-anchor amp
substrate is saturated. New programs MUST explore substrates NOT in
{first-sentence anchor amp, K-anti-amp, multi-LoRA fusion} and stay
under cost ceiling 6x.

Three programs added (all 0 hp, all <=3x, none in banned archetypes):

1. P193 = NOISE-DIRECTION REJECTION (Han Direction #4 inversion of P19).
   Compute noise direction = mean of bottom-100 docs per-query (the
   docs LEAST similar to q under sim_r). Project that direction OUT
   of q: q' = q - <q, noise_hat> * noise_hat. Re-rank by sim(q', d).
   Per-query gate: only fire if sign(<q, noise_hat>) > 0 AND
   gap_12 > 0 (so we know which doc to protect). Inversion of the
   entire P19/P104 amp family which PULLS q toward an anchor; here
   we PUSH q away from a noise direction. Cost 2x.

2. P194 = DOC-SIDE CORPUS-PRIOR SUBTRACTION (Han Direction #6).
   Precompute corpus mean d_bar from all doc embeddings under
   retrieval LoRA (~Nd*D ops, dwarfed by single sim matrix). Replace
   each d_i with d_i - <d_i, d_bar_hat> * d_bar_hat. This removes
   the dataset's bias direction from BOTH sides of the dot product.
   Per-query gate: fire if sign(<q, d_bar_hat>) > 0 (q is correlated
   with corpus prior, so subtracting will reshape its rankings) AND
   concentrated gate. Different from centering: removes a single
   axis (sign-detected), not full mean-subtract. Cost 2x.

3. P195 = PSEUDO-DOC TOP-3 CENTROID AS REPLACEMENT QUERY (Han
   Direction #2). For gap-confident concentrated queries, build a
   gap-weighted centroid over top-3 retrieved docs (weights = (sim_i
   - sim_3) / sum, with i=1,2; w_3 = epsilon-share for stability).
   This pseudo-doc REPLACES q at scoring time: sim_pdoc = sim(pdoc,
   d). Different from PRF (which iterates and amps the QUERY); here
   the pseudo-doc IS the query (rank-1 substitution). Different
   from corpus-cluster centroid (banned): top-3 is per-query, gap-
   weighted, sample-conditional. Per-query gate: concentrated AND
   gap_12 > 0 AND gap_12 > gap_2_3 (gap-confident at K=3). Cost 2x.

Substrate audit vs frontier (after gen 65):
  - Frontier 2x avg champ: P104 (first-sent anchor amp + AND gate). SUBSTRATE = doc-side anchor amp.
  - Frontier 3x avg champ: P148 (multi-anchor cascade). SUBSTRATE = doc-side anchor amp.
  - Frontier 4x: P171, 5x: P113. All anchor amp variants.
  - 5/6-positive: P182 family (q-projection). SUBSTRATE = q-side adaptive-rank.
  All NEW programs in v61 explore SUBSTRATES NOT YET ON FRONTIER:
    P193 = noise rejection (doc-side bottom-K mean projection out
           of q) -- never tried.
    P194 = doc-side corpus-prior projection out -- never tried.
    P195 = pseudo-doc REPLACEMENT query (rank-1 sub) -- never tried.

Banned archetype check:
  - K >= 100 anti-amp: NO. P193 uses bottom-100 mean as ONE
    direction (rank-1 projection), NOT 100 anti-amps. P194/P195 do
    not touch K=100 at all.
  - 4+ LoRA fusion: NO. All programs use retrieval LoRA only.
  - PRF beyond 3 iters: NO. Zero iteration in any of the 3.
  - ngram pseudo-doc / cluster centroid: P195 uses TOP-3 retrieved
    docs (per-query, gap-weighted) as pseudo-doc. This is NOT the
    corpus-cluster centroid (P101 banned shape) and NOT n-gram
    derived. It is per-query top-K sample reweighting -- a distinct
    substrate Han explicitly listed as Direction #2.
  - Sentence-level max-pool: NO. None of the 3 split docs into
    sentences.

Principles cited:
  P193: Principle 1 (per-query sign-derived rejection gate),
        Principle 6 (compute lives in noise-detection step).
  P194: Principle 1 (per-query sign-derived prior-overlap gate +
        concentration AND), Principle 6.
  P195: Principle 1 (per-query gap-confident gate at K=3),
        Principle 2 (anchor quality = top-3 gap-weighted centroid is
        a higher-quality anchor than first-sentence text on
        confident queries), Principle 6.
"""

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
from .v46 import _top2_and_gap


# ===========================================================================
# P193 : NOISE-DIRECTION REJECTION
# ===========================================================================
#
# Han Direction #4 (2026-05-01): "instead of pulling q toward an
# anchor, identify a 'noise direction' (mean of bottom-100 docs) and
# project it OUT of q. q' = q - <q,noise>*noise."
#
# Per-query construction:
#   1. From sim_r, identify the BOTTOM-100 doc indices (least similar
#      to this q). These are the docs the model is most CONFIDENT do
#      NOT match q -- so their mean direction approximates the
#      "complement axis" of q's intent in embedding space.
#   2. noise = l2norm(mean(d_bottom100, axis=0)).
#   3. q' = l2norm(q - <q, noise> * noise).  (Project out the noise
#      component from q.)
#   4. Re-score: sim_proj = pair_sim(q', d).
#
# Per-query gate (Principle 1, sign-derived):
#   gate = (concentrated AND gap_12 > 0 AND <q, noise> > 0)
#
# Rationale for the inner-product sign gate: if <q, noise> <= 0, q
# is already orthogonal to or anti-correlated with the bottom-100
# centroid -- the projection step would either be a no-op or PUSH q
# in the wrong direction. So we only fire when the projection
# strictly removes a positive overlap with the noise axis.
#
# Cost: 2x = sim_r (1) + sim_proj (1).  Bottom-100 mean is O(Nq * Nd)
# scan + O(Nq * 100 * D) mean = dominated by sim matrices.
#
# 0 hp.
#
# Distinct from EVERYTHING on frontier:
#   - P19/P104 family PULLS q toward anchor (additive amp).
#   - P182 family PROJECTS q onto top-K basis (additive in subspace).
#   - P193 SUBTRACTS noise direction from q. Inversion of amp.

@register_program(
    name="P193_noise_direction_rejection",
    motivation=(
        "Han 2026-05-01 PIVOT Direction #4: anchor REJECTION (not "
        "amp). Compute noise = l2norm(mean(d_bottom100)) per-query "
        "(docs LEAST similar to q under sim_r), then project that "
        "axis OUT of q: q' = l2norm(q - <q,noise>*noise). Re-score "
        "by sim(q', d). Per-query gate: concentrated AND gap_12 > 0 "
        "AND <q,noise> > 0 (sign-derived). Inversion of the entire "
        "P19/P104 amp family which PULLS q toward an anchor; here we "
        "PUSH q away from a noise axis. The bottom-100 mean is a "
        "single rank-1 direction, NOT a K=100 anti-amp consensus "
        "(banned archetype). 0 hp. Cost 2x. Embodies Principle 1 "
        "(sign-derived per-query rejection gate), Principle 6 (cost "
        "lives in noise-detection step). SUBSTRATE: q-side noise-"
        "direction rejection (NEW; never on frontier; inversion of "
        "anchor-amp substrate)."
    ),
    parent=None,
    hyperparams=0,
    generation=66,
)
def p193_noise_direction_rejection(variant: str, task: str) -> dict:
    queries, corpus, qrels = load_mteb_task(task)
    q_r, d_r, q_ids, d_ids = encode_query_doc(variant, "retrieval", queries, corpus, task)
    q_r = l2norm(q_r)
    d_r = l2norm(d_r)

    sim_r = pair_sim(q_r, d_r)  # 1x
    Nq, Nd = sim_r.shape

    # Identify bottom-100 docs per query (smallest sim).
    K = min(100, Nd)
    # argpartition with positive sim -> partition smallest K to the front.
    bot_idx = np.argpartition(sim_r, kth=K - 1, axis=1)[:, :K]  # [Nq, K]
    rows = np.arange(Nq)[:, None]
    bot_docs = d_r[bot_idx]  # [Nq, K, D]
    noise_raw = bot_docs.mean(axis=1)  # [Nq, D]
    noise = l2norm(noise_raw)  # [Nq, D]

    # <q, noise> per query
    qn = (q_r * noise).sum(axis=1)  # [Nq]

    # q' = l2norm(q - qn * noise)  (broadcast qn over D)
    q_proj = l2norm(q_r - qn[:, None] * noise)

    sim_proj = pair_sim(q_proj, d_r)  # 1x -- total 2x

    # Per-query gate: concentrated AND gap_12 > 0 AND qn > 0
    concentrated, _ = _concentration_gate(sim_r)
    _, gap_12 = _top2_and_gap(sim_r)
    gate = concentrated & (gap_12 > 0) & (qn > 0)

    sim_out = np.where(gate[:, None], sim_proj, sim_r)
    return score_results(rank_to_results(sim_out, q_ids, d_ids, top_k=1000),
                         qrels, k_values=K_VALUES)


# ===========================================================================
# P194 : DOC-SIDE CORPUS-PRIOR SUBTRACTION
# ===========================================================================
#
# Han Direction #6 (2026-05-01): "precompute corpus mean d_bar,
# replace each doc embedding with d_i - alpha*d_bar (alpha = sign-
# detected). Different from centering: removes bias direction, not
# centroid."
#
# Construction:
#   1. d_bar = l2norm(mean(d_r, axis=0)) -- the dataset's bias axis.
#      One-time precompute, amortized cost ~0 vs sim matrix.
#   2. For each doc: d_i' = l2norm(d_i - <d_i, d_bar> * d_bar).
#      This is NOT mean-subtract: it removes only the d_bar axis
#      (rank-1 projection out), preserving directions orthogonal to
#      the corpus bias.
#   3. sim_proj = pair_sim(q, d').
#
# Per-query gate (Principle 1, sign-derived):
#   For query q, also project: q_b = <q, d_bar>. If q_b <= 0, q is
#   orthogonal/anti to the corpus bias -- the d-side projection
#   barely changes its rankings (sim(q, d_i') ~ sim(q, d_i)). Only
#   fire on queries where q_b > 0 AND concentrated AND gap_12 > 0.
#
# Cost: 2x = sim_r (baseline, 1x) + sim_proj on adjusted docs (1x).
# d_bar precompute = O(Nd*D) mean = dominated. d_i' precompute =
# O(Nd*D) = dominated.
#
# 0 hp.
#
# Distinct from anything on frontier:
#   - All anchor-amp programs operate on q-side (adding to q).
#   - P182 q-projection rotates q in subspace.
#   - P194 modifies the DOC SIDE only -- never tried.

@register_program(
    name="P194_doc_corpus_prior_subtract",
    motivation=(
        "Han 2026-05-01 PIVOT Direction #6: doc-side corpus-prior "
        "subtraction. Precompute d_bar = l2norm(mean(d_r)) (the "
        "corpus bias axis), then replace each doc embedding with "
        "d_i' = l2norm(d_i - <d_i,d_bar>*d_bar). Re-score by "
        "sim(q, d'). Different from mean-centering: rank-1 projection "
        "out of d_bar axis, preserves directions orthogonal to it. "
        "Per-query gate (Principle 1, sign-derived): concentrated "
        "AND gap_12 > 0 AND <q, d_bar> > 0 (only fire on queries "
        "correlated with corpus bias; else the projection is a "
        "near-no-op). 0 hp. Cost 2x. Embodies Principle 1 (sign-"
        "derived per-query overlap-with-bias gate + concentration "
        "AND), Principle 6 (cost lives where signal lives -- prior "
        "subtraction acts only where prior is present). SUBSTRATE: "
        "doc-side corpus-prior rank-1 projection (NEW; first ever "
        "doc-side modification on this benchmark; never on frontier)."
    ),
    parent=None,
    hyperparams=0,
    generation=66,
)
def p194_doc_corpus_prior_subtract(variant: str, task: str) -> dict:
    queries, corpus, qrels = load_mteb_task(task)
    q_r, d_r, q_ids, d_ids = encode_query_doc(variant, "retrieval", queries, corpus, task)
    q_r = l2norm(q_r)
    d_r = l2norm(d_r)

    sim_r = pair_sim(q_r, d_r)  # 1x

    # Corpus bias axis (single direction)
    d_bar_raw = d_r.mean(axis=0)  # [D]
    d_bar = l2norm(d_bar_raw[None, :])[0]  # [D], unit norm

    # Project d_bar out of every doc: d_i' = l2norm(d_i - <d_i, d_bar>*d_bar)
    db_proj = (d_r @ d_bar)[:, None] * d_bar[None, :]  # [Nd, D]
    d_adj = l2norm(d_r - db_proj)

    sim_proj = pair_sim(q_r, d_adj)  # 1x -- total 2x

    # Per-query gate: <q, d_bar> > 0 AND concentrated AND gap_12 > 0
    qb = q_r @ d_bar  # [Nq]
    concentrated, _ = _concentration_gate(sim_r)
    _, gap_12 = _top2_and_gap(sim_r)
    gate = concentrated & (gap_12 > 0) & (qb > 0)

    sim_out = np.where(gate[:, None], sim_proj, sim_r)
    return score_results(rank_to_results(sim_out, q_ids, d_ids, top_k=1000),
                         qrels, k_values=K_VALUES)


# ===========================================================================
# P195 : PSEUDO-DOC TOP-3 CENTROID AS REPLACEMENT QUERY
# ===========================================================================
#
# Han Direction #2 (2026-05-01): "build a synthetic 'ideal doc'
# embedding by combining top-K retrieved doc embeddings weighted by
# gap-confidence (centroid in retrieval-LoRA space), then re-rank by
# sim(pseudo_doc, d). Cost ~3x. Different from PRF: pseudo-doc is
# the QUERY now, not q_amp."
#
# Construction (per-query):
#   1. Identify top-3 docs by sim_r.
#   2. Weights: w_i = (s_i - s_3) for i=1,2; w_3 = small share so the
#      centroid is well-defined. Normalize weights: sum = 1.
#      Specifically: raw = [s1-s3, s2-s3, eps]; w = raw / sum(raw).
#      This is gap-confidence weighting: when gap_12 is large,
#      weight concentrates on top-1; when gap_13 is small, weight
#      spreads.
#   3. pseudo_d = l2norm(sum_i w_i * d_top_i).
#   4. sim_pseudo = pair_sim(pseudo_d, d).  -- this REPLACES sim_r
#      for gated queries (rank-1 query substitution).
#
# Per-query gate (Principle 1):
#   Concentrated AND gap_12 > 0 AND gap_12 > gap_23 (the K=3 gap-
#   confident analog: top-1 stands out from top-2 more than top-2
#   from top-3; the pseudo-doc is then dominated by top-1 and
#   meaningfully reshaped by top-2 contribution).
#
# Cost: 2x = sim_r (1) + sim_pseudo (1). Pseudo-doc construction is
# O(Nq * 3 * D), dominated.
#
# 0 hp. (eps for w_3 is structural, not a tuned threshold; here
# eps = 1e-6 just guards division by zero when s1==s2==s3, which is
# vanishingly rare; result is identical to setting w_3=0 in normal
# cases.)
#
# Distinct from anything on frontier:
#   - P19/P104 anchor amp: adds first-sentence text emb to q.
#   - PRF family: iterates q amp using top-K docs.
#   - P101 corpus cluster centroid (BANNED): uses corpus-level cluster.
#   - P195: per-query top-3 doc centroid REPLACES q (not amps it).

@register_program(
    name="P195_pseudo_doc_top3_centroid",
    motivation=(
        "Han 2026-05-01 PIVOT Direction #2: pseudo-doc construction. "
        "Build a per-query 'ideal doc' = gap-weighted centroid of "
        "top-3 retrieved docs (weights w_i = (s_i - s_3) for i=1,2 "
        "+ epsilon-share for stability, normalized). Use pseudo-doc "
        "as REPLACEMENT QUERY for gated queries: sim_pseudo = "
        "sim(pseudo_d, d). Different from PRF (which iterates and "
        "amps the original q): here the pseudo-doc IS the query "
        "(rank-1 substitution, single-shot). Different from P101 "
        "corpus-cluster centroid (BANNED): top-3 is per-query, gap-"
        "weighted, sample-conditional. Per-query gate (Principle 1): "
        "concentrated AND gap_12 > 0 AND gap_12 > gap_23 (K=3 gap-"
        "confident; sign-derived). 0 hp (epsilon weight on top-3 is "
        "structural anti-singular guard, not tuned). Cost 2x. "
        "Embodies Principle 1 (per-query gap-confident gate at K=3), "
        "Principle 2 (top-3 gap-weighted centroid is HIGHER-QUALITY "
        "anchor than first-sentence text on confident queries: "
        "synthesizes 3 strong signals into ONE direction), "
        "Principle 6. SUBSTRATE: per-query top-K-weighted pseudo-doc "
        "centroid as REPLACEMENT query (NEW; never on frontier; "
        "Han Direction #2 explicit)."
    ),
    parent=None,
    hyperparams=0,
    generation=66,
)
def p195_pseudo_doc_top3_centroid(variant: str, task: str) -> dict:
    queries, corpus, qrels = load_mteb_task(task)
    q_r, d_r, q_ids, d_ids = encode_query_doc(variant, "retrieval", queries, corpus, task)
    q_r = l2norm(q_r)
    d_r = l2norm(d_r)

    sim_r = pair_sim(q_r, d_r)  # 1x
    Nq, Nd = sim_r.shape

    K = min(3, Nd)
    top_idx = np.argpartition(-sim_r, kth=K - 1, axis=1)[:, :K]
    rows = np.arange(Nq)[:, None]
    # Sort top-K descending by sim
    order = np.argsort(-sim_r[rows, top_idx], axis=1)
    top_sorted = top_idx[rows, order]  # [Nq, K]
    top_sims = sim_r[rows, top_sorted]  # [Nq, K]

    # Gap-confidence weights: raw = [s1 - s3, s2 - s3, eps]
    # If K < 3 (corner case for tiny corpora), pad: w fully on top-1.
    s1 = top_sims[:, 0]
    s2 = top_sims[:, 1] if K >= 2 else top_sims[:, 0]
    s3 = top_sims[:, 2] if K >= 3 else s2
    eps = 1e-6
    raw_w = np.stack([s1 - s3, s2 - s3, np.full_like(s1, eps)], axis=1)  # [Nq, 3]
    raw_w = np.clip(raw_w, 0.0, None)  # safety: gaps can't be negative if sorted desc
    sums = raw_w.sum(axis=1, keepdims=True) + eps
    w = raw_w / sums  # [Nq, 3]

    # Build pseudo-doc per query
    if K >= 3:
        top_docs = d_r[top_sorted]  # [Nq, 3, D]
    else:
        # Pad with first doc to make shape [Nq, 3, D]
        pad = np.broadcast_to(d_r[top_sorted[:, :1]],
                              (Nq, 3 - K, d_r.shape[1])).copy()
        top_docs = np.concatenate([d_r[top_sorted], pad], axis=1)
    pseudo_d_raw = (w[:, :, None] * top_docs).sum(axis=1)  # [Nq, D]
    pseudo_d = l2norm(pseudo_d_raw)

    sim_pseudo = pair_sim(pseudo_d, d_r)  # 1x -- total 2x

    # Per-query gate: concentrated AND gap_12 > 0 AND gap_12 > gap_23
    concentrated, _ = _concentration_gate(sim_r)
    gap_12 = s1 - s2
    gap_23 = s2 - s3
    gate = concentrated & (gap_12 > 0) & (gap_12 > gap_23)

    sim_out = np.where(gate[:, None], sim_pseudo, sim_r)
    return score_results(rank_to_results(sim_out, q_ids, d_ids, top_k=1000),
                         qrels, k_values=K_VALUES)
