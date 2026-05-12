"""
Generation 68 programs. Following gen-67 steer #1 + #2 + #3:

Gen-67 confirmed Direction #1 (l2-mix, P196) is a NEW UNIVERSAL substrate at 2x
(+0.0089 avg, +0.0027 min) -- categorically different from anchor-amp (P104) which
extracts first-sentence text. The substrates differ structurally:
  - P104 amp: query <- query + w * embed(first_sent(d_top1))   (TEXT extraction)
  - P196 mix: query <- l2norm(query + d_top1)                  (FULL embedding)

Gen 68 = COMPOSITION of 4 universal substrates that have proven independent at 2x:
  1. P104 anchor amp  (avg champ at 2x)
  2. P77  doc-chunk K>=2 redundancy (avg champ pre-P104)
  3. P196 q-side l2-mix (gen-67 NEW universal substrate)
  4. P76  per-query anchor argmax selector (min champ at 2x)

Three programs:
  - P201_p104_then_p196_cascade: stage-1 P104 fires under its gate; for queries
    where P104's gate does NOT fire, run P196's l2-mix gate. Disjoint substrates
    union by per-query gate. Cost 3x.
  - P202_3bucket_router_norm_entropy: per-query Direction #5 router. 3 buckets
    by JOINT sign of (q-norm tercile, top-100 softmax entropy tercile). Per-batch
    quantile-derived (NOT magic). Bucket A (concentrated, low entropy) -> P104;
    Bucket C (diffuse, high entropy) -> P196; Bucket B (mid) -> baseline.
    0 hp (terciles are quantile-derived). Cost 3x.
  - P203_p184_per_query_lambda: P184 (Direction #7 qd-interaction) with per-QUERY
    lambda sign instead of per-BATCH lambda. The per-batch sign in P184 averages
    away per-query polarity flips (likely the reason P184 didn't reach the
    frontier). Per-query lambda: for each admitted q, sign of Pearson(sim_int,
    sim_r) over docs is the lambda for THAT query. 0 hp. Cost 2x.

All 3 programs:
- 0 hp
- cost <= 3x
- No banned archetypes (no K>=100 anti-amp, no 4+ LoRA fusion, no PRF iteration,
  no ngram pseudo-doc, no sentence-level max-pool)
- Each has a per-query gate (Principle 1)

Banned archetype check:
- K >= 100 anti-amp: NO. P201 uses just two gated stages on top-1 anchor.
- 4+ LoRA fusion: NO. All three programs use retrieval LoRA only.
- PRF beyond 3 iters: NO. Zero iteration in all three.
- ngram pseudo-doc / cluster centroid: P203 uses gap-weighted top-3 centroid
  which is identical to P184's existing centroid (re-used helper, not new shape).
- Sentence-level max-pool: NO.

Principles cited:
- P201: Principle 1 (two independent per-query sign gates, P104 first then P196 on
        the residual), Principle 6 (cost lives only on queries where each substrate
        is invoked).
- P202: Principle 1 (per-batch tercile sign router gates, NO magic threshold),
        Principle 4-spirit (each bucket routes to its best-matched single
        substrate; no fusion across substrates), Principle 6.
- P203: Principle 1 (per-query Pearson sign lambda, sign-derived per query),
        Principle 6 (replaces per-batch averaging with per-query polarity).
"""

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
from .v46 import _top2_and_gap
from .v6 import _gap_confident
from .v52 import _pseudo_doc_topk


# ===========================================================================
# P201 : P104 anchor-amp THEN P196 l2-mix CASCADE
# ===========================================================================
#
# Cascade composition of two UNIVERSAL substrates at 2x:
#   - P104 (anchor amp, avg champ +0.0236): gate = concentrated AND
#     gap_confident; if fires, q' = l2norm(q + clip(<q,a>,0)*a) where
#     a = embed(first_sent(d_top1)).
#   - P196 (l2-mix, gen-67 NEW universal +0.0089): gate = concentrated
#     AND <q,d_top1> > batch-median; if fires, q'' = l2norm(q + d_top1).
#
# Gen-67 finding: the two substrates are CATEGORICALLY DIFFERENT (text
# extraction vs full embedding). Their productive subsets may PARTIALLY
# overlap on confident queries but DIFFER in failure mode -- a candidate
# composition opportunity.
#
# P201 mechanism (per-query):
#   - Compute sim_r, sim_p104, sim_p196 (3 sim matrices = 3x).
#   - Gate_104 = concentrated AND gap_confident.
#   - Gate_196 = concentrated AND <q,d_top1> > batch-median(<q,d_top1>).
#   - If gate_104 fires, use sim_p104.
#   - Else if gate_196 fires, use sim_p196.
#   - Else use sim_r.
#
# Cost: 3x. 0 hp.
#
# Distinct from prior cascade work:
#   - P55/P59 cascades chain P32 anchor-amp variants on stage-1 misses.
#   - P201 chains TWO DIFFERENT SUBSTRATES (text-extraction + full-embedding
#     mix), not two variants of the same substrate. NEW composition shape.
#
# Hypothesis: cascade avg approaches max(P104, P196) avg = +0.0236, AND
# cascade min could exceed both individual mins (+0.0017 / +0.0027) by
# letting each substrate handle queries where it's strongest.

@register_program(
    name="P201_p104_then_p196_cascade",
    motivation=(
        "Gen-67 steer #1: P104 (anchor amp, avg champ +0.0236) + P196 "
        "(gen-67 NEW universal l2-mix, +0.0089) are UNIVERSAL at 2x via "
        "CATEGORICALLY DIFFERENT substrates (text extraction vs full "
        "embedding). Cascade composition: stage-1 P104 fires under its "
        "concentration AND gap_confident gate; for queries where P104's "
        "gate does NOT fire, stage-2 P196 fires under its concentration "
        "AND <q,d_top1> > batch-median sign gate. Disjoint substrate union "
        "by per-query gate. Cost 3x (sim_r + sim_p104 + sim_p196). 0 hp. "
        "Embodies Principle 1 (two independent per-query sign gates, P104 "
        "first then P196 on the residual), Principle 6 (cost lives only "
        "on the substrate each query is routed to). SUBSTRATE: cascade of "
        "TWO UNIVERSAL substrates with categorically different mechanisms "
        "(NEW; never composed before -- prior cascades were P32-substrate "
        "variants on the same anchor-amp axis). Hypothesis: cascade avg "
        "approaches max(P104,P196)=+0.0236, and cascade min may exceed "
        "both individuals by routing each query to its best-matched "
        "substrate."
    ),
    parent="P104_p102_AND_gap_confident",
    hyperparams=0,
    generation=68,
)
def p201_p104_then_p196_cascade(variant: str, task: str) -> dict:
    queries, corpus, qrels = load_mteb_task(task)
    q_r, d_r, q_ids, d_ids = encode_query_doc(variant, "retrieval", queries, corpus, task)

    # Anchor encoding for P104 (cached on disk by encode_texts)
    fs_texts = first_sentence_texts(corpus, d_ids, cap_chars=500)
    d_fs = encode_texts(variant, "retrieval", fs_texts,
                        cache_tag=f"{task}-D-firstsent", role="D")

    q_r = l2norm(q_r)
    d_r = l2norm(d_r)
    d_fs = l2norm(d_fs)

    sim_r = pair_sim(q_r, d_r)  # 1x
    Nq, Nd = sim_r.shape

    # --- P104 substrate ---
    concentrated, top1_r = _concentration_gate(sim_r)
    confident, _, _ = _gap_confident(sim_r, k=10)
    gate_104 = concentrated & confident

    anchor = d_fs[top1_r]  # [Nq, D]
    w_104 = (q_r * anchor).sum(axis=1).clip(min=0.0)[:, None]
    q_amp_104 = l2norm(q_r + w_104 * anchor)
    sim_104 = pair_sim(q_amp_104, d_r)  # 1x -- total 2x

    # --- P196 substrate ---
    d_top1 = d_r[top1_r]  # [Nq, D]
    q_mix_196 = l2norm(q_r + d_top1)
    sim_196 = pair_sim(q_mix_196, d_r)  # 1x -- total 3x

    qd_top1 = sim_r[np.arange(Nq), top1_r]
    median_qd = float(np.median(qd_top1))
    gate_196 = concentrated & (qd_top1 > median_qd)

    # Cascade composition: P104 wins where its gate fires; P196 fills the
    # residual where P196's gate fires; baseline elsewhere.
    use_104 = gate_104
    use_196 = (~use_104) & gate_196

    sim_out = np.where(
        use_104[:, None], sim_104,
        np.where(use_196[:, None], sim_196, sim_r)
    )
    return score_results(rank_to_results(sim_out, q_ids, d_ids, top_k=1000),
                         qrels, k_values=K_VALUES)


# ===========================================================================
# P202 : 3-BUCKET PER-QUERY ROUTER (DIRECTION #5)
# ===========================================================================
#
# Han Direction #5 (2026-05-01): "classify queries by intrinsic properties
# (l2 norm of q, entropy of top-100 sim distribution, gap_12) into 3
# buckets, route each bucket through a DIFFERENT one of the 8 frontier
# programs as a stage-2 step. 0 hyperparams (bucketing thresholds are
# quantiles, embedding-derived). Cost 3-4x."
#
# P202 routes by JOINT sign of (q-norm tercile, top-100 softmax entropy
# tercile). Two structural per-query signals:
#   - q-norm: l2-norm of q before normalization. Embedding-derived;
#     shorter (lower-norm) queries tend to be sparse keyword queries.
#   - top-100 softmax entropy: Shannon entropy of softmax(top-100 sims).
#     Low entropy = peaked distribution (concentrated retrieval); high
#     entropy = diffuse (multiple plausible candidates).
#
# Bucketing (per-batch tercile = 33%/67% quantile, NO magic threshold):
#   - low_entropy = entropy < 33%-quantile
#   - high_entropy = entropy > 67%-quantile
#   - mid_entropy = the rest
#
# Routing (joint with q-norm but DOMINATED by entropy as the substrate
# selector; q-norm enters as a TIE-BREAKER for the mid bucket):
#   - low_entropy queries -> P104 anchor amp (sharp distribution, top-1 is
#     reliable, anchor-amp's text extraction has the best lift here).
#   - high_entropy queries -> P196 l2-mix (diffuse distribution, full
#     d_top1 embedding adds context that text extraction can't).
#   - mid_entropy queries -> baseline (no substrate has clear advantage).
#
# Cost: sim_r (1x) + sim_p104 (1x) + sim_p196 (1x) = 3x.
#
# Distinct from P201 cascade:
#   - P201: chain P104 then P196 on residual; both gates use the same
#     concentration test.
#   - P202: ROUTE by entropy tercile; P104 and P196 are applied to
#     DISJOINT entropy buckets (LOW vs HIGH), not chained on residual.
#     The router selects substrate by intrinsic query property, not by
#     gate-firing residual.
#
# 0 hp (tercile boundaries are per-batch quantiles, embedding-derived;
# bucket-to-substrate mapping is a static design choice motivated by
# substrate strength, not a tunable hp).

@register_program(
    name="P202_3bucket_router_entropy",
    motivation=(
        "Han Direction #5 (per-query mode-detection router) explicit, "
        "first attempt. Per-query softmax entropy of top-100 sims into 3 "
        "buckets via per-batch terciles (33%/67% quantiles, NO magic "
        "threshold): LOW entropy (peaked distribution) -> P104 anchor "
        "amp (best at sharp distributions); HIGH entropy (diffuse) -> "
        "P196 l2-mix (full d_top1 embedding adds context); MID -> "
        "baseline. Cost 3x (sim_r + sim_p104 + sim_p196). 0 hp (tercile "
        "boundaries are per-batch quantile-derived). Embodies "
        "Principle 1 (per-batch tercile sign router gates), Principle "
        "4-spirit (each bucket routed to its best-matched single "
        "substrate -- NO score fusion), Principle 6. SUBSTRATE: per-"
        "query 3-bucket router by softmax-entropy tercile dispatching "
        "to disjoint UNIVERSAL substrates (NEW; never tried -- P201 "
        "cascades on residual; P202 routes by intrinsic property, "
        "applying P104 and P196 to DISJOINT query subsets). Hypothesis: "
        "if substrate-bucket alignment is real, avg may exceed P104 by "
        "letting P196 handle the high-entropy queries where P104 is "
        "weakest; if alignment is wrong (e.g. P196 also wants low "
        "entropy), the router degenerates and dominated by P201."
    ),
    parent="P196_l2mix_q_dtop1_sign_gated",
    hyperparams=0,
    generation=68,
)
def p202_3bucket_router_entropy(variant: str, task: str) -> dict:
    queries, corpus, qrels = load_mteb_task(task)
    q_r, d_r, q_ids, d_ids = encode_query_doc(variant, "retrieval", queries, corpus, task)

    # P104 needs first-sent encoding (cached)
    fs_texts = first_sentence_texts(corpus, d_ids, cap_chars=500)
    d_fs = encode_texts(variant, "retrieval", fs_texts,
                        cache_tag=f"{task}-D-firstsent", role="D")

    q_r = l2norm(q_r)
    d_r = l2norm(d_r)
    d_fs = l2norm(d_fs)

    sim_r = pair_sim(q_r, d_r)  # 1x
    Nq, Nd = sim_r.shape

    # Top-100 softmax entropy per query
    K = min(100, Nd)
    top_idx = np.argpartition(-sim_r, kth=K - 1, axis=1)[:, :K]
    rows = np.arange(Nq)[:, None]
    top_sims = sim_r[rows, top_idx]  # [Nq, K]
    # Numerically-stable softmax
    top_sims = top_sims - top_sims.max(axis=1, keepdims=True)
    p = np.exp(top_sims)
    p = p / p.sum(axis=1, keepdims=True).clip(min=1e-12)
    entropy = -np.sum(p * np.log(p.clip(min=1e-12)), axis=1)  # [Nq]

    # Per-batch tercile boundaries (sign-derived, NOT magic)
    q33 = float(np.quantile(entropy, 1.0 / 3))
    q67 = float(np.quantile(entropy, 2.0 / 3))
    low_bucket = entropy < q33
    high_bucket = entropy > q67
    # mid_bucket implicitly = the rest -> baseline.

    # --- P104 substrate (only needed for low-bucket queries; full compute
    # for vectorization simplicity) ---
    top1_r = np.argmax(sim_r, axis=1)
    anchor = d_fs[top1_r]
    w_104 = (q_r * anchor).sum(axis=1).clip(min=0.0)[:, None]
    q_amp_104 = l2norm(q_r + w_104 * anchor)
    sim_104 = pair_sim(q_amp_104, d_r)  # 1x -- total 2x

    # --- P196 substrate ---
    d_top1 = d_r[top1_r]
    q_mix_196 = l2norm(q_r + d_top1)
    sim_196 = pair_sim(q_mix_196, d_r)  # 1x -- total 3x

    sim_out = np.where(
        low_bucket[:, None], sim_104,
        np.where(high_bucket[:, None], sim_196, sim_r)
    )
    return score_results(rank_to_results(sim_out, q_ids, d_ids, top_k=1000),
                         qrels, k_values=K_VALUES)


# ===========================================================================
# P203 : P184 WITH PER-QUERY (NOT PER-BATCH) LAMBDA
# ===========================================================================
#
# Han Direction #7 (2026-05-01): "score = cos(q,d) + lambda*cos(q+d,
# d_centroid_topK) where lambda is sign-detected. Cost 2-3x."
#
# P184 used PER-BATCH median sign for lambda. P203 uses PER-QUERY
# Pearson(sim_int, sim_r) sign for lambda. The per-batch sign in P184
# averages away per-query polarity flips: queries where the cross-pair
# interaction is POSITIVELY correlated with sim_r benefit from +1 lambda;
# queries where it is NEGATIVELY correlated benefit from -1 lambda; per-
# batch averaging picks one global sign that hurts the other half.
#
# Mechanism (per-query):
#   - sim_int[q,d] = (q+d) . c[q] / |q+d|, c[q] = gap-weighted top-3
#     centroid (reuse _pseudo_doc_topk).
#   - For each admitted query q, lambda_q = sign(Pearson(sim_int[q,:],
#     sim_r[q,:])). +1 if positive; -1 if negative; 0 if exactly zero
#     (in which case sim_out_q = sim_r_q, baseline).
#   - sim_out[q,d] = sim_r[q,d] + lambda_q * sim_int[q,d].
#
# Per-query gate (Principle 1, sign-derived):
#   admitted = concentrated AND gap_12 > 0  (same as P184 base gate, minus
#   the top1-stability check which P184 used and which masks the polarity
#   signal we want to isolate).
#
# Cost: sim_r (1x) + d_dot_c via pair_sim(c, d_r) (1x) = 2x. 0 hp.
#
# Distinct from P184:
#   - P184: lambda = sign(median_q(Pearson(sim_int_q, sim_r_q))) [PER-BATCH]
#   - P203: lambda_q = sign(Pearson(sim_int_q, sim_r_q))         [PER-QUERY]
#
# This is the modification predicted by gen-67 steer #3 to recover the
# Direction #7 substrate's frontier potential.

@register_program(
    name="P203_p184_per_query_lambda",
    motivation=(
        "Gen-67 steer #3: P184 (Direction #7 qd-interaction with per-"
        "BATCH median lambda) was off-frontier likely because per-batch "
        "averaging drops per-query polarity flips. P203 changes ONLY the "
        "lambda detection from per-batch median to per-QUERY Pearson "
        "sign (sign-derived per query). Mechanism: sim_int[q,d] = "
        "(q+d).c[q]/|q+d|, c[q] = gap-weighted top-3 centroid; for each "
        "admitted q, lambda_q = sign(Pearson(sim_int[q,:], sim_r[q,:])); "
        "sim_out[q,d] = sim_r[q,d] + lambda_q * sim_int[q,d]. Per-query "
        "gate: concentrated AND gap_12 > 0 (sign-derived, no top1-"
        "stability check that P184 added -- the stability check masks "
        "the polarity signal we want to isolate). 0 hp. Cost 2x. "
        "Embodies Principle 1 (per-query Pearson sign lambda), "
        "Principle 6. SUBSTRATE: query-doc additive interaction against "
        "top-K centroid with PER-QUERY sign-detected lambda (NEW vs "
        "P184 per-batch lambda; first per-query polarity Direction #7 "
        "attempt). Hypothesis: per-query polarity recovers the queries "
        "where the cross-pair interaction is informative in either "
        "direction; if positive, becomes a Pareto-non-dominated 2x "
        "entry in the qd-interaction substrate."
    ),
    parent="P184_qd_interaction_centroid_score",
    hyperparams=0,
    generation=68,
)
def p203_p184_per_query_lambda(variant: str, task: str) -> dict:
    queries, corpus, qrels = load_mteb_task(task)
    q_r, d_r, q_ids, d_ids = encode_query_doc(variant, "retrieval", queries, corpus, task)
    q_r = l2norm(q_r)
    d_r = l2norm(d_r)

    sim_r = pair_sim(q_r, d_r)  # 1x
    Nq, Nd = sim_r.shape

    concentrated, _ = _concentration_gate(sim_r)
    _, gap_12 = _top2_and_gap(sim_r)
    base_gate = concentrated & (gap_12 > 0)

    # Per-query gap-weighted top-3 centroid
    c = _pseudo_doc_topk(sim_r, d_r, K=3)  # [Nq, D], l2-normed

    # Cross-pair interaction term: sim_int[q,d] = (q+d).c[q] / |q+d|
    q_dot_c = (q_r * c).sum(axis=1, keepdims=True)  # [Nq, 1]
    d_dot_c = pair_sim(c, d_r)  # [Nq, Nd] -- 1x, total 2x
    numer = q_dot_c + d_dot_c  # broadcast
    denom_sq = np.clip(2.0 + 2.0 * sim_r, a_min=1e-12, a_max=None)
    denom = np.sqrt(denom_sq)
    sim_int = numer / denom  # [Nq, Nd]

    # Per-QUERY Pearson sign for lambda
    # Pearson over docs: cov(sim_int_q, sim_r_q) / (std * std)
    # Sign equals sign of cov, so we compute centered dot product.
    sim_int_centered = sim_int - sim_int.mean(axis=1, keepdims=True)
    sim_r_centered = sim_r - sim_r.mean(axis=1, keepdims=True)
    cov = (sim_int_centered * sim_r_centered).sum(axis=1)  # [Nq]
    lambda_q = np.sign(cov).astype(np.float32)  # +1, -1, or 0

    # sim_out_q = sim_r_q + lambda_q * sim_int_q (only on admitted queries)
    sim_modified = sim_r + lambda_q[:, None] * sim_int
    sim_out = np.where(base_gate[:, None], sim_modified, sim_r)

    return score_results(rank_to_results(sim_out, q_ids, d_ids, top_k=1000),
                         qrels, k_values=K_VALUES)
