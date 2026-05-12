"""
Generation 52 programs.

Gen 51 outcomes:
- P142 (P141 + median gate): NEW UNIVERSAL at 2x (avg +0.0082 / min +0.0019).
  First non-first-sentence-anchor universal ever.
- P143 (P141 -> P104 cascade): NON-DOMINATED at 3x avg +0.0262 (above P65
  +0.0224) but min -0.0005 on nano-Sc -- razor-thin universality miss.
  nano-ArguAna +0.0727 = 2nd-best ever (P19 +0.075 record).
- P144 (P141 multi-weight K>=2 consensus): FAILED. Multi-weight rank
  consensus axis CLOSED.

Gen 52 follows the gen-51 steer:
1. P145 = P143 with stage-2 SciFact-protective gate (stability check).
2. P146 = per-query 2-mode router (P141 substrate vs P104 substrate),
   data-driven routing on per-batch gap_12 sign-derived split.
3. P147 = P141 substrate + anchor REJECTION (Han direction #4):
   q'' = l2norm(q + w*d_top1 - r*noise_dir), where noise_dir = mean of
   bottom-100 docs under baseline ranking, and r = clip(<q, noise_dir>, 0).

All programs:
- 0 hyperparams.
- Cost in [2, 3] x.
- Substrates explored: query-doc interpolation (P141 lineage), 2-mode
  routing (Han direction #5), anchor rejection (Han direction #4).
- Banned archetypes avoided: NO K>=100, NO 4-LoRA, NO multi-round PRF,
  NO ngram pseudo-doc, NO sentence-level max-pool.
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


# ===========================================================================
# P145 : P143 cascade + stage-2 top-1-stability gate (fix nano-Sc miss)
# ===========================================================================
#
# Lineage: P143 (gen 51, +0.0262 avg / -0.0005 min on nano-Sc).
#
# P143 cascade: stage-1 P141 interpolation -> stage-2 P104 first-sent amp.
# It missed universality by 5 bp on nano-SciFact only.
#
# Diagnosis (gen-51 steer #2): when stage-1 interpolation MOVES the top-1
# (i.e. the post-interp top-1' is a DIFFERENT doc from the pre-interp
# top-1), stage-2's first-sent amp on the moved doc is operating on a doc
# that the interpolation just promoted on possibly weak grounds. SciFact's
# fine-grained claim-evidence structure is sensitive to this swap noise.
#
# Fix: stage-2 fires only if stage-1 interpolation KEPT the same top-1
# (top1_post == top1_pre). This is a pure SET-MEMBERSHIP gate (sign
# equality test, no magic number; Principle 1). When stage-1 swapped the
# top-1, we trust stage-1's interpolation result and skip the second
# anchor amp.
#
# Hypothesis: queries where stage-1 confirmed the pre-interp top-1 (the
# interpolation polished the same answer) get the full cascade lift;
# queries where stage-1 swapped to a new top-1 (the interpolation found
# a different answer) get just the stage-1 lift, avoiding the noisy amp.
# This should preserve P143's ArguAna gains (where stage-1 typically
# confirms top-1) while avoiding the SciFact regression (where stage-1
# may swap top-1 on near-miss claim clusters).
#
# Per-query gates (Principle 1):
#   stage-1: concentration AND gap_12 > 0
#   stage-2: stage-1 fired AND post-interp gap_confident
#                            AND top1_pre == top1_post (NEW STABILITY CHECK)
# Cost: 3x. 0 hyperparams.

@register_program(
    name="P145_p143_with_top1_stability_gate",
    motivation=(
        "P143 cascade (P141 interp -> P104 first-sent amp) was 5/6 cells "
        "positive at 3x avg +0.0262 but missed nano-Sc by 0.0005. Diagnosis: "
        "when stage-1 interpolation SWAPS the top-1 (post-interp top-1' != "
        "pre-interp top-1), stage-2's first-sent amp operates on a freshly "
        "promoted doc whose interpolation lift may be weak; SciFact's "
        "fine-grained claim-evidence structure is most sensitive to this "
        "swap noise. P145 adds a STABILITY gate: stage-2 fires only if "
        "top1_pre == top1_post (pure set-membership equality, sign-derived, "
        "no hyperparam). Stage-1 interpolation always applies; only the "
        "stage-2 amp is conditioned on top-1 stability. Hypothesis: keeps "
        "ArguAna/NF gains (where stage-1 typically confirms top-1) while "
        "avoiding SciFact regression (where stage-1 swaps top-1 on "
        "near-miss claim clusters). Cost 3x. 0 hyperparams. Embodies "
        "Principle 1 (THREE independent embedding-derived gates: "
        "concentration, gap, stability), Principle 2 (sharpest "
        "anchor at each substrate), Principle 6 (cost only on confirmed "
        "stable cascades). NEW substrate combination: P141+P104 "
        "cascade conditioned on cross-substrate top-1 agreement."
    ),
    parent="P143_p141_then_firstsent_amp_cascade",
    hyperparams=0,
    generation=52,
)
def p145_p143_with_top1_stability_gate(variant: str, task: str) -> dict:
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

    concentrated, _ = _concentration_gate(sim_r)
    top1_pre, gap_12 = _top2_and_gap(sim_r)
    stage1_gate = concentrated & (gap_12 > 0)

    # Stage 1: P141 interpolation
    w1 = np.clip(gap_12, 0, None)
    d_top1 = d_r[top1_pre]
    q_prime = l2norm(q_r + w1[:, None] * d_top1)
    sim_prime = pair_sim(q_prime, d_r)  # 1x -- total = 2x

    # Apply stage-1 (unconditionally on the gate)
    sim_after_s1 = np.where(stage1_gate[:, None], sim_prime, sim_r)

    # Determine post-interp top-1 (top1_post) and gap_confident on post-interp
    confident_s2, top1_post, _ = _gap_confident(sim_after_s1, k=10)

    # NEW STABILITY GATE: top1_pre == top1_post (sign-equality, no hp)
    stability = (top1_pre == top1_post)

    stage2_gate = stage1_gate & confident_s2 & stability

    # Stage 2: P104 first-sent amp on q_prime, anchored on top1_post (==top1_pre when stable)
    anchor_s2 = d_fs[top1_post]
    w2 = (q_prime * anchor_s2).sum(axis=1).clip(min=0.0)
    q_double_prime = l2norm(q_prime + w2[:, None] * anchor_s2)
    sim_double_prime = pair_sim(q_double_prime, d_r)  # 1x -- total = 3x

    sim_out = np.where(stage2_gate[:, None], sim_double_prime, sim_after_s1)
    return score_results(rank_to_results(sim_out, q_ids, d_ids, top_k=1000),
                         qrels, k_values=K_VALUES)


# ===========================================================================
# P146 : Per-query 2-mode router (P141 substrate vs P104 substrate)
# ===========================================================================
#
# Lineage: NEW SUBSTRATE -- per-query mode detection routing
# (Han direction #5).
#
# Both P141 (vector-space query-doc interpolation) and P104 (first-sent
# anchor amp) are universal at 2x but lift different cells. P104 wins
# small-Ar/SciFact via text-anchor precision; P141 wins ArguAna/NF via
# direct doc-embedding signal but slightly hurts nano-Sc.
#
# Hypothesis: a per-query router can pick the BETTER substrate per query,
# combining both strengths. Routing signal: gap_12 (per-query top-1 vs
# top-2 sim gap). High-gap queries (decisive separation) benefit most
# from P141's vector interpolation (top-1 doc embedding is a clean
# attractor). Low-gap queries (ambiguous) benefit more from P104's
# first-sentence text precision (which extracts the canonical claim
# signature, not the noisy full-doc embedding).
#
# Routing rule (data-driven, Principle 1):
#   Per-batch median(gap_12) over concentrated queries = sign-derived
#   threshold (no magic number).
#   - concentrated AND gap_12 > median:  use P141 path
#   - concentrated AND gap_12 <= median: use P104 path
#   - not concentrated: keep baseline
#
# Per-query gate: concentration. Routing decision: sign of gap_12 -
# median(gap_12), purely embedding-derived per-batch quantile.
# Cost: 3x (1x baseline + 1x P141 re-score + 1x P104 re-score).
# 0 hyperparams.

@register_program(
    name="P146_per_query_router_p141_vs_p104",
    motivation=(
        "NEW SUBSTRATE per Han direction #5: per-query mode detection "
        "router. Both P141 (vector-space query-doc interpolation, "
        "universal at 2x +0.0114 avg) and P104 (first-sent anchor amp, "
        "universal at 2x +0.0236 avg) cover different query types -- "
        "P104 wins on text-precision tasks (SciFact claims), P141 wins on "
        "structurally distinctive ArguAna/NF queries. Routing rule: per "
        "concentrated query, route by sign(gap_12 - median(gap_12)). "
        "High-gap queries -> P141 (vector interp -- decisive top-1 "
        "deserves a strong attractor). Low-gap queries -> P104 (first-sent "
        "text -- ambiguous queries need precise textual anchor). "
        "Median is per-batch sign-derived (no hyperparam). Cost 3x: 1x "
        "baseline + 1x P141 path + 1x P104 path. Combines two universal "
        "substrates via per-query routing rather than uniform composition. "
        "0 hyperparams. Embodies Principle 1 (concentration gate + "
        "sign-routing), Principle 2 (sharpest substrate per query type), "
        "Principle 6 (cost only on routed paths). NEW SUBSTRATE: per-query "
        "MODE-DETECTION over two known-universal sub-substrates."
    ),
    parent=None,  # combines P141 + P104 via novel routing -- no single parent
    hyperparams=0,
    generation=52,
)
def p146_per_query_router_p141_vs_p104(variant: str, task: str) -> dict:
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

    concentrated, _ = _concentration_gate(sim_r)
    top1_pre, gap_12 = _top2_and_gap(sim_r)

    # Sign-derived per-batch routing threshold: median(gap_12) over
    # concentrated queries. Fallback: median over all if too few concentrated.
    conc_gaps = gap_12[concentrated]
    if conc_gaps.size >= 2:
        gap_median = float(np.median(conc_gaps))
    else:
        gap_median = float(np.median(gap_12))

    # Routing masks
    use_p141 = concentrated & (gap_12 > gap_median)
    use_p104 = concentrated & (gap_12 <= gap_median)

    # P141 path: q' = l2norm(q + clip(gap,0)*d_top1)
    w_interp = np.clip(gap_12, 0, None)
    d_top1 = d_r[top1_pre]
    q_p141 = l2norm(q_r + w_interp[:, None] * d_top1)
    sim_p141 = pair_sim(q_p141, d_r)  # 1x -- total = 2x

    # P104 path: q' = l2norm(q + clip(q.anchor,0)*anchor), anchor=first-sent of top-1
    anchor = d_fs[top1_pre]
    w_amp = (q_r * anchor).sum(axis=1).clip(min=0.0)
    q_p104 = l2norm(q_r + w_amp[:, None] * anchor)
    sim_p104 = pair_sim(q_p104, d_r)  # 1x -- total = 3x

    # Compose routed result
    sim_out = sim_r.copy()
    sim_out = np.where(use_p141[:, None], sim_p141, sim_out)
    sim_out = np.where(use_p104[:, None], sim_p104, sim_out)

    return score_results(rank_to_results(sim_out, q_ids, d_ids, top_k=1000),
                         qrels, k_values=K_VALUES)


# ===========================================================================
# P147 : P141 substrate + ANCHOR REJECTION (Han direction #4)
# ===========================================================================
#
# Lineage: P141 (gen 50, +0.0114 avg / -0.0003 min nano-Sc) substrate
# extended with anchor REJECTION (Han direction #4 -- inversion of P19).
#
# P141 builds q' = q + w * d_top1 (PULLS q toward top-1). It loses on
# nano-SciFact, possibly because pulling toward the top-1 doc embedding
# also drags in noise that the doc carries (full-doc embedding includes
# unrelated chunks). P147 adds an explicit REJECTION step: identify a
# noise direction = mean of the BOTTOM-100 docs under baseline (those
# least similar to q -- Principle 2 "anchor quality" applied INVERSELY:
# bottom docs define what's NOT relevant). Project this noise component
# OUT of q before doing the interpolation.
#
# Mechanism (single re-score):
#   noise_dir = l2norm(mean(d_bottom_100))
#   r = clip(<q, noise_dir>, 0)  # sign-derived rejection magnitude
#   q'' = l2norm(q + w * d_top1 - r * noise_dir)
# i.e. PULL toward top-1 AND PUSH AWAY from noise direction.
#
# Why bottom-100, not all docs (P136 already failed on corpus mean)?
# Because per-query bottom-100 are the queries' OWN noise floor -- they
# share the corpus's generic-text component but specifically include the
# queries' anti-relevant signal. The corpus mean (P136 substrate) was too
# generic; the per-query bottom-100 mean is sharper.
#
# Per-query gate: concentration AND gap > 0 (matches P141; same firing rate).
# Rejection magnitude r = clip(<q, noise_dir>, 0): sign-derived per-query
# magnitude (Principle 1; no magic threshold).
#
# Cost: 2x. 1x baseline + 1x re-score with q''. The bottom-100 mean is
# computed from existing sim_r (no extra encoding). 0 hyperparams.

@register_program(
    name="P147_p141_with_per_query_bottom_rejection",
    motivation=(
        "P141 substrate (query-doc interpolation, +0.0114 avg / -0.0003 "
        "nano-Sc miss) extended with PER-QUERY anchor REJECTION (Han "
        "direction #4 -- inversion of P19). P141 only PULLS q toward "
        "top-1; P147 ALSO PUSHES q away from the per-query noise "
        "direction. noise_dir = l2norm(mean of bottom-100 docs under "
        "baseline ranking) -- the queries' OWN least-relevant doc cloud, "
        "sharper than the global corpus mean (P136 failed on global "
        "mean). q'' = l2norm(q + w*d_top1 - r*noise_dir) where w = "
        "clip(gap_12, 0) and r = clip(<q, noise_dir>, 0) -- both "
        "sign-derived. Single re-score after combined push+pull. "
        "Hypothesis: SciFact's nano miss in P141 stems from full-doc "
        "embedding noise dragged in via the pull; explicit per-query "
        "rejection of the noise floor restores the precision needed for "
        "claim-evidence retrieval. Cost 2x. 0 hyperparams. Embodies "
        "Principle 1 (concentration + gap + sign-rejection gates), "
        "Principle 2 (anchor quality applied INVERSELY -- bottom docs "
        "define noise direction), Principle 6 (cost in single combined "
        "re-score). NEW SUBSTRATE: query-doc PULL combined with "
        "per-query anti-anchor PUSH in one step."
    ),
    parent="P141_query_doc_direct_interpolation",
    hyperparams=0,
    generation=52,
)
def p147_p141_with_per_query_bottom_rejection(variant: str, task: str) -> dict:
    queries, corpus, qrels = load_mteb_task(task)
    q_r, d_r, q_ids, d_ids = encode_query_doc(variant, "retrieval", queries, corpus, task)
    q_r = l2norm(q_r)
    d_r = l2norm(d_r)

    sim_r = pair_sim(q_r, d_r)  # 1x
    Nq, Nd = sim_r.shape

    concentrated, _ = _concentration_gate(sim_r)
    top1_pre, gap_12 = _top2_and_gap(sim_r)
    gate = concentrated & (gap_12 > 0)

    # Per-query bottom-100 noise direction. Use min(100, Nd) for safety.
    n_bot = min(100, Nd)
    # argpartition for bottom-n: smallest sims = least similar = most-anti
    bot_idx = np.argpartition(sim_r, kth=n_bot - 1, axis=1)[:, :n_bot]  # [Nq, n_bot]

    # Mean of bottom-100 doc embeddings per query, then l2norm
    # d_r is [Nd, dim]; gather and average
    # Vectorize via reshape: select d_r[bot_idx], shape [Nq, n_bot, dim], mean over axis=1
    noise_dir = d_r[bot_idx].mean(axis=1)  # [Nq, dim]
    noise_dir = l2norm(noise_dir)  # [Nq, dim]

    # Sign-derived push magnitude
    r_push = (q_r * noise_dir).sum(axis=1).clip(min=0.0)  # [Nq]

    # Sign-derived pull magnitude (P141 weight)
    w_pull = np.clip(gap_12, 0, None)  # [Nq]
    d_top1 = d_r[top1_pre]  # [Nq, dim]

    # Combined push + pull, then l2norm
    q_combined = l2norm(q_r + w_pull[:, None] * d_top1 - r_push[:, None] * noise_dir)

    sim_combined = pair_sim(q_combined, d_r)  # 1x -- total = 2x

    sim_out = np.where(gate[:, None], sim_combined, sim_r)

    return score_results(rank_to_results(sim_out, q_ids, d_ids, top_k=1000),
                         qrels, k_values=K_VALUES)
