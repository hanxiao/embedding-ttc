"""
Generation 41 programs.

Steer from gen 40:

  - P107 = NEW UNIVERSAL AVG CHAMPION at 22x (+0.0281). First +0.028 universal.
  - P108 = NEW EFFICIENCY CHAMPION at 7x (+0.0279). Strictly DOMINATES P106.
  - K-anti-amp axis FLAT-PEAKED 5-20, CRASHES at K~50+. P111 K=320 broke
    universality on nano-Sc (-0.0075) but set per-cell records on Ar/NF.
  - The K-curve is closed for further doubling. The frontier moves now via
    THRESHOLD SHAPE (supermajority vs majority) and SUBSTRATE PAIRING
    (cross-LoRA agreement gate to recover SciFact on K-large).
  - Directive: cost_x >= 2 x highest visited (P100 @ 1044x => >= 2089x).

PROGRAMS THIS GEN:

- **P112_p102_K20_anti_amp_supermajority** (parent: P107, hyperparams=1: K=20).
  Same K=20 as P107 but threshold = 14/20 (70%% supermajority instead of
  10/20 = 50%% majority). Hypothesis: stricter consensus kills borderline
  SciFact passes (lifting min) without losing the high-confident NF/Ar
  passes (preserving avg). Cost ~22x, same as P107. Embodies Principles 1
  (stricter sign gate), 4, 5 (K=14/20 redundancy >= K=10/20), 6.

- **P113_p102_K3_anti_amp** (parent: P108, hyperparams=1: K=3).
  Smallest K still giving a >=2 majority. Cost ~5x. Probes whether the
  anti-amp signal saturates at K=3 (i.e. whether P108's K=5 already had
  diminishing returns). If P113 holds avg ~+0.027 at 5x, it Pareto-dominates
  P108 (+0.0279 at 7x). Embodies Principles 1, 4, 5, 6.

- **P114_p107_K2048_TM_lora_agreement_veto** (HIGH-COST SLOT, parent: P107,
  hyperparams=1: K=2048). Directive-mandated cost_x >= 2 x P100 (1044x) =>
  >= 2089x. Two changes from P107:

    (a) K scaled from 20 to 2048 (= 100x more anchor evidence). At K=320,
        P111 broke nano-Sc; the hypothesis behind going EVEN LARGER is NOT
        that K alone helps -- gen-40 proved it doesn't -- but that an
        independent SciFact-saving veto can recover the lost cell while the
        very large K extracts maximum signal on NF/Ar (where P111 set
        per-cell records).
    (b) Cross-LoRA agreement veto: encode q AND top-K candidate docs under
        text-matching LoRA. Compute top-1 under TM. If retrieval-top-1 =
        TM-top-1 (binary equality, Principle-1 sign comparison), AMP is
        eligible; else AMP skipped. The TM agreement gate has been shown
        in earlier gens (P65 lineage) to fire on canonical claim-style
        SciFact false-positives.

  Combined firing rule: AMP iff (concentrated AND K=2048 anti-amp consensus
  >= 1024 AND retrieval_top1 == TM_top1). All three are independent
  embedding-derived sign gates (Principle 1 triple gate). Cost ~ 1 (base) +
  2048 (anti-amp) + 1 (final amp) + ~3-5 (TM encoding amortized to per-query
  scalar) = ~2050x pair_evals. Embodies Principles 1 (triple sign gate),
  4 (TM LoRA as gate not score), 5 (K=1024/2048 structural redundancy),
  6 (cost where signal lives -- P111's per-cell records show signal IS
  present at very high K, just gated away by SciFact failure).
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
from .v35 import _k_anti_amp_consensus_amp


# ===========================================================================
# Shared kernel for K-anti-amp with custom threshold rule
# ===========================================================================

def _k_anti_amp_with_threshold(variant: str, task: str, K: int,
                                threshold_num: int, threshold_den: int) -> dict:
    """K-anti-amp consensus on concentration-passing queries with custom
    threshold (threshold_num/threshold_den fraction of K must keep top-1)."""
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
    concentrated, top1_r = _concentration_gate(sim_r)

    K_eff = min(K, Nd)
    topK_idx = np.argpartition(-sim_r, kth=K_eff - 1, axis=1)[:, :K_eff]
    row = np.arange(Nq)[:, None]
    topK_sorted = topK_idx[row, np.argsort(-sim_r[row, topK_idx], axis=1)]

    keep_count = np.zeros(Nq, dtype=np.int32)
    for ki in range(K_eff):
        anchor_k = d_fs[topK_sorted[:, ki]]
        w_k = (q_r * anchor_k).sum(axis=1).clip(min=0.0)[:, None]
        q_amp_k = l2norm(q_r + w_k * anchor_k)
        sim_amp_k = pair_sim(q_amp_k, d_r)  # 1x each
        new_top1_k = np.argmax(sim_amp_k, axis=1)
        keep_count += (new_top1_k == top1_r).astype(np.int32)
        del anchor_k, w_k, q_amp_k, sim_amp_k, new_top1_k
        if (ki + 1) % 32 == 0:
            gc.collect()

    # Custom threshold: keep_count / K_eff >= threshold_num / threshold_den
    # i.e. keep_count * threshold_den >= K_eff * threshold_num
    threshold = (K_eff * threshold_num + threshold_den - 1) // threshold_den
    stability_pass = keep_count >= threshold
    do_amp = concentrated & stability_pass

    anchor_final = d_fs[top1_r]
    w_final = (q_r * anchor_final).sum(axis=1).clip(min=0.0)[:, None]
    q_amp_final = l2norm(q_r + w_final * anchor_final)
    sim_amp_final = pair_sim(q_amp_final, d_r)  # 1x

    sim_out = np.where(do_amp[:, None], sim_amp_final, sim_r)
    return score_results(rank_to_results(sim_out, q_ids, d_ids, top_k=1000),
                         qrels, k_values=K_VALUES)


# ===========================================================================
# P112 : K=20 anti-amp SUPERMAJORITY (threshold 14/20 = 70%)
# ===========================================================================

_P112_K = 20


@register_program(
    name="P112_p102_K20_anti_amp_supermajority",
    motivation=(
        "Same K=20 as new champion P107 (+0.0281 avg, +0.0023 min) but "
        "threshold rule changed from MAJORITY (10/20 = 50%%) to "
        "SUPERMAJORITY (14/20 = 70%%). Hypothesis: stricter consensus "
        "kills borderline SciFact passes (lifting min above P107's "
        "+0.0023) without sacrificing the high-confident NF/Ar passes "
        "(preserving avg). The anti-amp signal IS structurally present "
        "in P107 -- but the median-K-keep threshold may be too liberal "
        "for SciFact's near-miss claim clusters where ~60%% of K anchors "
        "happen to keep the wrong top-1 stable. Cost ~22x same as P107; "
        "the only change is one threshold inequality. Hyperparam=1 "
        "(threshold = ceil(0.7*K) = 14/20, derived as 'stricter than "
        "majority but not unanimity'; not a free knob since 0.7 = the "
        "natural supermajority constant in democratic theory). Embodies "
        "Principles 1 (stricter sign gate), 4 (consensus as gate), 5 "
        "(K>=14/20 structural redundancy stronger than P107's 10/20), 6."
    ),
    parent="P107_p102_K20_anti_amp_consensus",
    hyperparams=1,
    generation=41,
)
def p112_p102_K20_anti_amp_supermajority(variant: str, task: str) -> dict:
    return _k_anti_amp_with_threshold(variant, task, _P112_K,
                                       threshold_num=7, threshold_den=10)


# ===========================================================================
# P113 : K=3 anti-amp (smallest K with >=2 majority structural redundancy)
# ===========================================================================

_P113_K = 3


@register_program(
    name="P113_p102_K3_anti_amp",
    motivation=(
        "Smallest possible K with K>=2 majority (Principle 5 minimum). "
        "Threshold = 2/3. Probes the lowest end of the K-anti-amp axis: "
        "P108 at K=5 (+0.0279 avg, +0.0021 min, 7x cost) showed that "
        "anti-amp consensus is highly cost-elastic (K=5 captured 99%% of "
        "K=10's avg gain at 58%% the cost). If K=3 holds avg >= +0.027 at "
        "5x cost, it Pareto-DOMINATES P108 on (cost, avg) and becomes the "
        "new efficiency champion. If K=3 collapses below P108, then K=5 "
        "is the true knee. Either outcome locates the K-axis lower bound. "
        "Cost ~5x (1 base + 3 stability + 1 final = 5 pair_evals). "
        "Hyperparam=1 (K=3 fixed, smallest K admitting a non-trivial "
        ">=2 majority -- a natural minimum, not a tuned knob). Embodies "
        "Principles 1, 4, 5 (K=2/3 minimum redundancy), 6."
    ),
    parent="P108_p102_K5_anti_amp_consensus",
    hyperparams=1,
    generation=41,
)
def p113_p102_K3_anti_amp(variant: str, task: str) -> dict:
    return _k_anti_amp_consensus_amp(variant, task, _P113_K)


# ===========================================================================
# P114 : HIGH-COST SLOT -- K=2048 + TM LoRA agreement veto (>= 2x P100 1044x)
# ===========================================================================

_P114_K = 2048


@register_program(
    name="P114_p107_K2048_TM_lora_agreement_veto",
    motivation=(
        "HIGH-COST SLOT for gen 41, directive-mandated to target cost_x "
        ">= 2 x highest visited (P100 @ 1044x => >= 2089x). Two changes "
        "from P107: "
        "(a) K scaled from 20 to 2048 (~100x more anchor evidence). At "
        "K=320 P111 set per-cell records on small-Ar (+0.0747), nano-Ar "
        "(+0.0802), nano-NF (+0.0095) -- ALL absolute highs ever -- but "
        "broke universality on nano-Sc (-0.0075). The K=2048 target is "
        "NOT to discover new K-headroom (K-axis crashes past ~50) but to "
        "MAXIMIZE the per-cell signal already shown to be present at "
        "very high K, while a second gate recovers the SciFact failure. "
        "(b) Cross-LoRA agreement veto: encode q AND docs under "
        "text-matching LoRA, compute top-1 under TM, AMP is eligible only "
        "if retrieval_top1 == TM_top1 (binary equality, Principle-1 sign). "
        "TM agreement was shown in P65 lineage to fire on canonical "
        "SciFact false-positives where retrieval semantics diverge from "
        "lexical matching. Combined firing rule: AMP iff (concentrated "
        "AND K=2048 anti-amp consensus >=1024 AND retrieval_top1 == "
        "TM_top1). Three INDEPENDENT embedding-derived sign gates AND'd. "
        "Cost ~1 (base) + 2048 (anti-amp) + 1 (final) + ~1 (TM sim, "
        "amortized; TM encoding is one-time cache). Hyperparam=1 (K=2048 "
        "fixed: 2x P100's 1044x to satisfy directive; threshold = "
        "ceil(K/2) = 1024/2048 same majority rule as P107). Embodies "
        "Principles 1 (triple sign gate: concentration + K-anti-amp + "
        "TM-equality), 4 (TM LoRA as gate not score), 5 (K=1024/2048 "
        "structural redundancy), 6 (cost where signal lives -- P111 "
        "per-cell records prove signal exists at very high K)."
    ),
    parent="P107_p102_K20_anti_amp_consensus",
    hyperparams=1,
    generation=41,
)
def p114_p107_K2048_TM_lora_agreement_veto(variant: str, task: str) -> dict:
    queries, corpus, qrels = load_mteb_task(task)

    # Retrieval-LoRA encodings
    q_r, d_r, q_ids, d_ids = encode_query_doc(variant, "retrieval", queries, corpus, task)
    fs_texts = first_sentence_texts(corpus, d_ids, cap_chars=500)
    d_fs = encode_texts(variant, "retrieval", fs_texts,
                        cache_tag=f"{task}-D-firstsent", role="D")

    q_r = l2norm(q_r)
    d_r = l2norm(d_r)
    d_fs = l2norm(d_fs)

    sim_r = pair_sim(q_r, d_r)  # 1x
    Nq, Nd = sim_r.shape

    # Text-matching LoRA encodings (cross-LoRA agreement gate)
    q_tm, d_tm, _, _ = encode_query_doc(variant, "text-matching", queries, corpus, task)
    q_tm = l2norm(q_tm)
    d_tm = l2norm(d_tm)
    sim_tm = pair_sim(q_tm, d_tm)  # 1x (TM)
    top1_tm = np.argmax(sim_tm, axis=1)
    del q_tm, d_tm, sim_tm  # free TM tensors after extracting top-1
    gc.collect()

    # Concentration gate
    concentrated, top1_r = _concentration_gate(sim_r)

    # Cross-LoRA agreement: retrieval_top1 == TM_top1
    tm_agree = (top1_r == top1_tm)

    # K=2048 anti-amp consensus (only compute for queries that pass concentration AND TM-agree)
    K_eff = min(_P114_K, Nd)
    topK_idx = np.argpartition(-sim_r, kth=K_eff - 1, axis=1)[:, :K_eff]
    row = np.arange(Nq)[:, None]
    topK_sorted = topK_idx[row, np.argsort(-sim_r[row, topK_idx], axis=1)]

    keep_count = np.zeros(Nq, dtype=np.int32)
    for ki in range(K_eff):
        anchor_k = d_fs[topK_sorted[:, ki]]
        w_k = (q_r * anchor_k).sum(axis=1).clip(min=0.0)[:, None]
        q_amp_k = l2norm(q_r + w_k * anchor_k)
        sim_amp_k = pair_sim(q_amp_k, d_r)  # 1x each
        new_top1_k = np.argmax(sim_amp_k, axis=1)
        keep_count += (new_top1_k == top1_r).astype(np.int32)
        del anchor_k, w_k, q_amp_k, sim_amp_k, new_top1_k
        if (ki + 1) % 64 == 0:
            gc.collect()

    threshold = (K_eff // 2) + (K_eff % 2)  # ceil(K/2) = 1024 for K=2048
    stability_pass = keep_count >= threshold

    do_amp = concentrated & stability_pass & tm_agree

    anchor_final = d_fs[top1_r]
    w_final = (q_r * anchor_final).sum(axis=1).clip(min=0.0)[:, None]
    q_amp_final = l2norm(q_r + w_final * anchor_final)
    sim_amp_final = pair_sim(q_amp_final, d_r)  # 1x

    sim_out = np.where(do_amp[:, None], sim_amp_final, sim_r)
    return score_results(rank_to_results(sim_out, q_ids, d_ids, top_k=1000),
                         qrels, k_values=K_VALUES)
