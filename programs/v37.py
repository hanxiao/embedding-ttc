"""
Generation 42 programs.

Steer from gen 41:

  - P107 (22x, +0.0281 avg, +0.0023 min) defended as universal AVG champion.
  - P108 (7x, +0.0279 avg, +0.0021 min) defended as efficiency champion.
  - K-anti-amp axis CLOSED: K=3 collapses, K=320 collapses, K=5..20 plateau.
  - Threshold sweet spot at MAJORITY (50%); supermajority (P112) hurt.
  - P114 K=2048+TM-veto = NEW universal at 2051x but DOMINATED by P107.
    BUT set TWO new per-cell absolute records: nano-NF +0.0106, small-NF
    +0.0076. The TM veto restored SciFact universality at huge K (P111 was
    -0.0075 on nano-Sc, P114 is +0.0021) but COST ArguAna 170bp.
  - Directive: cost_x >= 2 x highest visited (P114 @ 2051x => >= 4102x).

PROGRAMS THIS GEN:

- **P115_p107_TM_agree_when_TM_confident** (parent: P107, hyperparams=1: K=20).
  P107 substrate (concentration AND K=20 anti-amp consensus AND amp) +
  conditional TM-agreement veto: AMP is vetoed by TM-disagreement ONLY when
  TM is itself confident (TM gap_12 = sim_tm(top1) - sim_tm(top2) above the
  PER-CELL median TM gap). When TM is non-confident (gap below median),
  TM disagreement is uninformative noise -- ignore it. The median is an
  embedding-derived sign comparison (gap > median <=> binary sign), not a
  magic number.
  
  Hypothesis: P114 proved a UNCONDITIONAL TM-equality veto kills 170bp on
  ArguAna because TM disagrees with retrieval on many ArguAna queries where
  retrieval is correct AND TM is non-confident (low TM gap, top-1 essentially
  random under TM). Gating the veto on TM-self-confidence should keep the
  SciFact-saving behavior (TM IS confident on canonical claim/false-claim
  pairs) while dropping the ArguAna damage (TM is non-confident on
  pro/con argument pairs). Cost ~24x (1 base R + 1 TM + 20 anti-amp + 1
  final + ~1 amortized per-query gap math). Embodies Principles 1 (gated
  gate; gate-on-gate sign comparison), 4 (TM LoRA used as gated agreement
  signal not as score), 5 (K=20 structural redundancy), 6.

- **P116_p107_K2048_no_TM_veto** (parent: P114, hyperparams=1: K=2048).
  STRICT ABLATION of P114: identical pipeline but DROP the TM-equality
  veto. Combined firing rule reduces to: AMP iff (concentrated AND K=2048
  anti-amp consensus >= 1024). Compares directly against P114 on the same
  per-cell records. Tells us:
    - If P116 holds nano-NF >= +0.0106 / small-NF >= +0.0076 -> the per-cell
      records are pure K-doubling effects, TM veto did NOT add NF signal
      (TM veto was only doing SciFact rescue). High-K alone unlocks NF.
    - If P116 collapses on those cells -> the TM veto was actually
      CONTRIBUTING positive signal to NFCorpus too, not just rescuing
      SciFact. (Less likely given P107 K=20 already had small-NF +0.0050.)
    - On nano-Sc, P116 should regress toward P111's -0.0075 (without the
      TM veto, large K hits the SciFact failure mode). This pinpoints the
      TM veto's CONTRIBUTION as exactly the SciFact-rescue delta.
  
  Cost ~2050x (same as P114 minus the negligible TM gate cost). Hyperparam=1
  (K=2048 fixed, matches P114 for clean comparison). Embodies Principles 1
  (double sign gate: concentration + K-anti-amp), 4 (no LoRA score fusion),
  5 (K=1024/2048 redundancy), 6 (cost where signal lives).

- **P117_dual_lora_anti_amp_consensus_K4096** (HIGH-COST SLOT, parent: P114,
  hyperparams=1: K=4096). Directive: cost_x >= 2 x P114 (2051x) => >= 4102x.

  TWO INDEPENDENT anti-amp consensus gates, ONE per LoRA:
    (a) Retrieval-LoRA K=4096 anti-amp: as in P107 / P114, top-K candidate
        first-sent anchors, count how many keep retrieval_top1 stable.
        retrieval_pass = keep_count_R >= K/2.
    (b) Text-matching-LoRA K=4096 anti-amp: ENTIRELY SEPARATE pipeline.
        Encode q, d under TM-LoRA. Compute TM top-K, TM top-1. For each
        TM-top-K anchor (TM first-sent emb), check if TM_top1 stays.
        TM_pass = keep_count_TM >= K/2.

  AMP fires iff (concentrated AND retrieval_pass AND TM_pass). The TWO
  anti-amp gates are evaluated under DIFFERENT LoRAs on the SAME query --
  each LoRA's anti-amp is its own self-stability check; the cross-LoRA
  agreement is implicit in BOTH passing simultaneously. This embodies
  Principle 4 (each LoRA's verdict is a binary GATE, not a score
  contribution) and Principle 5 (structural redundancy is now K=2048+/4096
  PER LORA, AND the redundancy of TWO LoRAs both confirming).

  Why NOT just K=8192 single-LoRA: gen 41 proved K-axis crashes past 50.
  More retrieval-LoRA anchors at K>>20 = MORE noise on SciFact (P111 -0.0075).
  But TM-LoRA anti-amp is an INDEPENDENT mechanism with its own knee --
  unprobed. If TM-LoRA's K-anti-amp CONVERGES on the same top-1 as
  retrieval (when both are stable across K=4096 anchors), this is the
  strongest possible cross-LoRA agreement signal we can construct without
  crossing into score-fusion territory.

  Per-cell cost: K_eff = min(4096, Nd) per LoRA. Smallest cell (nano-NF
  ~2.7K docs): cost ~ 1 + 2700 + 1 + 2700 + 1 = 5403. Largest cell
  (small-Ar ~8.7K): cost ~ 1 + 4096 + 1 + 4096 + 1 = 8195. Average across
  6 cells: ~6500-7400x, well above 4102 directive. Hyperparam=1 (K=4096
  derived as 2x P114's K=2048 to satisfy doubling directive at the per-LoRA
  scale; threshold = ceil(K/2) majority same as P107). Embodies Principles
  1 (TRIPLE sign gate: concentration + retrieval-anti-amp + TM-anti-amp),
  4 (BOTH LoRAs as binary gates, no score fusion), 5 (per-LoRA K-majority
  redundancy), 6 (cost where signal lives -- per-cell records prove very
  high K extracts real signal; structural redundancy across LoRAs gates
  the SciFact failure mode).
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


# ===========================================================================
# P115 : K=20 anti-amp + TM agreement veto WHEN TM CONFIDENT
# ===========================================================================

_P115_K = 20


@register_program(
    name="P115_p107_TM_agree_when_TM_confident",
    motivation=(
        "P107 substrate (K=20 anti-amp consensus) + conditional TM-equality "
        "veto: TM disagreement vetoes AMP only when TM is itself confident "
        "(TM gap_12 above per-cell median TM gap_12). When TM is "
        "non-confident, TM disagreement is uninformative noise and is "
        "ignored. P114's UNCONDITIONAL TM veto saved SciFact universality "
        "at K=2048 (+0.0021 from P111's -0.0075) but COST ArguAna 170bp -- "
        "TM disagrees with retrieval on many Ar queries where retrieval is "
        "correct AND TM is just non-confident. Conditioning the veto on "
        "TM-self-confidence (sign-gated gate) should preserve the SciFact "
        "rescue (TM IS confident on canonical claim/non-claim pairs) "
        "while dropping the Ar damage (TM non-confident on pro/con). The "
        "per-cell median is an embedding-derived sign threshold (binary: "
        "gap_tm > median <=> 1, else 0), not a magic number. Cost ~24x "
        "(1 base R + 1 TM + 20 anti-amp + 1 final). Hyperparam=1 (K=20 "
        "fixed = P107's value). Embodies Principles 1 (sign-gated gate), "
        "4 (TM as gated binary signal not score), 5 (K=20 redundancy), 6."
    ),
    parent="P107_p102_K20_anti_amp_consensus",
    hyperparams=1,
    generation=42,
)
def p115_p107_tm_agree_when_tm_confident(variant: str, task: str) -> dict:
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
    concentrated, top1_r = _concentration_gate(sim_r)

    # TM-LoRA encodings + per-query TM gap_12
    q_tm, d_tm, _, _ = encode_query_doc(variant, "text-matching", queries, corpus, task)
    q_tm = l2norm(q_tm)
    d_tm = l2norm(d_tm)
    sim_tm = pair_sim(q_tm, d_tm)  # 1x (TM)

    # TM top-1 and gap (top1 - top2)
    top1_tm = np.argmax(sim_tm, axis=1)
    sim_tm_sorted = np.sort(sim_tm, axis=1)[:, ::-1]
    tm_gap = sim_tm_sorted[:, 0] - sim_tm_sorted[:, 1]
    # Embedding-derived sign threshold: per-cell median TM gap
    tm_gap_median = np.median(tm_gap)
    tm_confident = tm_gap > tm_gap_median  # binary sign mask

    # TM agreement (binary, only meaningful when tm_confident)
    tm_agree = (top1_r == top1_tm)

    # Veto rule: AMP is vetoed iff (TM is confident AND TM disagrees)
    # i.e. tm_pass = NOT (tm_confident AND NOT tm_agree)
    #             = (NOT tm_confident) OR tm_agree
    tm_pass = (~tm_confident) | tm_agree

    del q_tm, d_tm, sim_tm, sim_tm_sorted
    gc.collect()

    # K=20 retrieval anti-amp consensus
    K_eff = min(_P115_K, Nd)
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

    threshold = (K_eff // 2) + (K_eff % 2)  # ceil(K/2) majority
    stability_pass = keep_count >= threshold

    do_amp = concentrated & stability_pass & tm_pass

    anchor_final = d_fs[top1_r]
    w_final = (q_r * anchor_final).sum(axis=1).clip(min=0.0)[:, None]
    q_amp_final = l2norm(q_r + w_final * anchor_final)
    sim_amp_final = pair_sim(q_amp_final, d_r)  # 1x

    sim_out = np.where(do_amp[:, None], sim_amp_final, sim_r)
    return score_results(rank_to_results(sim_out, q_ids, d_ids, top_k=1000),
                         qrels, k_values=K_VALUES)


# ===========================================================================
# P116 : ABLATION of P114 -- K=2048 anti-amp WITHOUT TM veto
# ===========================================================================

_P116_K = 2048


@register_program(
    name="P116_p107_K2048_no_TM_veto",
    motivation=(
        "STRICT ABLATION of P114: identical pipeline (K=2048 retrieval "
        "anti-amp consensus on concentration-passing queries) but DROP "
        "the TM-equality veto. Compares directly against P114 to attribute "
        "P114's per-cell records (nano-NF +0.0106, small-NF +0.0076) to "
        "either K-doubling alone or to the TM veto. Three diagnostic "
        "outcomes: (1) P116 keeps NF records but loses SciFact -> K=2048 "
        "alone gave NF lift, TM veto's role was purely SciFact rescue; "
        "(2) P116 loses NF too -> TM veto was contributing NF signal beyond "
        "rescue; (3) P116 holds across the board -> P114 was over-vetoing. "
        "(1) is the most-likely outcome and tells us K-doubling is a "
        "WORTHY mechanism for NF when paired with a SciFact rescue gate. "
        "Cost ~2050x (same as P114 minus negligible TM gate). Hyperparam=1 "
        "(K=2048 fixed, matches P114). Embodies Principles 1 (double sign "
        "gate: concentration + K-anti-amp), 4 (no LoRA score fusion), "
        "5 (K=1024/2048 redundancy), 6 (cost where signal lives)."
    ),
    parent="P114_p107_K2048_TM_lora_agreement_veto",
    hyperparams=1,
    generation=42,
)
def p116_p107_K2048_no_TM_veto(variant: str, task: str) -> dict:
    queries, corpus, qrels = load_mteb_task(task)
    q_r, d_r, q_ids, d_ids = encode_query_doc(variant, "retrieval", queries, corpus, task)
    fs_texts = first_sentence_texts(corpus, d_ids, cap_chars=500)
    d_fs = encode_texts(variant, "retrieval", fs_texts,
                        cache_tag=f"{task}-D-firstsent", role="D")

    q_r = l2norm(q_r)
    d_r = l2norm(d_r)
    d_fs = l2norm(d_fs)

    sim_r = pair_sim(q_r, d_r)
    Nq, Nd = sim_r.shape
    concentrated, top1_r = _concentration_gate(sim_r)

    K_eff = min(_P116_K, Nd)
    topK_idx = np.argpartition(-sim_r, kth=K_eff - 1, axis=1)[:, :K_eff]
    row = np.arange(Nq)[:, None]
    topK_sorted = topK_idx[row, np.argsort(-sim_r[row, topK_idx], axis=1)]

    keep_count = np.zeros(Nq, dtype=np.int32)
    for ki in range(K_eff):
        anchor_k = d_fs[topK_sorted[:, ki]]
        w_k = (q_r * anchor_k).sum(axis=1).clip(min=0.0)[:, None]
        q_amp_k = l2norm(q_r + w_k * anchor_k)
        sim_amp_k = pair_sim(q_amp_k, d_r)
        new_top1_k = np.argmax(sim_amp_k, axis=1)
        keep_count += (new_top1_k == top1_r).astype(np.int32)
        del anchor_k, w_k, q_amp_k, sim_amp_k, new_top1_k
        if (ki + 1) % 64 == 0:
            gc.collect()

    threshold = (K_eff // 2) + (K_eff % 2)
    stability_pass = keep_count >= threshold
    do_amp = concentrated & stability_pass

    anchor_final = d_fs[top1_r]
    w_final = (q_r * anchor_final).sum(axis=1).clip(min=0.0)[:, None]
    q_amp_final = l2norm(q_r + w_final * anchor_final)
    sim_amp_final = pair_sim(q_amp_final, d_r)

    sim_out = np.where(do_amp[:, None], sim_amp_final, sim_r)
    return score_results(rank_to_results(sim_out, q_ids, d_ids, top_k=1000),
                         qrels, k_values=K_VALUES)


# ===========================================================================
# P117 : HIGH-COST SLOT -- DUAL-LoRA K=4096 anti-amp consensus
# ===========================================================================

_P117_K = 4096


@register_program(
    name="P117_dual_lora_anti_amp_consensus_K4096",
    motivation=(
        "HIGH-COST SLOT for gen 42, directive-mandated cost_x >= 2 x P114 "
        "(2051x) => >= 4102x. Two INDEPENDENT anti-amp consensus gates, "
        "ONE per LoRA: (a) Retrieval K=4096 anti-amp: K candidate first-sent "
        "anchors under retrieval LoRA, count how many keep retrieval_top1 "
        "stable. (b) Text-matching K=4096 anti-amp: separate pipeline -- "
        "K TM-top-K candidate first-sent anchors under TM LoRA, count how "
        "many keep TM_top1 stable. AMP fires iff (concentrated AND "
        "retrieval_pass AND TM_pass). Each LoRA is a BINARY anti-amp GATE "
        "(Principle 4: never a score). Both LoRAs INDEPENDENTLY confirming "
        "self-stability across K=2048+ anchors is the strongest cross-LoRA "
        "redundancy signal achievable without score fusion. P107 single-LoRA "
        "K=20 already saturates retrieval anti-amp; pushing retrieval K to "
        "4096 alone would only re-introduce P111's nano-Sc -0.0075 failure. "
        "But TM K=4096 anti-amp is an UNPROBED axis -- TM has its own knee, "
        "and the hypothesis is that on the SciFact false-positive cases "
        "where retrieval anti-amp at K=4096 'agrees' (still keeps the WRONG "
        "top-1 stable), TM anti-amp will DISAGREE because TM's first-sent "
        "anchors point at lexically-different docs. Per-cell cost: K_eff = "
        "min(4096, Nd) per LoRA. Range 5400-8200x per cell, average "
        "~6500-7400x across 6 cells, well above 4102x directive. "
        "Hyperparam=1 (K=4096 fixed = 2x P114's K=2048 to satisfy directive "
        "at the per-LoRA scale; threshold = ceil(K/2) majority same as P107, "
        "P114). Embodies Principles 1 (TRIPLE sign gate), 4 (BOTH LoRAs as "
        "binary gates, no score fusion), 5 (per-LoRA K-majority redundancy "
        "AND across-LoRA double-confirmation), 6 (cost where signal lives -- "
        "P111/P114 per-cell records prove very high K extracts real signal; "
        "dual-LoRA double-gate kills the SciFact failure mode at the source)."
    ),
    parent="P114_p107_K2048_TM_lora_agreement_veto",
    hyperparams=1,
    generation=42,
)
def p117_dual_lora_anti_amp_consensus_K4096(variant: str, task: str) -> dict:
    queries, corpus, qrels = load_mteb_task(task)

    # === Retrieval LoRA ===
    q_r, d_r, q_ids, d_ids = encode_query_doc(variant, "retrieval", queries, corpus, task)
    fs_texts = first_sentence_texts(corpus, d_ids, cap_chars=500)
    d_fs_r = encode_texts(variant, "retrieval", fs_texts,
                          cache_tag=f"{task}-D-firstsent", role="D")
    q_r = l2norm(q_r)
    d_r = l2norm(d_r)
    d_fs_r = l2norm(d_fs_r)

    sim_r = pair_sim(q_r, d_r)  # 1x
    Nq, Nd = sim_r.shape
    concentrated, top1_r = _concentration_gate(sim_r)

    K_eff = min(_P117_K, Nd)
    threshold = (K_eff // 2) + (K_eff % 2)  # ceil(K/2) majority

    # --- Retrieval anti-amp consensus ---
    topK_idx_r = np.argpartition(-sim_r, kth=K_eff - 1, axis=1)[:, :K_eff]
    row = np.arange(Nq)[:, None]
    topK_sorted_r = topK_idx_r[row, np.argsort(-sim_r[row, topK_idx_r], axis=1)]

    keep_count_r = np.zeros(Nq, dtype=np.int32)
    for ki in range(K_eff):
        anchor_k = d_fs_r[topK_sorted_r[:, ki]]
        w_k = (q_r * anchor_k).sum(axis=1).clip(min=0.0)[:, None]
        q_amp_k = l2norm(q_r + w_k * anchor_k)
        sim_amp_k = pair_sim(q_amp_k, d_r)
        new_top1_k = np.argmax(sim_amp_k, axis=1)
        keep_count_r += (new_top1_k == top1_r).astype(np.int32)
        del anchor_k, w_k, q_amp_k, sim_amp_k, new_top1_k
        if (ki + 1) % 64 == 0:
            gc.collect()

    retrieval_pass = keep_count_r >= threshold
    del topK_idx_r, topK_sorted_r, keep_count_r
    gc.collect()

    # === TM LoRA (separate anti-amp pipeline) ===
    q_tm, d_tm, _, _ = encode_query_doc(variant, "text-matching", queries, corpus, task)
    d_fs_tm = encode_texts(variant, "text-matching", fs_texts,
                           cache_tag=f"{task}-D-firstsent-tm", role="D")
    q_tm = l2norm(q_tm)
    d_tm = l2norm(d_tm)
    d_fs_tm = l2norm(d_fs_tm)

    sim_tm = pair_sim(q_tm, d_tm)  # 1x (TM)
    top1_tm = np.argmax(sim_tm, axis=1)

    K_eff_tm = min(_P117_K, Nd)  # same K
    threshold_tm = (K_eff_tm // 2) + (K_eff_tm % 2)
    topK_idx_tm = np.argpartition(-sim_tm, kth=K_eff_tm - 1, axis=1)[:, :K_eff_tm]
    topK_sorted_tm = topK_idx_tm[row, np.argsort(-sim_tm[row, topK_idx_tm], axis=1)]

    keep_count_tm = np.zeros(Nq, dtype=np.int32)
    for ki in range(K_eff_tm):
        anchor_k = d_fs_tm[topK_sorted_tm[:, ki]]
        w_k = (q_tm * anchor_k).sum(axis=1).clip(min=0.0)[:, None]
        q_amp_k = l2norm(q_tm + w_k * anchor_k)
        sim_amp_k = pair_sim(q_amp_k, d_tm)
        new_top1_k = np.argmax(sim_amp_k, axis=1)
        keep_count_tm += (new_top1_k == top1_tm).astype(np.int32)
        del anchor_k, w_k, q_amp_k, sim_amp_k, new_top1_k
        if (ki + 1) % 64 == 0:
            gc.collect()

    tm_pass = keep_count_tm >= threshold_tm
    del q_tm, d_tm, d_fs_tm, sim_tm, topK_idx_tm, topK_sorted_tm, keep_count_tm
    gc.collect()

    do_amp = concentrated & retrieval_pass & tm_pass

    # Final amp using retrieval LoRA canonical first-sent of retrieval_top1
    anchor_final = d_fs_r[top1_r]
    w_final = (q_r * anchor_final).sum(axis=1).clip(min=0.0)[:, None]
    q_amp_final = l2norm(q_r + w_final * anchor_final)
    sim_amp_final = pair_sim(q_amp_final, d_r)  # 1x

    sim_out = np.where(do_amp[:, None], sim_amp_final, sim_r)
    return score_results(rank_to_results(sim_out, q_ids, d_ids, top_k=1000),
                         qrels, k_values=K_VALUES)
