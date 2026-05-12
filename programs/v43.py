"""
Generation 48 programs.

Steer from gen 47 (P107 +0.0281 universal AVG champion still defended;
weight-rule axis closed; cross-LoRA pure-gate axis on K=20 substrate
closed via P132; HIGH-COST P133 dual-LoRA quad-anchor REPLICATION
COMPLETED with: small-NF +0.0002 / small-Ar +0.0624 / small-Sc +0.0058
/ nano-NF +0.0059 / nano-Ar +0.0802 (TIES all-time record) / nano-Sc
-0.0013 → NOT universal):

  - P133 outcome confirms gen-47 hypothesis qualitatively:
    nano-Sc -0.0118 (P130, 1 LoRA AND) → -0.0013 (P133, 2 LoRA AND).
    Adding the TM-LoRA quad-anchor anti-amp DID kill 90% of the nano-Sc
    bleed — but at the cost of small-NF dropping from +0.0045 (P130) to
    +0.0002 (P133). The 8-fold AND is too restrictive on small-NF where
    the two LoRAs disagree on multiple anchors. STRUCTURAL DIAGNOSIS:
    AND-composition of N independent gates filters MULTIPLICATIVELY;
    for queries where the LoRAs partially disagree (e.g. small-NF), the
    pass rate collapses to near-zero. Universal break is now caused by
    the OPPOSITE failure mode of P130's: P130 failed nano-Sc by
    over-amping; P133 fails small-NF by under-amping (almost-no-amp,
    deltal=+0.0002 means almost no queries trigger amp on small-NF).

  - The mechanism axis "cross-LoRA AGREEMENT as gate" is sound (P132
    showed ZERO regression on min vs P107 even at K=20 substrate; P133
    showed it DID rescue nano-Sc from -0.0118 to -0.0013 at K=corpus
    substrate). The failure is the COMPOSITION RULE (strict AND),
    NOT the cross-LoRA gate itself.

  - HIGH-COST DIRECTIVE: highest cost ever visited = P133 69395x
    (ArguAna). Gen-48 must target >= 138790x. Per gen-47 contingency:
    propose 3-LoRA replication (~104k cost) or 4-LoRA replication
    (~138.8k cost = literal 2x). Embracing 2x literal: P135 uses 4
    LoRAs (retrieval + text-matching + classification + clustering),
    each with quad-anchor K=corpus anti-amp = 16 binary anti-amp banks
    total. Replaces P133's strict AND with parameter-free MAJORITY rule
    (require >= 9 of 16 banks pass — majority of 16). The majority rule
    is structurally derived from N=16 (no hyperparam). This composes
    cross-LoRA agreement as a CONSENSUS not a unanimous-AND, exploiting
    the fact that Principle 4 says "use as gate not as score" — but
    doesn't mandate AND-composition specifically.

PROGRAMS THIS GEN:

- **P134_p133_majority_of_8_gates** (parent: P133, hyperparams=1: K=corpus_max).
  Same encoding cost as P133 (~69395x ArguAna), but replaces strict
  8-AND with parameter-free majority-of-8 (require >= 5 of 8 anti-amp
  banks pass). Low-risk diversification: tests whether relaxing the
  composition rule (without changing the substrate) restores small-NF
  amp signal while preserving nano-Sc protection. Embodies Principles
  1 (concentration + majority gate), 2 (4 anchor types), 4 (cross-LoRA
  agreement as majority not AND), 5 (TWO redundancy axes).

- **P135_4LoRA_quad_anchor_majority_of_16** (HIGH-COST SLOT, parent:
  P133, hyperparams=1: K=corpus_max). 4 LoRAs (retrieval + text-matching
  + classification + clustering) each with quad-anchor K=corpus anti-amp
  consensus = 16 binary anti-amp banks. AMP fires iff (concentration_R
  AND >= 9 of 16 banks pass — parameter-free majority of 16). Per-cell
  cost on ArguAna: ~4 * 34698 = 138792x = 2x P133 = directive met.
  Wall ~75 min/full-set; cron resume handles overrun. Hypothesis: 4-LoRA
  consensus majority extracts a stronger structural agreement signal
  while remaining permissive enough on cells where individual LoRAs
  disagree (small-NF). Embodies Principles 1 (NINE+ sign gates), 2
  (4 anchor types enumerated), 4 (cross-LoRA AGREEMENT as majority,
  not score fusion), 5 (TWO redundancy axes — anchor + LoRA), 6 (cost
  where signal lives — the structural ceiling of K-axis × LoRA-axis).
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
    first_n_sentence_texts,
    K_VALUES,
)
from .v34 import _concentration_gate
from .v25 import _doc_chunk_texts
from .v41 import _encode_4_anchor_banks
from .v42 import _encode_4_anchor_banks_TM, _quad_anchor_consensus, _P133_K


# ===========================================================================
# Helper: encode 4-anchor banks under an arbitrary LoRA (CL or CF).
# ===========================================================================

def _encode_4_anchor_banks_lora(variant: str, task: str, corpus, d_ids, lora: str):
    """Same as _encode_4_anchor_banks but under arbitrary LoRA (classification/clustering).

    cache_tag suffix uses LoRA short code so caches don't collide between LoRAs.
    """
    short = {"classification": "CF", "clustering": "CL", "text-matching": "TM",
             "retrieval": "R"}[lora]
    fs1_texts = first_sentence_texts(corpus, d_ids, cap_chars=500)
    fs2_texts = first_n_sentence_texts(corpus, d_ids, n_sents=2, cap_chars=1000)
    fs3_texts = first_n_sentence_texts(corpus, d_ids, n_sents=3, cap_chars=1500)
    d_fs1 = encode_texts(variant, lora, fs1_texts,
                         cache_tag=f"{task}-D-firstsent-{short}", role="D")
    d_fs2 = encode_texts(variant, lora, fs2_texts,
                         cache_tag=f"{task}-D-firsttwo-{short}", role="D")
    d_fs3 = encode_texts(variant, lora, fs3_texts,
                         cache_tag=f"{task}-D-firstthree-{short}", role="D")
    chunk_texts = _doc_chunk_texts(corpus, d_ids, n_chunks=4, cap_chars=800)
    d_chunks = []
    for ci in range(4):
        d_ci = encode_texts(variant, lora, chunk_texts[ci],
                            cache_tag=f"{task}-D-chunk{ci+1}of4-{short}", role="D")
        d_chunks.append(l2norm(d_ci))
    d_centroid = l2norm(np.mean(np.stack(d_chunks, axis=0), axis=0))
    del d_chunks
    gc.collect()
    return l2norm(d_fs1), l2norm(d_fs2), l2norm(d_fs3), d_centroid


def _quad_anchor_banks_pass_list(q_e, d_e, anchor_banks, top1_r, sim_e):
    """Return list of 4 boolean Nq arrays — one per anchor bank's anti-amp pass.

    Splits _quad_anchor_consensus's inner loop so callers can custom-compose.
    """
    Nq, Nd = sim_e.shape
    K_eff = min(_P133_K, Nd)
    threshold = (K_eff // 2) + (K_eff % 2)
    topK_idx = np.argpartition(-sim_e, kth=K_eff - 1, axis=1)[:, :K_eff]
    row = np.arange(Nq)[:, None]
    topK_sorted = topK_idx[row, np.argsort(-sim_e[row, topK_idx], axis=1)]

    bank_pass_list = []
    for d_bank in anchor_banks:
        keep_count = np.zeros(Nq, dtype=np.int32)
        for ki in range(K_eff):
            anchor_k = d_bank[topK_sorted[:, ki]]
            w_k = (q_e * anchor_k).sum(axis=1).clip(min=0.0)[:, None]
            q_amp_k = l2norm(q_e + w_k * anchor_k)
            sim_amp_k = pair_sim(q_amp_k, d_e)  # 1x per inner iter
            new_top1_k = np.argmax(sim_amp_k, axis=1)
            keep_count += (new_top1_k == top1_r).astype(np.int32)
            del anchor_k, w_k, q_amp_k, sim_amp_k, new_top1_k
            if (ki + 1) % 64 == 0:
                gc.collect()
        bank_pass_list.append(keep_count >= threshold)
        del keep_count
        gc.collect()
    return bank_pass_list


# ===========================================================================
# P134 : P133 substrate, AND-of-8 relaxed to MAJORITY-OF-8 anti-amp banks
# ===========================================================================


@register_program(
    name="P134_p133_majority_of_8_gates",
    motivation=(
        "Same encoding cost as P133 (~69395x ArguAna), but replaces "
        "strict 8-AND with parameter-free MAJORITY-OF-8 (require >= 5 "
        "of 8 anti-amp banks pass — 4 retrieval + 4 TM). Diagnoses "
        "P133 small-NF +0.0002 collapse: AND of 8 partially-disagreeing "
        "gates filters MULTIPLICATIVELY, leaving near-zero amps on "
        "cells where the two LoRAs disagree (NF). MAJORITY rule allows "
        "3 banks to dissent while still enforcing structural cross-"
        "LoRA agreement. Hypothesis: small-NF lift restored toward "
        "P130's +0.0045 (or P107's +0.0050) while nano-Sc stays "
        "non-negative (some bleed-through queries that pass under "
        "majority-of-8 may now mildly hurt nano-Sc but the rule keeps "
        ">=5/8 agreement which still kills the worst false-positives). "
        "Hyperparam=1 (K=corpus_max). Embodies Principles 1 "
        "(concentration + majority sign gate), 2 (4 anchor types), 4 "
        "(cross-LoRA agreement as MAJORITY not AND), 5 (TWO redundancy "
        "axes — anchor + LoRA), 6."
    ),
    parent="P133_p130_with_TM_quad_anchor_replication",
    hyperparams=1,
    generation=48,
)
def p134_p133_majority_of_8_gates(variant: str, task: str) -> dict:
    queries, corpus, qrels = load_mteb_task(task)
    q_r, d_r, q_ids, d_ids = encode_query_doc(variant, "retrieval", queries, corpus, task)
    q_m, d_m, _, _ = encode_query_doc(variant, "text-matching", queries, corpus, task)

    # Reuse cached banks from P133.
    d_fs1_R, d_fs2_R, d_fs3_R, d_cent_R = _encode_4_anchor_banks(variant, task, corpus, d_ids)
    d_fs1_M, d_fs2_M, d_fs3_M, d_cent_M = _encode_4_anchor_banks_TM(variant, task, corpus, d_ids)

    q_r = l2norm(q_r); d_r = l2norm(d_r)
    q_m = l2norm(q_m); d_m = l2norm(d_m)

    sim_r = pair_sim(q_r, d_r)  # 1x
    sim_m = pair_sim(q_m, d_m)  # 1x
    Nq, Nd = sim_r.shape
    concentrated, top1_r = _concentration_gate(sim_r)

    # 4 retrieval-LoRA bank passes.
    R_passes = _quad_anchor_banks_pass_list(
        q_r, d_r, [d_fs1_R, d_fs2_R, d_fs3_R, d_cent_R], top1_r, sim_r,
    )
    # 4 TM-LoRA bank passes (test SAME retrieval top1_r — cross-LoRA agreement).
    M_passes = _quad_anchor_banks_pass_list(
        q_m, d_m, [d_fs1_M, d_fs2_M, d_fs3_M, d_cent_M], top1_r, sim_m,
    )

    # Stack and majority-vote: require >= ceil(8/2) = 4? No — majority of 8
    # = strictly more than half = >= 5. Use ceil((8+1)/2) = 5 to match the
    # convention "majority" used in P107 K-anti-amp (>= ceil(K/2) is half;
    # majority is ceil((K+1)/2)). Per convention in this codebase: P107/P132
    # use threshold = (K // 2) + (K % 2) = ceil(K/2). For K=8 that gives 4
    # which is HALF, not majority. To be parameter-free AND strictly majority
    # we use >= 5 = ceil(8/2) + 1 when K is even = (K // 2) + 1. We adopt
    # parameter-free rule: threshold = floor(N/2) + 1 = strict majority.
    all_passes = np.stack(R_passes + M_passes, axis=0)  # [8, Nq] bool
    num_pass = all_passes.sum(axis=0).astype(np.int32)
    N_banks = all_passes.shape[0]
    majority_threshold = (N_banks // 2) + 1  # = 5 for N_banks=8
    majority_pass = num_pass >= majority_threshold

    do_amp = concentrated & majority_pass

    anchor_final = d_fs1_R[top1_r]
    w_final = (q_r * anchor_final).sum(axis=1).clip(min=0.0)[:, None]
    q_amp_final = l2norm(q_r + w_final * anchor_final)
    sim_amp_final = pair_sim(q_amp_final, d_r)  # 1x

    sim_out = np.where(do_amp[:, None], sim_amp_final, sim_r)
    return score_results(rank_to_results(sim_out, q_ids, d_ids, top_k=1000),
                         qrels, k_values=K_VALUES)


# ===========================================================================
# P135 : HIGH-COST SLOT — 4 LoRAs (R + TM + CF + CL) quad-anchor anti-amp
#        Per-cell cost on ArguAna ~ 4 * 34698 = 138792x  (>= 2 * P133 SATISFIED)
# ===========================================================================


@register_program(
    name="P135_4LoRA_quad_anchor_majority_of_16",
    motivation=(
        "HIGH-COST SLOT for gen 48. 4 LoRAs (retrieval + text-matching + "
        "classification + clustering) each with quad-anchor K=corpus "
        "anti-amp consensus = 16 binary anti-amp banks total. AMP fires "
        "iff (concentration_R AND >= 9 of 16 banks pass — parameter-"
        "free strict majority of 16). Per-cell cost on ArguAna ~ 4 * "
        "34698 = 138792x = 2x P133 = directive met (>= 138790x). Wall "
        "~75 min/full-set; cron resume handles overrun. Hypothesis: "
        "4-LoRA structural consensus extracts the strongest agreement "
        "signal yet probed; majority composition (vs P133's strict AND) "
        "remains permissive on cells where individual LoRAs partially "
        "disagree (small-NF — the LoRAs encode NF queries with "
        "different topical priors). Embodies Principles 1 (DOZEN+ "
        "sign gates), 2 (4 anchor types enumerated), 4 (cross-LoRA "
        "AGREEMENT as MAJORITY, never as score fusion), 5 (TWO "
        "redundancy axes: anchor + LoRA), 6 (cost where signal lives — "
        "the structural ceiling of K-axis × full-LoRA-axis)."
    ),
    parent="P133_p130_with_TM_quad_anchor_replication",
    hyperparams=1,
    generation=48,
)
def p135_4lora_quad_anchor_majority_of_16(variant: str, task: str) -> dict:
    queries, corpus, qrels = load_mteb_task(task)
    q_r, d_r, q_ids, d_ids = encode_query_doc(variant, "retrieval", queries, corpus, task)
    q_m, d_m, _, _ = encode_query_doc(variant, "text-matching", queries, corpus, task)
    q_cf, d_cf, _, _ = encode_query_doc(variant, "classification", queries, corpus, task)
    q_cl, d_cl, _, _ = encode_query_doc(variant, "clustering", queries, corpus, task)

    # 4 LoRAs * 4 anchor types = 16 anchor banks.
    d_fs1_R, d_fs2_R, d_fs3_R, d_cent_R = _encode_4_anchor_banks(variant, task, corpus, d_ids)
    d_fs1_M, d_fs2_M, d_fs3_M, d_cent_M = _encode_4_anchor_banks_TM(variant, task, corpus, d_ids)
    d_fs1_CF, d_fs2_CF, d_fs3_CF, d_cent_CF = _encode_4_anchor_banks_lora(
        variant, task, corpus, d_ids, "classification"
    )
    d_fs1_CL, d_fs2_CL, d_fs3_CL, d_cent_CL = _encode_4_anchor_banks_lora(
        variant, task, corpus, d_ids, "clustering"
    )

    q_r = l2norm(q_r); d_r = l2norm(d_r)
    q_m = l2norm(q_m); d_m = l2norm(d_m)
    q_cf = l2norm(q_cf); d_cf = l2norm(d_cf)
    q_cl = l2norm(q_cl); d_cl = l2norm(d_cl)

    sim_r = pair_sim(q_r, d_r)  # 1x
    sim_m = pair_sim(q_m, d_m)  # 1x
    sim_cf = pair_sim(q_cf, d_cf)  # 1x
    sim_cl = pair_sim(q_cl, d_cl)  # 1x
    Nq, Nd = sim_r.shape
    concentrated, top1_r = _concentration_gate(sim_r)

    # Run quad-anchor anti-amp under each LoRA, all targeting retrieval top1_r.
    R_passes = _quad_anchor_banks_pass_list(
        q_r, d_r, [d_fs1_R, d_fs2_R, d_fs3_R, d_cent_R], top1_r, sim_r,
    )
    del sim_r
    gc.collect()
    M_passes = _quad_anchor_banks_pass_list(
        q_m, d_m, [d_fs1_M, d_fs2_M, d_fs3_M, d_cent_M], top1_r, sim_m,
    )
    del sim_m, q_m, d_m, d_fs1_M, d_fs2_M, d_fs3_M, d_cent_M
    gc.collect()
    CF_passes = _quad_anchor_banks_pass_list(
        q_cf, d_cf, [d_fs1_CF, d_fs2_CF, d_fs3_CF, d_cent_CF], top1_r, sim_cf,
    )
    del sim_cf, q_cf, d_cf, d_fs1_CF, d_fs2_CF, d_fs3_CF, d_cent_CF
    gc.collect()
    CL_passes = _quad_anchor_banks_pass_list(
        q_cl, d_cl, [d_fs1_CL, d_fs2_CL, d_fs3_CL, d_cent_CL], top1_r, sim_cl,
    )
    del sim_cl, q_cl, d_cl, d_fs1_CL, d_fs2_CL, d_fs3_CL, d_cent_CL
    gc.collect()

    all_passes = np.stack(R_passes + M_passes + CF_passes + CL_passes, axis=0)  # [16, Nq]
    num_pass = all_passes.sum(axis=0).astype(np.int32)
    N_banks = all_passes.shape[0]
    majority_threshold = (N_banks // 2) + 1  # = 9 for N_banks=16 (strict majority)
    majority_pass = num_pass >= majority_threshold

    do_amp = concentrated & majority_pass

    # Final amp: retrieval LoRA + first-sent anchor (P107/P130/P133 default).
    sim_r_final = pair_sim(q_r, d_r)  # recompute (1x)
    anchor_final = d_fs1_R[top1_r]
    w_final = (q_r * anchor_final).sum(axis=1).clip(min=0.0)[:, None]
    q_amp_final = l2norm(q_r + w_final * anchor_final)
    sim_amp_final = pair_sim(q_amp_final, d_r)  # 1x

    sim_out = np.where(do_amp[:, None], sim_amp_final, sim_r_final)
    return score_results(rank_to_results(sim_out, q_ids, d_ids, top_k=1000),
                         qrels, k_values=K_VALUES)
