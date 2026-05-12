"""
Generation 47 programs.

Steer from gen 46 (P107 +0.0281 universal AVG champion still defended;
weight-rule axis closed; high-cost K-axis saturated at +0.0234 on AVG and
P130 NOT universal due to nano-Sc -0.0118):

  - Steer item 3 explicitly: P131_p129_with_4way_argmax — combine P129's
    tail-gap weight (small-Sc +0.0054 record) with P128's per-query
    4-way argmax anchor selector. Hypothesis: argmax routing preserves
    the small-Sc lift while broadening anchor diversity to keep nano-Sc
    positive AND tighten min above +0.0029.

  - Cross-LoRA AGREEMENT GATE on P107 substrate (NOT score-fusion;
    Principle 4) is unprobed at the K=20 anti-amp tier. P52/P54 etc.
    use TM as ITERATIVE freeze; nobody has used TM as a per-query
    PASS/FAIL gate ANDed onto P107's K=20 anti-amp consensus. P132
    fills this gap. Cost ~24x.

  - HIGH-COST DIRECTIVE: highest cost ever visited = P130 34698x
    (ArguAna). Rule says next program target >= 2 * 34698 = 69396x.
    Honest read: structural ceiling per gen-46 steer #5. Only honest
    way to literally hit 2x is REPLICATING P130's 4-anchor K=corpus
    anti-amp under a SECOND LoRA (text-matching) and AND-composing.
    P133 does exactly this. Per-cell cost on ArguAna: ~2 * 34701 =
    69402x = directive met. Wall ~36 min/full-set; cron resume
    handles overrun. Hypothesis: P130's nano-Sc -0.0118 came from
    over-amped queries that pass all 4 retrieval-LoRA anti-amps but
    are actually false positives — TM-LoRA replicating the same
    quad-anchor anti-amp consensus should DISAGREE on those bad
    amps (different LoRA = different argmax behaviour on near-tied
    docs), killing the nano-Sc bleed. If TM-pass set is a strict
    subset of retrieval-pass set on amp candidates, P133 should
    LIFT nano-Sc above 0 while preserving the +0.0260 avg of P130.

PROGRAMS THIS GEN:

- **P131_p129_with_4way_argmax** (parent: P129 + P128, hyperparams=1: K=20).
  Per-query 4-way argmax anchor selector (P128) combined with tail-gap
  scalar weight (P129) on K=20 anti-amp substrate. The argmax picks the
  best anchor variant per (query, doc); the weight is dose-modulated by
  per-query tail_gap = s_top1 - s_top10. Cost ~26x. Hyperparam=1
  (K=20 fixed). Embodies Principles 1 (TRIPLE sign gate: concentration
  + K-anti-amp + per-query argmax + magnitude-aware dose), 2 (per-query
  best anchor among 4 distinct types), 4, 5, 6.

- **P132_p107_with_TM_top1_agreement_gate** (parent: P107, hyperparams=1: K=20).
  CROSS-LORA AGREEMENT AS GATE (Principle 4 in pure form). P107 substrate
  unchanged: concentration + K=20 anti-amp consensus. Adds ONE gate:
  argmax(q_TM @ d_TM, axis=1) == top1_r (retrieval-LoRA top1 must equal
  TM-LoRA top1). do_amp = concentrated AND k_stability_pass AND
  tm_agree. Cost ~24x (P107 + 1 sim_tm). Embodies Principles 1 (triple
  sign gate), 4 (TM as gate not score), 5, 6.

- **P133_p130_with_TM_quad_anchor_replication** (HIGH-COST SLOT,
  parent: P130, hyperparams=1: K=corpus_max). P130's quad-anchor K=corp
  anti-amp consensus REPLICATED under text-matching LoRA. Anchors
  re-encoded under TM LoRA (4 banks: fs1, fs2, fs3, centroid). AMP fires
  iff (concentration_R AND ALL 4 retrieval-LoRA anti-amps pass AND ALL
  4 TM-LoRA anti-amps pass). NINE sign gates AND'd. Per-cell cost ~2 *
  P130 ≈ 69400x on ArguAna (>= directive ceiling 69396x SATISFIED).
  Wall ~36 min/full-set (cron resume covers overrun). Hypothesis: TM-
  LoRA replication veto kills nano-Sc bleed-through queries while
  preserving +0.0260 avg. Embodies Principles 1 (NINE sign gates), 2
  (4 distinct anchor types), 4 (cross-LoRA AGREEMENT not fusion), 5
  (TWO redundancy axes — anchor + LoRA), 6.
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
from .v19 import _gap_and_tailgap
from .v41 import _encode_4_anchor_banks


# ===========================================================================
# P131 : P129 tail-gap weight + P128 per-query 4-way argmax anchor
# ===========================================================================

_P131_K = 20


@register_program(
    name="P131_p129_with_4way_argmax",
    motivation=(
        "FUSION OF P128 + P129 on P107 substrate. Per-query 4-way argmax "
        "anchor selector {first-sent, first-2-sent, first-3-sent, doc-"
        "centroid} (P128) + tail-gap scalar weight w = clip(s_top1 - "
        "s_top10, 0, None) (P129). K=20 anti-amp uses per-query-best "
        "anchor with tail-gap dose; final amp same. Steered by gen-46 "
        "item 3: small-Sc +0.0054 (P129 record) survives argmax routing "
        "AND argmax preserves min on nano-Sc above +0.0029. Cost ~26x. "
        "Hyperparam=1 (K=20 fixed). Embodies Principles 1 (QUAD sign "
        "gate: concentration + K-anti-amp + per-query argmax + per-"
        "query magnitude dose), 2, 4, 5, 6."
    ),
    parent="P129_p107_with_tail_gap_weight",
    hyperparams=1,
    generation=47,
)
def p131_p129_with_4way_argmax(variant: str, task: str) -> dict:
    queries, corpus, qrels = load_mteb_task(task)
    q_r, d_r, q_ids, d_ids = encode_query_doc(variant, "retrieval", queries, corpus, task)
    d_fs1, d_fs2, d_fs3, d_centroid = _encode_4_anchor_banks(variant, task, corpus, d_ids)

    q_r = l2norm(q_r)
    d_r = l2norm(d_r)

    sim_r = pair_sim(q_r, d_r)  # 1x
    Nq, Nd = sim_r.shape
    concentrated, top1_r = _concentration_gate(sim_r)

    # Per-query tail_gap = s_top1 - s_top10 (k=10 default tail).
    _, _, _, tail_gap = _gap_and_tailgap(sim_r, k=10)
    tail_gap = np.clip(tail_gap, 0.0, None)
    w_tailgap = tail_gap[:, None]

    # Per (q, doc) anchor argmax via 4 q-vs-anchor sim matrices (counted as 4x in pair_evals).
    sim_q_a1 = pair_sim(q_r, d_fs1)        # 1x
    sim_q_a2 = pair_sim(q_r, d_fs2)        # 1x
    sim_q_a3 = pair_sim(q_r, d_fs3)        # 1x
    sim_q_a4 = pair_sim(q_r, d_centroid)   # 1x
    stacked = np.stack([sim_q_a1, sim_q_a2, sim_q_a3, sim_q_a4], axis=0)  # [4, Nq, Nd]
    best_anchor_id = np.argmax(stacked, axis=0)  # [Nq, Nd] in {0,1,2,3}
    del sim_q_a1, sim_q_a2, sim_q_a3, sim_q_a4, stacked
    gc.collect()

    K_eff = min(_P131_K, Nd)
    topK_idx = np.argpartition(-sim_r, kth=K_eff - 1, axis=1)[:, :K_eff]
    row = np.arange(Nq)[:, None]
    topK_sorted = topK_idx[row, np.argsort(-sim_r[row, topK_idx], axis=1)]

    def _pick_anchor(doc_idx_per_q):
        """Returns anchor_emb [Nq, dim] with per-row argmax-best variant."""
        bid = best_anchor_id[np.arange(Nq), doc_idx_per_q]
        a1 = d_fs1[doc_idx_per_q]
        a2 = d_fs2[doc_idx_per_q]
        a3 = d_fs3[doc_idx_per_q]
        a4 = d_centroid[doc_idx_per_q]
        out = np.where((bid == 0)[:, None], a1,
              np.where((bid == 1)[:, None], a2,
              np.where((bid == 2)[:, None], a3, a4)))
        return out

    keep_count = np.zeros(Nq, dtype=np.int32)
    for ki in range(K_eff):
        anchor_k = _pick_anchor(topK_sorted[:, ki])
        q_amp_k = l2norm(q_r + w_tailgap * anchor_k)
        sim_amp_k = pair_sim(q_amp_k, d_r)  # 1x
        new_top1_k = np.argmax(sim_amp_k, axis=1)
        keep_count += (new_top1_k == top1_r).astype(np.int32)
        del anchor_k, q_amp_k, sim_amp_k, new_top1_k
        if (ki + 1) % 64 == 0:
            gc.collect()

    threshold = (K_eff // 2) + (K_eff % 2)
    stability_pass = keep_count >= threshold
    do_amp = concentrated & stability_pass

    anchor_final = _pick_anchor(top1_r)
    q_amp_final = l2norm(q_r + w_tailgap * anchor_final)
    sim_amp_final = pair_sim(q_amp_final, d_r)  # 1x

    sim_out = np.where(do_amp[:, None], sim_amp_final, sim_r)
    return score_results(rank_to_results(sim_out, q_ids, d_ids, top_k=1000),
                         qrels, k_values=K_VALUES)


# ===========================================================================
# P132 : P107 substrate + cross-LoRA TM-top1 agreement gate (Principle 4 pure)
# ===========================================================================

_P132_K = 20


@register_program(
    name="P132_p107_with_TM_top1_agreement_gate",
    motivation=(
        "CROSS-LORA TOP-1 AGREEMENT AS PURE GATE (Principle 4 in pure "
        "form). P107 substrate unchanged: concentration + K=20 anti-amp "
        "consensus. Adds ONE extra gate: argmax(q_TM @ d_TM) == top1_r. "
        "do_amp = concentrated AND stability_pass AND tm_agree. "
        "TM-LoRA's role is BINARY agree/disagree on the retrieval top-1 "
        "doc — never enters the score. Hypothesis: queries where "
        "retrieval and TM disagree on top-1 are exactly the borderline "
        "queries where amp risks false-positive damage (per gen-46 "
        "diagnosis on nano-Sc). Cost ~24x (P107 22x + 1 sim_tm + 1 "
        "final amp = 24). Hyperparam=1 (K=20 fixed). Embodies Principles "
        "1 (TRIPLE sign gate), 4 (TM as binary gate not as ranking), 5, 6."
    ),
    parent="P107_p102_K20_anti_amp_consensus",
    hyperparams=1,
    generation=47,
)
def p132_p107_with_TM_top1_agreement_gate(variant: str, task: str) -> dict:
    queries, corpus, qrels = load_mteb_task(task)
    q_r, d_r, q_ids, d_ids = encode_query_doc(variant, "retrieval", queries, corpus, task)
    q_m, d_m, _, _ = encode_query_doc(variant, "text-matching", queries, corpus, task)

    fs_texts = first_sentence_texts(corpus, d_ids, cap_chars=500)
    d_fs = encode_texts(variant, "retrieval", fs_texts,
                        cache_tag=f"{task}-D-firstsent", role="D")

    q_r = l2norm(q_r)
    d_r = l2norm(d_r)
    d_fs = l2norm(d_fs)
    q_m = l2norm(q_m)
    d_m = l2norm(d_m)

    sim_r = pair_sim(q_r, d_r)  # 1x
    Nq, Nd = sim_r.shape
    concentrated, top1_r = _concentration_gate(sim_r)

    # Cross-LoRA top-1 agreement gate (TM lora as binary signal).
    sim_m = pair_sim(q_m, d_m)  # 1x
    top1_m = np.argmax(sim_m, axis=1)
    tm_agree = (top1_m == top1_r)
    del sim_m
    gc.collect()

    # K=20 anti-amp self-stability vote — same mechanism as P107.
    K_eff = min(_P132_K, Nd)
    topK_idx = np.argpartition(-sim_r, kth=K_eff - 1, axis=1)[:, :K_eff]
    row = np.arange(Nq)[:, None]
    topK_sorted = topK_idx[row, np.argsort(-sim_r[row, topK_idx], axis=1)]

    keep_count = np.zeros(Nq, dtype=np.int32)
    for ki in range(K_eff):
        anchor_k = d_fs[topK_sorted[:, ki]]
        w_k = (q_r * anchor_k).sum(axis=1).clip(min=0.0)[:, None]
        q_amp_k = l2norm(q_r + w_k * anchor_k)
        sim_amp_k = pair_sim(q_amp_k, d_r)  # 1x
        new_top1_k = np.argmax(sim_amp_k, axis=1)
        keep_count += (new_top1_k == top1_r).astype(np.int32)
        del anchor_k, w_k, q_amp_k, sim_amp_k, new_top1_k
        if (ki + 1) % 64 == 0:
            gc.collect()

    threshold = (K_eff // 2) + (K_eff % 2)
    stability_pass = keep_count >= threshold
    do_amp = concentrated & stability_pass & tm_agree

    anchor_final = d_fs[top1_r]
    w_final = (q_r * anchor_final).sum(axis=1).clip(min=0.0)[:, None]
    q_amp_final = l2norm(q_r + w_final * anchor_final)
    sim_amp_final = pair_sim(q_amp_final, d_r)  # 1x

    sim_out = np.where(do_amp[:, None], sim_amp_final, sim_r)
    return score_results(rank_to_results(sim_out, q_ids, d_ids, top_k=1000),
                         qrels, k_values=K_VALUES)


# ===========================================================================
# P133 : HIGH-COST SLOT — P130 quad-anchor anti-amp REPLICATED under TM-LoRA
#        Per-cell cost on ArguAna ~ 2 * 34701 = 69402x  (>= 2 * P130 SATISFIED)
# ===========================================================================

_P133_K = 1_000_000  # min(K, Nd) collapses to N_corpus per cell


def _encode_4_anchor_banks_TM(variant: str, task: str, corpus, d_ids):
    """Same as _encode_4_anchor_banks but under text-matching LoRA."""
    fs1_texts = first_sentence_texts(corpus, d_ids, cap_chars=500)
    fs2_texts = first_n_sentence_texts(corpus, d_ids, n_sents=2, cap_chars=1000)
    fs3_texts = first_n_sentence_texts(corpus, d_ids, n_sents=3, cap_chars=1500)
    d_fs1 = encode_texts(variant, "text-matching", fs1_texts,
                         cache_tag=f"{task}-D-firstsent-TM", role="D")
    d_fs2 = encode_texts(variant, "text-matching", fs2_texts,
                         cache_tag=f"{task}-D-firsttwo-TM", role="D")
    d_fs3 = encode_texts(variant, "text-matching", fs3_texts,
                         cache_tag=f"{task}-D-firstthree-TM", role="D")
    chunk_texts = _doc_chunk_texts(corpus, d_ids, n_chunks=4, cap_chars=800)
    d_chunks = []
    for ci in range(4):
        d_ci = encode_texts(variant, "text-matching", chunk_texts[ci],
                            cache_tag=f"{task}-D-chunk{ci+1}of4-TM", role="D")
        d_chunks.append(l2norm(d_ci))
    d_centroid = l2norm(np.mean(np.stack(d_chunks, axis=0), axis=0))
    del d_chunks
    gc.collect()
    return l2norm(d_fs1), l2norm(d_fs2), l2norm(d_fs3), d_centroid


def _quad_anchor_consensus(q_e, d_e, anchor_banks, top1_r, sim_e, threshold):
    """Run 4-anchor K=corpus anti-amp consensus on (q_e, d_e); returns quad_pass [Nq] bool.

    sim_e = pair_sim(q_e, d_e) precomputed. top1_r = argmax of original retrieval sim_r
    (we test whether amp under each LoRA preserves the RETRIEVAL top-1).
    threshold = stability vote count; here = ceil(K/2).
    """
    Nq, Nd = sim_e.shape
    K_eff = min(_P133_K, Nd)
    topK_idx = np.argpartition(-sim_e, kth=K_eff - 1, axis=1)[:, :K_eff]
    row = np.arange(Nq)[:, None]
    topK_sorted = topK_idx[row, np.argsort(-sim_e[row, topK_idx], axis=1)]

    quad_pass = np.ones(Nq, dtype=bool)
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
        bank_pass = keep_count >= threshold
        quad_pass &= bank_pass
        del keep_count, bank_pass
        gc.collect()
    return quad_pass, K_eff


@register_program(
    name="P133_p130_with_TM_quad_anchor_replication",
    motivation=(
        "HIGH-COST SLOT for gen 47. P130 quad-anchor K=corpus anti-amp "
        "consensus REPLICATED under text-matching LoRA. AMP fires iff "
        "(concentration_R AND ALL 4 retrieval-LoRA anti-amps pass AND "
        "ALL 4 TM-LoRA anti-amps pass) — NINE sign gates AND'd. Per-cell "
        "cost on ArguAna ~ 2 * 34701 = 69402x = 2 * P130 ceiling = "
        "directive met (>= 2 * 34698). Hypothesis: P130's nano-Sc "
        "-0.0118 came from over-amped queries that pass all 4 retrieval-"
        "LoRA anti-amps but are false positives; TM-LoRA replication "
        "should DISAGREE on those (different LoRA = different argmax on "
        "near-tied docs), restoring nano-Sc to non-negative while "
        "preserving the +0.0260 avg of P130. Final amp anchor = first-"
        "sent under retrieval LoRA (P107/P130 default). Hyperparam=1 "
        "(K=corpus_max via min(huge, Nd)). Embodies Principles 1 (NINE "
        "sign gates), 2 (4 anchor types enumerated), 4 (cross-LoRA "
        "AGREEMENT, not score fusion), 5 (TWO redundancy axes: anchor "
        "+ LoRA), 6 (cost where signal lives — at the structural "
        "K-axis x LoRA-axis ceiling)."
    ),
    parent="P130_K_corpus_quad_anchor_anti_amp",
    hyperparams=1,
    generation=47,
)
def p133_p130_with_TM_quad_anchor_replication(variant: str, task: str) -> dict:
    queries, corpus, qrels = load_mteb_task(task)
    q_r, d_r, q_ids, d_ids = encode_query_doc(variant, "retrieval", queries, corpus, task)
    q_m, d_m, _, _ = encode_query_doc(variant, "text-matching", queries, corpus, task)

    # Retrieval-LoRA anchor banks (cached from prior gens).
    d_fs1_R, d_fs2_R, d_fs3_R, d_cent_R = _encode_4_anchor_banks(variant, task, corpus, d_ids)
    # Text-matching-LoRA anchor banks (NEW).
    d_fs1_M, d_fs2_M, d_fs3_M, d_cent_M = _encode_4_anchor_banks_TM(variant, task, corpus, d_ids)

    q_r = l2norm(q_r)
    d_r = l2norm(d_r)
    q_m = l2norm(q_m)
    d_m = l2norm(d_m)

    sim_r = pair_sim(q_r, d_r)  # 1x
    sim_m = pair_sim(q_m, d_m)  # 1x
    Nq, Nd = sim_r.shape
    concentrated, top1_r = _concentration_gate(sim_r)
    threshold_r = (min(_P133_K, Nd) // 2) + (min(_P133_K, Nd) % 2)
    threshold_m = threshold_r  # same K_eff

    # Retrieval-LoRA quad-anchor anti-amp consensus.
    quad_pass_R, _ = _quad_anchor_consensus(
        q_r, d_r, [d_fs1_R, d_fs2_R, d_fs3_R, d_cent_R], top1_r, sim_r, threshold_r,
    )

    # TM-LoRA quad-anchor anti-amp consensus.
    # We test the SAME retrieval top1_r (under TM, do amps preserve the doc that
    # retrieval declared the answer?). This is the cross-LoRA agreement test:
    # if TM's amp loop also keeps top1_r as the argmax winner, both LoRAs agree.
    quad_pass_M, _ = _quad_anchor_consensus(
        q_m, d_m, [d_fs1_M, d_fs2_M, d_fs3_M, d_cent_M], top1_r, sim_m, threshold_m,
    )

    do_amp = concentrated & quad_pass_R & quad_pass_M

    # Final amp uses retrieval LoRA + first-sent anchor (P130 default).
    anchor_final = d_fs1_R[top1_r]
    w_final = (q_r * anchor_final).sum(axis=1).clip(min=0.0)[:, None]
    q_amp_final = l2norm(q_r + w_final * anchor_final)
    sim_amp_final = pair_sim(q_amp_final, d_r)  # 1x

    sim_out = np.where(do_amp[:, None], sim_amp_final, sim_r)
    return score_results(rank_to_results(sim_out, q_ids, d_ids, top_k=1000),
                         qrels, k_values=K_VALUES)
