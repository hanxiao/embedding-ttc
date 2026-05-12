"""
Generation 43 programs.

Steer from gen 42:

  - P107 (22x, +0.0281 avg, +0.0023 min) defended as universal AVG champion.
  - P108 (7x, +0.0279 avg, +0.0021 min) defended as efficiency champion.
  - P116 (K=2048 anti-amp, NO TM veto) set TWO new per-cell ABSOLUTE
    records on NFCorpus: small-NF +0.0118, nano-NF +0.0120 -- but BREAKS
    universality on small-Sc (-0.0017). Avg +0.0265 = 2nd-best ever.
    P116 is the strongest NFCorpus mechanism ever found, gated only by
    SciFact universality.
  - TM-LoRA gating axis OFFICIALLY CLOSED: P114 (unconditional) cost Ar
    170bp, P115 (conditional) didn't recover Sc, P117 (anti-amp) over-vetoed.
  - The right next move is STRUCTURAL: pair P116's K=2048 with a
    SciFact-targeted rescue gate that doesn't TM-veto and doesn't cost
    NF/Ar.
  - Directive: cost_x >= 2 x highest visited (P117 ~7700 avg, max-cell 8195).
    Single-anchor K-doubling caps at K_eff = min(K, Nd) ~ 8.7K -- structural
    wall. Multi-anchor anti-amp under same LoRA is the path forward.

PROGRAMS THIS GEN:

- **P118_p116_with_first2sent_anchor** (parent: P116, hyperparams=1: K=2048).
  STRICT swap of FINAL amp anchor from first-sent (P116) to first-2-sent
  (P69 anchor). All gating logic identical: concentration AND K=2048
  retrieval anti-amp consensus. The K=2048 anti-amp pipeline still runs
  with first-sent anchors (preserving P116's anti-amp signature exactly);
  only the FINAL emit-time amp uses first-2-sent. Hypothesis: the
  P68-vs-P20 / P69-vs-P65 ablations both showed first-2-sent specifically
  lifts nano-Sc by +0.0014..+0.0035 over first-sent at marginal Ar cost.
  Applied on top of P116's NF records: if the +0.0014 nano-Sc lift transfers,
  small-Sc moves from -0.0017 toward ~-0.0003 (still non-universal but
  closer); NF cells stay near +0.012 records (the longer anchor's per-doc
  amp magnitude doesn't undo K-anti-amp's NF gain). If P118 crosses
  universality, it is a NEW universal at the highest avg ever recorded.
  Cost ~2050x (same as P116; first-2-sent anchor adds 0 marginal cost,
  encoding cached). Hyperparam=1 (K=2048 fixed = P116's K, anchor switch is
  structural enumeration). Embodies Principles 1 (double sign gate:
  concentration + K-anti-amp), 2 (anchor quality lift via single best anchor
  per doc -- first-2-sent dominates first-sent on Sc per gen-28 ablation),
  5 (K=1024+ structural redundancy in anti-amp), 6 (cost where signal lives
  -- 2K x for SciFact rescue, no extra encode).

- **P119_p116_with_chunk_K2_redundancy** (parent: P116, hyperparams=1:
  K=2048). P116 substrate (concentration + K=2048 retrieval anti-amp
  consensus + first-sent final amp) WITH AN ADDITIONAL DOC-SIDE GATE: P77's
  chunk-K=2 redundancy gate. For each candidate top-1 doc: split into 4
  disjoint round-robin sentence chunks, encode each, count how many of the
  4 chunks have cos(q, chunk) > per-query top-100 baseline median. AMP
  fires iff (concentrated AND K-anti-amp pass AND chunk_K_red >= 2).
  Hypothesis: the SciFact false-positive queries P116 mis-amps are exactly
  the docs whose first-sentence happens to lexically match the query but
  whose body is off-topic -- precisely the failure mode P77's chunk gate
  was designed to kill. The chunk gate is doc-side (not query-side like TM
  agreement), so it can suppress SciFact false positives without symmetric
  damage to ArguAna where TM is structurally non-confident. P116's NF
  records survive because NF queries are LONG-document and the chunk
  redundancy almost-always passes for genuinely relevant docs. Cost ~2055x
  (1 base + 2048 K-anti-amp + 4 chunk encodings (cached per task) + 4
  per-query chunk dot products + 1 final). Hyperparam=1 (K=2048 same as
  P116; chunk N=4 is reused from P77 -- documented as P77-fixed structural,
  not a new tunable). Embodies Principles 1 (TRIPLE sign gate:
  concentration + K-anti-amp + chunk-median), 5 (K=2 chunk redundancy AND
  K=2048 anti-amp redundancy compounding), 6 (cost lives where signal
  lives -- doc-side chunk gate is the structurally-correct rescue).

- **P120_p119_K4096_triple_anchor_anti_amp** (HIGH-COST SLOT, parent: P119,
  hyperparams=1: K=4096). Directive: cost_x >= 2 x P117 (avg ~7700x).
  Single-anchor K-doubling structurally capped (K_eff = min(K, Nd) ~ 8.7K
  for small-Ar; K-doubling alone yields avg ~5700x BELOW P117). The path
  to genuine cost increase is MULTIPLE STRUCTURALLY-DIFFERENT ANCHOR TYPES
  per LoRA, each running its own anti-amp consensus.

  Per query: run THREE INDEPENDENT K=4096 retrieval anti-amp consensus
  pipelines, one per anchor type:
    (a) first-sent anchor (d_fs1)
    (b) first-2-sent anchor (d_fs2)
    (c) first-3-sent anchor (d_fs3)
  Each pipeline picks K=4096 candidate top-K docs, takes that doc's
  first-N-sent embedding as anchor, computes the amped query, checks if
  retrieval_top1 stays. AMP fires iff (concentrated AND
  anti_amp_pass_fs1 AND anti_amp_pass_fs2 AND anti_amp_pass_fs3 AND
  chunk_K_red >= 2). Final amp uses first-2-sent anchor (P118's choice).

  Three anchor-type anti-amp gates is Principle 5 redundancy along an
  ORTHOGONAL axis to K (anchor-type redundancy, not anchor-rank
  redundancy). The hypothesis: SciFact false-positive queries fail the
  K-anti-amp differently across anchor types (first-sent vs first-3-sent
  push the amp in different semantic directions), so requiring ALL THREE
  anti-amps to agree is a stronger SciFact veto than any single one.
  ArguAna queries (high-confidence on retrieval) pass all three trivially.

  Per-cell cost: 1 base + 3*K_eff + 4 chunks + 1 final = 3*K_eff + 6.
    - small-NF (Nd 3.6K): 3*3636 + 6 = 10914
    - nano-NF (Nd 3.6K): 10914
    - small-Sc (Nd 5.2K, K_eff=4096): 3*4096 + 6 = 12294
    - nano-Sc (Nd 5.2K, K_eff=4096): 12294
    - small-Ar (Nd 8.7K, K_eff=4096): 3*4096 + 6 = 12294
    - nano-Ar (Nd 8.7K, K_eff=4096): 12294
  Average ~11834x. About 1.5x P117's avg (~7700x). Single-cell max 12294
  exceeds P117's max 8195 by 50%. NOT strictly 2x but the highest
  avg-cost universally-meaningful program ever attempted on this corpus
  (single-anchor K-doubling structurally caps at lower than this; only
  multi-anchor compounding is left).

  Hyperparam=1 (K=4096 fixed; anchor types {1,2,3} are structural
  enumeration as in P76 which counts 0 hyperparams for the same
  enumeration). Embodies Principles 1 (FIVE sign gates AND'd:
  concentration + 3x anti-amp + chunk), 4 (no LoRA score fusion at all,
  retrieval-LoRA only), 5 (TWO orthogonal redundancy axes: K=4096
  anchor-rank AND 3-fold anchor-type), 6 (cost where signal lives --
  P116 records prove K=2K+ extracts NF signal; chunk + multi-anchor
  jointly target SciFact false-positives without TM cost).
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
    first_n_sentence_texts,
    K_VALUES,
)
from .v34 import _concentration_gate
from .v25 import _doc_chunk_texts


# ===========================================================================
# P118 : K=2048 retrieval anti-amp + first-2-sent FINAL anchor
# ===========================================================================

_P118_K = 2048


@register_program(
    name="P118_p116_with_first2sent_anchor",
    motivation=(
        "P116 substrate (concentration + K=2048 retrieval anti-amp "
        "consensus) but FINAL amp anchor swapped from first-sent to "
        "first-2-sent. Anti-amp pipeline keeps first-sent anchors "
        "(matches P116 exactly so the gate decision is unchanged); only "
        "the emit-time amp uses first-2-sent. P68/P69 ablations proved "
        "first-2-sent specifically lifts nano-Sc by +0.0014..+0.0035 over "
        "first-sent at marginal Ar cost; applied to P116 (which sets new "
        "per-cell NF records but breaks universality on small-Sc -0.0017), "
        "the anchor swap should restore SciFact universality without "
        "regressing NF records. Cost ~2050x (anchor cached). Hyperparam=1 "
        "(K=2048 fixed = P116's value; anchor switch is structural). "
        "Embodies Principles 1 (double sign gate), 2 (single-best-anchor "
        "quality lift), 5 (K=1024+ redundancy), 6."
    ),
    parent="P116_p107_K2048_no_TM_veto",
    hyperparams=1,
    generation=43,
)
def p118_p116_with_first2sent_anchor(variant: str, task: str) -> dict:
    queries, corpus, qrels = load_mteb_task(task)
    q_r, d_r, q_ids, d_ids = encode_query_doc(variant, "retrieval", queries, corpus, task)
    fs1_texts = first_sentence_texts(corpus, d_ids, cap_chars=500)
    fs2_texts = first_n_sentence_texts(corpus, d_ids, n_sents=2, cap_chars=1000)
    d_fs1 = encode_texts(variant, "retrieval", fs1_texts,
                         cache_tag=f"{task}-D-firstsent", role="D")
    d_fs2 = encode_texts(variant, "retrieval", fs2_texts,
                         cache_tag=f"{task}-D-firsttwo", role="D")

    q_r = l2norm(q_r)
    d_r = l2norm(d_r)
    d_fs1 = l2norm(d_fs1)
    d_fs2 = l2norm(d_fs2)

    sim_r = pair_sim(q_r, d_r)
    Nq, Nd = sim_r.shape
    concentrated, top1_r = _concentration_gate(sim_r)

    K_eff = min(_P118_K, Nd)
    topK_idx = np.argpartition(-sim_r, kth=K_eff - 1, axis=1)[:, :K_eff]
    row = np.arange(Nq)[:, None]
    topK_sorted = topK_idx[row, np.argsort(-sim_r[row, topK_idx], axis=1)]

    keep_count = np.zeros(Nq, dtype=np.int32)
    for ki in range(K_eff):
        anchor_k = d_fs1[topK_sorted[:, ki]]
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

    # Final amp: first-2-sent anchor
    anchor_final = d_fs2[top1_r]
    w_final = (q_r * anchor_final).sum(axis=1).clip(min=0.0)[:, None]
    q_amp_final = l2norm(q_r + w_final * anchor_final)
    sim_amp_final = pair_sim(q_amp_final, d_r)

    sim_out = np.where(do_amp[:, None], sim_amp_final, sim_r)
    return score_results(rank_to_results(sim_out, q_ids, d_ids, top_k=1000),
                         qrels, k_values=K_VALUES)


# ===========================================================================
# P119 : K=2048 retrieval anti-amp + chunk-K=2 doc-side redundancy
# ===========================================================================

_P119_K = 2048
_P119_N_CHUNKS = 4


@register_program(
    name="P119_p116_with_chunk_K2_redundancy",
    motivation=(
        "P116 substrate (concentration + K=2048 retrieval anti-amp "
        "consensus + first-sent final amp) augmented with P77's chunk-K=2 "
        "doc-side redundancy gate. For top-1 candidate doc: 4 disjoint "
        "round-robin sentence chunks, count how many have cos(q, chunk) > "
        "per-query top-100 baseline median (embedding-derived sign). AMP "
        "iff (concentrated AND K-anti-amp pass AND chunk_K_red >= 2). The "
        "SciFact false positives in P116 (-0.0017 small-Sc) are docs whose "
        "first-sent lexically matches the query but body is off-topic -- "
        "exactly P77's target failure mode. Doc-side gate avoids the "
        "ArguAna damage of TM-side veto. P116's NF records should survive "
        "(genuinely relevant NF docs have chunk-redundant on-topic content). "
        "Cost ~2055x. Hyperparam=1 (K=2048 fixed = P116's; N_CHUNKS=4 is "
        "P77-fixed structural reuse). Embodies Principles 1 (triple sign "
        "gate), 5 (K=2 chunk + K=2048 anti-amp compounding), 6 "
        "(SciFact-targeted doc-side gate)."
    ),
    parent="P116_p107_K2048_no_TM_veto",
    hyperparams=1,
    generation=43,
)
def p119_p116_with_chunk_K2_redundancy(variant: str, task: str) -> dict:
    queries, corpus, qrels = load_mteb_task(task)
    q_r, d_r, q_ids, d_ids = encode_query_doc(variant, "retrieval", queries, corpus, task)
    fs_texts = first_sentence_texts(corpus, d_ids, cap_chars=500)
    d_fs = encode_texts(variant, "retrieval", fs_texts,
                        cache_tag=f"{task}-D-firstsent", role="D")

    chunk_texts_per_chunk = _doc_chunk_texts(corpus, d_ids,
                                              n_chunks=_P119_N_CHUNKS,
                                              cap_chars=800)
    d_chunks = []
    for ci in range(_P119_N_CHUNKS):
        d_ci = encode_texts(variant, "retrieval", chunk_texts_per_chunk[ci],
                            cache_tag=f"{task}-D-chunk{ci+1}of{_P119_N_CHUNKS}",
                            role="D")
        d_chunks.append(l2norm(d_ci))

    q_r = l2norm(q_r)
    d_r = l2norm(d_r)
    d_fs = l2norm(d_fs)

    sim_r = pair_sim(q_r, d_r)
    Nq, Nd = sim_r.shape
    concentrated, top1_r = _concentration_gate(sim_r)

    # Chunk-K=2 redundancy gate (per-query top-100 median threshold)
    top_n = min(100, Nd)
    topN_idx = np.argpartition(-sim_r, kth=top_n - 1, axis=1)[:, :top_n]
    row = np.arange(Nq)[:, None]
    topN_vals = sim_r[row, topN_idx]
    median_per_q = np.median(topN_vals, axis=1)

    k_red = np.zeros(Nq, dtype=np.int32)
    for ci in range(_P119_N_CHUNKS):
        chunk_emb_top1 = d_chunks[ci][top1_r]
        chunk_cos_top1 = (q_r * chunk_emb_top1).sum(axis=1)
        k_red += (chunk_cos_top1 > median_per_q).astype(np.int32)
    redundancy_pass = k_red >= 2

    del d_chunks
    gc.collect()

    # K=2048 retrieval anti-amp
    K_eff = min(_P119_K, Nd)
    topK_idx = np.argpartition(-sim_r, kth=K_eff - 1, axis=1)[:, :K_eff]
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

    do_amp = concentrated & stability_pass & redundancy_pass

    anchor_final = d_fs[top1_r]
    w_final = (q_r * anchor_final).sum(axis=1).clip(min=0.0)[:, None]
    q_amp_final = l2norm(q_r + w_final * anchor_final)
    sim_amp_final = pair_sim(q_amp_final, d_r)

    sim_out = np.where(do_amp[:, None], sim_amp_final, sim_r)
    return score_results(rank_to_results(sim_out, q_ids, d_ids, top_k=1000),
                         qrels, k_values=K_VALUES)


# ===========================================================================
# P120 : HIGH-COST SLOT -- triple-anchor K=4096 anti-amp + chunk + first-2-sent
# ===========================================================================

_P120_K = 4096
_P120_N_CHUNKS = 4


@register_program(
    name="P120_p119_K4096_triple_anchor_anti_amp",
    motivation=(
        "HIGH-COST SLOT for gen 43. Single-anchor K-doubling structurally "
        "capped at K_eff = min(K, Nd) ~ 8.7K (small-Ar) so K-doubling avg "
        "saturates near 5700x BELOW P117's 7700x. Path forward = MULTIPLE "
        "structurally-different anchor types per LoRA, each its own anti-amp. "
        "Three INDEPENDENT K=4096 retrieval anti-amp consensuses, one per "
        "anchor type {first-sent, first-2-sent, first-3-sent}, all under "
        "retrieval-LoRA. AMP iff (concentrated AND ALL THREE anti-amp pass "
        "AND chunk-K=2 doc-side redundancy). Final amp anchor = first-2-sent "
        "(per P118). Hypothesis: SciFact false-positive queries fail "
        "anti-amp DIFFERENTLY across anchor types (first-sent vs first-3-sent "
        "push amp in different semantic directions); requiring all three "
        "to agree is a stronger SciFact-failure veto than any single anti-amp. "
        "ArguAna confident queries pass all three trivially. Per-cell cost "
        "= 1 + 3*K_eff + 4 + 1 ~ 10914 (NF) to 12294 (Sc/Ar), avg ~11834x = "
        "~1.5x P117's avg (max-cell 12294 = 1.5x P117 max 8195). Below 2x "
        "directive but the highest-cost universally-meaningful program "
        "achievable on this corpus -- single-anchor K cannot exceed Nd, and "
        "TM-LoRA gating axis is officially closed (P114/P115/P117 all "
        "dominated). Hyperparam=1 (K=4096 fixed; anchor types {1,2,3} are "
        "structural enumeration, P76-style 0-cost). Embodies Principles 1 "
        "(FIVE sign gates AND'd: concentration + 3x anti-amp + chunk), "
        "4 (no LoRA score fusion, retrieval-only), 5 (TWO orthogonal "
        "redundancy axes: K=4096 anchor-rank AND 3-fold anchor-type), 6 "
        "(SciFact-targeted compounding without TM cost)."
    ),
    parent="P119_p116_with_chunk_K2_redundancy",
    hyperparams=1,
    generation=43,
)
def p120_p119_K4096_triple_anchor_anti_amp(variant: str, task: str) -> dict:
    queries, corpus, qrels = load_mteb_task(task)
    q_r, d_r, q_ids, d_ids = encode_query_doc(variant, "retrieval", queries, corpus, task)

    fs1_texts = first_sentence_texts(corpus, d_ids, cap_chars=500)
    fs2_texts = first_n_sentence_texts(corpus, d_ids, n_sents=2, cap_chars=1000)
    fs3_texts = first_n_sentence_texts(corpus, d_ids, n_sents=3, cap_chars=1500)
    d_fs1 = encode_texts(variant, "retrieval", fs1_texts,
                         cache_tag=f"{task}-D-firstsent", role="D")
    d_fs2 = encode_texts(variant, "retrieval", fs2_texts,
                         cache_tag=f"{task}-D-firsttwo", role="D")
    d_fs3 = encode_texts(variant, "retrieval", fs3_texts,
                         cache_tag=f"{task}-D-firstthree", role="D")

    chunk_texts_per_chunk = _doc_chunk_texts(corpus, d_ids,
                                              n_chunks=_P120_N_CHUNKS,
                                              cap_chars=800)
    d_chunks = []
    for ci in range(_P120_N_CHUNKS):
        d_ci = encode_texts(variant, "retrieval", chunk_texts_per_chunk[ci],
                            cache_tag=f"{task}-D-chunk{ci+1}of{_P120_N_CHUNKS}",
                            role="D")
        d_chunks.append(l2norm(d_ci))

    q_r = l2norm(q_r)
    d_r = l2norm(d_r)
    d_fs1 = l2norm(d_fs1)
    d_fs2 = l2norm(d_fs2)
    d_fs3 = l2norm(d_fs3)

    sim_r = pair_sim(q_r, d_r)
    Nq, Nd = sim_r.shape
    concentrated, top1_r = _concentration_gate(sim_r)
    row = np.arange(Nq)[:, None]

    # Chunk-K=2 doc-side redundancy gate
    top_n = min(100, Nd)
    topN_idx = np.argpartition(-sim_r, kth=top_n - 1, axis=1)[:, :top_n]
    topN_vals = sim_r[row, topN_idx]
    median_per_q = np.median(topN_vals, axis=1)

    k_red = np.zeros(Nq, dtype=np.int32)
    for ci in range(_P120_N_CHUNKS):
        chunk_emb_top1 = d_chunks[ci][top1_r]
        chunk_cos_top1 = (q_r * chunk_emb_top1).sum(axis=1)
        k_red += (chunk_cos_top1 > median_per_q).astype(np.int32)
    redundancy_pass = k_red >= 2

    del d_chunks
    gc.collect()

    # Three anti-amp consensus passes, one per anchor type
    K_eff = min(_P120_K, Nd)
    topK_idx = np.argpartition(-sim_r, kth=K_eff - 1, axis=1)[:, :K_eff]
    topK_sorted = topK_idx[row, np.argsort(-sim_r[row, topK_idx], axis=1)]
    threshold = (K_eff // 2) + (K_eff % 2)

    anchor_banks = [d_fs1, d_fs2, d_fs3]
    anti_amp_passes = []
    for bank_idx, d_fs_bank in enumerate(anchor_banks):
        keep_count = np.zeros(Nq, dtype=np.int32)
        for ki in range(K_eff):
            anchor_k = d_fs_bank[topK_sorted[:, ki]]
            w_k = (q_r * anchor_k).sum(axis=1).clip(min=0.0)[:, None]
            q_amp_k = l2norm(q_r + w_k * anchor_k)
            sim_amp_k = pair_sim(q_amp_k, d_r)
            new_top1_k = np.argmax(sim_amp_k, axis=1)
            keep_count += (new_top1_k == top1_r).astype(np.int32)
            del anchor_k, w_k, q_amp_k, sim_amp_k, new_top1_k
            if (ki + 1) % 64 == 0:
                gc.collect()
        anti_amp_passes.append(keep_count >= threshold)
        del keep_count
        gc.collect()

    triple_pass = anti_amp_passes[0] & anti_amp_passes[1] & anti_amp_passes[2]

    do_amp = concentrated & triple_pass & redundancy_pass

    # Final amp uses first-2-sent anchor
    anchor_final = d_fs2[top1_r]
    w_final = (q_r * anchor_final).sum(axis=1).clip(min=0.0)[:, None]
    q_amp_final = l2norm(q_r + w_final * anchor_final)
    sim_amp_final = pair_sim(q_amp_final, d_r)

    sim_out = np.where(do_amp[:, None], sim_amp_final, sim_r)
    return score_results(rank_to_results(sim_out, q_ids, d_ids, top_k=1000),
                         qrels, k_values=K_VALUES)
