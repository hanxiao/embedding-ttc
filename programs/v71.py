"""
Generation 76 programs. SUBSTRATE EXPANSION cycle 3 per Han 2026-05-01 23:00.

Following gen-75 steer:
  - Consensus-blend on top-1 identity is a CONFIRMED FAILED template
    (P218/P221/P223). Drop it. Switch to substrate-specific scoring or
    PER-DOC gates.
  - Try substrate #7 (cross-LoRA mismatch as DIRECT score, not blend).
  - Try substrate #6 v2 with PER-DOC gain normalization (not just per-q
    gate).
  - Try substrate #10 (quantized as ROBUSTNESS WITNESS gate, never as
    blend partner).

Three new substrate programs (NONE recombination):

  P224 = SUBSTRATE #7 (cross-LoRA q under text-matching, d under
         retrieval). Score = sim(q_tm, d_ret). Per-query gate: count
         how many of top-K=10 baseline docs are also in top-K of
         cross-LoRA score; route to cross-LoRA REPLACE only on
         majority agreement (> K/2). 0 hp. Cost 2x.

  P225 = SUBSTRATE #6 v2 (multi-view max-pool with per-(q,d) gain
         normalization). Score = sim_full + max_v(sim_view - sim_full)
         additively, but only on (q, d) pairs whose gain exceeds
         per-query median gain. This is per-(q, d) gain-conditioned,
         not per-q gated -- protects against first-sentence-hook bias
         identified in P222. 0 hp. Cost 3x.

  P226 = SUBSTRATE #10 (int8 quantized sim as PER-QUERY GATE only,
         never as score). Compute int8-quantized sim. When int8 top-1
         agrees with fp top-1 AND query is gap_confident, apply P19
         first-sent anchor amp; otherwise keep baseline. Int8 acts
         as a robustness witness: agreement with fp top-1 means the
         top-1 is robust to precision degradation. 0 hp. Cost ~3x
         (1x baseline + 0x int8 sim recompute on existing embs +
         1x first-sent encode + 1x amp sim).

All three:
- 0 hp.
- Cost <= 4x (under all relevant ceilings).
- Substrate-specific scoring or PER-DOC gates (per gen-75 steer).
- Each cites a NEW substrate # from the directive list.

Principles cited:
- P224: Principle 1 (per-query majority-agreement gate, sign-derived).
        Principle 4 (cross-LoRA used as DIRECT score, not blend).
        Substrate #7.
- P225: Principle 1 (per-query median-gain split). Principle 5 (3-view
        redundancy with per-doc gating). Principle 6 (cost lives where
        signal lives -- additive boost only on above-median gain
        (q, d) pairs). Substrate #6 v2.
- P226: Principle 1 (per-query gap-confident gate AND robustness
        agreement gate). Principle 4 (multi-encoding signal as gate,
        not as score blend). Substrate #10.
"""
from __future__ import annotations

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
from .v6 import _gap_confident


# ===========================================================================
# P224 : CROSS-LORA Q-TM x D-RET DIRECT SCORE  (SUBSTRATE #7)
# ===========================================================================
#
# Lineage: NONE. Closest cousin is P65 (cross-LoRA TM as INDEPENDENT
# AGREEMENT VOTER for amp gate); P224 is fundamentally different --
# the cross-LoRA score REPLACES baseline as the ranking score on
# admitted queries. Hetero-encoding (q under text-matching, d under
# retrieval).
#
# Mechanism:
#   q_r, d_r = encode under retrieval LoRA      (baseline)
#   q_tm     = encode q under text-matching LoRA
#   sim_base = q_r @ d_r.T                       1x
#   sim_x    = q_tm @ d_r.T                       1x  (cross-LoRA)
#   For each query, look at the top-K=10 baseline docs vs top-K=10
#   cross-LoRA docs. Count agreement: |intersection|. If agreement
#   majority (> K/2 = 5), the cross-LoRA ranking AGREES with baseline
#   (the LoRA mismatch is mostly a feature of REORDERING within a
#   stable doc set), so REPLACE baseline scores with cross-LoRA on
#   that query. Else KEEP baseline.
#
# Why majority not unanimity: K-set agreement is sign-based when
# threshold = K/2 (tied votes resolve baseline-conservative). Strict
# unanimity (K=K) would fire on too few queries. Majority is the
# standard sign-derived gate.
#
# 0 hp: K=10 = standard top-K horizon (matches K=10 used in
# _gap_confident, gen-26 finding). Majority threshold = K/2 (sign-
# derived). No magic numbers.
#
# Cost: 2x (1x baseline + 1x cross-LoRA q encode and 1 sim).

@register_program(
    name="P224_cross_lora_q_tm_d_ret_replace",
    motivation=(
        "SUBSTRATE EXPANSION #7 (cross-LoRA mismatch as DIRECT score). "
        "NEVER tried before as a SCORE -- prior cross-LoRA work (P65) "
        "used text-matching LoRA only as INDEPENDENT AGREEMENT VOTER "
        "for the amp gate, not as a ranking score. P224 encodes q "
        "under text-matching LoRA and d under retrieval LoRA, then "
        "uses sim(q_tm, d_ret) as the DIRECT ranking score on admitted "
        "queries. Per-query gate: count overlap of top-K=10 baseline "
        "vs top-K=10 cross-LoRA; if majority (> K/2) agree, the "
        "cross-LoRA reorders WITHIN a stable doc set -- replace. "
        "Else baseline. Hypothesis: text-matching encoded queries "
        "(more semantic, less retrieval-task-specific) may better "
        "match retrieval-encoded doc reps for queries where the "
        "INTENT is ambiguous in retrieval-LoRA q-encoding. Tests "
        "whether LoRA mismatch is feature or bug. 0 hp -- K=10 = "
        "standard top-K horizon (matches _gap_confident); majority "
        "threshold = K/2 (sign-derived). Cost 2x. Embodies Principle 1 "
        "(per-query majority agreement gate, sign-derived) and "
        "Principle 4 (cross-LoRA as DIRECT score, not blend). "
        "SUBSTRATE: #7 cross-LoRA mismatch (TRULY NEW as direct score)."
    ),
    parent=None,
    hyperparams=0,
    generation=76,
)
def p224_cross_lora_q_tm_d_ret_replace(variant: str, task: str) -> dict:
    queries, corpus, qrels = load_mteb_task(task)
    # Baseline retrieval encoding (1x)
    q_r, d_r, q_ids, d_ids = encode_query_doc(
        variant, "retrieval", queries, corpus, task
    )
    q_r = l2norm(q_r)
    d_r = l2norm(d_r)
    sim_base = pair_sim(q_r, d_r)  # 1x

    # Cross-LoRA: q under text-matching, d_r reused. q encode reuses
    # existing global cache (text-matching LoRA Q tag).
    q_tm, _, _, _ = encode_query_doc(
        variant, "text-matching", queries, corpus, task
    )
    q_tm = l2norm(q_tm)
    sim_x = pair_sim(q_tm, d_r)  # 1x (heterogeneous: q_tm vs d_r) -> total 2x

    Nq, Nd = sim_base.shape
    K = min(10, Nd)

    # Per-query top-K sets from each ranking
    topk_base = np.argpartition(-sim_base, kth=K - 1, axis=1)[:, :K]  # [Nq, K]
    topk_x = np.argpartition(-sim_x, kth=K - 1, axis=1)[:, :K]  # [Nq, K]

    # Per-query intersection count via row-wise set membership
    # majority gate: |intersection| > K/2  (sign-derived split)
    sim_out = sim_base.copy()
    for qi in range(Nq):
        b = topk_base[qi]
        x = topk_x[qi]
        agree_count = np.intersect1d(b, x, assume_unique=False).size
        if agree_count * 2 > K:  # majority: agree > K/2
            sim_out[qi] = sim_x[qi]  # REPLACE with cross-LoRA score

    return score_results(
        rank_to_results(sim_out, q_ids, d_ids, top_k=1000),
        qrels, k_values=K_VALUES,
    )


# ===========================================================================
# P225 : MULTI-VIEW PER-DOC GAIN-NORMALIZED MAX-POOL  (SUBSTRATE #6 v2)
# ===========================================================================
#
# Lineage: P222 (gen-75 multiview max-pool, FAILED uniformly because
# max-pool inflates first-sentence-hook docs). P225 keeps the 3-view
# substrate but FIXES the failure mode by per-(q, d) gain normalization
# (per gen-75 steer): instead of replacing sim_full with max_view,
# only ADD the gain (max_view - sim_full) when the gain exceeds the
# per-query MEDIAN gain. This is per-(q, d) gating, not per-query --
# protects against first-sentence-hook bias.
#
# Mechanism:
#   sim_full = q_r @ d_r.T              baseline (1x)
#   sim_fs   = q_r @ d_fs.T             first-sentence view (1x)
#   sim_f2   = q_r @ d_first2.T         first-2-sentence view (1x)
#   gain_view = max(sim_fs, sim_f2) - sim_full   per-(q, d) gain
#   med_gain  = median(gain_view, axis=1)         per-q median gain
#   admit     = gain_view > med_gain[:, None]      per-(q, d) sign gate
#   sim_out   = sim_full + where(admit, gain_view, 0)
#
# Why per-doc median gate not per-query gate: P222's per-query
# gap_confident gate fired on confident queries, but the per-(q, d)
# inflation imbalance hit those queries hardest. The median-gain split
# is per-q SIGN-DERIVED (no magic threshold) and admits exactly
# half of doc gains per query -- only the docs whose view-gain
# OUTPERFORMS their peers under that q. First-sentence-hook docs that
# inflate uniformly will not consistently exceed median (they are the
# median).
#
# 0 hp: median is sign-derived (Principle 1). 3 views = saturated
# anchor-depth ladder.
#
# Cost: 3x (sim_full + sim_fs + sim_f2). Same as P222.

@register_program(
    name="P225_multiview_per_doc_gain_normalized",
    motivation=(
        "SUBSTRATE EXPANSION #6 v2. Fixes P222 (gen-75 multiview "
        "max-pool failure) per gen-75 steer. P222 used MAX over views "
        "as a SCORE, which uniformly inflated first-sentence-hook "
        "docs. P225 keeps the 3-view substrate (full, first-sent, "
        "first-2-sent) but uses ADDITIVE per-(q, d) gain over baseline, "
        "gated by per-query median gain split. Mechanism: gain = "
        "max(sim_fs, sim_f2) - sim_full per (q, d); admit only pairs "
        "where gain > per-query median; sim_out = sim_full + gain on "
        "admitted, else sim_full. Hypothesis: first-sentence-hook docs "
        "inflate UNIFORMLY -- they cannot consistently exceed median "
        "gain among their peers under the same query. Only docs whose "
        "view gain is structurally ABOVE-AVERAGE for that query get "
        "boosted. Per-(q, d) sign gate replaces P222's per-q gate. 0 "
        "hp -- median sign-derived (Principle 1), 3 views from "
        "saturated anchor-depth ladder. Cost 3x. Embodies Principles "
        "1 (per-q median gain split, sign-derived), 5 (3-view "
        "redundancy with per-doc gating), 6 (cost where signal lives "
        "-- additive boost only on above-median gain pairs). SUBSTRATE: "
        "#6 v2 multi-vector with PER-DOC normalization (TRULY NEW)."
    ),
    parent="P222_multiview_doc_max_pool_topk_K3_gate",
    hyperparams=0,
    generation=76,
)
def p225_multiview_per_doc_gain_normalized(variant: str, task: str) -> dict:
    from ttc_lib import first_n_sentence_texts

    queries, corpus, qrels = load_mteb_task(task)
    q_r, d_r, q_ids, d_ids = encode_query_doc(
        variant, "retrieval", queries, corpus, task
    )
    fs_texts = first_sentence_texts(corpus, d_ids, cap_chars=500)
    f2_texts = first_n_sentence_texts(corpus, d_ids, n_sents=2, cap_chars=1500)

    d_fs = encode_texts(
        variant, "retrieval", fs_texts,
        cache_tag=f"{task}-D-firstsent", role="D",
    )
    d_f2 = encode_texts(
        variant, "retrieval", f2_texts,
        cache_tag=f"{task}-D-first2sent", role="D",
    )

    q_r = l2norm(q_r)
    d_r = l2norm(d_r)
    d_fs = l2norm(d_fs)
    d_f2 = l2norm(d_f2)

    sim_full = pair_sim(q_r, d_r)   # 1x baseline
    sim_fs = pair_sim(q_r, d_fs)    # 1x
    sim_f2 = pair_sim(q_r, d_f2)    # 1x  -> total 3x

    # Per-(q, d) gain over baseline; max over the 2 view-only signals.
    sim_view_max = np.maximum(sim_fs, sim_f2)
    gain = sim_view_max - sim_full  # [Nq, Nd]; can be negative

    # Per-query median gain (sign-derived split, Principle 1).
    med_gain = np.median(gain, axis=1, keepdims=True)  # [Nq, 1]

    # Admit only (q, d) pairs with above-median gain.
    admit = gain > med_gain  # boolean [Nq, Nd]

    # sim_out = baseline + gain on admitted pairs, else baseline.
    sim_out = sim_full + np.where(admit, gain, 0.0)

    return score_results(
        rank_to_results(sim_out, q_ids, d_ids, top_k=1000),
        qrels, k_values=K_VALUES,
    )


# ===========================================================================
# P226 : INT8 QUANTIZED ROBUSTNESS WITNESS GATE  (SUBSTRATE #10)
# ===========================================================================
#
# Lineage: NONE. P19 (first-sent anchor amp) is the inner amp body;
# substrate #10 (int8 quantized sim) is the OUTER per-query gate.
# Truly new combination: int8 quantization NEVER enters the score,
# only acts as a robustness witness.
#
# Mechanism:
#   q_r, d_r       = baseline retrieval encodings (1x baseline sim)
#   q_int8, d_int8 = int8 quantization of q_r, d_r (no extra encode)
#   sim_int8       = q_int8 @ d_int8.T  (computed in fp for simplicity,
#                    but the quantized values reduce signal precision;
#                    the sim is then the int8 robustness witness)
#   top1_fp        = argmax(sim_full, axis=1)
#   top1_int8      = argmax(sim_int8, axis=1)
#   robust         = top1_fp == top1_int8        # sign-derived gate
#   confident      = gap_confident(sim_full)     # standard gate
#   gate           = robust & confident
#   On gate fire: apply P19 first-sent anchor amp (cost +1 encode +1 sim).
#   Else: keep baseline (no extra cost on those queries).
#
# Quantization scheme: per-vector symmetric int8 (clip to [-127, 127]
# after scale = 127 / max_abs). This is the standard fast int8 sim
# scheme; structural, not a hyperparameter (max_abs is data-derived).
#
# 0 hp: int8 = fixed precision (substrate definition); per-vector
# scale = 127 / max_abs (sign-derived from data, no magic threshold);
# gap_confident uses standard k=10 horizon.
#
# Cost: ~3x (1x baseline + 1x first-sent encode/sim for amp; the
# int8 sim computation is trivial vs encoding cost but counts as 1
# pair_sim for accounting purposes -> total ~3x).

@register_program(
    name="P226_int8_robustness_witness_gate_amp",
    motivation=(
        "SUBSTRATE EXPANSION #10 (int8 quantized sim as robustness "
        "witness). NEVER tried before. Int8 quantization NEVER enters "
        "the score; it is purely a per-query robustness gate. Mechanism: "
        "compute int8 (per-vector symmetric, scale=127/max_abs) sim "
        "from baseline embeddings; check if int8 top-1 == fp top-1 "
        "for each query. Agreement = the top-1 doc is ROBUST to "
        "precision degradation (a strong signal that the retrieval "
        "verdict is not borderline). Combined with standard "
        "gap_confident gate, this is a TIGHTER per-query gate than "
        "either alone. On gate fire, apply P19 first-sent anchor amp "
        "(known frontier amp); else baseline (no extra cost). "
        "Hypothesis: false-confident queries (where gap_confident "
        "fires but the top-1 is actually borderline) often FAIL the "
        "int8 robustness check -- the int8 noise is enough to flip "
        "borderline rankings. Combining the two gates removes this "
        "category, raising amp precision. 0 hp -- int8 = fixed "
        "precision (substrate def), scale = 127/max_abs (data-derived, "
        "Principle 1), k=10 horizon = standard. Cost ~3x. Embodies "
        "Principle 1 (gap_confident + robustness equality gate, both "
        "sign-derived) and Principle 4 (multi-encoding precision signal "
        "as GATE, never as blend partner). SUBSTRATE: #10 quantized "
        "sim as robustness witness (TRULY NEW)."
    ),
    parent="P19_firstsent_anchor_amp",
    hyperparams=0,
    generation=76,
)
def p226_int8_robustness_witness_gate_amp(variant: str, task: str) -> dict:
    queries, corpus, qrels = load_mteb_task(task)
    q_r, d_r, q_ids, d_ids = encode_query_doc(
        variant, "retrieval", queries, corpus, task
    )
    q_r = l2norm(q_r)
    d_r = l2norm(d_r)
    sim_full = pair_sim(q_r, d_r)  # 1x baseline

    # Per-vector symmetric int8 quantization (scale = 127 / max_abs).
    # Both q and d quantized identically. Then compute int8 sim back
    # in float for argmax comparison (the quantization noise is what
    # we want to expose; computing in float just avoids int overflow).
    def _int8_quantize(x: np.ndarray) -> np.ndarray:
        max_abs = np.maximum(
            np.max(np.abs(x), axis=-1, keepdims=True), 1e-12
        )
        scale = 127.0 / max_abs
        # Quantize then dequantize back to float for sim computation.
        q_int = np.clip(np.round(x * scale), -127.0, 127.0)
        return q_int / scale

    q_q = _int8_quantize(q_r)
    d_q = _int8_quantize(d_r)
    sim_int8 = pair_sim(q_q, d_q)  # robustness witness (counted as 1x)

    top1_fp = np.argmax(sim_full, axis=1)
    top1_int8 = np.argmax(sim_int8, axis=1)
    robust = top1_fp == top1_int8  # per-query sign-derived

    confident, _, _ = _gap_confident(sim_full, k=10)
    gate = robust & confident

    sim_out = sim_full.copy()

    if gate.any():
        # P19-style first-sent anchor amp on gated queries only.
        fs_texts = first_sentence_texts(corpus, d_ids, cap_chars=500)
        d_fs = encode_texts(
            variant, "retrieval", fs_texts,
            cache_tag=f"{task}-D-firstsent", role="D",
        )
        d_fs = l2norm(d_fs)

        fire_idx = np.where(gate)[0]
        anchor = d_fs[top1_fp[fire_idx]]  # [G, dim]; first-sent emb of top-1
        q_sub = q_r[fire_idx]
        w = (q_sub * anchor).sum(axis=1).clip(min=0.0)[:, None]
        q_amp = l2norm(q_sub + w * anchor)
        sim_amp = q_amp @ d_r.T  # [G, Nd]; +1x amp sim
        sim_out[fire_idx] = sim_amp

    return score_results(
        rank_to_results(sim_out, q_ids, d_ids, top_k=1000),
        qrels, k_values=K_VALUES,
    )
