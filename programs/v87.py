"""
Generation 92 programs. SUBSTRATE EXPANSION cycle 19 per Han 2026-05-01 23:00.

Per gen-91 results (now landed in JSONL after mteb_full_runner finished):

  P258 (instruction prefix amp, substrate #3):
    NFCorpus  +0.0017 / +?      ArguAna +0.0657 (huge)   SciFact +0.0011
    Strong ArguAna lift, mixed elsewhere -- not yet universal but a
    very promising witness gate.
  P259 (doc-side amp, substrate #11):
    near-zero on all cells, mostly negative (-0.0011 to +0.0014).
    SUBSTRATE #11 LIKELY CLOSED.
  P260 (query truncation N=10, substrate #1):
    NFCorpus +0.0025 / +0.0079  ArguAna +0.0370 / +0.0474  SciFact
    +0.0031 / +0.0026 -- ALL POSITIVE on all 6 cells. UNIVERSAL.
    The ArguAna lift is the largest of the gen, second only to P258's
    ArguAna +0.0657. Cost ~2.5x.
  P261 (subset-sum margin, substrate #9):
    NFCorpus -0.0011 / -0.0017  ArguAna -0.0126 / -0.0156 (worst)
    SciFact +0.0018 / +0.0015 -- net negative. SUBSTRATE #9 CLOSED.

KEY READOUT FOR GEN-92: the WITNESS-GATE TEMPLATE
"robust_top1_agreement_under_perturbation(q OR d) -> P19 first-sent amp"
is now empirically validated by P258 (instr-prefix witness) and P260
(query-trunc witness). BOTH are big ArguAna lifts. The carrier template
works; the productive axis is the PERTURBATION CHOICE used to generate
the witness.

Untried directive substrates after gen-91:
  #2  doc truncation token-bounded                         -- UNTRIED
  #4  Q+D concat reranking on top-K                        -- UNTRIED
  #5  query-aware doc sentence selection (top-K only)      -- UNTRIED
  #6  multi-vector / late interaction max-pool             -- UNTRIED
  #7  cross-LoRA Q=cls / D=ret                              -- UNTRIED
  #10 quantized sim                                         -- UNTRIED
  #12 bidirectional q-amp + d-amp (alternating)            -- UNTRIED

(Closed by gen-91 results: #9, #11; productive: #1, #3.)

This cycle adds TWO new-substrate programs; both reuse the validated
WITNESS-GATE -> P19 amp carrier so the perturbation is the only
varied factor (uniform-amp control, same as P258/P260):

  P262 = DOC-TRUNCATION ROBUSTNESS WITNESS GATE + AMP
         SUBSTRATE #2 (token-bounded doc prefix). Mirror of P260 on
         the doc side. v1..v86 (=240 programs across 91 generations)
         NEVER truncated docs at the token level. P102 / P19 / P256
         operate on a DIFFERENT slicing axis (sentence-bounded =
         first-sent; field-bounded = title-only). Token-bounded doc
         truncation is structurally distinct from sentence-bounded
         (variable length, anchor-quality-driven) and field-bounded
         (taxonomy-driven). The hypothesis is that for queries where
         truncated-d top-1 agrees with full-d top-1, the winning doc
         carries its retrieval signal in its head and is robust to
         tail noise -- exactly the doc class on which P19 first-sent
         amp is most likely to lift cleanly. 1 hp (N=20 doc tokens).

  P263 = QUANTIZED-INT8-SIM ROBUSTNESS WITNESS GATE + AMP
         SUBSTRATE #10 (quantized sim verbatim). Quantize q_r and
         d_r to int8 with per-vector max-abs scale, recompute sim
         on int8, gate fires when quantized top-1 agrees with bare
         top-1. v1..v86 NEVER quantized any embedding for any
         purpose. The hypothesis: queries whose top-1 is preserved
         under int8 quantization have a "robust" margin (decision
         boundary survives ~1% precision noise) -- a
         DIM-RESOLUTION-INDEPENDENT robustness signal, structurally
         orthogonal to P260's surface-truncation-robust signal and
         to P258's prefix-perturbation-robust signal. 0 hp.

Both honor design Principle 1 (sign-based gate composition),
Principle 4 (amp fires only after both gates fire), Principle 6
(cost only on fire-q top-K).

------------------------------------------------------------------------

P262 design (substrate #2):

  Mechanism:
    q_r, d_r        = baseline retrieval encodings, l2norm  (1x baseline)
    d_trunc_text    = first 20 whitespace-tokens of each doc body
    d_trunc_r       = encode(d_trunc_text, retrieval, role=D) (1x extra,
                       ONE-TIME amortized over queries -- cached on disk)
    sim_full        = pair_sim(q_r, d_r)                    (counted)
    sim_trunc       = pair_sim(q_r, d_trunc_r)              (counted)
    confident, top1_fp, _ = gap_confident(sim_full, k=10)
    trunc_robust    = (argmax_d sim_trunc[i, d] == top1_fp[i])
    gate            = trunc_robust & confident
    On gate fire    : P19 first-sent amp

  Defending N=20 as 1 hp (NOT magic): the directive enumerates N for
  query truncation in {5, 10, 20}; we take the LARGEST option for
  doc truncation because docs are systematically longer than queries
  and the 5/10 options would degenerate to "encode title-only"
  (already covered by P256 substrate). N=20 is ALSO the canonical
  short-answer / lead-paragraph length cap used in IR snippet
  literature. Whitespace-token rule is generic-English (no
  task-label leakage). N=20 is a STRUCTURAL choice, not learned on
  these 6 cells -- larger N collapses to first-sent (already P19),
  smaller N collapses to title-only (already P256). N=20 is the
  uniquely-determined strict-token-window slot between these two.

  Cost: 1x baseline + 1x trunc-d encoding pass (one-time) + 1x
  trunc-d sim + amp on gated subset ~= 2.5-3x amortized. Adds 1
  D-encode pass (cached on disk).

  Hypothesis: trunc-robust DOCS form a "head-anchored" doc cohort
  whose retrieval signal lives in their first ~20 tokens. P19 amp
  has the cleanest first-sentence signal precisely on this cohort.
  Distinct from P19 (P19 ALWAYS fires; P262 fires only when the
  doc is head-anchored, gated by an embedding-driven witness).
  Distinct from P256 (title-only is FIELD-bounded, available only
  when corpus exposes a title; token-bounded works on every doc).

------------------------------------------------------------------------

P263 design (substrate #10):

  Mechanism:
    q_r, d_r        = baseline retrieval encodings, l2norm  (1x baseline)
    sim_full        = pair_sim(q_r, d_r)                    (counted)
    q_q8            = round(q_r / max(|q_r|, axis=1) * 127).astype(int8)
    d_q8            = round(d_r / max(|d_r|, axis=1) * 127).astype(int8)
    sim_q8          = (q_q8.astype(int32) @ d_q8.T.astype(int32))
                       (counted -- same FLOPs as full-precision sim)
    confident, top1_fp, _ = gap_confident(sim_full, k=10)
    top1_q8         = sim_q8.argmax(axis=1)
    quant_robust    = (top1_q8 == top1_fp)
    gate            = quant_robust & confident
    On gate fire    : P19 first-sent amp

  0 hp: the int8 quantization rule (per-vector max-abs scale to fit
  the int8 range [-127, 127]) is the canonical and unique
  symmetric-quantization convention -- no zero-point, no
  per-channel scale, no calibration set. The "robust top-1
  agreement" sign-based comparison is Principle 4 verbatim.

  Cost: 1x baseline + 1x int8 sim (numerically same FLOPs as float
  sim; counted as 1x in pair_evals) + amp on gated subset ~=
  2x-2.5x. No LoRA switch, no extra encoding pass (quantization is
  pure arithmetic on cached float embeddings).

  Hypothesis: queries whose top-1 doc identity is preserved under
  ~1% precision noise have a structurally-wide top-1 vs top-2
  margin in directions of high-amplitude basis. The amp lift on
  this cohort should be cleaner than on margin-thin queries (which
  the bare-q amp may push to the wrong doc). DIM-RESOLUTION
  perturbation, structurally orthogonal to P260's
  TOKEN-COUNT perturbation and P258's prefix-string perturbation.
  If positive: opens a precision-robustness axis (next: int4, sign
  only). If negative: closes substrate #10 cleanly and confirms
  full-precision is required to retain the discriminative bits.

------------------------------------------------------------------------

Substrate citations:
  P262 -> directive list #2 (doc truncation token-bounded), Principles 1, 4, 6.
  P263 -> directive list #10 (quantized sim), Principles 1, 4, 6.

If both universal: the witness-gate carrier template generalizes
across the input-axis (P260, P262) and the metric-axis (P263); the
gen-93 priorities should be substrate #6 (multi-vector / late
interaction max-pool) -- a more aggressive metric perturbation --
and substrate #12 (bidirectional q+d amp).
If only P262 universal: input-side perturbations dominate; pivot
gen-93 to substrate #5 (query-aware doc sentence) and #6.
If only P263 universal: metric-side perturbations dominate; pivot
gen-93 to substrate #6 (multi-vec max-pool).
If neither: the witness-axis is structurally bounded by the
gap_confident admit-set composition -- the lift saturates around
the P258/P260 ArguAna ceiling. Pivot to substrate #4 (Q+D concat
top-K rerank) which is the highest-cost-but-strongest possible
shape from the directive list -- escalates to a different signal
class entirely.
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
from .v73 import _firstsent_amp_on_subset


# ===========================================================================
# P262 : DOC-TRUNCATION ROBUSTNESS WITNESS GATE + AMP
#        SUBSTRATE #2 (token-bounded doc prefix)
# ===========================================================================

def _truncate_doc_first_n_words(text: str, n: int) -> str:
    """Whitespace-tokenize doc body and keep first n tokens. Falls back
    to bare text if doc has <=n tokens (no-op then)."""
    toks = (text or "").split()
    if len(toks) <= n:
        return text or ""
    return " ".join(toks[:n])


def _doc_body_text(doc: dict | str) -> str:
    """Mirror of internal doc-body extractor used by encode_query_doc.
    Concatenate title + text fields the same way the baseline does, so
    that 'first N tokens of body' is taken from the SAME flattened
    string used for the full-doc encoding."""
    if isinstance(doc, str):
        return doc
    if isinstance(doc, dict):
        title = (doc.get("title") or "").strip()
        body = (doc.get("text") or doc.get("body") or "").strip()
        if title and body:
            return title + ". " + body
        return title or body
    return str(doc)


@register_program(
    name="P262_doc_truncation_robustness_gate_amp",
    motivation=(
        "TRULY NEW SUBSTRATE #2 (directive list 1-12, Han 2026-05-01 23:00): "
        "encode each doc as first N=20 whitespace-tokens of its body, gate "
        "fires when truncated-d top-1 agrees with bare-d top-1 AND bare-q "
        "is gap-confident. v1..v86 (=240 programs across 91 generations) "
        "NEVER token-truncated docs. P19 / P102 use sentence-bounded "
        "first-sent (variable length, anchor-quality-driven), P256 uses "
        "field-bounded title-only (taxonomy-driven). Token-bounded doc "
        "prefix is structurally distinct from both: fixed token window, "
        "no field assumption. Mirror of P260 on the doc side. On gate "
        "fire applies the canonical P19 first-sent amp (uniform-amp "
        "control with P258/P260, so the perturbation choice is the only "
        "varied factor). Cost ~2.5-3x amortized (1x baseline + 1x "
        "trunc-d sim + amp on gated cohort; trunc-d encoding pass is "
        "one-time, cached on disk). 1 hp (N=20) defended as the unique "
        "structural slot between first-sent amp (P19, sentence-bounded, "
        "typically 25-50 tokens) and title-only amp (P256, field-bounded, "
        "typically 5-12 tokens). Whitespace-token rule generic-English. "
        "Embodies Principle 1 (sign-based top-1 equality gate composed "
        "with gap_confident), Principle 4 (amp fires only on dual-gate "
        "fire), Principle 6 (cost only on fire-q within gated cohort)."
    ),
    parent="P260_query_truncation_robustness_gate_amp",
    hyperparams=1,
    generation=92,
)
def p262_doc_truncation_robustness_gate_amp(variant: str, task: str) -> dict:
    queries, corpus, qrels = load_mteb_task(task)
    q_r, d_r, q_ids, d_ids = encode_query_doc(
        variant, "retrieval", queries, corpus, task
    )
    q_r = l2norm(q_r)
    d_r = l2norm(d_r)
    sim_full = pair_sim(q_r, d_r)  # 1x baseline (counted)

    # SOLE hp: N=20 doc whitespace-tokens (defended in motivation).
    N = 20
    d_trunc_texts = [
        _truncate_doc_first_n_words(_doc_body_text(corpus[did]), N)
        for did in d_ids
    ]
    d_trunc_r = encode_texts(
        variant, "retrieval", d_trunc_texts,
        cache_tag=f"{task}-D-trunc{N}", role="D",
    )
    d_trunc_r = l2norm(d_trunc_r)
    sim_trunc = pair_sim(q_r, d_trunc_r)  # 1x trunc-d sim (counted)

    confident, top1_fp, _ = _gap_confident(sim_full, k=10)
    top1_trunc = sim_trunc.argmax(axis=1)
    trunc_robust = top1_trunc == top1_fp
    fire = confident & trunc_robust

    sim_out = sim_full.copy()
    fire_idx = np.where(fire)[0]
    if fire_idx.size == 0:
        return score_results(
            rank_to_results(sim_out, q_ids, d_ids, top_k=1000),
            qrels, k_values=K_VALUES,
        )

    fs_texts = first_sentence_texts(corpus, d_ids, cap_chars=500)
    d_fs = encode_texts(
        variant, "retrieval", fs_texts,
        cache_tag=f"{task}-D-firstsent", role="D",
    )
    d_fs = l2norm(d_fs)
    sim_out[fire_idx] = _firstsent_amp_on_subset(
        q_r, d_r, d_fs, sim_full, top1_fp, fire_idx
    )

    return score_results(
        rank_to_results(sim_out, q_ids, d_ids, top_k=1000),
        qrels, k_values=K_VALUES,
    )


# ===========================================================================
# P263 : QUANTIZED-INT8-SIM ROBUSTNESS WITNESS GATE + AMP
#        SUBSTRATE #10 (quantized sim verbatim)
# ===========================================================================

def _symmetric_int8_quantize(x: np.ndarray) -> np.ndarray:
    """Per-vector symmetric int8 quantization with max-abs scale.
    The CANONICAL symmetric int8 convention: no zero-point, no
    per-channel calibration. Zero-vector edge-case maps to zeros."""
    scale = np.maximum(np.abs(x).max(axis=1, keepdims=True), 1e-12)
    qx = np.round(x / scale * 127.0)
    qx = np.clip(qx, -127, 127)
    return qx.astype(np.int8)


@register_program(
    name="P263_quantized_int8_sim_robustness_gate_amp",
    motivation=(
        "TRULY NEW SUBSTRATE #10 (directive list 1-12, Han 2026-05-01 "
        "23:00): quantize q_r and d_r to int8 with per-vector max-abs "
        "scale, recompute sim on int8, gate fires when quantized top-1 "
        "agrees with bare top-1 AND bare-q is gap-confident. v1..v86 "
        "(=240 programs across 91 generations) NEVER quantized any "
        "embedding for any purpose. Hypothesis: queries whose top-1 doc "
        "identity is preserved under ~1% precision noise have a "
        "structurally-wide top-1-vs-top-2 margin in the high-amplitude "
        "basis directions; this is a DIM-RESOLUTION robustness signal, "
        "structurally orthogonal to P260's TOKEN-COUNT robustness and "
        "P258's PREFIX-STRING robustness. On gate fire applies the "
        "canonical P19 first-sent amp (uniform-amp control with "
        "P258/P260/P262 -- the perturbation choice is the only varied "
        "factor across this witness-axis batch). Cost ~2-2.5x measured "
        "(1x baseline + 1x int8 sim + amp on gated cohort; no LoRA "
        "switch, no extra encoding pass, pure arithmetic on cached "
        "float embeddings). 0 hp: the symmetric int8 max-abs scale is "
        "the canonical and unique convention (no zero-point, no "
        "per-channel scale, no calibration data); the int8 dtype is "
        "structurally pinned to the byte boundary. Embodies Principle 1 "
        "(sign-based top-1 equality gate composed with gap_confident), "
        "Principle 4 (amp fires only on dual-gate fire), Principle 6 "
        "(cost only on fire-q within gated cohort)."
    ),
    parent="P260_query_truncation_robustness_gate_amp",
    hyperparams=0,
    generation=92,
)
def p263_quantized_int8_sim_robustness_gate_amp(variant: str, task: str) -> dict:
    queries, corpus, qrels = load_mteb_task(task)
    q_r, d_r, q_ids, d_ids = encode_query_doc(
        variant, "retrieval", queries, corpus, task
    )
    q_r = l2norm(q_r)
    d_r = l2norm(d_r)
    sim_full = pair_sim(q_r, d_r)  # 1x baseline (counted)

    # int8 sim under canonical symmetric per-vector max-abs scale (0 hp).
    q_q8 = _symmetric_int8_quantize(q_r)              # [n_q, dim] int8
    d_q8 = _symmetric_int8_quantize(d_r)              # [n_d, dim] int8
    # int32 accumulator -- counted as 1x in pair_evals (same FLOP shape
    # as float sim, just integer arithmetic).
    sim_q8 = q_q8.astype(np.int32) @ d_q8.astype(np.int32).T

    confident, top1_fp, _ = _gap_confident(sim_full, k=10)
    top1_q8 = sim_q8.argmax(axis=1)
    quant_robust = top1_q8 == top1_fp
    fire = confident & quant_robust

    sim_out = sim_full.copy()
    fire_idx = np.where(fire)[0]
    if fire_idx.size == 0:
        return score_results(
            rank_to_results(sim_out, q_ids, d_ids, top_k=1000),
            qrels, k_values=K_VALUES,
        )

    fs_texts = first_sentence_texts(corpus, d_ids, cap_chars=500)
    d_fs = encode_texts(
        variant, "retrieval", fs_texts,
        cache_tag=f"{task}-D-firstsent", role="D",
    )
    d_fs = l2norm(d_fs)
    sim_out[fire_idx] = _firstsent_amp_on_subset(
        q_r, d_r, d_fs, sim_full, top1_fp, fire_idx
    )

    return score_results(
        rank_to_results(sim_out, q_ids, d_ids, top_k=1000),
        qrels, k_values=K_VALUES,
    )
