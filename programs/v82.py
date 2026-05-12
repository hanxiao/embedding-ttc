"""
Generation 87 programs. SUBSTRATE EXPANSION cycle 14 per Han 2026-05-01 23:00.

Per gen-86 steers #2 (PRIORITY: orthogonal-across-dimensions intersection)
and #3 (PRIORITY: NEW input-mutation sibling -- punctuation-strip):

  - GEN-86 META-LESSON 1: orthogonal CONSENSUS GATES over query-side
    input mutations (P247: P245 reverse + P227 prefix) collapsed to
    the same admit set as single-witness P244 -- the witness-axis is
    downstream of gap_confident's admit set, ALL query-side input
    mutations agree on the same ~30% confident cohort. The genuinely
    orthogonal axis is INPUT-side x ENCODING-side: one witness
    mutates input TEXT (P248 drop-stopwords -- preserves order +
    content semantics, removes function words), the other mutates
    NUMERICAL ENCODING (P226 int8 quantization -- preserves text
    + LoRA, mutates precision). These are admit-set generators on
    STRUCTURALLY DIFFERENT MACHINERY (the encoder's text-processing
    stack vs its numerical precision tolerance) -- their cohorts
    should be less correlated than any pair of within-axis witnesses.

  - GEN-86 META-LESSON 3: drop-stopwords beat token-reverse on small-NF
    + nano-NF -- the input-mutation FAMILY rewards removing low-signal
    function tokens more than scrambling order. Punctuation-strip is
    the next sibling along this same axis (preserves alphanumeric
    content + word order + capitalization, removes only punctuation).
    A different KIND of low-signal token deletion than drop-stopwords:
    function words are SEMANTIC connectives, punctuation is SYNTACTIC
    delimiter -- mechanistically distinct admit-set generators.

This cycle adds:

  P249 = P248 + P226 CROSS-DIMENSIONAL INTERSECTION GATE
         (RECOMBINATION; gen-86 steer #2 PRIORITY).
         AND-gate: BOTH (P248 dropsw-q top-1 == baseline top-1) AND
         (P226 int8 top-1 == baseline top-1) AND gap_confident.
         P19 first-sent amp on intersection. The two witnesses are
         STRUCTURALLY ORTHOGONAL across machinery (input-text mutation
         vs numerical-precision mutation), not just within the
         query-side input axis -- intended to break the gen-85/86
         redundancy ceiling on consensus gates. Cost ~3.5x. 0 hp.

  P250 = QUERY PUNCTUATION-STRIP ROBUSTNESS GATE
         (TRULY NEW SUBSTRATE, BEYOND list 1-12; query-side
         input-text mutation sibling of P248 in the input-mutation
         FAMILY but mechanistically distinct -- removes SYNTACTIC
         delimiters rather than SEMANTIC function words).
         Encode q with all punctuation removed (deterministic; uses
         a fixed punctuation char-class -- exhaustively-enumerated
         GENERIC English typographic marks; explicit Hard rule 2
         exception, NOT a tunable). Gate fires iff
         (top1_punctstrip == top1_baseline) AND gap_confident.
         P19 first-sent amp on fire. Cost ~2.5x. 0 hp.

Both honor the gen-76 WIN PATTERN: substrate-derived per-q sign gate
AND gap_confident -> P19 first-sent amp body.
"""
from __future__ import annotations

import string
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
from .v81 import _drop_stopwords, _query_text


# Hard-coded GENERIC English punctuation char-class (string.punctuation
# is the canonical Python enumeration: !"#$%&'()*+,-./:;<=>?@[\]^_`{|}~ ).
# This is an exhaustively-enumerated taxonomy of generic English
# typographic marks (Hard rule 2 exception), NOT a tunable hyperparameter
# and NOT task-specific vocabulary.
_PUNCT_TRANSLATE_TABLE = str.maketrans("", "", string.punctuation)


def _strip_punctuation(text: str) -> str:
    """Remove all ASCII punctuation from `text`. Preserves word order,
    case, and all alphanumeric content. Deterministic."""
    out = text.translate(_PUNCT_TRANSLATE_TABLE)
    # Collapse any whitespace runs created by punctuation removal.
    out = " ".join(out.split())
    if not out:
        # Fallback: degenerate query consisting entirely of punctuation;
        # keep original to avoid an empty encode.
        return text
    return out


# ===========================================================================
# P249 : P248 + P226 CROSS-DIMENSIONAL INTERSECTION GATE
#        (RECOMBINATION; STRUCTURALLY ORTHOGONAL ACROSS MACHINERY)
# ===========================================================================

@register_program(
    name="P249_p248_p226_cross_dim_intersection_gate_amp",
    motivation=(
        "CROSS-DIMENSIONAL CONSENSUS GATE over STRUCTURALLY ORTHOGONAL "
        "witnesses across DIFFERENT MACHINERY (gen-86 steer #2 "
        "PRIORITY; honors gen-86 META-LESSON 1 that within-axis "
        "consensus gates collapse to the smaller witness's cohort -- "
        "P247 (P245+P227, both query-side input mutations) returned "
        "IDENTICAL deltas to single-witness P244, confirming all "
        "within-axis query-side mutations admit the same ~30% "
        "confident cohort). AND-gate: BOTH (P248 drop-stopwords-q "
        "top-1 == baseline top-1) AND (P226 int8-quantized top-1 == "
        "baseline top-1) AND gap_confident. P19 first-sent amp on "
        "intersection. The two witnesses are admit-set generators on "
        "STRUCTURALLY DIFFERENT MACHINERY: P248 mutates the encoder's "
        "INPUT-TEXT processing path (drops function-word tokens before "
        "encoding); P226 mutates the encoder's NUMERICAL OUTPUT "
        "precision (int8 quantization of the produced embeddings). "
        "P248 leaves the embedding precision intact but feeds a "
        "different token sequence; P226 feeds the SAME token sequence "
        "but degrades the resulting vector's numerical resolution. "
        "These probe orthogonal failure modes of the encoder -- input-"
        "text robustness vs precision robustness -- so their admit "
        "cohorts should be MUCH less correlated than any pair of "
        "within-axis (e.g. order-flip + prefix, both query-text edits) "
        "witnesses. Hypothesis: the cross-dimensional intersection "
        "produces a SHARPER cohort -- queries that survive BOTH input "
        "perturbation AND precision degradation are doubly-anchored "
        "and yield higher per-fire amp precision, lifting min above "
        "+0.00113 (the gap_confident-bound ceiling that has held for "
        "16 within-axis substrate-witness probes). Cost ~3.5x (1 "
        "baseline + 1 dropsw-q encode/sim + 1 int8 sim recompute on "
        "existing embs + amp). 0 hp. Structurally distinct from a "
        "2-step cascade because both witnesses gate the SAME amp body "
        "simultaneously rather than routing to different bodies. "
        "Neither P248 nor P226 is a frontier program (P248 is a "
        "marginal sub-2.5x universal; P226 is a universal but "
        "dominated by P104) so this does NOT violate the 'no 2-step "
        "cascade of frontier programs' ban. Embodies Principles 1 "
        "(sign-derived top-1 equality on each leg + gap_confident), "
        "4 (each witness as GATE only, never as score), 4.5 (multi-"
        "substrate consensus over CROSS-DIMENSIONAL orthogonal "
        "machinery), 6 (sharper gate justifies modest cost growth)."
    ),
    parent="P248_query_dropstopwords_robustness_gate_amp",
    hyperparams=0,
    generation=87,
)
def p249_p248_p226_cross_dim_intersection_gate_amp(variant: str, task: str) -> dict:
    queries, corpus, qrels = load_mteb_task(task)
    q_r, d_r, q_ids, d_ids = encode_query_doc(
        variant, "retrieval", queries, corpus, task
    )
    q_r = l2norm(q_r)
    d_r = l2norm(d_r)
    sim_full = pair_sim(q_r, d_r)  # 1x baseline

    confident, top1_fp, _ = _gap_confident(sim_full, k=10)

    # ---- P248 leg: drop-stopwords query top-1 (input-text mutation) ----
    q_dropsw_texts = [_drop_stopwords(_query_text(queries[qid])) for qid in q_ids]
    q_dropsw = encode_texts(
        variant, "retrieval", q_dropsw_texts,
        cache_tag=f"{task}-Q-dropsw", role="Q",
    )
    q_dropsw = l2norm(q_dropsw)
    sim_dropsw = pair_sim(q_dropsw, d_r)  # 1x witness
    top1_dropsw = np.argmax(sim_dropsw, axis=1)
    robust_dropsw = top1_dropsw == top1_fp

    # ---- P226 leg: int8-quantized sim top-1 (numerical-precision mutation) ----
    def _int8_quantize(x: np.ndarray) -> np.ndarray:
        max_abs = np.maximum(
            np.max(np.abs(x), axis=-1, keepdims=True), 1e-12
        )
        scale = 127.0 / max_abs
        q_int = np.clip(np.round(x * scale), -127.0, 127.0)
        return q_int / scale

    q_q = _int8_quantize(q_r)
    d_q = _int8_quantize(d_r)
    sim_int8 = pair_sim(q_q, d_q)  # 1x witness (same embeddings, recomputed sim)
    top1_int8 = np.argmax(sim_int8, axis=1)
    robust_int8 = top1_int8 == top1_fp

    gate = confident & robust_dropsw & robust_int8

    sim_out = sim_full.copy()
    if gate.any():
        fs_texts = first_sentence_texts(corpus, d_ids, cap_chars=500)
        d_fs = encode_texts(
            variant, "retrieval", fs_texts,
            cache_tag=f"{task}-D-firstsent", role="D",
        )
        d_fs = l2norm(d_fs)
        fire_idx = np.where(gate)[0]
        sim_out[fire_idx] = _firstsent_amp_on_subset(
            q_r, d_r, d_fs, sim_full, top1_fp, fire_idx
        )

    return score_results(
        rank_to_results(sim_out, q_ids, d_ids, top_k=1000),
        qrels, k_values=K_VALUES,
    )


# ===========================================================================
# P250 : QUERY PUNCTUATION-STRIP ROBUSTNESS GATE       (TRULY NEW SUBSTRATE)
# ===========================================================================

@register_program(
    name="P250_query_punctstrip_robustness_gate_amp",
    motivation=(
        "TRULY NEW SUBSTRATE (query-side SYNTACTIC-DELIMITER mutation, "
        "BEYOND directive list 1-12; sibling of P248 in the input-text "
        "mutation FAMILY but mechanistically distinct -- removes "
        "punctuation rather than function words). Encode the query "
        "with ALL ASCII punctuation removed (deterministic; uses "
        "Python's string.punctuation -- a fixed, exhaustively-"
        "enumerated GENERIC English typographic char-class, explicit "
        "Hard rule 2 exception, NOT a task-specific vocabulary and "
        "NOT a tunable hyperparameter). Gate fires iff "
        "(top1_punctstrip == top1_baseline) AND gap_confident; on "
        "fire P19 first-sent amp, else baseline. Different from ALL "
        "prior input-mutation witnesses: P245 (token-REVERSE) "
        "preserves all tokens, scrambles ORDER -- positional "
        "robustness; P248 (DROP-STOPWORDS) preserves order + "
        "punctuation, removes SEMANTIC function words -- content-"
        "anchor robustness; P227 (INSTRUCTION-PREFIX) preserves "
        "original q intact, PREPENDS context -- framing sensitivity; "
        "P250 preserves order + capitalization + alphanumeric content, "
        "removes only SYNTACTIC delimiters (commas, periods, "
        "question marks, parens, hyphens, etc.) -- tests whether "
        "punctuation carries discriminative signal in the encoder's "
        "tokenization or attention. Mechanistically distinct admit-"
        "set generator from P248: dropping function words may flip "
        "queries whose intent lives in syntax (negations, "
        "comparatives) but punctuation-strip leaves negations + "
        "comparatives + question words intact -- so P250 will admit "
        "a DIFFERENT cohort. Queries whose punctuation carries "
        "structural signal (e.g., 'X vs Y?' may parse differently "
        "without '?'; quoted phrases may lose phrase-binding) will "
        "fail the witness; queries whose semantics are punctuation-"
        "invariant (most factoid queries) will pass. Cost ~2.5x "
        "(1 baseline + 1 punctstrip-q encode/sim + amp). 0 hp "
        "(punctuation char-class is enumerated taxonomy). Embodies "
        "Principles 1 (sign-derived top-1 equality + gap_confident), "
        "4 (sim_punctstrip as GATE only, never as score), 6 (sharp "
        "gate, witness adds <1.5x cost). SUBSTRATE: NEW (query-side "
        "punctuation deletion). Lineage: P19 amp body; gate = novel "
        "input mutation distinct from list 1-12 and from P245 "
        "(order) / P248 (function-words) / P227 (prefix) / P244 "
        "(LoRA task-type swap)."
    ),
    parent="P248_query_dropstopwords_robustness_gate_amp",
    hyperparams=0,
    generation=87,
)
def p250_query_punctstrip_robustness_gate_amp(variant: str, task: str) -> dict:
    queries, corpus, qrels = load_mteb_task(task)
    q_r, d_r, q_ids, d_ids = encode_query_doc(
        variant, "retrieval", queries, corpus, task
    )
    q_r = l2norm(q_r)
    d_r = l2norm(d_r)
    sim_full = pair_sim(q_r, d_r)  # 1x baseline

    # Build punctuation-stripped query texts.
    q_punctstrip_texts = [
        _strip_punctuation(_query_text(queries[qid])) for qid in q_ids
    ]

    q_punctstrip = encode_texts(
        variant, "retrieval", q_punctstrip_texts,
        cache_tag=f"{task}-Q-punctstrip", role="Q",
    )
    q_punctstrip = l2norm(q_punctstrip)
    sim_punctstrip = pair_sim(q_punctstrip, d_r)  # 1x witness

    top1_fp = np.argmax(sim_full, axis=1)
    top1_punctstrip = np.argmax(sim_punctstrip, axis=1)
    robust = top1_fp == top1_punctstrip
    confident, _, _ = _gap_confident(sim_full, k=10)
    gate = robust & confident

    sim_out = sim_full.copy()
    if gate.any():
        fs_texts = first_sentence_texts(corpus, d_ids, cap_chars=500)
        d_fs = encode_texts(
            variant, "retrieval", fs_texts,
            cache_tag=f"{task}-D-firstsent", role="D",
        )
        d_fs = l2norm(d_fs)
        fire_idx = np.where(gate)[0]
        sim_out[fire_idx] = _firstsent_amp_on_subset(
            q_r, d_r, d_fs, sim_full, top1_fp, fire_idx
        )

    return score_results(
        rank_to_results(sim_out, q_ids, d_ids, top_k=1000),
        qrels, k_values=K_VALUES,
    )
