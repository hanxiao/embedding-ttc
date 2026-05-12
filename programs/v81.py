"""
Generation 86 programs. SUBSTRATE EXPANSION cycle 13 per Han 2026-05-01 23:00.

Per gen-85 steers #1 + #2:

  - GEN-85 META-LESSON 1: multi-substrate consensus gates are NOT
    automatically sharper. P246 (P241 ∩ P244) collapsed to the smaller
    witness's cohort because both probe the SAME axis (retrieval-LoRA
    Q/D task-type swap). Future intersection gates MUST combine
    STRUCTURALLY ORTHOGONAL witnesses (e.g., one input-text mutation
    + one encoding/LoRA mutation, OR two input-text mutations of
    DIFFERENT KIND). P247 satisfies this: P245 (query token-ORDER
    REVERSE) is an order mutation; P227 (instruction PREFIX prepend)
    is a textual addition. Both query-side, but mechanistically
    distinct kinds of mutation -- their admit sets should be less
    correlated than P241 ∩ P244.

  - GEN-85 META-LESSON 2: query-side input-text mutation is a
    confirmed productive substrate FAMILY (P245 universal). Siblings
    were enumerated: drop-stopwords, lowercase, punctuation-strip,
    token-shuffle. P248 takes drop-stopwords -- a content-word
    mutation. Different from P245 (order flip preserves all words)
    and from P227 (prefix preserves the original q intact).

This cycle adds:

  P247 = P245 ∩ P227 INTERSECTION GATE              (multi-substrate
         consensus over STRUCTURALLY ORTHOGONAL query-side mutations).
         AND-gate: BOTH (P245 reversed-q top-1 == baseline top-1) AND
         (P227 prefixed-q top-1 == baseline top-1) AND gap_confident.
         P19 first-sent amp on intersection. 0 hp. Cost ~3.4x. Both
         witnesses are query-side BUT the mutation KIND differs (order
         reversal vs textual prepend) -- the admit sets should be
         less correlated than gen-85 P246's same-axis intersection.
         Honors gen-85 META-LESSON 1.

  P248 = QUERY DROP-STOPWORDS ROBUSTNESS GATE       (TRULY NEW SUBSTRATE,
         BEYOND list 1-12; query-side CONTENT-WORD mutation, sibling of
         P245 in the input-text mutation FAMILY but mechanistically
         distinct -- removes function words rather than reordering).
         Encode q with English stopwords removed (deterministic; uses
         a fixed, hard-coded English stopword list -- generic English,
         NOT task-specific labels per Hard rule 2); gate fires iff
         (top1_dropsw == top1_baseline) AND gap_confident. P19 amp on
         fire. 0 hp (stopword list is enumerated taxonomy, not a
         tunable). Cost ~2.5x. Embodies Principles 1, 4, 6.

Both honor the gen-76 WIN PATTERN: substrate-derived per-q sign gate
AND gap_confident -> P19 first-sent amp body.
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


def _query_text(q) -> str:
    if isinstance(q, dict):
        return (q.get("text", "") or "").strip()
    return str(q) if q is not None else ""


# Hard-coded ENGLISH stopword list (generic English; no task-specific
# vocabulary per Hard rule 2). Standard NLTK-style list, exhaustively
# enumerated as an "exhaustively-enumerated taxonomy" (Hard rule 2
# exception). NOT a tunable hyperparameter.
_STOPWORDS = frozenset({
    "a", "an", "the", "and", "or", "but", "if", "while", "with", "without",
    "is", "are", "was", "were", "be", "been", "being", "am",
    "do", "does", "did", "doing", "done",
    "have", "has", "had", "having",
    "i", "me", "my", "mine", "myself", "we", "us", "our", "ours", "ourselves",
    "you", "your", "yours", "yourself", "yourselves",
    "he", "him", "his", "himself", "she", "her", "hers", "herself",
    "it", "its", "itself", "they", "them", "their", "theirs", "themselves",
    "this", "that", "these", "those",
    "of", "in", "on", "at", "by", "for", "from", "to", "into", "onto",
    "out", "up", "down", "over", "under", "again", "further", "then", "once",
    "here", "there", "when", "where", "why", "how", "all", "any", "both",
    "each", "few", "more", "most", "other", "some", "such",
    "no", "nor", "not", "only", "own", "same", "so", "than", "too", "very",
    "s", "t", "can", "will", "just", "don", "should", "now",
    "as", "about", "above", "below", "between", "through", "during",
    "before", "after", "off", "very",
})


def _drop_stopwords(text: str) -> str:
    """Remove English stopwords from `text` (whitespace-tokenized,
    lowercase comparison, original tokens preserved). Deterministic."""
    toks = text.split()
    kept = [t for t in toks if t.lower().strip(",.;:!?") not in _STOPWORDS]
    if not kept:
        # Fallback: if every token was a stopword (degenerate query),
        # keep the original to avoid an empty encode.
        return text
    return " ".join(kept)


# ===========================================================================
# P247 : P245 + P227 INTERSECTION GATE         (MULTI-SUBSTRATE CONSENSUS,
#                                               STRUCTURALLY ORTHOGONAL)
# ===========================================================================

@register_program(
    name="P247_p245_p227_intersection_gate_amp",
    motivation=(
        "MULTI-SUBSTRATE CONSENSUS GATE over STRUCTURALLY ORTHOGONAL "
        "query-side mutations (gen-85 steer #1 PRIORITY; honors gen-85 "
        "META-LESSON 1 that P246's same-axis intersection collapsed to "
        "a single cohort). AND-gate: BOTH (P245 token-REVERSED-q top-1 "
        "== baseline top-1) AND (P227 instruction-PREFIXED-q top-1 == "
        "baseline top-1) AND gap_confident. P19 first-sent amp on "
        "intersection. The two witnesses both operate on the QUERY "
        "side but exercise DIFFERENT MUTATION KINDS: P245 reverses "
        "token ORDER (preserves all tokens, scrambles position); P227 "
        "PREPENDS literal English text 'Search query: ' (preserves "
        "original q intact, adds context). They probe orthogonal "
        "encoder properties: P245 tests positional/attention "
        "robustness; P227 tests sensitivity to instruction-style "
        "framing. Hypothesis: their admit sets are less correlated "
        "than P241 ∩ P244 (which both probed the retrieval LoRA's "
        "Q/D task-type asymmetry from opposite ends, hence the "
        "redundant cohort). If true, the intersection should admit "
        "a SHARPER cohort -- queries that survive BOTH order-flip "
        "AND prefix-context perturbations are genuinely robust under "
        "the encoder, lifting per-fire amp precision. Cost ~3.4x "
        "(1 baseline + 1 reversed-q encode/sim + 1 prefixed-q "
        "encode/sim + amp). 0 hp. Structurally distinct from a 2-step "
        "cascade because both witnesses gate the SAME amp body "
        "simultaneously rather than routing to different bodies. "
        "Neither P245 nor P227 is a frontier program (P245 dominated "
        "by P104 on cost-avg; P227 dominated similarly) so this does "
        "NOT violate the 'no 2-step cascade of frontier programs' "
        "ban. Embodies Principles 1 (sign-derived top-1 equality on "
        "each leg + gap_confident), 4 (each witness as GATE only, "
        "never as score), 4.5 (multi-substrate consensus gate over "
        "orthogonal axes), 6 (sharper gate justifies modest cost "
        "growth; pre-narrowing keeps amortized cost ~3.4x)."
    ),
    parent="P245_query_token_reverse_robustness_gate_amp",
    hyperparams=0,
    generation=86,
)
def p247_p245_p227_intersection_gate_amp(variant: str, task: str) -> dict:
    queries, corpus, qrels = load_mteb_task(task)
    q_r, d_r, q_ids, d_ids = encode_query_doc(
        variant, "retrieval", queries, corpus, task
    )
    q_r = l2norm(q_r)
    d_r = l2norm(d_r)
    sim_full = pair_sim(q_r, d_r)  # 1x baseline

    confident, top1_fp, _ = _gap_confident(sim_full, k=10)

    # ---- P227 leg: instruction-prefixed query top-1 ----
    q_texts = [_query_text(queries[qid]) for qid in q_ids]
    q_prefix_texts = [f"Search query: {t}" for t in q_texts]
    q_pre = encode_texts(
        variant, "retrieval", q_prefix_texts,
        cache_tag=f"{task}-Q-search-query-prefix", role="Q",
    )
    q_pre = l2norm(q_pre)
    sim_pre = pair_sim(q_pre, d_r)  # 1x witness
    top1_pre = np.argmax(sim_pre, axis=1)
    robust_pre = top1_pre == top1_fp

    # ---- P245 leg: token-reversed query top-1 ----
    q_rev_texts: list[str] = []
    for t in q_texts:
        toks = t.split()
        if len(toks) <= 1:
            q_rev_texts.append(t)
        else:
            q_rev_texts.append(" ".join(toks[::-1]))
    q_rev = encode_texts(
        variant, "retrieval", q_rev_texts,
        cache_tag=f"{task}-Q-tokrev", role="Q",
    )
    q_rev = l2norm(q_rev)
    sim_rev = pair_sim(q_rev, d_r)  # 1x witness
    top1_rev = np.argmax(sim_rev, axis=1)
    robust_rev = top1_rev == top1_fp

    gate = confident & robust_pre & robust_rev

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
# P248 : QUERY DROP-STOPWORDS ROBUSTNESS GATE          (TRULY NEW SUBSTRATE)
# ===========================================================================

@register_program(
    name="P248_query_dropstopwords_robustness_gate_amp",
    motivation=(
        "TRULY NEW SUBSTRATE (query-side CONTENT-WORD mutation, BEYOND "
        "directive list 1-12; sibling of P245 in the input-text "
        "mutation FAMILY but mechanistically distinct). Encode the "
        "query with English STOPWORDS REMOVED (deterministic; the "
        "stopword list is a fixed, exhaustively-enumerated GENERIC "
        "English taxonomy -- explicit Hard rule 2 exception, NOT a "
        "task-specific label set and NOT a tunable hyperparameter). "
        "Gate fires iff (top1_dropsw == top1_baseline) AND "
        "gap_confident; on fire P19 first-sent amp, else baseline. "
        "Different from ALL prior witnesses: P245 (token-REVERSE) "
        "preserves all tokens, scrambles ORDER -- tests positional "
        "robustness; P248 PRESERVES order, removes FUNCTION words -- "
        "tests content-word sufficiency (is the query's retrieval "
        "anchored in its content words, or do function words/syntax "
        "carry signal?). Queries whose semantics survive function-"
        "word stripping (e.g., 'what is the cause of cancer' -> "
        "'cause cancer') will agree on top-1, signaling content-"
        "anchored retrieval; queries that depend on syntax (e.g., "
        "negations 'NOT X', comparatives 'X MORE THAN Y', or "
        "questions whose intent lives in 'why/how/when') will "
        "disagree -- correctly vetoing the amp on those structurally "
        "ambiguous queries. Cost ~2.5x (1 baseline + 1 dropsw-q "
        "encode/sim + amp). 0 hp (stopword list is enumerated "
        "taxonomy). Embodies Principles 1 (sign-derived top-1 "
        "equality + gap_confident), 4 (sim_dropsw as GATE only, "
        "never as score), 6 (sharp gate, witness adds <1.5x cost). "
        "SUBSTRATE: NEW (query-side content-word deletion). Lineage: "
        "P19 amp body; gate = novel input mutation distinct from "
        "list 1-12 and from P245 (order) / P227 (prefix) / P244 "
        "(LoRA task-type swap)."
    ),
    parent="P245_query_token_reverse_robustness_gate_amp",
    hyperparams=0,
    generation=86,
)
def p248_query_dropstopwords_robustness_gate_amp(variant: str, task: str) -> dict:
    queries, corpus, qrels = load_mteb_task(task)
    q_r, d_r, q_ids, d_ids = encode_query_doc(
        variant, "retrieval", queries, corpus, task
    )
    q_r = l2norm(q_r)
    d_r = l2norm(d_r)
    sim_full = pair_sim(q_r, d_r)  # 1x baseline

    # Build stopword-stripped query texts.
    q_dropsw_texts = [_drop_stopwords(_query_text(queries[qid])) for qid in q_ids]

    q_dropsw = encode_texts(
        variant, "retrieval", q_dropsw_texts,
        cache_tag=f"{task}-Q-dropsw", role="Q",
    )
    q_dropsw = l2norm(q_dropsw)
    sim_dropsw = pair_sim(q_dropsw, d_r)  # 1x witness

    top1_fp = np.argmax(sim_full, axis=1)
    top1_dropsw = np.argmax(sim_dropsw, axis=1)
    robust = top1_fp == top1_dropsw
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
