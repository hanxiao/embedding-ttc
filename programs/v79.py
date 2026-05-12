"""
Generation 84 programs. SUBSTRATE EXPANSION cycle 11 per Han 2026-05-01 23:00.

Gen-83 META-LESSON 2: ASYMMETRIC ENCODING (doc-as-query) is a NEW witness
primitive that confirmed the substrate-witness axis is OPEN beyond the
directive's enumerated list 1-12. P241 (HyDE-via-top1) succeeded as
universal but Pareto-dominated by P104 at 2x. Gen-83 also confirmed that
substrate #2 has multiple non-equivalent positional variants -- P230
(head) and P242 (tail) both universal and admit DIFFERENT cohorts on the
same substrate.

This cycle takes the two PRIORITY paths from gen-83 steers:

  P243 = DOC MIDDLE-N TOK ROBUSTNESS GATE. Substrate #2 third position
         variant. Head (P230) and tail (P242) are universal; middle is
         the ONLY untested position on the same substrate. The middle
         slice skips both intro and conclusion -- captures body
         discussion. Structurally orthogonal admit set vs head and
         tail. Gen-83 steer #1 PRIORITY.

  P244 = QUERY-AS-PASSAGE ROBUSTNESS GATE. ASYMMETRIC ENCODING family
         expansion (BEYOND list 1-12). Inverse of P241: encode the QUERY
         under retrieval.PASSAGE LoRA (asymmetric vs natural retrieval.
         QUERY encoding) and check whether the q-as-passage top-1
         matches the baseline top-1. Different from P241 (which encodes
         doc-as-query): P244 encodes query-as-passage. The two witnesses
         span the bidirectional asymmetric-encoding axis. Gen-83 steer
         #2 PRIORITY.

Both honor the gen-76 WIN PATTERN (substrate-derived per-q sign gate AND
gap_confident -> P19 first-sent amp body). Each has 0-1 hp.

----------------------------------------------------------------------------

P243 = DOC MIDDLE-N TOK ROBUSTNESS GATE              (SUBSTRATE #2 var)

  Mechanism:
    q_r, d_r       = baseline retrieval encodings, l2norm.
    sim_full       = q_r @ d_r.T                                   (1x baseline)
    For each doc d:
      toks = d.split()
      mid_text(d) = " ".join(toks[max(0,len(toks)//2 - N//2) : ...+N])  N=128
    d_mid          = encode(mid_text, retrieval.passage)           (1x witness)
    sim_mid        = q_r @ d_mid.T
    top1_fp        = argmax sim_full
    top1_mid       = argmax sim_mid
    robust         = (top1_fp == top1_mid)                         (sign-derived)
    confident      = gap_12 > gap_2_10                             (Principle 1)
    gate           = robust AND confident
    On fire: P19 first-sent amp on the gated subset.
    Else: baseline.

  Why DIFFERENT from P230 (head) and P242 (tail):
    Many corpora have intro-first / conclusion-last structure. Middle
    captures BODY content (mechanism description in NFCorpus medical
    abstracts, evidence chain in SciFact, argument elaboration in
    ArguAna). A middle-witness will admit/veto a DIFFERENT cohort than
    head- or tail-witnesses; the three are structurally orthogonal D-
    side text mutations on the same substrate. Head/middle/tail form a
    natural 3-position witness axis on substrate #2.

  Cost analysis: ~3x (1 extra D-encode + 1 extra full sim).

  Hyperparams: 1 (N=128 token cap; identical to P230/P242 for ablation
    parity across the three positional variants).

  Embodies Principles 1 (sign-derived equality + gap_confident),
    4 (sim_mid as GATE only, never as score),
    6 (witness lives only at GATE level; amp body unchanged).

  SUBSTRATE: #2 variant (middle position). Lineage: P19 amp body
    (universal since gen-26); gate = directive substrate #2 third
    position (after P230 head + P242 tail).

----------------------------------------------------------------------------

P244 = QUERY-AS-PASSAGE ROBUSTNESS GATE              (NEW SUBSTRATE)

  Mechanism:
    q_r, d_r       = baseline retrieval encodings, l2norm.
    sim_full       = q_r @ d_r.T                                   (1x baseline)
    q_p            = encode(q_text, retrieval.PASSAGE)             (asymmetric)
    sim_qp         = q_p @ d_r.T                                   (1x witness)
    top1_fp        = argmax sim_full
    top1_qp        = argmax sim_qp
    robust         = (top1_fp == top1_qp)                          (sign-derived)
    confident      = gap_12 > gap_2_10                             (Principle 1)
    gate           = robust AND confident
    On fire: P19 first-sent amp on the gated subset.
    Else: baseline.

  Why TRULY NEW SUBSTRATE (vs all prior programs):
    - P241 encodes the DOC-AS-QUERY (doc text under retrieval.QUERY
      LoRA) as a self-retrieval check. P244 inverts the asymmetry:
      encode the QUERY-AS-PASSAGE (query text under retrieval.PASSAGE
      LoRA) and check whether the query "behaves like a passage" in
      retrieving its own baseline top-1. The two together span the
      BIDIRECTIONAL asymmetric-encoding axis on the same retrieval
      LoRA pair (Q-side / D-side task type swap).
    - All prior gen-76+ universal witnesses (P226 int8, P227 instr-
      prefix, P229 d-amp orientation, P230 head trunc, P231 subset-
      sum, P232 multi-vec, P234 bidirectional, P236 TM/TM, P238 Q+D
      concat, P241 HyDE-via-top1, P242 tail trunc) work WITHIN the
      retrieval task type or use a DIFFERENT LoRA. P244 stays in the
      retrieval LoRA family but flips the query's task type to
      passage -- a genuinely new witness shape.
    - Different from P227 (instruction prefix): P227 prepends literal
      English text; P244 changes the LoRA task-type prompt embedding
      that the encoder injects under-the-hood. Two separate substrates.
    - Different from P164 (q-projection on top-3 subspace): P244 re-
      encodes the query under a different task type; P164 is pure
      linear algebra on the original encoding.

  Cost analysis: ~1.3x (1 extra Q-encode under PASSAGE LoRA + 1 extra
    full sim). Q-encode is a tiny fraction of pair-sim cost.

  Hyperparams: 0.

  Embodies Principles 1 (sign-derived equality + gap_confident),
    4 (sim_qp as GATE only, never as score),
    6 (sharp gate; witness adds <0.5x cost).

  SUBSTRATE: NEW (query-as-passage asymmetric LoRA-task-type encoding).
    Lineage: P19 amp body; gate = inverse of P241 along the asymmetric
    encoding axis. Gen-83 steer #2 PRIORITY.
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


def _doc_text(d) -> str:
    if isinstance(d, dict):
        return (d.get("title", "") + " " + d.get("text", "")).strip()
    return str(d) if d is not None else ""


def _query_text(q) -> str:
    if isinstance(q, dict):
        return (q.get("text", "") or "").strip()
    return str(q) if q is not None else ""


# ===========================================================================
# P243 : DOC MIDDLE-N TOK ROBUSTNESS GATE              (SUBSTRATE #2 var)
# ===========================================================================

@register_program(
    name="P243_doc_middle128tok_robustness_gate_amp",
    motivation=(
        "SUBSTRATE #2 third positional variant (doc MIDDLE-N tokens). "
        "P230 tested HEAD (first-128); P242 tested TAIL (last-128); "
        "MIDDLE is the only untested position on the same substrate. "
        "Slice tokens centered at len/2 with width N=128. Captures body "
        "discussion (mechanism in NFCorpus, evidence chain in SciFact, "
        "argument elaboration in ArguAna), skipping intro and conclusion. "
        "Different ADMIT SET than head and tail witnesses on the same "
        "substrate -- three structurally orthogonal D-side text mutations "
        "form a natural positional axis. Combined with gap_confident gate, "
        "fires P19 first-sent amp on the agreement set. Cost ~3x (1 extra "
        "D-encode + 1 extra full sim). 1 hp (N=128 for ablation parity "
        "with P230/P242). Embodies Principles 1, 4, 6. SUBSTRATE: #2 "
        "variant (middle position). Gen-83 steer #1 PRIORITY."
    ),
    parent="P19_firstsent_anchor_amp",
    hyperparams=1,
    generation=84,
)
def p243_doc_middle128tok_robustness_gate_amp(variant: str, task: str) -> dict:
    queries, corpus, qrels = load_mteb_task(task)
    q_r, d_r, q_ids, d_ids = encode_query_doc(
        variant, "retrieval", queries, corpus, task
    )
    q_r = l2norm(q_r)
    d_r = l2norm(d_r)
    sim_full = pair_sim(q_r, d_r)  # 1x baseline

    N = 128  # SOLE hp; middle slice token cap (parity with P230/P242).
    d_mid_texts: list[str] = []
    for did in d_ids:
        t = _doc_text(corpus[did])
        toks = t.split()
        if len(toks) <= N:
            d_mid_texts.append(t)
        else:
            mid = len(toks) // 2
            lo = max(0, mid - N // 2)
            hi = lo + N
            d_mid_texts.append(" ".join(toks[lo:hi]))

    d_mid = encode_texts(
        variant, "retrieval", d_mid_texts,
        cache_tag=f"{task}-D-mid{N}tok", role="D",
    )
    d_mid = l2norm(d_mid)
    sim_mid = pair_sim(q_r, d_mid)  # 1x witness

    top1_fp = np.argmax(sim_full, axis=1)
    top1_mid = np.argmax(sim_mid, axis=1)
    robust = top1_fp == top1_mid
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


# ===========================================================================
# P244 : QUERY-AS-PASSAGE ROBUSTNESS GATE             (NEW SUBSTRATE)
# ===========================================================================

@register_program(
    name="P244_query_as_passage_robustness_gate_amp",
    motivation=(
        "TRULY NEW SUBSTRATE (asymmetric encoding family expansion, "
        "BEYOND directive list 1-12). Inverse of P241 along the "
        "bidirectional asymmetric-encoding axis: encode the QUERY under "
        "the retrieval.PASSAGE LoRA task type (asymmetric vs natural "
        "retrieval.QUERY encoding). Check whether the q-as-passage top-1 "
        "matches baseline top-1; if YES the (q, top1) pair is doubly-"
        "anchored across both task-type encodings. Together with P241 "
        "(doc-as-query) this spans the full Q/D task-type swap surface. "
        "Different from P227 (instruction prefix prepends English text); "
        "P244 changes the LoRA task-type prompt embedding the encoder "
        "injects internally. Different from all prior witnesses which "
        "stay within the retrieval.QUERY task type or use a DIFFERENT "
        "LoRA. Combined with gap_confident gate, fires P19 first-sent "
        "amp on agreement set. Cost ~1.3x (1 extra Q-encode under "
        "passage task type + 1 extra full sim). 0 hp. Embodies Principles "
        "1 (sign-derived equality + gap_confident), 4 (sim_qp as GATE "
        "only), 6 (sharp gate, witness adds <0.5x cost). SUBSTRATE: NEW "
        "(query-as-passage asymmetric LoRA-task-type encoding). Lineage: "
        "P19 amp body; gate = inverse of P241 along Q/D task-type axis. "
        "Gen-83 steer #2 PRIORITY."
    ),
    parent="P19_firstsent_anchor_amp",
    hyperparams=0,
    generation=84,
)
def p244_query_as_passage_robustness_gate_amp(variant: str, task: str) -> dict:
    queries, corpus, qrels = load_mteb_task(task)
    q_r, d_r, q_ids, d_ids = encode_query_doc(
        variant, "retrieval", queries, corpus, task
    )
    q_r = l2norm(q_r)
    d_r = l2norm(d_r)
    sim_full = pair_sim(q_r, d_r)  # 1x baseline

    # Encode queries under retrieval.PASSAGE task type (asymmetric).
    # Use role="D" so encode_texts dispatches task_type_d_for("retrieval")
    # = retrieval.passage. The cache tag scopes this asymmetric encoding
    # by task so it does not collide with the natural Q encoding.
    q_texts = [_query_text(queries[qid]) for qid in q_ids]
    q_p = encode_texts(
        variant, "retrieval", q_texts,
        cache_tag=f"{task}-Q-as-passage", role="D",
    )
    q_p = l2norm(q_p)
    sim_qp = pair_sim(q_p, d_r)  # 1x witness

    top1_fp = np.argmax(sim_full, axis=1)
    top1_qp = np.argmax(sim_qp, axis=1)
    robust = top1_fp == top1_qp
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
