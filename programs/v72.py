"""
Generation 77 programs. SUBSTRATE EXPANSION cycle 4 per Han 2026-05-01 23:00.

Following gen-76 steer:
  - P226 (int8 robustness witness gate + P19 amp) was the FIRST positive
    substrate-expansion result -- Pareto-co-located with P104 at 2x.
  - The win pattern is CONFIRM-BEFORE-AMP: a substrate-derived per-query
    sign gate AND gap_confident -> known frontier amp body.
  - Try the same template with three more substrates from list #1-#12:
       #3  instruction prefix as ROBUSTNESS GATE  (NOT blend)
       #1  query truncation as ROBUSTNESS GATE   (NOT blend; first-N tokens)
       #11 doc-side amp as VETO GATE              (compute, never apply)

Three new programs (NONE recombination):

  P227 = SUBSTRATE #3 instruction prefix as ROBUSTNESS GATE.
         Encode q with prefix "Search query: "; check top-1 agreement with
         raw q encoding; if agree AND gap_confident, apply P19 first-sent
         anchor amp; else baseline. Prefix is a fixed structural string
         (Principle 2 generic English; not a task-specific template).
         0 hp. Cost ~3x.

  P228 = SUBSTRATE #1 query truncation as ROBUSTNESS GATE.
         Encode q first-10 whitespace tokens (head); check top-1 agreement
         with full-q encoding; if agree AND gap_confident, apply P19 amp;
         else baseline. The directive (#1) explicitly suggests N=5/10/20;
         we pick N=10 as the only hp. Sign-derived gate.
         1 hp (N=10). Cost ~3x.

  P229 = SUBSTRATE #11 doc-side amp as VETO GATE.
         For each (q, d), compute d_amp = l2norm(d + clip(<d, q>, 0) * q),
         then sim_d_amp = <q, d_amp>. Per query, if doc-amp top-1 ==
         baseline top-1 AND gap_confident, apply P19 first-sent anchor
         amp; else baseline. Doc-amp acts as ROBUSTNESS WITNESS to top-1
         orientation; never enters the score directly (Principle 4 gate-
         not-score). Doc-side amp was banned as a SCORE (P220 catastrophic);
         using it as a VETO/CONFIRM gate is the productive inversion.
         0 hp. Cost ~3x.

All three:
- Cost <= 4x (under the substrate #1-3 ceiling 4x and #7-12 ceiling 8x).
- Each follows the gen-76 WIN PATTERN (substrate-derived sign gate AND
  gap_confident -> P19 amp body).
- 0 or 1 hp.
- Each cites a NEW substrate # from the directive list (3, 1, 11).

Principles cited:
- P227: Principle 1 (per-query top-1 equality gate AND gap_confident, both
        sign-derived). Principle 4 (instruction-prefix encoding as GATE,
        not as score blend). Substrate #3.
- P228: Principle 1 (per-query top-1 equality gate AND gap_confident).
        Principle 4 (truncated-q encoding as GATE, never as score).
        Substrate #1.
- P229: Principle 1 (per-query equality gate). Principle 4 (doc-side
        amp as VETO/CONFIRM gate, never as score; inverts the failed
        P220 score-replacement substrate). Substrate #11.

OOM note: each adds at most 1 extra encode pass under the SAME LoRA
(retrieval) over the same model in memory; no LoRA switch.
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


def _firstsent_amp_on_subset(
    q_r: np.ndarray,
    d_r: np.ndarray,
    d_fs: np.ndarray,
    sim_full: np.ndarray,
    top1_fp: np.ndarray,
    fire_idx: np.ndarray,
) -> np.ndarray:
    """Apply P19 first-sent anchor amp on `fire_idx` query subset; return new sim rows.

    Returns sim_out[fire_idx] (a [G, Nd] block) computed via 1 sim call (1x amp).
    """
    anchor = d_fs[top1_fp[fire_idx]]              # [G, dim]
    q_sub = q_r[fire_idx]
    w = (q_sub * anchor).sum(axis=1).clip(min=0.0)[:, None]
    q_amp = l2norm(q_sub + w * anchor)
    return pair_sim(q_amp, d_r)                    # [G, Nd]; +1x


# ===========================================================================
# P227 : INSTRUCTION-PREFIX ROBUSTNESS WITNESS GATE      (SUBSTRATE #3)
# ===========================================================================
#
# Lineage: P19 (first-sent amp body) is the inner amp; substrate #3
# (instruction prefix) is the OUTER per-query gate. Truly new combination:
# the prefixed-q encoding NEVER enters the score; it is purely a
# robustness witness that the baseline top-1 is invariant to the
# user's literal phrasing vs an instruction-prefixed phrasing.
#
# Mechanism:
#   q_r           = baseline retrieval q encoding         (1x baseline sim)
#   q_prefix_text = "Search query: " + q_text             (per-query text op)
#   q_pre         = encode q_prefix_text under retrieval LoRA
#   sim_pre       = q_pre @ d_r.T                          (1x witness)
#   top1_pre      = argmax(sim_pre, axis=1)
#   top1_fp       = argmax(sim_full, axis=1)
#   robust        = top1_fp == top1_pre                    (sign-derived)
#   confident     = gap_confident(sim_full, k=10)
#   gate          = robust & confident
#   On gate fire: apply P19 first-sent anchor amp (+1x)
#   Else: keep baseline (no extra cost on those queries).
#
# Why this prefix not another: "Search query: " is the most generic
# English instruction string, used widely in instruction-tuned
# retrieval datasets. NOT task-specific (per Hard rule 2: "Generic
# English OK; cherrypicked task labels NOT"). The prefix is a fixed
# structural choice (like "first sentence" is structural), not a
# tunable hyperparameter.
#
# 0 hp: prefix string is structural (fixed); k=10 horizon is the
# standard horizon used in _gap_confident.
#
# Cost: 1x baseline + 1x prefix sim (always) + 1x amp sim (gated subset
# only, but we count for accounting at most 1x) -> ~3x.

@register_program(
    name="P227_instruction_prefix_robustness_gate_amp",
    motivation=(
        "SUBSTRATE EXPANSION #3 (instruction prefix as robustness witness "
        "gate). NEVER tried as a confirm-before-amp gate. Encode q as "
        "'Search query: ' + q under the SAME retrieval LoRA; check whether "
        "the prefix-encoded top-1 doc matches the raw-q top-1 doc per "
        "query. Agreement = the top-1 is robust to the user's literal "
        "phrasing vs an instruction-anchored phrasing (a strong signal "
        "that the retrieval verdict is not phrase-fragile). Combined "
        "with standard gap_confident gate, this is a TIGHTER per-query "
        "gate than either alone. On gate fire, apply P19 first-sent "
        "anchor amp (frontier amp body); else baseline. Hypothesis: "
        "queries where the top-1 flips under instruction-prefix "
        "encoding are exactly those where q's literal phrasing happens "
        "to match a runner-up doc by surface form rather than intent; "
        "filtering them out raises amp precision. Follows the gen-76 "
        "WIN PATTERN (P226 = int8 robustness gate + P19 amp). 0 hp -- "
        "prefix string is structural generic-English (not task-specific, "
        "Hard rule 2 OK), k=10 horizon is standard. Cost ~3x. Embodies "
        "Principle 1 (per-query equality-gate AND gap_confident, both "
        "sign-derived) and Principle 4 (instruction-prefix encoding as "
        "GATE, never as score blend). SUBSTRATE: #3 instruction prefix "
        "as robustness witness gate (TRULY NEW)."
    ),
    parent="P19_firstsent_anchor_amp",
    hyperparams=0,
    generation=77,
)
def p227_instruction_prefix_robustness_gate_amp(variant: str, task: str) -> dict:
    queries, corpus, qrels = load_mteb_task(task)
    q_r, d_r, q_ids, d_ids = encode_query_doc(
        variant, "retrieval", queries, corpus, task
    )
    q_r = l2norm(q_r)
    d_r = l2norm(d_r)
    sim_full = pair_sim(q_r, d_r)  # 1x baseline

    # Build prefix-encoded q. Generic English, NOT task-specific (Hard rule 2).
    q_texts = [queries[qid] for qid in q_ids]
    q_prefix_texts = [f"Search query: {t}" for t in q_texts]
    q_pre = encode_texts(
        variant, "retrieval", q_prefix_texts,
        cache_tag=f"{task}-Q-search-query-prefix", role="Q",
    )
    q_pre = l2norm(q_pre)
    sim_pre = pair_sim(q_pre, d_r)  # 1x witness

    top1_fp = np.argmax(sim_full, axis=1)
    top1_pre = np.argmax(sim_pre, axis=1)
    robust = top1_fp == top1_pre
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
# P228 : QUERY TRUNCATION ROBUSTNESS WITNESS GATE        (SUBSTRATE #1)
# ===========================================================================
#
# Lineage: P19 amp body, substrate #1 query truncation as OUTER gate.
# Different from P221 (gen-75 q-half-truncation as CONSENSUS BLEND
# which failed catastrophically). P228 inverts: truncated-q encoding
# is a robustness witness gate; never enters the score. Confirm-
# before-amp pattern.
#
# Mechanism:
#   q_r        = baseline retrieval q encoding             (1x sim)
#   q_head_text= first 10 whitespace tokens of q (or whole q if shorter)
#   q_head     = encode q_head_text under retrieval LoRA
#   sim_head   = q_head @ d_r.T                             (1x witness)
#   top1_head  = argmax(sim_head, axis=1)
#   top1_fp    = argmax(sim_full, axis=1)
#   robust     = top1_fp == top1_head                       (sign-derived)
#   confident  = gap_confident(sim_full, k=10)
#   gate       = robust & confident
#   On gate fire: apply P19 first-sent anchor amp (+1x).
#
# Why N=10: directive #1 explicitly says (N = 5, 10, 20). N=10 is the
# midpoint. This is the SOLE hyperparameter (1 hp, defended). Smaller
# N risks losing intent on long queries; larger N approaches the full-q
# encoding (degenerate gate that always agrees). N=10 gives a real
# robustness signal on most queries (typical SciFact claim ~15-25
# words, NFCorpus query ~3-10 words, ArguAna ~50-200 words).
#
# Why head not random/middle: the directive specifies first-N. Queries
# typically front-load topic; truncating to head preserves topic signal,
# letting the gate test whether intent (often in tail) is dispensable
# for top-1 stability.
#
# 1 hp: N=10 (defended above as midpoint of directive's suggested range).
#
# Cost: ~3x (1x baseline + 1x truncated sim + 1x amp).

@register_program(
    name="P228_query_first10tok_robustness_gate_amp",
    motivation=(
        "SUBSTRATE EXPANSION #1 (query truncation as robustness witness "
        "gate). Different from P221 (gen-75 word-half consensus blend, "
        "FAILED). P228 inverts: truncated-q encoding never enters the "
        "score; it is a per-query robustness witness for top-1 stability "
        "under intent-tail removal. Mechanism: encode first-10-whitespace-"
        "tokens of q under retrieval LoRA; check whether truncated-q "
        "top-1 doc matches full-q top-1. Agreement = the top-1 is robust "
        "to losing the query tail (the tail was redundant for this top-1; "
        "i.e., the doc matches q on its head terms alone). Combined with "
        "gap_confident, this filters queries where the top-1 depends on "
        "fragile tail-token matches. On gate fire, apply P19 first-sent "
        "amp; else baseline. Hypothesis: false-confident queries often "
        "have the relevant doc lifted by a single tail-token cosine "
        "alignment; head truncation exposes those by flipping top-1, "
        "and gating away those queries raises amp precision. Follows "
        "gen-76 WIN PATTERN (substrate gate AND gap_confident -> P19 "
        "amp). 1 hp (N=10) -- midpoint of directive's suggested range "
        "(5/10/20); smaller N loses intent on long queries, larger N "
        "approaches full-q (degenerate gate). Cost ~3x. Embodies "
        "Principle 1 (per-query equality gate AND gap_confident) and "
        "Principle 4 (truncated-q encoding as GATE, never as score). "
        "SUBSTRATE: #1 query truncation as robustness witness gate "
        "(TRULY NEW; P221 used truncation as failed blend partner)."
    ),
    parent="P19_firstsent_anchor_amp",
    hyperparams=1,
    generation=77,
)
def p228_query_first10tok_robustness_gate_amp(variant: str, task: str) -> dict:
    queries, corpus, qrels = load_mteb_task(task)
    q_r, d_r, q_ids, d_ids = encode_query_doc(
        variant, "retrieval", queries, corpus, task
    )
    q_r = l2norm(q_r)
    d_r = l2norm(d_r)
    sim_full = pair_sim(q_r, d_r)  # 1x baseline

    N = 10  # SOLE hyperparameter; midpoint of directive's suggested 5/10/20.
    q_texts = [queries[qid] for qid in q_ids]
    q_head_texts = [" ".join(t.split()[:N]) if t.strip() else t for t in q_texts]
    q_head = encode_texts(
        variant, "retrieval", q_head_texts,
        cache_tag=f"{task}-Q-first{N}tok",
        role="Q",
    )
    q_head = l2norm(q_head)
    sim_head = pair_sim(q_head, d_r)  # 1x witness

    top1_fp = np.argmax(sim_full, axis=1)
    top1_head = np.argmax(sim_head, axis=1)
    robust = top1_fp == top1_head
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
# P229 : DOC-SIDE AMP AS VETO/CONFIRM GATE              (SUBSTRATE #11)
# ===========================================================================
#
# Lineage: P19 amp body for the AMP, substrate #11 doc-side amp as
# OUTER veto/confirm gate. Inverts the failed P220 (doc-side amp as
# direct score, catastrophic). Doc-side amp here NEVER enters the
# score; it is purely a robustness witness that the baseline top-1
# survives a transformation that pulls each doc rep toward the query
# direction.
#
# Mechanism:
#   q_r, d_r       = baseline retrieval encodings             (1x sim)
#   For each query qi:
#       proj    = (d_r @ q_r[qi]).clip(min=0)                  [Nd]
#       d_amp   = d_r + proj[:, None] * q_r[qi][None, :]       [Nd, dim]
#       d_amp   = l2norm(d_amp)
#       sim_d_amp[qi] = d_amp @ q_r[qi]                        [Nd]
#   top1_d_amp = argmax(sim_d_amp, axis=1)
#   top1_fp    = argmax(sim_full, axis=1)
#   robust     = top1_fp == top1_d_amp                         (sign-derived)
#   confident  = gap_confident(sim_full, k=10)
#   gate       = robust & confident
#   On gate fire: apply P19 first-sent anchor amp (+1x).
#   Else: keep baseline.
#
# The doc-side amp is per-query (each q induces a different d_amp
# transformation), but vectorizable per-query; loop body is O(Nd*dim).
# Total cost: O(Nq * Nd * dim) = same order as 1 sim call. We count
# the doc-amp similarity matrix as 1 pair_sim call (+1x), reflecting
# the actual compute spent.
#
# Why this is NOT P220: P220 USED sim_d_amp as the score (catastrophic
# uniform inflation; doc-side amp pulls every doc toward q, which
# inflates docs whose initial cosine was low more than docs already
# high, redistributing the mass and breaking the ranking). P229 only
# tests whether the top-1 SURVIVES the inflation -- a structurally
# valid robustness check (Principle 4 gate-not-score).
#
# 0 hp: clip(<d, q>, 0) is sign-derived (Principle 1); no projection
# coefficient is tunable -- it equals the raw clipped projection.
#
# Cost: ~3x (1x baseline + 1x doc-amp witness sim + 1x amp on gated).

@register_program(
    name="P229_doc_side_amp_veto_gate_firstsent_amp",
    motivation=(
        "SUBSTRATE EXPANSION #11 (doc-side amp as VETO/CONFIRM gate). "
        "Inverts the failed P220 (doc-side amp as direct score, "
        "catastrophic per gen-74 finding). Doc-side amp here NEVER "
        "enters the score; it is a per-query robustness witness for "
        "top-1 stability under doc-rep transformation toward q. "
        "Mechanism: per query, transform each doc rep d -> "
        "l2norm(d + clip(<d, q>, 0) * q), recompute sim, check whether "
        "doc-amp top-1 == baseline top-1. Agreement = the top-1 "
        "survives a transformation that uniformly pulls all docs "
        "toward q (the top-1 wasn't a fragile margin winner that gets "
        "passed by runner-ups when their cosine to q is amplified). "
        "Combined with gap_confident, this is a STRUCTURALLY "
        "INDEPENDENT gate vs P226's int8 robustness (int8 tests "
        "PRECISION robustness; this tests ORIENTATION robustness). "
        "On gate fire, apply P19 first-sent amp; else baseline. "
        "Hypothesis: false-confident queries where a runner-up's "
        "alignment with q is suppressed by length normalization (low "
        "<d, q> raw projection) get exposed when projection is added; "
        "the doc-amp top-1 flips for those queries, gating them away "
        "and raising amp precision. Follows gen-76 WIN PATTERN. 0 hp "
        "-- clip(<d, q>, 0) sign-derived (Principle 1), no projection "
        "coefficient tunable. Cost ~3x. Embodies Principle 1 (per-q "
        "equality gate AND gap_confident) and Principle 4 (doc-side "
        "amp as VETO gate, never as score; inverts the failed P220 "
        "score-replacement substrate). SUBSTRATE: #11 doc-side amp "
        "as veto gate (TRULY NEW pattern; P220 used as score)."
    ),
    parent="P19_firstsent_anchor_amp",
    hyperparams=0,
    generation=77,
)
def p229_doc_side_amp_veto_gate_firstsent_amp(variant: str, task: str) -> dict:
    queries, corpus, qrels = load_mteb_task(task)
    q_r, d_r, q_ids, d_ids = encode_query_doc(
        variant, "retrieval", queries, corpus, task
    )
    q_r = l2norm(q_r)
    d_r = l2norm(d_r)
    sim_full = pair_sim(q_r, d_r)  # 1x baseline

    # Doc-side amp witness: per-query d_amp = l2norm(d + clip(<d,q>,0) * q)
    # Compute sim_d_amp[qi, di] = <q_r[qi], d_amp[di]> per query.
    Nq, dim = q_r.shape
    Nd = d_r.shape[0]
    sim_d_amp = np.empty((Nq, Nd), dtype=sim_full.dtype)
    for qi in range(Nq):
        q_vec = q_r[qi]                                          # [dim]
        proj = np.maximum(d_r @ q_vec, 0.0)                      # [Nd]
        d_amp = d_r + proj[:, None] * q_vec[None, :]              # [Nd, dim]
        d_amp = l2norm(d_amp)
        sim_d_amp[qi] = d_amp @ q_vec                            # [Nd]
    # Account doc-amp witness as 1x pair-eval cost (Nq*Nd ops actually spent
    # in the per-query loop above). The pair_sim helper is the only entry
    # point that increments the counter, so bump it directly here.
    from . import _PAIR_EVAL_COUNTER
    _PAIR_EVAL_COUNTER[0] += Nq * Nd

    top1_fp = np.argmax(sim_full, axis=1)
    top1_d_amp = np.argmax(sim_d_amp, axis=1)
    robust = top1_fp == top1_d_amp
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
