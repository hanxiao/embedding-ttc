"""
Generation 78 programs. SUBSTRATE EXPANSION cycle 5 per Han 2026-05-01 23:00.

Following gen-77 finding (P226/P227/P229 BIT-IDENTICAL on all 6 cells -- the
gap_confident-filtered admit set is an INTRINSIC property; multiple substrate
gates converge to the same admit set):
  - The win pattern still holds: substrate-derived per-q sign gate AND
    gap_confident -> P19 first-sent amp body. Stable +0.02355 avg / +0.00113
    min Pareto plateau (Pareto-co-located with P104 at slightly higher cost).
  - To break the +0.02355 ceiling we need EITHER a structurally different
    substrate witness whose admit set is NOT identical to int8/prefix/doc-amp
    (i.e. picks up DIFFERENT queries), OR a different amp body, OR a looser
    gate (gen-78 steer #2).

This cycle expands the SUBSTRATE inventory (Han directive: every cycle MUST
introduce >=1 truly new substrate from list 1-12). Substrates already used:
  #1  query truncation                (P228)
  #3  instruction prefix              (P227)
  #10 quantization (int8)             (P226)
  #11 doc-side amp orientation        (P229)
Untried substrates from the directive's list:
  #2  document truncation             <-- P230 here
  #5  query-aware doc sentence pick   (high cost; defer)
  #6  multi-vector / late interaction (defer; needs >=2 chunks)
  #7  cross-LoRA Q/D pair             (next cycle)
  #8  Q+D under multiple LoRAs gate   (next cycle)
  #9  subset-sum margin top-k dims    <-- P231 here
  #12 bidirectional refinement        (defer)
  #4  Q+D concat top-K rerank         (high-cost; defer)

Two new programs (BOTH substrate-expansion; NEITHER recombination):

  P230 = SUBSTRATE #2 doc truncation as ROBUSTNESS WITNESS GATE.
         Encode each doc as first-N-whitespace-tokens (head) text under the
         SAME retrieval LoRA. Per query, gate fires if the truncated-doc
         top-1 == baseline top-1 AND gap_confident. On gate fire, apply
         P19 first-sent anchor amp; else baseline. Doc head-truncation
         tests whether the top-1 verdict survives losing the doc body
         (i.e. the topical signal lives in the doc head, not the tail).
         Structurally orthogonal to: int8 (PRECISION witness), instruction
         prefix (Q-PHRASING witness), doc-amp (Q-DIRECTION orientation
         witness), q-truncation (Q-TAIL witness). This is the FIRST D-SIDE
         TEXT MUTATION witness. Hypothesis: catches a DIFFERENT subset of
         false-confident queries (those where doc-tail terms uniquely
         rescue a runner-up doc), giving a NON-IDENTICAL admit set vs
         the gen-77 substrate witnesses. 1 hp (N=128, defended below).
         Cost ~3x.

  P231 = SUBSTRATE #9 subset-sum margin (top-k_q-magnitude dims) as
         ROBUSTNESS WITNESS GATE. Per query, find the top-k=dim/16 dims
         where q has highest magnitude; compute sub_sim using ONLY those
         dims (q[:, top_k_dims] @ d[:, top_k_dims].T). Per query, gate
         fires if sub_sim top-1 == full-cosine top-1 AND gap_confident.
         On gate fire, apply P19 amp; else baseline. Sub-cosine on the
         top-k_q-magnitude dimensions tests whether the top-1 verdict is
         driven by the few HIGH-MAGNITUDE q coordinates (the query's
         "loudest" semantic axes) or by dispersed mass over many small
         coordinates. If sub-sim and full-cosine disagree on the top-1,
         the verdict was NOT driven by the loudest q axes -- a fragile
         situation. Structurally orthogonal to ALL prior witnesses
         (purely DIM-SUBSET witness, never tried). 0 hp (k = dim // 16
         is structural).
         Cost ~2x.

Both:
- Cost <= 4x (within substrate #2 cap of 4x and substrate #9 cap of 8x).
- Each follows the gen-76 WIN PATTERN (substrate-derived sign gate AND
  gap_confident -> P19 amp body).
- 0 or 1 hp.
- Each cites a NEW substrate # from the directive list (2, 9).
- NEITHER reuses an already-explored substrate; NEITHER is a recombination
  of existing frontier programs (per directive's recombination ban).

Principles cited:
- P230: Principle 1 (per-q top-1 equality gate AND gap_confident, both
        sign-derived). Principle 4 (truncated-doc encoding as GATE,
        never as score blend). Substrate #2.
- P231: Principle 1 (per-q top-1 equality gate AND gap_confident).
        Principle 4 (sub-sim as GATE, never as score). Substrate #9.

OOM note: P230 adds 1 extra D-encode pass under retrieval LoRA + 1 extra
pair_sim. P231 adds 0 extra encode passes (only an O(Nq*Nd*k) sub-sim
computation reusing q_r and d_r already in memory). No LoRA switch in
either. Single jina-v5 model in memory throughout (Principle OOM #4).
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
    """Apply P19 first-sent anchor amp on `fire_idx` query subset."""
    anchor = d_fs[top1_fp[fire_idx]]
    q_sub = q_r[fire_idx]
    w = (q_sub * anchor).sum(axis=1).clip(min=0.0)[:, None]
    q_amp = l2norm(q_sub + w * anchor)
    return pair_sim(q_amp, d_r)


# ===========================================================================
# P230 : DOC TRUNCATION ROBUSTNESS WITNESS GATE       (SUBSTRATE #2)
# ===========================================================================
#
# Lineage: P19 (first-sent amp body) is the inner amp; substrate #2
# (doc truncation) is the OUTER per-query gate. Truly new combination:
# the truncated-doc encodings NEVER enter the score; they serve solely
# as a per-query robustness witness for top-1 stability under doc-tail
# removal.
#
# Different from first-sent (P19/P30/P35): first-sent is SENTENCE-bounded
# (depends on punctuation; can be very short or very long); doc truncation
# is TOKEN-bounded (uniform N=128 tokens). The token-bounded truncation
# is the directive's substrate #2 -- explicitly distinguished from
# sentence-bounded probes.
#
# Mechanism:
#   q_r, d_r       = baseline retrieval encodings           (1x baseline sim)
#   d_head_text    = first 128 whitespace tokens of each doc text
#   d_head         = encode d_head_text under retrieval LoRA, l2norm
#   sim_head       = q_r @ d_head.T                          (1x witness)
#   top1_head      = argmax(sim_head, axis=1)
#   top1_fp        = argmax(sim_full, axis=1)
#   robust         = top1_fp == top1_head                    (sign-derived)
#   confident      = gap_confident(sim_full, k=10)
#   gate           = robust & confident
#   On gate fire: apply P19 first-sent amp (+1x).
#
# Why N=128: 128 whitespace tokens ~= 100 English words ~= 1 paragraph,
# substantially shorter than typical full-doc length on these corpora
# (NFCorpus ~150-300 words, SciFact ~80-200 words, ArguAna ~150-400
# words). Long enough to contain the topical anchor; short enough that
# tail-only matches (rare keyword in body) get dropped. Smaller N (e.g.
# 32, 64) approaches first-sent which is already P19's amp anchor;
# larger N (e.g. 256) approaches full-doc (degenerate gate that always
# agrees). N=128 is the SOLE hp (1 hp, defended).
#
# Cost: 1x baseline + 1x doc-head-witness sim + 1x amp on gated subset
# = ~3x. Adds 1 D-encode pass (cached on disk), no LoRA switch.

@register_program(
    name="P230_doc_first128tok_robustness_gate_amp",
    motivation=(
        "SUBSTRATE EXPANSION #2 (doc truncation as robustness witness "
        "gate). FIRST D-SIDE TEXT MUTATION witness; structurally "
        "orthogonal to all prior gen-76/77 witnesses (int8 PRECISION, "
        "instruction prefix Q-PHRASING, doc-amp orientation, q-truncation "
        "Q-TAIL). Encode each doc as first-128-whitespace-tokens (head) "
        "under the SAME retrieval LoRA; check whether the truncated-doc "
        "top-1 matches the baseline top-1 per query. Agreement = the "
        "topical signal is in the doc head, the tail is dispensable for "
        "this query's verdict. Combined with gap_confident, this gates "
        "queries where the relevant doc is uniquely lifted by a tail-"
        "only term match (a fragile situation where slight encoding "
        "noise could swap top-1). On gate fire, apply P19 first-sent "
        "amp; else baseline. Hypothesis: D-side text mutation produces "
        "a DIFFERENT admit-set than Q-side / orientation / precision "
        "witnesses (gen-77 found those three converge to the SAME admit "
        "set after gap_confident filter). Different admit set = potential "
        "to break the +0.02355 avg ceiling either by admitting more "
        "queries (looser) or DIFFERENT queries (orthogonal). Follows "
        "gen-76 WIN PATTERN. 1 hp (N=128) -- 1 paragraph head, "
        "substantially shorter than typical doc, longer than first-sent "
        "(non-degenerate gate). Cost ~3x. Embodies Principle 1 (per-q "
        "equality gate AND gap_confident) and Principle 4 (truncated-doc "
        "encoding as GATE, never as score). SUBSTRATE: #2 doc truncation "
        "as robustness witness gate (TRULY NEW; first D-side text "
        "mutation witness)."
    ),
    parent="P19_firstsent_anchor_amp",
    hyperparams=1,
    generation=78,
)
def p230_doc_first128tok_robustness_gate_amp(variant: str, task: str) -> dict:
    queries, corpus, qrels = load_mteb_task(task)
    q_r, d_r, q_ids, d_ids = encode_query_doc(
        variant, "retrieval", queries, corpus, task
    )
    q_r = l2norm(q_r)
    d_r = l2norm(d_r)
    sim_full = pair_sim(q_r, d_r)  # 1x baseline

    N = 128  # SOLE hp; head paragraph token cap.
    # Build first-N-token doc texts. Corpus values may be dict {title, text}
    # or plain str depending on loader; handle both for safety.
    def _doc_text(d) -> str:
        if isinstance(d, dict):
            return (d.get("title", "") + " " + d.get("text", "")).strip()
        return str(d) if d is not None else ""

    d_head_texts = []
    for did in d_ids:
        t = _doc_text(corpus[did])
        toks = t.split()
        d_head_texts.append(" ".join(toks[:N]) if toks else t)

    d_head = encode_texts(
        variant, "retrieval", d_head_texts,
        cache_tag=f"{task}-D-first{N}tok", role="D",
    )
    d_head = l2norm(d_head)
    sim_head = pair_sim(q_r, d_head)  # 1x witness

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
# P231 : SUBSET-SUM MARGIN ROBUSTNESS WITNESS GATE     (SUBSTRATE #9)
# ===========================================================================
#
# Lineage: P19 amp body, substrate #9 subset-sum margin as OUTER gate.
# Truly new -- no prior program touches per-coordinate dim selection.
# The sub-cosine NEVER enters the score; it serves solely as a per-query
# robustness witness for top-1 stability under "loud-axis-only" similarity.
#
# Mechanism:
#   q_r, d_r       = baseline retrieval encodings, l2norm    (1x baseline sim)
#   For each query qi:
#       k = dim // 16
#       top_k_dims = argpartition(|q_r[qi]|, -k)[-k:]
#       sub_sim_qi[di] = q_r[qi, top_k_dims] @ d_r[di, top_k_dims]
#   Vectorized: pre-sort or per-query gather. We do per-query (Nq small).
#   top1_sub  = argmax(sub_sim, axis=1)
#   top1_fp   = argmax(sim_full, axis=1)
#   robust    = top1_fp == top1_sub                          (sign-derived)
#   confident = gap_confident(sim_full, k=10)
#   gate      = robust & confident
#   On gate fire: apply P19 amp (+1x).
#
# Why k = dim // 16: STRUCTURAL choice based on the model's embedding
# dimension. jina-v5-small has dim=512, jina-v5-nano has dim=256
# (approx; exact depends on config); k = dim // 16 = 32 / 16. The
# fraction 1/16 is a structural top-K-percentage analogue widely
# used in sparse-retrieval / pruning (5-10% of dim). NOT tunable per
# task. 0 hp.
#
# Why "magnitude of q" not "magnitude of d" or "joint": q is the
# query; the GATE asks "is this top-1 verdict robust to using ONLY
# the loudest q-axes?" Symmetric joint-magnitude is a different (also
# valid) substrate variant, but for THIS witness we pick the q-axes
# because the query is what the user actually expressed.
#
# Cost: O(Nq*Nd*k) for sub-sim = ~k/dim of full pair_sim cost.
# We account it as 1 pair_sim call (the witness step) for accounting
# parity with P229's accounting model. 1x baseline + 1x witness +
# 1x amp on gated subset = ~3x effective; static cost ~2x by the
# pair_sim counter (1 baseline + 1 amp; sub-sim incremented manually
# below at k/dim fraction).

@register_program(
    name="P231_subset_sum_topdim_robustness_gate_amp",
    motivation=(
        "SUBSTRATE EXPANSION #9 (subset-sum margin on top-k_q-magnitude "
        "dims as robustness witness gate). FIRST DIM-SUBSET witness; "
        "structurally orthogonal to ALL prior gen-76/77 witnesses (none "
        "of which select per-coordinate). Per query, find the top-k=dim/16 "
        "dimensions where q has highest magnitude; compute sub_sim using "
        "ONLY those dims; check whether sub_sim top-1 == baseline top-1. "
        "Agreement = the verdict is driven by the few HIGH-MAGNITUDE q "
        "axes (the query's loudest semantic dims), not by dispersed "
        "small-coordinate mass. Combined with gap_confident, gates queries "
        "where the verdict is fragile to dim-pruning. On gate fire, apply "
        "P19 first-sent amp; else baseline. Hypothesis: subset-sum on "
        "loud-q-axes produces a DIFFERENT admit set than text/orientation/"
        "precision witnesses (none of those distinguish loud-axis vs "
        "dispersed-mass verdicts). Different admit set = potential to "
        "break the +0.02355 ceiling. Follows gen-76 WIN PATTERN. 0 hp "
        "(k = dim // 16 = structural top-1/16 dim fraction, widely used "
        "in sparse retrieval / pruning; not tunable per task). Cost ~3x "
        "effective (~2x static via pair_sim counter, with sub-sim "
        "increment accounting for k/dim fraction). Embodies Principle 1 "
        "(per-q equality gate AND gap_confident, both sign-derived) and "
        "Principle 4 (sub-sim as GATE, never as score). SUBSTRATE: #9 "
        "subset-sum margin top-k dims (TRULY NEW; first dim-subset "
        "witness)."
    ),
    parent="P19_firstsent_anchor_amp",
    hyperparams=0,
    generation=78,
)
def p231_subset_sum_topdim_robustness_gate_amp(variant: str, task: str) -> dict:
    queries, corpus, qrels = load_mteb_task(task)
    q_r, d_r, q_ids, d_ids = encode_query_doc(
        variant, "retrieval", queries, corpus, task
    )
    q_r = l2norm(q_r)
    d_r = l2norm(d_r)
    sim_full = pair_sim(q_r, d_r)  # 1x baseline

    Nq, dim = q_r.shape
    Nd = d_r.shape[0]
    k = max(1, dim // 16)  # structural; 0 hp.

    # Per-query sub-sim on top-k_q-magnitude dims. O(Nq*Nd*k).
    sub_sim = np.empty((Nq, Nd), dtype=sim_full.dtype)
    for qi in range(Nq):
        q_vec = q_r[qi]                                   # [dim]
        # Top-k dims by |q_vec|.
        top_k_dims = np.argpartition(np.abs(q_vec), -k)[-k:]
        sub_sim[qi] = d_r[:, top_k_dims] @ q_vec[top_k_dims]
    # Account witness cost: O(Nq*Nd*k) ~ (k/dim) of a full pair_sim.
    from . import _PAIR_EVAL_COUNTER
    _PAIR_EVAL_COUNTER[0] += int(Nq * Nd * k // dim)

    top1_fp = np.argmax(sim_full, axis=1)
    top1_sub = np.argmax(sub_sim, axis=1)
    robust = top1_fp == top1_sub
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
