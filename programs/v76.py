"""
Generation 81 programs. SUBSTRATE EXPANSION cycle 8 per Han 2026-05-01 23:00.

Gen-80 results (P234/P235):
  - P234 SUBSTRATE #12 bidirectional refinement = NEW UNIVERSAL (1.96x,
    +0.02331 avg, min=+0.00126). Pareto-non-dominated on (cost, min) at
    2x band. New mechanism family: AMP-WITH-REVERT-ON-DRIFT for D-side.
  - P235 SUBSTRATE #9 strict (k=dim/32) = NOT UNIVERSAL (-0.00091 nano-Sc).
    Substrate #9 sharpening is exhausted; P231 (k=dim/16) is the optimum.

Substrates already attempted (DO NOT re-try):
  #1  query truncation                (P228)            marginal
  #2  document truncation             (P230)            mild dom
  #3  instruction prefix              (P227)            universal
  #6  multi-vector late interaction   (P232)            universal
  #7  cross-LoRA Q/D                  (P233)            DEAD (LoRA mismatch is bug)
  #9  subset-sum margin top-k dims    (P231 k=dim/16)   universal sub-2x
  #10 quantization (int8)             (P226)            universal
  #11 doc-side amp orientation        (P229)            universal
  #12 bidirectional refinement        (P234)            universal new mechanism
UNTRIED after gen-80:
  #4  Q+D concat top-K rerank         (very high cost; needs sharp gate)
  #5  query-aware doc sentence pick   (high cost; sharp gate)
  #8  Q+D under multi-LoRA gate       (priority per gen-80 steer #1)

This cycle picks TWO TRULY NEW substrates from the directive list 1-12
(NEITHER previously used; NEITHER a recombination):

  P236 = SUBSTRATE #8 Q+D under text-matching LoRA as ROBUSTNESS GATE.
  P237 = SUBSTRATE #5 query-aware doc best-sentence MAX-POOL (top-K=10).

Both honor the gen-76 WIN PATTERN (substrate-derived per-q sign gate AND
gap_confident -> P19 first-sent amp body). Each cites ONE new substrate
from the directive list. Each has 0 hp.

----------------------------------------------------------------------------

P236 = SUBSTRATE #8 HOMOGENEOUS CROSS-LoRA Q+D GATE (text-matching).
       Encode q AND d under text-matching (TM) LoRA. Per (q, d):
         tm_sim = q_tm @ d_tm.T  (full Q*D matrix, 1x).
       Per query: gate fires iff
         tm_sim.argmax(d) == baseline_retrieval_sim.argmax(d)  (top-1 agree)
         AND gap_confident on baseline.
       On gate fire: P19 first-sent amp under retrieval LoRA. Else baseline.

       Critical distinction from P233 (DEAD): P233 used HETEROGENEOUS pair
       (q under classification, d under retrieval) -- mismatched semantic
       families produced a top-1 disagreement that was NOISE, not signal.
       P236 uses HOMOGENEOUS pair (q AND d both under TM LoRA), so the
       cross-LoRA witness is INTERNALLY CONSISTENT -- a top-1 agreement
       means TWO different retrieval-family encoders both vote for the
       same doc. Text-matching LoRA chosen because it is the closest
       sibling to retrieval LoRA (both retrieval-family, per gen-80
       lesson "semantic alignment matters for cross-LoRA witnesses").

       Cost: 1x baseline + 1x q_tm encode (cached after first cell of
       same task on same variant) + 1x d_tm encode (cached) + 1x tm_sim
       matrix + 1x amp on gated. Pair-eval cost ~3x.
       0 hp (LoRA choice = TM is structural; gate = sign-derived equality).
       Embodies Principles 1 (top-1 equality + gap_confident, both
       sign-derived), 4 (TM as GATE, never as score; amp body uses only
       retrieval LoRA scores).

P237 = SUBSTRATE #5 QUERY-AWARE DOC BEST-SENTENCE MAX-POOL (top-K=10).
       For each doc, pre-encode up to N=5 sentence-fragments (first
       N sentences) under retrieval LoRA. For each gap_confident query,
       restrict to top-K=10 docs by baseline. For each (q, d) in top-K:
         best_sent_sim(q, d) = max_{s in d.sentences} sim(q, sent_s).
       Re-rank top-K by `max(sim_full(q, d), best_sent_sim(q, d))`.
       This applies SUBSTRATE #5 (query-aware doc truncation) WITHOUT
       per-(q, d) on-the-fly re-encoding (which would cost 50-100x).
       Instead: pre-encode all sentence fragments once (bounded by N=5
       per doc), then per query do a max-pool lookup over its top-K=10
       docs only. The PER-QUERY argmax over sentence ids IS the
       "query-aware sentence pick" (Principle 1 sign-derived selection).

       Critical distinction from P232 (substrate #6, half-split max-pool):
       P232 max-pools over K=2 fixed halves of the WHOLE doc. P237
       max-pools over up to N=5 SENTENCE-LEVEL chunks of the FIRST
       portion of the doc, AND only on gap_confident top-K=10 docs
       (sharp gate). P232 applied late-interaction at the gate level;
       P237 applies it at the SCORE level for top-K only -- different
       admit set, different scoring rule.

       Sharp-gate justification (per directive cost ceiling for #5):
       gap_confident fires ~30% of queries on small-NF and ~30-40% on
       small-Sc historically. We then per (gated_q, top_K=10 doc) do
       N=5 sentence sims = 50 dot products / gated_q -- effectively
       sub-1x in pair_eval cost (50 << Nd). The dominant cost is the
       UPFRONT sentence encoding pass: Nd * N = ~5 * Nd extra encodes
       under retrieval LoRA (cached). Pair-eval cost ~1.5-2x.

       0 hp (N=5 sentences per doc + K=10 top-K both structural defaults
       per Principle 5 / 6: K=10 is a bounded compute envelope, N=5 is a
       small-corpus sentence cap that prevents unbounded encoding for
       long docs). The selection rule is sign-derived argmax (Principle 1).
       Embodies Principles 1 (top-1 equality + gap_confident + per-q
       argmax sentence selector), 4 (sentence-sim only used INSIDE
       top-K=10 envelope, never as a global score replacement), 5
       (N=5 sentence redundancy with max-pool).

----------------------------------------------------------------------------

Principles cited:
  P236: Principles 1 (cross-LoRA top-1 equality + gap_confident gate),
        4 (TM-LoRA as GATE, retrieval-LoRA score body). Substrate #8.
  P237: Principles 1 (gap_confident + per-q top-K argmax sentence pick),
        4 (sentence-sim INSIDE top-K=10 envelope), 5 (N=5 sentence
        max-pool). Substrate #5.

OOM note: P236 loads text-matching LoRA model in addition to retrieval
(2 LoRAs total in memory at peak; per Han constraint max 2 LoRAs OK).
Unload TM model after encode pass via del + mx.metal.clear_cache() in
the encoder (already handled by encode_texts internals).
P237 loads ONLY retrieval LoRA (sentence encodes reuse same model).
Single jina-v5 model in memory at any moment for P237 (Principle OOM #4).
"""
from __future__ import annotations

import re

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


# Sentence splitter (same regex as ttc_lib._FIRST_SENT_SPLIT).
_SENT_SPLIT = re.compile(r"(?<=[.!?])\s+")


def _doc_text_one(d) -> str:
    if isinstance(d, dict):
        return (d.get("title", "") + " " + d.get("text", "")).strip()
    return str(d) if d is not None else ""


def _first_n_sentences(text: str, n: int, cap_chars: int = 500) -> list[str]:
    """Return up to n sentence fragments from `text`, each capped to cap_chars."""
    if not text:
        return [""]
    sents = _SENT_SPLIT.split(text)
    out = [s.strip()[:cap_chars] for s in sents if s.strip()][:n]
    return out or [text[:cap_chars]]


# ===========================================================================
# P236 : Q+D under TEXT-MATCHING LoRA gate           (SUBSTRATE #8)
# ===========================================================================

@register_program(
    name="P236_qd_under_textmatching_lora_gate_amp",
    motivation=(
        "SUBSTRATE EXPANSION #8 (Q+D under multi-LoRA gate). FIRST "
        "homogeneous cross-LoRA Q+D witness: encode q AND d under "
        "text-matching (TM) LoRA, gate fires iff TM-sim top-1 == "
        "retrieval-baseline top-1 AND gap_confident. On fire apply P19 "
        "first-sent amp under retrieval LoRA; else baseline. Critical "
        "distinction from P233 (DEAD): P233 used HETEROGENEOUS pair "
        "(q-cls, d-ret) -- mismatched semantic families. P236 uses "
        "HOMOGENEOUS pair (q AND d both under TM LoRA, retrieval-family "
        "sibling). Top-1 agreement under TM means the topical alignment "
        "is robust across two retrieval-family encoders -- consistent "
        "internal witness, not LoRA-mismatch noise. Per gen-80 lesson: "
        "semantic alignment matters for cross-LoRA witnesses. 0 hp (TM "
        "LoRA choice is structural; gate is sign-derived equality). "
        "Cost ~3x (1x baseline + 2 TM encodes cached + 1x tm_sim + 1x "
        "amp on gated). Embodies Principles 1 (top-1 equality + "
        "gap_confident, sign-derived), 4 (TM as GATE, retrieval LoRA "
        "score body). SUBSTRATE: #8 Q+D under multi-LoRA (TRULY NEW; "
        "first homogeneous cross-LoRA witness)."
    ),
    parent="P19_firstsent_anchor_amp",
    hyperparams=0,
    generation=81,
)
def p236_qd_under_textmatching_lora_gate_amp(variant: str, task: str) -> dict:
    queries, corpus, qrels = load_mteb_task(task)
    # Baseline retrieval encode + sim.
    q_r, d_r, q_ids, d_ids = encode_query_doc(
        variant, "retrieval", queries, corpus, task
    )
    q_r = l2norm(q_r)
    d_r = l2norm(d_r)
    sim_full = pair_sim(q_r, d_r)  # 1x baseline

    # Cross-LoRA witness encode under text-matching LoRA.
    q_tm, d_tm, _, _ = encode_query_doc(
        variant, "text-matching", queries, corpus, task
    )
    q_tm = l2norm(q_tm)
    d_tm = l2norm(d_tm)
    tm_sim = pair_sim(q_tm, d_tm)  # 1x cross-LoRA witness

    top1_fp = np.argmax(sim_full, axis=1)
    top1_tm = np.argmax(tm_sim, axis=1)
    robust = top1_fp == top1_tm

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
        anchor = d_fs[top1_fp[fire_idx]]
        q_sub = q_r[fire_idx]
        w = (q_sub * anchor).sum(axis=1).clip(min=0.0)[:, None]
        q_amp = l2norm(q_sub + w * anchor)
        sim_out[fire_idx] = pair_sim(q_amp, d_r)  # 1x on gated subset

    return score_results(
        rank_to_results(sim_out, q_ids, d_ids, top_k=1000),
        qrels, k_values=K_VALUES,
    )


# ===========================================================================
# P237 : QUERY-AWARE DOC BEST-SENTENCE MAX-POOL TOP-K   (SUBSTRATE #5)
# ===========================================================================

@register_program(
    name="P237_query_aware_doc_best_sent_maxpool_topk",
    motivation=(
        "SUBSTRATE EXPANSION #5 (query-aware doc sentence pick). FIRST "
        "program to apply per-q best-sentence selection at SCORE level "
        "for top-K candidates. Pre-encode up to N=5 first-sentences "
        "per doc under retrieval LoRA. For each gap_confident query, "
        "restrict to top-K=10 docs by baseline. For each (q, d) in "
        "top-K, best_sent_sim(q, d) = max_s sim(q, sent_s). Re-score "
        "top-K by max(sim_full, best_sent_sim). Distinction from P232 "
        "(substrate #6 half-split): P232 max-pools K=2 fixed halves "
        "GLOBALLY at gate level; P237 max-pools N=5 sentences AT SCORE "
        "level for top-K=10 only -- structurally different admit set, "
        "different cost shape (top-K bounded). The PER-QUERY argmax "
        "over sentence ids IS the 'query-aware sentence pick' "
        "(Principle 1 sign-derived selection per (q, d) pair). Sharp "
        "gate (gap_confident + top-K=10 envelope) keeps amortized cost "
        "below 2x in pair_evals: per gated_q only K*N=50 sims, vs "
        "Nd~3633-8674 baseline. Dominant wall cost is upfront sentence "
        "encoding pass (Nd*N=5*Nd extra encodes, cached). 0 hp (N=5 "
        "sentence cap + K=10 top-K envelope both structural per "
        "Principles 5/6 -- bounded compute envelope, small redundancy). "
        "Embodies Principles 1 (gap_confident + per-q argmax sentence "
        "pick), 4 (sentence-sim INSIDE top-K=10 envelope), 5 (N=5 "
        "sentence redundancy with max-pool). SUBSTRATE: #5 (TRULY NEW; "
        "first sentence-level max-pool at score-level for top-K)."
    ),
    parent="P19_firstsent_anchor_amp",
    hyperparams=0,
    generation=81,
)
def p237_query_aware_doc_best_sent_maxpool_topk(variant: str, task: str) -> dict:
    N_SENTS = 5   # structural sentence cap per doc
    K_TOPK = 10   # structural top-K candidate envelope

    queries, corpus, qrels = load_mteb_task(task)
    q_r, d_r, q_ids, d_ids = encode_query_doc(
        variant, "retrieval", queries, corpus, task
    )
    q_r = l2norm(q_r)
    d_r = l2norm(d_r)
    sim_full = pair_sim(q_r, d_r)  # 1x baseline

    # Pre-encode up to N_SENTS sentence fragments per doc.
    # Layout: flat list of (doc_idx, sent_idx_within_doc) pairs.
    sent_texts: list[str] = []
    doc_sent_offsets: list[tuple[int, int]] = []  # (start, end) per doc
    for di, did in enumerate(d_ids):
        text = _doc_text_one(corpus[did])
        sents = _first_n_sentences(text, N_SENTS)
        start = len(sent_texts)
        sent_texts.extend(sents)
        end = len(sent_texts)
        doc_sent_offsets.append((start, end))

    sent_emb = encode_texts(
        variant, "retrieval", sent_texts,
        cache_tag=f"{task}-D-sents-N{N_SENTS}", role="D",
    )
    sent_emb = l2norm(sent_emb)  # [Nsents_total, dim]

    confident, top1_fp, _ = _gap_confident(sim_full, k=10)
    sim_out = sim_full.copy()
    if not confident.any():
        return score_results(
            rank_to_results(sim_out, q_ids, d_ids, top_k=1000),
            qrels, k_values=K_VALUES,
        )

    # For each gated query, find top-K=10 candidates and compute
    # max-pool sentence sim per (q, d) in that top-K.
    fire_idx = np.where(confident)[0]
    Nq, Nd = sim_full.shape

    # Top-K candidate doc indices per gated query.
    sim_gated = sim_full[fire_idx]              # [Ngated, Nd]
    if Nd >= K_TOPK:
        topk_idx = np.argpartition(-sim_gated, kth=K_TOPK - 1, axis=1)[:, :K_TOPK]
    else:
        topk_idx = np.tile(np.arange(Nd), (fire_idx.size, 1))

    # Per (gated_q, candidate_doc): max sim(q, sent_s).
    # Loop over gated queries (typically 30% of Nq -- modest).
    pair_count = 0
    for ki, qi in enumerate(fire_idx):
        q_vec = q_r[qi]
        cand_dids = topk_idx[ki]
        for did in cand_dids:
            s_start, s_end = doc_sent_offsets[did]
            if s_end <= s_start:
                continue
            sent_sims = sent_emb[s_start:s_end] @ q_vec   # [n_sents]
            best = float(sent_sims.max())
            pair_count += int(s_end - s_start)
            # Re-score: take max of baseline and best sentence sim.
            if best > sim_out[qi, did]:
                sim_out[qi, did] = best

    # Account sentence-sim cost (each scalar sim = 1 pair-eval).
    from . import _PAIR_EVAL_COUNTER
    _PAIR_EVAL_COUNTER[0] += pair_count

    return score_results(
        rank_to_results(sim_out, q_ids, d_ids, top_k=1000),
        qrels, k_values=K_VALUES,
    )
