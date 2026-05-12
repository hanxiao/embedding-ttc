"""
Generation 82 programs. SUBSTRATE EXPANSION cycle 9 per Han 2026-05-01 23:00.

Gen-81 results (P236/P237):
  - P236 SUBSTRATE #8 Q+D under TM LoRA gate = NEW UNIVERSAL (~2.45x,
    +0.02200 avg, min=+0.00244). Pareto-non-dominated on (cost, min) at
    2.5x band. HOMOGENEOUS cross-LoRA pair works (vs P233 heterogeneous
    failure).
  - P237 SUBSTRATE #5 query-aware best-sent MAX-POOL AS SCORE = LOSS.
    Naive max-pool re-score broke Argu/Sci. Salvage path: use sentence
    redundancy AS GATE (Principle 5), not as score replacement.

Substrates already attempted (DO NOT re-try as identical):
  #1  query truncation                (P228)            marginal
  #2  document truncation             (P230)            mild dom
  #3  instruction prefix              (P227)            universal
  #5  query-aware doc sentence pick   (P237 max-pool)   DEAD as SCORE
  #6  multi-vector late interaction   (P232)            universal
  #7  cross-LoRA Q/D heterogeneous    (P233)            DEAD
  #8  Q+D under multi-LoRA gate       (P236 TM/TM)      universal
  #9  subset-sum margin top-k dims    (P231 k=dim/16)   universal sub-2x
  #10 quantization (int8)             (P226)            universal
  #11 doc-side amp orientation        (P229)            universal
  #12 bidirectional refinement        (P234)            universal new mech

UNTRIED after gen-81 (LAST truly-new substrate from list 1-12):
  #4  Q+D concat top-K rerank         (this cycle, P238)

This cycle picks ONE TRULY NEW substrate (#4 - the LAST untried) and ONE
SALVAGE of substrate #5 (P237 dead as score; re-attempt as K>=2 sentence
redundancy GATE per Principle 5 / gen-81 steer #3):

  P238 = SUBSTRATE #4 Q+D concat top-K=10 rerank ROBUSTNESS GATE.
  P240 = SUBSTRATE #5 SALVAGE: K>=2 sentence redundancy AS GATE.

Both honor the gen-76 WIN PATTERN (substrate-derived per-q sign gate AND
gap_confident -> P19 first-sent amp body). Each has 0 hp.

----------------------------------------------------------------------------

P238 = SUBSTRATE #4 Q+D CONCAT TOP-K REROBUSTNESS GATE (LAST UNTRIED).
       The directive's most expensive substrate. Per gap_confident query
       (~30% fire rate), restrict to top-K=10 candidate docs by baseline.
       For each (gated_q, top_K_doc) pair, encode the joint pseudo-passage
         joint_text(q, d) = f"{q} [SEP] {d}"
       under retrieval LoRA with task_type=retrieval.passage. Compute
         joint_sim(q, d) = sim(q_r, qd_concat_emb).
       Find joint_top1 = argmax over top-K=10 of joint_sim.
       GATE fires iff joint_top1 == baseline_top1 AND gap_confident.
       On fire: P19 first-sent amp under retrieval LoRA. Else baseline.

       CRITICAL: avoids P237 trap by using joint_sim AS A GATE (top-1
       robustness check), NEVER as a final score replacement (Principle 4).
       The Q+D concat is the substrate (truly new); the gate logic is the
       proven WIN PATTERN of P226/P227/P229/P236.

       Sharp-gate justification (per directive's <30% fire rate / <50x
       amortized cost requirement):
         - gap_confident historically fires ~30% of queries.
         - Per gated query: K=10 concat encodes + K=10 sims to q_r.
         - Encoding cost: 0.3 * Nq * 10 = 3 * Nq extra encodes (cached
           per (q, d) pair via content_hash).
         - Pair_eval cost: K=10 per gated query = 3 * Nq pair_evals.
           Negligible vs Nq * Nd baseline (~Nd >> 10).
         - Total cost_x ~1.3-1.5x baseline. WAY under 200x ceiling.
         - "EFFECTIVE cost" including encodings: each concat encode is
           ~1 fwd pass through jina-v5; for nano-NF (Nq=323, Nd=3633)
           ~970 extra encodes vs 323+3633=3956 baseline encodes ~25%
           overhead -> ~1.25x effective. For small-Argu (Nq=1406, Nd=8674)
           ~4218 extra vs 10080 baseline -> ~42% overhead -> ~1.4x.

       Cost: ~1.4-1.7x effective. 0 hp (K=10 structural envelope per
       Principle 6; gate is sign-derived top-1 equality per Principle 1).
       Embodies Principles 1 (top-1 equality + gap_confident, sign-derived),
       4 (joint_sim as GATE never as score), 6 (top-K=10 envelope bounds
       per-query cost). SUBSTRATE: #4 Q+D concat top-K rerank (TRULY NEW;
       LAST untried from directive list 1-12).

P240 = SUBSTRATE #5 SALVAGE: K>=2 SENTENCE REDUNDANCY AS GATE.
       P237 (substrate #5 max-pool AS SCORE) catastrophically broke
       Argu/Sci because max-pool re-score scrambled within-top-K ranking.
       Gen-81 lesson: sentence-level signals MUST be used AS GATE (K>=2
       redundancy per Principle 5), not as score replacement.

       Mechanism: pre-encode N=3 first-sentences per doc under retrieval
       LoRA (cached; reuses P237's sentence-encoding pattern but with
       N=3 not N=5 to keep gate strict). For each gap_confident query,
       on top-1 doc by baseline:
         - Compute sim(q, sent_i) for each of N=3 sents of top-1 doc.
         - count_red = #{sents where sim(q, sent_i) > sim_full(q, top-1)}.
         - If count_red >= 2: AMP fires (P19 first-sent amp).
         - Else: baseline only.

       Embedding-driven (Principle 1): the comparison
         sim(q, sent_i) > sim(q, top-1_doc_full)
       is sign-derived (cosine-cosine inequality, no magic threshold).
       count_red >= 2 is a pure K>=2 redundancy condition (Principle 5):
       at least 2 sentences in the top-1 doc each individually beat the
       full-doc embedding's score, meaning the doc has REDUNDANT in-topic
       signal across multiple parts (not just one accidentally-good
       sentence). This is a high-confidence amp gate.

       CRITICAL distinction from P237: P237 used max-pool sentence sim
       AS SCORE on top-K=10 (broke ranking). P240 uses sentence sim
       comparison AS GATE on top-1 ONLY (preserves ranking). Score body
       is unchanged (P19 amp on retrieval LoRA).

       Cost: per gated_q, only N=3 sentence sims for top-1 doc.
       0.3 * Nq * 3 = 0.9 * Nq pair_evals (negligible vs Nq * Nd).
       Plus pre-encoding pass for first-3-sents per doc (cached; cheap).
       Plus P19 amp on gated subset = 0.3x baseline pair_evals.
       Total cost_x ~1.3-1.5x baseline.

       0 hp (N=3 structural sentence cap per Principle 5; K_red=2 is
       the literal Principle 5 minimum redundancy; gate is sign-derived).
       Embodies Principles 1 (sign-derived sentence-vs-full comparison),
       4 (sentence-sim AS GATE never as score), 5 (K>=2 sentence
       redundancy as gate). SUBSTRATE: #5 (SALVAGE; first proper-gated
       sentence redundancy on substrate #5).

----------------------------------------------------------------------------

Principles cited:
  P238: Principles 1 (sign-derived top-1 equality + gap_confident),
        4 (joint_sim as GATE only, P19 amp body unchanged),
        6 (top-K=10 envelope bounds per-query cost). Substrate #4.
  P240: Principles 1 (sign-derived sentence-vs-full comparison),
        4 (sentence-sim as GATE only), 5 (K>=2 sentence redundancy
        as gate, not score). Substrate #5 (SALVAGE).

OOM note: both programs use only retrieval LoRA. Single jina-v5 model in
memory (Principle OOM #4). Sentence/concat encodes go through embed_with_cache
(.npy on disk; re-loadable). No multi-LoRA load.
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


_SENT_SPLIT = re.compile(r"(?<=[.!?])\s+")


def _doc_text_one(d) -> str:
    if isinstance(d, dict):
        return (d.get("title", "") + " " + d.get("text", "")).strip()
    return str(d) if d is not None else ""


def _first_n_sentences(text: str, n: int, cap_chars: int = 500) -> list[str]:
    if not text:
        return [""]
    sents = _SENT_SPLIT.split(text)
    out = [s.strip()[:cap_chars] for s in sents if s.strip()][:n]
    return out or [text[:cap_chars]]


def _query_text_one(q) -> str:
    if isinstance(q, dict):
        return q.get("text", "") or q.get("title", "") or ""
    return str(q) if q is not None else ""


# ===========================================================================
# P238 : Q+D CONCAT TOP-K=10 RERANK ROBUSTNESS GATE        (SUBSTRATE #4)
# ===========================================================================

@register_program(
    name="P238_qd_concat_topK_rerank_robustness_gate_amp",
    motivation=(
        "SUBSTRATE EXPANSION #4 (Q+D concat top-K rerank). LAST UNTRIED "
        "substrate from directive list 1-12. For gap_confident queries "
        "only (~30% fire), restrict to top-K=10 candidates by baseline. "
        "For each (q, d) in top-K, encode joint pseudo-passage "
        "f'{q} [SEP] {d}' under retrieval.passage and compute "
        "joint_sim(q, d) = sim(q_r, qd_concat_emb). GATE fires iff "
        "argmax_topK(joint_sim) == baseline_top1 AND gap_confident. "
        "On fire: P19 first-sent amp. Else: baseline. CRITICAL: avoids "
        "P237 trap by using joint_sim AS GATE (top-1 robustness), NEVER "
        "as final score (Principle 4). Sharp-gate keeps cost <2x: per "
        "gated_q only K=10 extra encodes + K=10 sims; total cost_x ~1.4x "
        "effective. 0 hp (K=10 structural envelope, gate sign-derived). "
        "Embodies Principles 1 (top-1 equality + gap_confident sign-"
        "derived), 4 (joint_sim as GATE not score), 6 (top-K=10 bounded "
        "envelope). SUBSTRATE: #4 Q+D concat top-K rerank (TRULY NEW; "
        "the LAST untried substrate from directive list 1-12)."
    ),
    parent="P19_firstsent_anchor_amp",
    hyperparams=0,
    generation=82,
)
def p238_qd_concat_topK_rerank_robustness_gate_amp(variant: str, task: str) -> dict:
    K_TOPK = 10  # structural top-K candidate envelope (Principle 6)

    queries, corpus, qrels = load_mteb_task(task)
    q_r, d_r, q_ids, d_ids = encode_query_doc(
        variant, "retrieval", queries, corpus, task
    )
    q_r = l2norm(q_r)
    d_r = l2norm(d_r)
    sim_full = pair_sim(q_r, d_r)  # 1x baseline

    Nq, Nd = sim_full.shape
    confident, top1_fp, _ = _gap_confident(sim_full, k=10)
    sim_out = sim_full.copy()

    if not confident.any():
        return score_results(
            rank_to_results(sim_out, q_ids, d_ids, top_k=1000),
            qrels, k_values=K_VALUES,
        )

    # Get top-K=10 candidates per gated query.
    fire_idx = np.where(confident)[0]
    sim_gated = sim_full[fire_idx]              # [Ngated, Nd]
    if Nd >= K_TOPK:
        topk_idx = np.argpartition(-sim_gated, kth=K_TOPK - 1, axis=1)[:, :K_TOPK]
    else:
        topk_idx = np.tile(np.arange(Nd), (fire_idx.size, 1))

    # Build joint texts: one per (gated_q, top_K_doc) pair.
    # Order is deterministic so cache hashing works across cell reruns.
    q_texts_by_id = [_query_text_one(queries[qid]) for qid in q_ids]
    d_texts_by_id = [_doc_text_one(corpus[did]) for did in d_ids]

    joint_texts: list[str] = []
    pair_index: list[tuple[int, int]] = []  # (fire_idx_pos, cand_pos_in_topk)
    for ki, qi in enumerate(fire_idx):
        qt = q_texts_by_id[qi]
        # cap query / doc text lengths to keep encoding bounded
        qt_capped = qt[:200] if len(qt) > 200 else qt
        for cj, di in enumerate(topk_idx[ki]):
            dt = d_texts_by_id[int(di)]
            dt_capped = dt[:1500] if len(dt) > 1500 else dt
            joint_texts.append(f"{qt_capped} [SEP] {dt_capped}")
            pair_index.append((ki, cj))

    # Encode joint texts under retrieval.passage. Cache hashed by content.
    joint_emb = encode_texts(
        variant, "retrieval", joint_texts,
        cache_tag=f"{task}-QDconcat-K{K_TOPK}", role="D",
    )
    joint_emb = l2norm(joint_emb)  # [n_joint, dim]

    # Compute joint_sim per (gated_q, top_K_doc): sim(q_r[qi], joint_emb[idx])
    Ngated = fire_idx.size
    joint_score = np.zeros((Ngated, K_TOPK), dtype=np.float32)
    for n, (ki, cj) in enumerate(pair_index):
        qi = fire_idx[ki]
        joint_score[ki, cj] = float(q_r[qi] @ joint_emb[n])

    # Account these K * Ngated extra dot products as pair_evals.
    from . import _PAIR_EVAL_COUNTER
    _PAIR_EVAL_COUNTER[0] += int(Ngated * K_TOPK)

    # Robust top-1: argmax of joint_score within top-K maps back to global doc id.
    joint_argmax_local = np.argmax(joint_score, axis=1)            # [Ngated]
    joint_top1_global = topk_idx[np.arange(Ngated), joint_argmax_local]
    base_top1_gated = top1_fp[fire_idx]
    robust = joint_top1_global == base_top1_gated                  # [Ngated]

    # Apply P19 first-sent amp on robust gated subset.
    amp_fire_pos = np.where(robust)[0]                              # idx into fire_idx
    if amp_fire_pos.size > 0:
        amp_qi = fire_idx[amp_fire_pos]
        fs_texts = first_sentence_texts(corpus, d_ids, cap_chars=500)
        d_fs = encode_texts(
            variant, "retrieval", fs_texts,
            cache_tag=f"{task}-D-firstsent", role="D",
        )
        d_fs = l2norm(d_fs)
        anchor = d_fs[base_top1_gated[amp_fire_pos]]
        q_sub = q_r[amp_qi]
        w = (q_sub * anchor).sum(axis=1).clip(min=0.0)[:, None]
        q_amp = l2norm(q_sub + w * anchor)
        sim_out[amp_qi] = pair_sim(q_amp, d_r)  # gated amp sim

    return score_results(
        rank_to_results(sim_out, q_ids, d_ids, top_k=1000),
        qrels, k_values=K_VALUES,
    )


# ===========================================================================
# P240 : SENTENCE REDUNDANCY K>=2 AS GATE         (SUBSTRATE #5 SALVAGE)
# ===========================================================================

@register_program(
    name="P240_sentence_redundancy_k2_gate_amp",
    motivation=(
        "SUBSTRATE #5 SALVAGE per gen-81 steer #3. P237 (max-pool AS "
        "SCORE) catastrophically broke Argu/Sci because max-pool re-score "
        "scrambled top-K ranking. Gen-81 lesson: sentence signals MUST "
        "be used AS GATE not score (Principle 5 K>=2 redundancy). P240 "
        "pre-encodes N=3 first-sents per doc under retrieval LoRA. For "
        "each gap_confident query, on TOP-1 doc only: count_red = "
        "#{sents where sim(q, sent_i) > sim_full(q, top-1)}. AMP fires "
        "iff count_red >= 2 (literal K>=2 redundancy). The comparison "
        "sim(q, sent) > sim(q, top-1_full_doc) is sign-derived "
        "(Principle 1) and the K>=2 condition is exact Principle 5. "
        "When 2+ sentences each individually beat the full-doc score, "
        "the doc has REDUNDANT in-topic signal across multiple parts "
        "(not one accidental match) -> high-confidence amp gate. Cost "
        "~1.3-1.5x (per gated_q only N=3 extra sims for top-1 doc; "
        "pre-encoding pass for first-3-sents cached). 0 hp (N=3 "
        "structural cap, K_red=2 literal Principle 5 minimum). Embodies "
        "Principles 1, 4 (sentence-sim as GATE), 5 (K>=2 redundancy as "
        "gate not score). SUBSTRATE: #5 (SALVAGE; first proper-gated "
        "sentence redundancy on substrate #5)."
    ),
    parent="P19_firstsent_anchor_amp",
    hyperparams=0,
    generation=82,
)
def p240_sentence_redundancy_k2_gate_amp(variant: str, task: str) -> dict:
    N_SENTS = 3   # structural sentence cap per doc (K>=2 minimum redundancy)
    K_RED = 2     # literal Principle 5 K>=2 minimum

    queries, corpus, qrels = load_mteb_task(task)
    q_r, d_r, q_ids, d_ids = encode_query_doc(
        variant, "retrieval", queries, corpus, task
    )
    q_r = l2norm(q_r)
    d_r = l2norm(d_r)
    sim_full = pair_sim(q_r, d_r)  # 1x baseline

    Nq, Nd = sim_full.shape
    confident, top1_fp, _ = _gap_confident(sim_full, k=10)
    sim_out = sim_full.copy()

    if not confident.any():
        return score_results(
            rank_to_results(sim_out, q_ids, d_ids, top_k=1000),
            qrels, k_values=K_VALUES,
        )

    # Pre-encode first-N=3 sentences per doc.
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
    sent_emb = l2norm(sent_emb)  # [n_sents_total, dim]

    fire_idx = np.where(confident)[0]
    base_top1_gated = top1_fp[fire_idx]

    # For each gated query, on top-1 doc only: compute N=3 sent sims and count
    # how many beat sim_full(q, top-1).
    pair_count = 0
    redundancy_gate = np.zeros(fire_idx.size, dtype=bool)
    for ki, qi in enumerate(fire_idx):
        di = int(base_top1_gated[ki])
        s_start, s_end = doc_sent_offsets[di]
        if s_end - s_start < K_RED:
            continue  # not enough sentences to satisfy K>=2 redundancy
        full_doc_sim = float(sim_full[qi, di])
        sent_sims = sent_emb[s_start:s_end] @ q_r[qi]   # [n_sents] dot products
        pair_count += int(s_end - s_start)
        count_red = int((sent_sims > full_doc_sim).sum())
        if count_red >= K_RED:
            redundancy_gate[ki] = True

    # Account sentence-sim cost (each scalar sim = 1 pair-eval).
    from . import _PAIR_EVAL_COUNTER
    _PAIR_EVAL_COUNTER[0] += pair_count

    # Apply P19 first-sent amp on redundant-gated subset.
    amp_fire_pos = np.where(redundancy_gate)[0]
    if amp_fire_pos.size > 0:
        amp_qi = fire_idx[amp_fire_pos]
        fs_texts = first_sentence_texts(corpus, d_ids, cap_chars=500)
        d_fs = encode_texts(
            variant, "retrieval", fs_texts,
            cache_tag=f"{task}-D-firstsent", role="D",
        )
        d_fs = l2norm(d_fs)
        anchor = d_fs[base_top1_gated[amp_fire_pos]]
        q_sub = q_r[amp_qi]
        w = (q_sub * anchor).sum(axis=1).clip(min=0.0)[:, None]
        q_amp = l2norm(q_sub + w * anchor)
        sim_out[amp_qi] = pair_sim(q_amp, d_r)

    return score_results(
        rank_to_results(sim_out, q_ids, d_ids, top_k=1000),
        qrels, k_values=K_VALUES,
    )
