"""
Generation 88 programs. SUBSTRATE EXPANSION cycle 15 per Han 2026-05-01 23:00.

Per gen-87 META-LESSON 3 (TIGHTER AMP BODY is the structural lever left
to break the 2x +0.02364 ceiling -- 18+ universal witness probes since
gen-78 have ALL collapsed onto the same gap_confident admit set composed
with the SAME P19 fixed-first-sent amp body) and gen-87 steers #3 (P251
query-aware first-sent amp) + #4 (P253 HyDE top-3 majority gate).

The witness-axis is now CONFIRMED FUTILE for cohort-sharpening (gen-85
P246 within-axis collapse, gen-86 P247 orthogonal-within-axis collapse,
gen-87 P249 cross-dimensional collapse). Future cycles MUST move OFF
the witness-axis. The two remaining levers are:

  (a) TIGHTER AMP BODY -- replace P19's fixed first-sent anchor with a
      per-q anchor that produces a sharper signal on the SAME admit set.
  (c) MOVE THE HIGH-COST SLOT -- P89 still owns 80x at +0.0234. A 5-10x
      program that beats it on (cost, avg) Pareto would be a frontier
      entry on a corner that has been STAGNANT since gen-50.

This cycle adds:

  P251 = QUERY-AWARE BEST-SENT AMP
         (TIGHTER AMP BODY; gen-87 META-LESSON 3 path a; substrate
         composition NEW: fixed-first-sent -> per-q argmax-sentence
         anchor inside the P19 amp formula). For each gap_confident
         fire-q, split top-1 doc into sentences, encode each, pick
         argmax sim(q, sent_i) as the amp anchor (replaces P19's
         fixed first sentence). Embedding-driven anchor selection
         (Principle 1: argmax). 0 hp. Cost ~3x amortized at ~30%
         fire-rate. NEW SUBSTRATE for amp body (BEYOND list 1-12;
         the directive items 1-12 list witness/gate substrates;
         list omits anchor-body substrates -- this is genuinely
         orthogonal to the witness axis that has saturated).

  P253 = HYDE TOP-3 MAJORITY GATE + AMP
         (HIGH-COST SLOT; gen-87 steer #4; substrate combines
         doc-as-pseudo-q (#5/#7 territory) with multi-vector
         consensus (#6 territory) -- a NEW composition not yet
         tried). For each gap_confident fire-q, take top-3 baseline
         docs, encode each as a pseudo-query under retrieval.query
         task-type, and check whether each pseudo-q's argmax over
         the corpus equals the baseline top-1. Gate fires iff
         MAJORITY (>=2/3) agree. On fire: P19 first-sent amp.
         1 hp (K=3 -- defended as the MIN odd K for majority
         consensus on multi-vector pseudo-q, NOT a tunable on
         these 6 cells). Cost ~3-4x.

Both honor gen-76 WIN PATTERN (substrate-derived per-q sign gate
AND gap_confident -> anchor-based amp body) and Principle 4
(gates do not enter score; anchor selection in P251 is via
argmax of sims, NOT via injecting amp output into final ranking).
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
from .v73 import _firstsent_amp_on_subset


_SENT_SPLIT = re.compile(r"(?<=[.!?])\s+")


def _doc_text(d) -> str:
    if isinstance(d, dict):
        return ((d.get("title", "") or "") + " " + (d.get("text", "") or "")).strip()
    return str(d) if d is not None else ""


def _query_text(q) -> str:
    if isinstance(q, dict):
        return q.get("text", "") or q.get("title", "") or ""
    return str(q) if q is not None else ""


def _split_sentences(text: str, cap_chars: int = 500, max_sents: int = 16) -> list[str]:
    """Split text into sentences. max_sents is a structural envelope (not tunable)
    to bound encoding work; chosen large enough to admit any reasonable doc body
    on these tasks (NF/SciFact/ArguAna docs avg <8 sents)."""
    if not text:
        return [""]
    sents = _SENT_SPLIT.split(text)
    out = [s.strip()[:cap_chars] for s in sents if s.strip()][:max_sents]
    return out or [text[:cap_chars]]


# ===========================================================================
# P251 : QUERY-AWARE BEST-SENT AMP   (TIGHTER AMP BODY -- new amp substrate)
# ===========================================================================

@register_program(
    name="P251_query_aware_best_sent_amp",
    motivation=(
        "TIGHTER AMP BODY (gen-87 META-LESSON 3 path a). The structural "
        "ceiling at 2x band has held against 18+ universal witness probes "
        "since gen-78 because they ALL compose with the SAME P19 fixed "
        "first-sentence amp body. Witness-axis confirmed FUTILE for "
        "cohort-sharpening (gen-85/86/87 collapse trio). The remaining "
        "lever is the AMP BODY itself -- replace P19's fixed first-sent "
        "of top-1 with a per-q embedding-driven sentence pick: for each "
        "gap_confident fire-q, split top-1 doc into sentences (max_sents=16 "
        "structural envelope, NOT a tunable), encode each, pick the "
        "argmax sim(q, sent_i) as the amp anchor. Hypothesis: "
        "first-sent is a HEURISTIC anchor (works because doc opening "
        "tends to be informative), but per-q argmax-sentence is the "
        "OPTIMAL anchor under the same q.anchor amp formula -- queries "
        "whose intent matches a mid-doc or final sentence will get a "
        "stronger amp signal, and the gap_confident gate ensures we "
        "only invoke this on queries where top-1 is already trustworthy. "
        "Distinct from P237 (max_pool over sentences as SCORE -- violates "
        "Principle 4 by scoring sentence-level signals): P251 uses "
        "argmax-sentence as ANCHOR for the EXISTING q.anchor amp "
        "formula, never as a score component. 0 hp (max_sents=16 is a "
        "structural envelope on encoding work, justified by NF/SciFact/"
        "ArguAna doc length distribution; argmax is sign-derived per "
        "Principle 1). Cost: 1x baseline + ~max_sents x 0.3 sentence "
        "encodes for fire-rate ~30% + 0.3x amp re-rank ~= 3x effective. "
        "Embodies Principles 1 (argmax sentence pick + gap_confident), "
        "4 (sentence sims used ONLY for anchor selection, NOT as score), "
        "6 (cost lives where amp signal lives -- per fire-q, ~5-8 "
        "sentence encodes). SUBSTRATE: NEW amp-body substrate (BEYOND "
        "directive list 1-12; list 1-12 enumerates WITNESS substrates, "
        "P251 mutates the AMP BODY itself -- per-q anchor selection "
        "vs fixed first-sent). Lineage: P104 gate (gap_confident) + "
        "novel anchor-selection amp body."
    ),
    parent="P104_p102_AND_gap_confident",
    hyperparams=0,
    generation=88,
)
def p251_query_aware_best_sent_amp(variant: str, task: str) -> dict:
    queries, corpus, qrels = load_mteb_task(task)
    q_r, d_r, q_ids, d_ids = encode_query_doc(
        variant, "retrieval", queries, corpus, task
    )
    q_r = l2norm(q_r)
    d_r = l2norm(d_r)
    sim_full = pair_sim(q_r, d_r)  # 1x baseline

    confident, top1_fp, _ = _gap_confident(sim_full, k=10)
    sim_out = sim_full.copy()
    fire_idx = np.where(confident)[0]
    if fire_idx.size == 0:
        return score_results(
            rank_to_results(sim_out, q_ids, d_ids, top_k=1000),
            qrels, k_values=K_VALUES,
        )

    # For each fire-q, gather sentences of its top-1 doc.
    # Deduplicate doc-ids across fire queries (multiple fire-qs may share top-1).
    unique_top1_dids = sorted(set(int(top1_fp[qi]) for qi in fire_idx))
    did_to_sents: dict[int, list[str]] = {}
    all_sents: list[str] = []
    sent_owner: list[int] = []  # which doc-id each sent belongs to
    sent_local_idx: list[int] = []  # sent index within its doc
    for di in unique_top1_dids:
        sents = _split_sentences(_doc_text(corpus[d_ids[di]]))
        did_to_sents[di] = sents
        for j, s in enumerate(sents):
            all_sents.append(s)
            sent_owner.append(di)
            sent_local_idx.append(j)

    # Bulk-encode all sentences once (under retrieval.passage; same as docs).
    sent_emb = encode_texts(
        variant, "retrieval", all_sents,
        cache_tag=f"{task}-D-bestsents-cap16",
        role="D",
    )
    sent_emb = l2norm(sent_emb)

    # For each fire-q, find argmax sentence over its top-1 doc's sentences.
    # Build per-doc slice index for fast lookup.
    sent_owner_arr = np.asarray(sent_owner, dtype=np.int64)
    chosen_anchor = np.zeros((fire_idx.size, sent_emb.shape[1]), dtype=sent_emb.dtype)
    for ki, qi in enumerate(fire_idx):
        di = int(top1_fp[qi])
        mask = (sent_owner_arr == di)
        sub_emb = sent_emb[mask]                  # [n_sents_i, dim]
        sims = sub_emb @ q_r[qi]                  # [n_sents_i]
        # Account these as pair_evals.
        from . import _PAIR_EVAL_COUNTER
        _PAIR_EVAL_COUNTER[0] += int(sub_emb.shape[0])
        best = int(np.argmax(sims))
        chosen_anchor[ki] = sub_emb[best]

    # Apply P19-style q.anchor amp on fire subset using the chosen anchors.
    q_sub = q_r[fire_idx]
    w = (q_sub * chosen_anchor).sum(axis=1).clip(min=0.0)[:, None]
    q_amp = l2norm(q_sub + w * chosen_anchor)
    sim_out[fire_idx] = pair_sim(q_amp, d_r)

    return score_results(
        rank_to_results(sim_out, q_ids, d_ids, top_k=1000),
        qrels, k_values=K_VALUES,
    )


# ===========================================================================
# P253 : HYDE TOP-3 MAJORITY GATE + AMP   (HIGH-COST SLOT; multi-vec consensus)
# ===========================================================================

@register_program(
    name="P253_hyde_top3_majority_gate_amp",
    motivation=(
        "HIGH-COST SLOT (gen-87 steer #4 PRIORITY). The high-cost corner "
        "(>=10x) has been stagnant since gen-50 with P89 owning 80x at "
        "+0.0234. P253 attempts a 3-4x program with majority consensus "
        "across multiple PSEUDO-QUERIES derived from the top-K baseline "
        "docs themselves (no external generation; the docs ARE the HyDE "
        "pseudo-queries -- truly real-document-based HyDE rather than "
        "LLM-generated, training-free per Hard rule 1). For each "
        "gap_confident fire-q: take top-K=3 baseline docs (K=3 = MIN odd "
        "K for majority consensus, structural choice for consensus "
        "voting NOT a tunable for these 6 cells); re-encode each as a "
        "pseudo-query under retrieval.query task-type (the asymmetric "
        "doc-as-q task-type swap, mirror of P241); for each pseudo-q, "
        "compute argmax sim over corpus; gate fires iff >= 2/3 of the "
        "pseudo-q's argmax matches the baseline top-1. On fire: P19 "
        "first-sent amp. SUBSTRATE COMPOSITION NEW: combines #5 "
        "(query-aware via doc-as-q, but using top-K not top-1) with "
        "#6 (multi-vector consensus, but on pseudo-q-side not doc-"
        "side) -- distinct from any prior witness. Multi-vector "
        "consensus per Principle 5 (>=2 redundancy). Distinct from "
        "P241 (single doc-as-q top-1 equality witness): P253 has K=3 "
        "pseudo-queries voting, NOT a single binary check. Distinct "
        "from P247 (intersection of two single witnesses): P253 has "
        "MAJORITY voting, not AND-intersection -- one outlier pseudo-"
        "q can disagree without vetoing. 1 hp (K=3 -- defended as "
        "the MIN odd integer admitting majority on multi-vector "
        "consensus; smaller K=1 collapses to P241; larger K=5 has "
        "diminishing structural-novelty returns). Cost: 1x baseline + "
        "~3x pseudo-q encodes for fire-rate ~30% + 3*0.3=0.9x pseudo-q "
        "x corpus sims + 0.3x amp re-rank ~= 3-3.5x effective. "
        "Embodies Principles 1 (argmax + majority sign-derived), 4 "
        "(pseudo-q sims used ONLY for gate, NEVER as score), 5 "
        "(K=3 majority redundancy, >=2 votes required), 6 (cost lives "
        "where consensus signal lives). SUBSTRATE: NEW composition "
        "(doc-as-q multi-vec majority); cleanest path to a non-"
        "dominated entry at the under-explored 3-4x cost band."
    ),
    parent="P241_pseudo_query_from_top1_robustness_gate_amp",
    hyperparams=1,
    generation=88,
)
def p253_hyde_top3_majority_gate_amp(variant: str, task: str) -> dict:
    K_HYDE = 3  # MIN odd K for majority consensus (1 hp, defended in motivation)

    queries, corpus, qrels = load_mteb_task(task)
    q_r, d_r, q_ids, d_ids = encode_query_doc(
        variant, "retrieval", queries, corpus, task
    )
    q_r = l2norm(q_r)
    d_r = l2norm(d_r)
    sim_full = pair_sim(q_r, d_r)  # 1x baseline

    confident, top1_fp, _ = _gap_confident(sim_full, k=10)
    sim_out = sim_full.copy()
    fire_idx = np.where(confident)[0]
    if fire_idx.size == 0:
        return score_results(
            rank_to_results(sim_out, q_ids, d_ids, top_k=1000),
            qrels, k_values=K_VALUES,
        )

    # For each fire-q, get top-K=3 doc indices by baseline sim.
    sim_gated = sim_full[fire_idx]                       # [Ngated, Nd]
    Nd = d_r.shape[0]
    if Nd >= K_HYDE:
        topk_idx = np.argpartition(-sim_gated, kth=K_HYDE - 1, axis=1)[:, :K_HYDE]
        # Sort within top-K by score so [:, 0] = top-1 baseline.
        for r in range(topk_idx.shape[0]):
            order = np.argsort(-sim_gated[r, topk_idx[r]])
            topk_idx[r] = topk_idx[r, order]
    else:
        topk_idx = np.tile(np.arange(Nd), (fire_idx.size, 1))[:, :K_HYDE]

    # Collect unique doc indices to encode as pseudo-queries (dedup across fire-qs).
    unique_dids = sorted(set(int(di) for row in topk_idx for di in row))
    pseudo_q_texts = [_doc_text(corpus[d_ids[di]]) for di in unique_dids]

    # Encode under retrieval.query task-type (asymmetric doc-as-q swap; mirror of P241).
    pseudo_q_emb = encode_texts(
        variant, "retrieval", pseudo_q_texts,
        cache_tag=f"{task}-D-as-Q-hyde-K{K_HYDE}",
        role="Q",
    )
    pseudo_q_emb = l2norm(pseudo_q_emb)
    did_to_pq_row = {di: i for i, di in enumerate(unique_dids)}

    # For each fire-q's K=3 pseudo-queries, compute argmax over corpus.
    # Build pseudo_q matrix [Ngated * K_HYDE, dim] in fire-q order.
    Ngated = fire_idx.size
    pq_rows = np.array(
        [did_to_pq_row[int(topk_idx[r, k])] for r in range(Ngated) for k in range(K_HYDE)],
        dtype=np.int64,
    )
    pq_block = pseudo_q_emb[pq_rows]                       # [Ngated*K_HYDE, dim]
    pq_sim_full = pair_sim(pq_block, d_r)                  # full corpus sims for pseudo-qs
    pq_top1_global = np.argmax(pq_sim_full, axis=1).reshape(Ngated, K_HYDE)

    base_top1_gated = top1_fp[fire_idx]                    # [Ngated]
    matches = (pq_top1_global == base_top1_gated[:, None]) # [Ngated, K_HYDE]
    vote_count = matches.sum(axis=1)
    majority_pass = vote_count >= ((K_HYDE // 2) + 1)      # >=2 / 3

    # Apply P19 first-sent amp on the majority-pass subset.
    amp_fire_pos = np.where(majority_pass)[0]              # idx into fire_idx
    if amp_fire_pos.size > 0:
        amp_qi = fire_idx[amp_fire_pos]
        fs_texts = first_sentence_texts(corpus, d_ids, cap_chars=500)
        d_fs = encode_texts(
            variant, "retrieval", fs_texts,
            cache_tag=f"{task}-D-firstsent",
            role="D",
        )
        d_fs = l2norm(d_fs)
        sim_out[amp_qi] = _firstsent_amp_on_subset(
            q_r, d_r, d_fs, sim_full, top1_fp, amp_qi
        )

    return score_results(
        rank_to_results(sim_out, q_ids, d_ids, top_k=1000),
        qrels, k_values=K_VALUES,
    )
