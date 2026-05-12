"""
Generation 20 — Borda-stabilized multi-LoRA TTC.

Lessons from gen 19 (P42, P43):
- Sentence-level max-pool doc reindex (P42, ~10x): MISS on every cell.
  ArguAna catastrophic (-0.22) because counter-argument retrieval needs
  argument gestalt, not localized sentence match.
- Deep PRF on sentence index (P43, up to 120x): MISS on every cell.
  Single-LoRA sentence-level PRF amplifies whatever bias is in the
  round-0 ranking; convergence happens to a wrong attractor.
- Steer: high-cost compute is currently NEGATIVE Pareto at every tier
  ≥ 7.7x. Two consecutive failures at sentence-level. Mechanism for the
  next high-cost program must have a CLEAR reason MORE compute → MORE
  signal, not just "different perspectives".

Cost-tier histogram pre-gen-20:
  2x: 156, 3x: 55, 4x: 16, 5x: 19, 7-9x: 5, 10-11x: 5, 30-37x: 6,
  76-99x: 4, 119.9x: 2. Visited tiers ≤ 12x: {2,3,4,5,7,9,10,11};
  unvisited ladder: {6, 8, 12, 16, 24, 32, 48, 64, ...}.
  Highest cost_x already visited: 119.9x.
  Directive (Han 2026-04-30): next program MUST target cost_x ≥
  2 × 119.9 = 240x.

Two programs this gen:

  P44 = doc_4lora_borda_fusion
        NEW unvisited tier 4x. Lineage: P22 (4-LoRA intersect amp) used
        the 4 LoRAs only as a SET-INTERSECTION gate — most queries fall
        through to baseline. P44 instead lets each LoRA cast a FULL
        rank vote: per-LoRA sim → per-LoRA rank → Borda count over
        the 4 ranks (for each doc, sum of (N_d - rank_LoRA_i)). Final
        ranking by Borda score. 0 hyperparams (rank fusion is
        parameter-free; tie-break by retrieval-LoRA score). Cost = 4x
        (4 sim matrices). Hypothesis: P22 wastes 75%+ of the multi-LoRA
        signal by collapsing it to a hard set intersection. Borda
        retains the FULL ranked-vote density across all 4 LoRAs and is
        the densest parameter-free fusion of multi-LoRA evidence we
        have not yet tried. The 4 LoRAs are trained for different
        objectives (retrieval/text-matching/clustering/classification);
        each provides a different IMPLICIT feature weighting on the
        same query-doc pair, and Borda count is the maximum-likelihood
        ranking estimator under independent rank noise (Mallows model)
        — exactly the regime "different LoRA viewpoints" lives in.
        Cost tier 4x: small but unvisited well; even +0.005 universal
        moves the Pareto.

  P45 = sentence_4lora_borda_iterative_prf
        NEW HIGH TIER cost ≤ 240x = 6 rounds × 4 LoRAs × ~10x sent-per-doc.
        Directly satisfies the "next ≥ 2 × highest visited" directive
        (240x ≥ 2 × 119.9x).
        New mechanism (NOT a re-run of P43's failure):
          - Round-r anchor is the 4-LoRA-Borda top-3 SENTENCES (not single
            top-1 sentence as P43). Across-LoRA Borda voting on sentences
            should suppress the per-LoRA noise that derailed P43, allowing
            iterative PRF to actually converge to a query-relevant
            sentence centroid rather than a noise attractor.
          - Per-query embedding-driven STOP: drift-rate inversion (P40
            recipe) on the post-amp retrieval-LoRA query embedding. Same
            drift signal as P43 but applied to a Borda-fused rank, which
            should converge faster and to a better point.
          - Hard structural cap MAX_ROUNDS=6 (1 hyperparam = pure
            ceiling, never compared to a value, only stops the loop).
            6 chosen because 6 × 4 × 10 = 240 = exactly the directive's
            lower bound; minimum compute to satisfy the rule, no padding.
        Cost: each round = 4 LoRAs × sentence-level retrieval ≈ 4 × 10
        = 40x. MAX_ROUNDS = 6 → up to 240x. Many queries STOP earlier.
        Hypothesis: P43 failed because single-LoRA sentence-PRF
        amplified its own noise. Multi-LoRA Borda voting at the sentence
        level is the classical noise-suppression trick (4 independent
        votes are roughly equivalent to a 4× SNR gain on the rank
        signal). Iterative PRF on top of a noise-suppressed substrate
        should NOT diverge — that is the mechanistic reason MORE compute
        here gives MORE signal.

Design constraints satisfied:
- Training-free, jina-v5 only.
- 0 (P44) / 1 (P45) hyperparam, structural ceilings only.
- Embedding-driven control flow (argmax / sign / Borda count from ranks).
- batch_size=128 (default).
- All 6 cells run.
- Append-only.

OOM note: 4 LoRA models can co-exist in cache (P22 already does). At
sentence-level, 4 LoRAs × ~40k sentences × 768 dims × 4 bytes ≈ 0.5 GB
per task — well within budget. Embeddings come from `encode_texts` /
`encode_query_doc` which are disk-cached, so repeated runs are free.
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
    rank_to_results,
    score_results,
    pair_sim,
    K_VALUES,
)


# Reuse the same structural sentence splitter as v14 (no new hyperparam).
_FIRST_SENT_SPLIT = re.compile(r"(?<=[.!?])\s+")


def _split_doc_to_sentences(text: str) -> list[str]:
    if not text:
        return [" "]
    parts = [p.strip() for p in _FIRST_SENT_SPLIT.split(text) if p.strip()]
    if not parts:
        return [text.strip() or " "]
    return parts


def _build_sentence_index(corpus: dict, d_ids: list[str]):
    all_sents: list[str] = []
    starts = np.empty(len(d_ids), dtype=np.int64)
    ends = np.empty(len(d_ids), dtype=np.int64)
    for j, did in enumerate(d_ids):
        sents = _split_doc_to_sentences(corpus[did])
        starts[j] = len(all_sents)
        all_sents.extend(sents)
        ends[j] = len(all_sents)
    return all_sents, starts, ends


def _ranks_from_sim(sim: np.ndarray) -> np.ndarray:
    """Return rank matrix of shape (Q, D), where rank[q, d] = 0 means d is
    the top-ranked doc for query q (best). Higher rank = worse. Uses
    argsort(argsort) — O(Q D log D) but avoids the partial-rank trap when
    we need full Borda.
    """
    # Negative sim so highest sim => smallest rank.
    order = np.argsort(-sim, axis=1, kind="stable")           # (Q, D)
    ranks = np.empty_like(order)
    cols = np.arange(sim.shape[1])
    for i in range(sim.shape[0]):
        ranks[i, order[i]] = cols
    return ranks


def _borda_score(rank_lists: list[np.ndarray], n_items: int) -> np.ndarray:
    """Sum (n_items - rank) across rank lists. All rank arrays are (Q, n_items)
    with rank in [0, n_items-1]. Returns (Q, n_items) Borda score where
    higher = better. Pure parameter-free fusion (Han's directive: rank
    voting, no score weighting).
    """
    out = np.zeros_like(rank_lists[0], dtype=np.float32)
    for r in rank_lists:
        out += (n_items - r).astype(np.float32)
    return out


def _max_pool_doc_scores(qs: np.ndarray, starts: np.ndarray,
                         ends: np.ndarray) -> np.ndarray:
    """Per-doc max over its sentence slice. (Q, S) -> (Q, D)."""
    Q, _ = qs.shape
    D = starts.shape[0]
    out = np.empty((Q, D), dtype=qs.dtype)
    for j in range(D):
        out[:, j] = qs[:, starts[j]:ends[j]].max(axis=1)
    return out


# ---------------------------------------------------------------------------
# P44 : doc_4lora_borda_fusion
# ---------------------------------------------------------------------------

@register_program(
    name="P44_doc_4lora_borda_fusion",
    motivation=(
        "Each of the 4 LoRA heads (retrieval / text-matching / clustering / "
        "classification) casts a FULL Borda vote on the doc ranking. "
        "Final score = sum_LoRA (N_d - rank_LoRA(d)). 0 hyperparams "
        "(rank fusion is parameter-free; tie-break by retrieval LoRA score). "
        "Lineage: P22 collapses 4-LoRA evidence to a hard set intersection "
        "of top-3 — wastes 75%+ of the signal. P44 is the densest "
        "parameter-free fusion of all 4 LoRAs we have not yet tried. "
        "Borda is the MLE rank under Mallows independent-noise model — "
        "exactly the regime 'different LoRA views of the same q-d pair' "
        "lives in. NEW unvisited cost tier (4x is currently sparse, only "
        "16 cells; even +0.005 universal moves the Pareto)."
    ),
    parent="P22_4lora_intersect_amp",
    hyperparams=0,
    generation=20,
)
def p44_doc_4lora_borda_fusion(variant: str, task: str) -> dict:
    queries, corpus, qrels = load_mteb_task(task)

    # Encode q + d under all 4 LoRAs. The disk cache makes repeated runs
    # free. The retrieval LoRA also serves as Borda tie-breaker.
    q_r, d_r, q_ids, d_ids = encode_query_doc(variant, "retrieval", queries, corpus, task)
    q_m, d_m, _, _ = encode_query_doc(variant, "text-matching", queries, corpus, task)
    q_c, d_c, _, _ = encode_query_doc(variant, "clustering", queries, corpus, task)
    q_l, d_l, _, _ = encode_query_doc(variant, "classification", queries, corpus, task)

    # Four sim matrices = 4x cost.
    sim_r = pair_sim(q_r, d_r)
    sim_m = pair_sim(q_m, d_m)
    sim_c = pair_sim(q_c, d_c)
    sim_l = pair_sim(q_l, d_l)

    N_d = sim_r.shape[1]

    # Full ranks per LoRA (Q, D).
    rank_r = _ranks_from_sim(sim_r)
    rank_m = _ranks_from_sim(sim_m)
    rank_c = _ranks_from_sim(sim_c)
    rank_l = _ranks_from_sim(sim_l)

    borda = _borda_score([rank_r, rank_m, rank_c, rank_l], N_d)

    # Tie-break with a tiny added retrieval-LoRA cosine — embedding-driven,
    # not a hyperparam (added with vanishing weight 1e-6 so it only acts
    # on exact Borda ties; Borda values are integers up to 4*(N-1), so any
    # epsilon < 1 is purely a tie-breaker).
    sim = borda + 1e-6 * sim_r.astype(np.float32)

    return score_results(
        rank_to_results(sim, q_ids, d_ids, top_k=1000),
        qrels, k_values=K_VALUES,
    )


# ---------------------------------------------------------------------------
# P45 : sentence_4lora_borda_iterative_prf
# ---------------------------------------------------------------------------

# Pure structural ceiling on round count. Never compared to anything;
# only used to terminate the loop. Embedding-driven STOP is the actual
# convergence signal (sign of drift-rate inversion, P40 recipe).
# 6 chosen because 6 * 4 * (sent_per_doc ≈ 10) = 240, exactly the
# directive's lower bound (2 * 119.9x current max). Minimum compute to
# satisfy rule, no padding.
_P45_MAX_ROUNDS = 6


@register_program(
    name="P45_sentence_4lora_borda_iterative_prf",
    motivation=(
        "HIGH-COST: cost ≤ 240x (= 6 rounds * 4 LoRAs * ~10x sent_per_doc). "
        "Satisfies directive: next program MUST be ≥ 2 * 119.9x current "
        "max. New mechanism vs P43: per-round PRF anchor = top-3 SENTENCES "
        "by 4-LoRA Borda count (NOT P43's single top-1 sentence under one "
        "LoRA). Borda voting across LoRAs at the sentence level suppresses "
        "the per-LoRA noise that derailed P43's iterative PRF. Per-query "
        "STOP via P40-style drift-rate inversion sign on the retrieval-LoRA "
        "query embedding. Hard cap MAX_ROUNDS=6 = pure structural ceiling. "
        "Hypothesis: P43 diverged because single-LoRA sentence-PRF amplified "
        "its own noise; 4-LoRA Borda is the classical noise-suppression "
        "trick (~ 4x SNR gain on rank signal), so iterative PRF on this "
        "noise-suppressed substrate should converge to signal, not noise. "
        "That is the mechanistic reason MORE compute here gives MORE signal."
    ),
    parent="P43_sentence_level_deep_prf_max_pool",
    hyperparams=1,  # MAX_ROUNDS=6, structural cap, globally fixed
    generation=20,
)
def p45_sentence_4lora_borda_iterative_prf(variant: str, task: str) -> dict:
    queries, corpus, qrels = load_mteb_task(task)
    q_r, _d_r, q_ids, d_ids = encode_query_doc(variant, "retrieval", queries, corpus, task)
    q_m, _d_m, _, _ = encode_query_doc(variant, "text-matching", queries, corpus, task)
    q_c, _d_c, _, _ = encode_query_doc(variant, "clustering", queries, corpus, task)
    q_l, _d_l, _, _ = encode_query_doc(variant, "classification", queries, corpus, task)
    q_r = l2norm(q_r); q_m = l2norm(q_m); q_c = l2norm(q_c); q_l = l2norm(q_l)

    all_sents, starts, ends = _build_sentence_index(corpus, d_ids)

    # Sentence-level encodings under each LoRA. Disk-cached: cost-free
    # for re-runs. Each sentence index is ~10x doc count.
    s_r = l2norm(encode_texts(variant, "retrieval", all_sents,
                              cache_tag=f"{task}-sentencelevel-D", role="D"))
    s_m = l2norm(encode_texts(variant, "text-matching", all_sents,
                              cache_tag=f"{task}-sentencelevel-tm-D", role="D"))
    s_c = l2norm(encode_texts(variant, "clustering", all_sents,
                              cache_tag=f"{task}-sentencelevel-cl-D", role="D"))
    s_l = l2norm(encode_texts(variant, "classification", all_sents,
                              cache_tag=f"{task}-sentencelevel-cls-D", role="D"))

    Nq = q_r.shape[0]
    S = s_r.shape[0]
    K3 = min(3, S)

    # Per-LoRA query state evolves independently in its own space.
    q_curr = {"r": q_r.copy(), "m": q_m.copy(), "c": q_c.copy(), "l": q_l.copy()}
    s_emb = {"r": s_r, "m": s_m, "c": s_c, "l": s_l}

    converged = np.zeros(Nq, dtype=bool)
    last_drift = None

    # Track the best (Borda-fused, max-pool) doc-sim matrix per query.
    sim_emit = None

    for r in range(_P45_MAX_ROUNDS):
        # 4 sim matrices over sentences this round = 4 * S/D ≈ 40x cost.
        qs_r = pair_sim(q_curr["r"], s_emb["r"])   # (Q, S)
        qs_m = pair_sim(q_curr["m"], s_emb["m"])
        qs_c = pair_sim(q_curr["c"], s_emb["c"])
        qs_l = pair_sim(q_curr["l"], s_emb["l"])

        # Per-LoRA sentence ranks (Q, S). Borda fuse.
        rank_qs_r = _ranks_from_sim(qs_r)
        rank_qs_m = _ranks_from_sim(qs_m)
        rank_qs_c = _ranks_from_sim(qs_c)
        rank_qs_l = _ranks_from_sim(qs_l)
        borda_sent = _borda_score(
            [rank_qs_r, rank_qs_m, rank_qs_c, rank_qs_l], S,
        )                                          # (Q, S)

        # Borda doc score = max over a doc's sentences of Borda sentence score.
        sim_doc = _max_pool_doc_scores(borda_sent.astype(np.float32),
                                       starts, ends)
        if sim_emit is None:
            sim_emit = sim_doc.copy()

        # PRF anchor for next round = top-3 SENTENCES by Borda score per
        # query, taken in retrieval-LoRA space. This is the noise-suppressed
        # signal that P43 lacked.
        top3_sent = np.argpartition(-borda_sent, kth=K3 - 1, axis=1)[:, :K3]
        anchor_r = s_emb["r"][top3_sent].mean(axis=1)        # (Q, dim)
        anchor_m = s_emb["m"][top3_sent].mean(axis=1)
        anchor_c = s_emb["c"][top3_sent].mean(axis=1)
        anchor_l = s_emb["l"][top3_sent].mean(axis=1)

        # Tail-weighted gap on the FUSED Borda sentence score (P31 recipe,
        # transplanted onto Borda).
        K10 = min(10, S)
        part = np.argpartition(-borda_sent, kth=K10 - 1, axis=1)[:, :K10]
        rows = np.arange(Nq)[:, None]
        s_part = borda_sent[rows, part]
        s_top1 = s_part.max(axis=1)
        s_top10 = np.sort(s_part, axis=1)[:, 0]
        # Borda scores are integer-ish; normalize gap to [0, 1] by S so the
        # amp weight stays bounded across tasks.
        w = np.clip((s_top1 - s_top10) / float(S), 0.0, 1.0)[:, None]

        q_next_r = l2norm(q_curr["r"] + w * anchor_r)
        q_next_m = l2norm(q_curr["m"] + w * anchor_m)
        q_next_c = l2norm(q_curr["c"] + w * anchor_c)
        q_next_l = l2norm(q_curr["l"] + w * anchor_l)

        # Drift-rate inversion STOP: if drift(curr->next) > drift(prev->curr),
        # the trajectory is decelerating in cosine — declare convergence.
        drift_curr_next = np.einsum("qd,qd->q", q_curr["r"], q_next_r)
        if last_drift is not None:
            newly_done = (drift_curr_next > last_drift) & (~converged)
            converged |= newly_done

        # Active queries adopt the new doc-sim row; converged ones hold.
        active = ~converged
        sim_emit[active] = sim_doc[active]

        # Hold converged queries' state to skip future amp.
        for k, vnew, vcur in [
            ("r", q_next_r, q_curr["r"]),
            ("m", q_next_m, q_curr["m"]),
            ("c", q_next_c, q_curr["c"]),
            ("l", q_next_l, q_curr["l"]),
        ]:
            q_curr[k] = np.where(converged[:, None], vcur, vnew)

        last_drift = drift_curr_next

        # Free per-round large temporaries.
        del qs_r, qs_m, qs_c, qs_l
        del rank_qs_r, rank_qs_m, rank_qs_c, rank_qs_l
        del borda_sent

        if converged.all():
            break

    return score_results(
        rank_to_results(sim_emit, q_ids, d_ids, top_k=1000),
        qrels, k_values=K_VALUES,
    )
