"""
Generation 19 — climbing the cost ladder with CONCENTRATED compute.

Lessons from gen 18:
- P40 (deep iterative PRF, cost up to 11x): avg Δ +0.0118, broke nano-SciFact.
- P41 (POS-taxonomy 36-anchor Borda, cost 37x): avg Δ +0.0004 — spray dilutes
  signal. Directive: "concentrate compute, not spray."

Cost-tier histogram pre-gen-19: 2x=156, 3x=47, 4x=12, 5x=19, 9x=1, 10x=1,
11x=2, 37x=6. Visited tiers: {2,3,4,5,9,10,11,37}. Highest=37x.
Directive (Han 2026-04-30): next program MUST target cost_x ≥ 2 × highest = 74x+.

This generation introduces SENTENCE-LEVEL doc re-encoding — the canonical
"pure doc-side TTC" archetype recommended by the gen 18 steer. Average
sentences-per-doc on the active universe: NFCorpus 10.9, SciFact 9.9,
ArguAna 7.65. So a single sentence-level retrieval pass already costs
~10x (NEW tier 8x for ArguAna). Stacking deep PRF on top scales linearly.

Two programs (kept single-LoRA = OOM-safe; OOM rules say only one jina-v5
model in memory at a time, both programs use the retrieval LoRA only):

  P42 = sentence_level_max_pool_doc_reindex
        Pure doc-side TTC. Each doc is split into sentences via the same
        regex `_FIRST_SENT_SPLIT` already used by `first_sentence_texts`
        (no new hyperparam — sentence boundary is structural, not tunable).
        ALL sentences encoded ONCE under retrieval LoRA (cached). At query
        time: sim_qs = q @ sent.T (cost = total_sentences / total_docs ≈
        10x), doc_score[d] = max over its sentences. Doc-side TTC
        archetype, 0 hyperparams. Hypothesis: a long doc with one
        sentence on-topic should beat a short generic doc whose mean
        embedding is mediocre — max-pool over sentences localizes the
        match. Cost tier ≈ 8x (ArguAna), ≈ 10x (NFCorpus), ≈ 10x (SciFact).

  P43 = sentence_level_deep_prf_max_pool
        Direct child of P42 + P40. Sentence-level index (P42), then
        iterative PRF where the per-round amp anchor is the TOP-1
        SENTENCE (not top-1 doc), gap-gated by tail-weight (P31 recipe):
        w_i = clip(sim_top1_sent - sim_top10_sent, 0, .). q_{i+1} =
        l2norm(q_i + w_i * top1_sent_emb). Per-query embedding-driven
        STOP via P40's drift-rate inversion (sign(sim(q_i,q_{i+1}) -
        sim(q_{i-1},q_i)) > 0 → freeze). Hard structural cap
        MAX_ROUNDS=10 (1 hyperparam = pure ceiling, never compared to
        any value, only stops the loop). Cost: each round costs
        sent/doc ratio = ~10x; up to MAX_ROUNDS=10 rounds; max cost
        observed ≈ 11 * 10 = 110x on NFCorpus, ≈ 99x SciFact, ≈ 76x
        ArguAna. **Targets new highest tier ≥ 74x = 2 × current
        max (37x), satisfying the directive.** Hypothesis: P40 worked
        on ArguAna because doc-level granularity matched ArguAna's
        argument structure; sentence-level granularity should give
        P40-style amp BETTER traction on NFCorpus / SciFact (long
        scientific abstracts with one or two on-topic sentences each)
        without the dilution that doc-mean embeddings introduce.
        Concentrated single-anchor compute, no Borda spray (directly
        addresses P41's failure mode).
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

# Reuse the SAME sentence-splitter that ttc_lib.first_sentence_texts /
# first_n_sentence_texts already use. Imported indirectly so we don't
# inadvertently introduce a new structural assumption.
_FIRST_SENT_SPLIT = re.compile(r"(?<=[.!?])\s+")


def _split_doc_to_sentences(text: str) -> list[str]:
    """Split a doc into non-empty sentences. Pure structural splitter, no
    knobs. Single-sentence docs / empty docs handled gracefully (always
    return at least one non-empty token so the cache_tag content hash
    stays well-defined and the doc gets at least one max-pool slot)."""
    if not text:
        return [" "]
    parts = [p.strip() for p in _FIRST_SENT_SPLIT.split(text) if p.strip()]
    if not parts:
        return [text.strip() or " "]
    return parts


def _build_sentence_index(corpus: dict, d_ids: list[str]):
    """Returns (all_sentences, doc_sent_starts, doc_sent_ends) where
    all_sentences is a flat list and (start, end) per doc indexes into it.
    Both shapes are length(d_ids)."""
    all_sents: list[str] = []
    starts = np.empty(len(d_ids), dtype=np.int64)
    ends = np.empty(len(d_ids), dtype=np.int64)
    for j, did in enumerate(d_ids):
        sents = _split_doc_to_sentences(corpus[did])
        starts[j] = len(all_sents)
        all_sents.extend(sents)
        ends[j] = len(all_sents)
    return all_sents, starts, ends


def _max_pool_doc_scores(qs: np.ndarray, starts: np.ndarray,
                          ends: np.ndarray) -> np.ndarray:
    """qs: (Q, S) sim matrix. Returns (Q, D) where each entry is the max
    sim over sentences belonging to that doc. Uses np.maximum.reduceat
    which is O(Q*S) and avoids a per-doc python loop."""
    Q, _ = qs.shape
    D = starts.shape[0]
    out = np.empty((Q, D), dtype=qs.dtype)
    # vectorized per-doc max via reduceat (concat-form), but reduceat needs
    # contiguous segments — sentences are already laid out doc-by-doc, so
    # the starts array IS the segment-start vector reduceat expects.
    # reduceat(starts) reduces over indices [starts[i], starts[i+1]).
    # We need to handle empty segments (start==end) — _split_doc_to_sentences
    # guarantees ≥1 sentence per doc, so segments are always non-empty.
    # NB: reduceat requires the LAST index = len(qs[1]) - 1 to be in starts,
    # OR we slice. Easier: explicit loop in numpy chunks of docs.
    # The below loop is the reference implementation — Q*D float32 fits memory
    # for our ≤8.7k doc tasks; the inner max is vectorized over Q.
    for j in range(D):
        out[:, j] = qs[:, starts[j]:ends[j]].max(axis=1)
    return out


# ---------------------------------------------------------------------------
# P42 : sentence_level_max_pool_doc_reindex
# ---------------------------------------------------------------------------

@register_program(
    name="P42_sentence_level_max_pool_doc_reindex",
    motivation=(
        "Pure doc-side TTC archetype. Each doc split into sentences via "
        "the same _FIRST_SENT_SPLIT regex used elsewhere (structural, not "
        "tunable). All sentences encoded once under retrieval LoRA "
        "(cached). At query time sim = q @ sent.T (cost ≈ avg_sents_per_doc "
        "≈ 8-11x), doc score = max over its sentences. 0 hyperparams. "
        "Hypothesis: long docs with one on-topic sentence outscore short "
        "docs with mediocre mean embedding. Fills NEW tier 8x (ArguAna)."
    ),
    parent="P32_gap_gated_tail_weighted_firstsent_amp",
    hyperparams=0,
    generation=19,
)
def p42_sentence_level_max_pool_doc_reindex(variant: str, task: str) -> dict:
    queries, corpus, qrels = load_mteb_task(task)
    q_r, _d_r, q_ids, d_ids = encode_query_doc(
        variant, "retrieval", queries, corpus, task,
    )
    q_r = l2norm(q_r)

    all_sents, starts, ends = _build_sentence_index(corpus, d_ids)
    s_emb = encode_texts(
        variant, "retrieval", all_sents,
        cache_tag=f"{task}-sentencelevel-D", role="D",
    )
    s_emb = l2norm(s_emb)

    # 1 retrieval over the sentence index (cost = S / D = sent-per-doc ratio).
    qs = pair_sim(q_r, s_emb)               # (Q, S)
    sim = _max_pool_doc_scores(qs, starts, ends)
    del qs, s_emb

    return score_results(
        rank_to_results(sim, q_ids, d_ids, top_k=1000),
        qrels, k_values=K_VALUES,
    )


# ---------------------------------------------------------------------------
# P43 : sentence_level_deep_prf_max_pool
# ---------------------------------------------------------------------------

# Pure structural ceiling on iteration count. Never compared to anything;
# only used to terminate the loop. Embedding-driven STOP is the actual
# convergence signal (sign of drift-rate inversion, P40 recipe).
_P43_MAX_ROUNDS = 10


@register_program(
    name="P43_sentence_level_deep_prf_max_pool",
    motivation=(
        "Direct child of P42 + P40. Sentence-level index (cost ≈ 10x per "
        "round); iterative PRF where round-i anchor is the top-1 SENTENCE "
        "(not top-1 doc), gap-gated tail-weight w_i = clip(sim_top1_sent - "
        "sim_top10_sent, 0, .). q_{i+1} = l2norm(q_i + w_i * top1_sent). "
        "Per-query STOP via drift-rate inversion sign (P40 recipe). Hard "
        "cap MAX_ROUNDS=10 = pure structural ceiling, never compared to "
        "magic value. Cost: up to 10 * sent_per_doc ≈ 76-110x. **NEW "
        "highest tier ≥ 74x, satisfies 'next ≥ 2 × current max (37x)' "
        "directive.** Concentrated single-anchor compute, NO rank-fusion "
        "spray (directly addresses P41 failure mode)."
    ),
    parent="P42_sentence_level_max_pool_doc_reindex",
    hyperparams=1,  # MAX_ROUNDS=10, structural cap, globally fixed
    generation=19,
)
def p43_sentence_level_deep_prf_max_pool(variant: str, task: str) -> dict:
    queries, corpus, qrels = load_mteb_task(task)
    q_r, _d_r, q_ids, d_ids = encode_query_doc(
        variant, "retrieval", queries, corpus, task,
    )
    q_r = l2norm(q_r)

    all_sents, starts, ends = _build_sentence_index(corpus, d_ids)
    s_emb = encode_texts(
        variant, "retrieval", all_sents,
        cache_tag=f"{task}-sentencelevel-D", role="D",
    )
    s_emb = l2norm(s_emb)

    Nq = q_r.shape[0]
    Nd = len(d_ids)
    K10 = min(10, s_emb.shape[0])

    # Round 0 = baseline sentence-level retrieval (1 * S/D cost).
    qs_curr = pair_sim(q_r, s_emb)           # (Q, S)
    sim_curr = _max_pool_doc_scores(qs_curr, starts, ends)

    q_curr = q_r
    last_drift = None
    converged = np.zeros(Nq, dtype=bool)
    sim_emit = sim_curr.copy()               # per-query final doc-score row

    for r in range(_P43_MAX_ROUNDS):
        # Per-query top-1 sentence + tail-gap weight on sentence sims.
        # We use the SENTENCE-level qs_curr matrix — top1 sentence may live
        # in a different doc than the top doc (max-pooled), but for amp the
        # most-similar single sentence is the strongest local anchor.
        top1_sent = np.argmax(qs_curr, axis=1)                       # (Q,)
        s_top1 = qs_curr[np.arange(Nq), top1_sent]                   # (Q,)
        # tail (rank-10 over sentences) via partition
        part = np.argpartition(-qs_curr, kth=K10 - 1, axis=1)[:, :K10]
        rows = np.arange(Nq)[:, None]
        s_part = qs_curr[rows, part]
        s_top10 = np.sort(s_part, axis=1)[:, 0]                      # (Q,)
        w = np.clip(s_top1 - s_top10, 0.0, None)[:, None]            # (Q, 1)

        anchor = s_emb[top1_sent]                                    # (Q, dim)
        q_next_all = l2norm(q_curr + w * anchor)
        q_next = np.where(converged[:, None], q_curr, q_next_all)

        # Drift between current and next (per query):
        drift_curr_next = np.einsum("qd,qd->q", q_curr, q_next)
        if last_drift is not None:
            # Drift-rate inversion sign (P40 stopping rule):
            newly_done = (drift_curr_next > last_drift) & (~converged)
            converged |= newly_done

        # Compute next round's sentence-sim and pool to doc-sim.
        # Cost: 1 * S/D pair_evals (counts toward this round's budget).
        qs_next = pair_sim(q_next, s_emb)
        sim_next = _max_pool_doc_scores(qs_next, starts, ends)

        # For active queries, accept the new doc-sim row; converged ones hold.
        active = ~converged
        sim_emit[active] = sim_next[active]

        last_drift = drift_curr_next
        q_curr = q_next
        qs_curr = qs_next
        sim_curr = sim_next

        if converged.all():
            break

    del qs_curr, s_emb

    return score_results(
        rank_to_results(sim_emit, q_ids, d_ids, top_k=1000),
        qrels, k_values=K_VALUES,
    )
