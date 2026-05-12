"""
Generation 13 — first AGGRESSIVE COMPUTE programs.

Per Han 2026-04-30 directive: "cost 5x is barely TTC. Universal can only
progress by climbing the cost ladder." Current cost histogram (pre-FiQA-drop):
2x=138 cells, 3x=42, 5x=18, 4x/6x/8x/16x+=ZERO. Max cost_x ever observed = 5.0.
This generation pushes the next program ≥ 2x current max (target ≥ 10x), and
the second program goes to ~37x to populate the high end of the Pareto.

Universe is now 6 cells (FiQA dropped): {NFCorpus,SciFact,ArguAna} x {small,nano}.
Universal champion under nDCG@5 is P32 at min Δ +0.0019 / avg +0.0193 / cost 2x.
That's the bar to beat at higher cost.

Lineage / context (delta_ndcg5 view):
- P32 saturated at the 2x tier. To climb, we either spend more rounds (P40)
  or sweep more anchor diversity (P41).
- P38/P39 (D2D-on-shortlist) are still landing — high-cost programs are
  designed to be ORTHOGONAL to D2D (no shortlist re-scoring) so we get
  independent signal axes.

Two programs (kept short to limit OOM blast radius — both single-LoRA):

  P40 = deep_iterative_prf_convergence (cost up to 11x).
        Iterative PRF: round i computes sim_i = q_i @ d_r.T, amp anchor =
        d_r[argmax(sim_i)] with P31-style tail-gap weight, then
        q_{i+1} = l2norm(q_i + w_i * anchor_i). Embedding-driven STOP:
        once we have q_{i-1}, q_i, q_{i+1}, compare drift rates
        sim(q_{i-1}, q_i) vs sim(q_i, q_{i+1}); if the change-rate has
        crossed (later-drift > earlier-drift = orbit closing on a fixed
        point), STOP and emit ranking from sim_i. Hard cap MAX_ROUNDS=10
        — pure structural safety cap, NOT a tuned threshold (no number
        compared to a magic value, only sign of an embedding-derived
        difference). 1 hyperparam = MAX_ROUNDS=10, globally fixed every
        cell. Cost: 1 baseline + up to 10 round-retrievals = up to 11x.
        Hypothesis: P32-style amp converges; running it to its embedding-
        detected fixed point gives a strictly better anchor than 1 round.

  P41 = pos_taxonomy_36anchor_borda_fusion (cost = 37x).
        Encode the full Penn Treebank POS taxonomy (36 generic English
        tag *full names*) as document-side anchors under retrieval LoRA
        (one-time, cached). For each query: 36 sibling amp queries
        q + w_pos * pos_anchor, where w_pos = clip(sim(q, pos_anchor), 0, ·)
        is data-derived (NOT a tuned hyperparam — it's an embedding-driven
        per-(q,POS) weight). 36 independent retrievals + 1 baseline = 37
        ranked lists. Final ranking = Borda count (sum of (1001 - rank))
        per doc across 37 lists, argsort descending. Cost = 37x.
        0 hyperparam. The POS taxonomy is exhaustively enumerated (full
        Penn Treebank tag set, no cherry-picking allowed by the rules).
        Hypothesis: each POS tag pulls the query toward a different
        linguistic-role neighborhood in embedding space; voting across
        all 36 should converge on documents that match the query under
        ALL plausible role-projections, suppressing surface keyword
        flukes. Highest cost tier ever attempted in this loop.
"""
from __future__ import annotations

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


# ---------------------------------------------------------------------------
# P40 : deep_iterative_prf_convergence
# ---------------------------------------------------------------------------

# Structural safety cap on iterations. Pure ceiling — the program never
# compares this number to anything; it only stops the loop. The actual
# stopping is embedding-driven (sign of drift-rate inversion).
_P40_MAX_ROUNDS = 10


@register_program(
    name="P40_deep_iterative_prf_convergence",
    motivation=(
        "First program at the >5x cost tier (current ceiling). Iterative PRF "
        "with P31-style tail-gap weighting, run to embedding-detected fixed "
        "point. At round i: sim_i = q_i @ d_r.T, anchor_i = d_r[argmax(sim_i)], "
        "w_i = clip(sim(top1)-sim(top10), 0, .), q_{i+1} = l2norm(q_i + w_i * "
        "anchor_i). STOP signal: sign(sim(q_i, q_{i+1}) - sim(q_{i-1}, q_i)) > 0 "
        "= drift-rate inverted = orbit closing on fixed point. Hard cap "
        "MAX_ROUNDS=10 is a structural safety ceiling, never compared to a "
        "magic value (no thresholds). Cost up to 11x (1 baseline + 10 amp "
        "rounds). Hypothesis: P32-style amp converges; running it to "
        "embedding-detected convergence beats stopping at round 1."
    ),
    parent="P32_gap_gated_tail_weighted_firstsent_amp",
    hyperparams=1,  # MAX_ROUNDS=10 structural cap, globally fixed
    generation=13,
)
def p40_deep_iterative_prf_convergence(variant: str, task: str) -> dict:
    queries, corpus, qrels = load_mteb_task(task)
    q_r, d_r, q_ids, d_ids = encode_query_doc(variant, "retrieval", queries, corpus, task)
    q_r = l2norm(q_r)
    d_r = l2norm(d_r)

    sim_curr = pair_sim(q_r, d_r)        # round 0 = baseline (1x cost)
    Nq, Nd = sim_curr.shape

    q_prev = q_r                          # q_{i-1}
    q_curr = q_r                          # q_i (start = baseline)
    last_drift = None                     # sim(q_{i-1}, q_i) per query
    converged = np.zeros(Nq, dtype=bool)  # per-query frozen flag
    sim_emit = sim_curr.copy()            # per-query final sim row

    for r in range(_P40_MAX_ROUNDS):
        # Per-query top1 + tail-gap weight (P31 recipe).
        K10 = min(10, Nd)
        top1_idx = np.argmax(sim_curr, axis=1)                 # (Q,)
        # rank-10 sim per query via partition (cheap O(Q*Nd)):
        part = np.argpartition(-sim_curr, kth=K10 - 1, axis=1)[:, :K10]
        rows = np.arange(Nq)[:, None]
        s_part = sim_curr[rows, part]                           # (Q, K10)
        # top1 sim (max), top10 sim (10th-largest within partition)
        s_top1 = sim_curr[np.arange(Nq), top1_idx]
        s_top10 = np.sort(s_part, axis=1)[:, 0]                 # smallest of K10
        w = np.clip(s_top1 - s_top10, 0.0, None)[:, None]       # (Q, 1)

        anchor = d_r[top1_idx]                                  # (Q, dim)
        q_next_all = l2norm(q_curr + w * anchor)                # (Q, dim)
        # Frozen queries keep q unchanged so future drifts read 1.0:
        q_next = np.where(converged[:, None], q_curr, q_next_all)

        # Drift between current and next (per query): cosine(q_curr, q_next).
        drift_curr_next = np.einsum("qd,qd->q", q_curr, q_next)

        if last_drift is not None:
            # STOP signal: drift-rate inverted (current step is *more* similar
            # than previous step = orbit slowed down). Sign-only comparison.
            newly_done = (drift_curr_next > last_drift) & (~converged)
            converged |= newly_done
        # Always update emitted sim for not-yet-converged queries with this
        # round's score (so converged queries hold their last unconverged
        # ranking, fresh ones get the new one).
        # Compute next round's sim now (counts toward cost):
        sim_next = pair_sim(q_next, d_r)                        # 1x
        # For queries not yet converged at start of this iteration, accept the
        # new sim row; for converged ones, keep prior sim_emit row.
        active = ~converged
        sim_emit[active] = sim_next[active]

        # Roll: q_{i-1} <- q_curr, q_i <- q_next, sim_curr <- sim_next
        last_drift = drift_curr_next
        q_prev = q_curr
        q_curr = q_next
        sim_curr = sim_next

        if converged.all():
            break

    return score_results(rank_to_results(sim_emit, q_ids, d_ids, top_k=1000),
                         qrels, k_values=K_VALUES)


# ---------------------------------------------------------------------------
# P41 : pos_taxonomy_36anchor_borda_fusion
# ---------------------------------------------------------------------------

# Full Penn Treebank POS tag set (36 generic English categories). This is
# an exhaustive linguistic taxonomy — NOT cherry-picked task labels — so
# it satisfies the "exhaustively-enumerated taxonomies" exception in the
# hard rules. Source: standard NLTK / Penn Treebank tagset.
_PENN_POS_FULLNAMES = [
    "coordinating conjunction",
    "cardinal number",
    "determiner",
    "existential there",
    "foreign word",
    "preposition or subordinating conjunction",
    "adjective",
    "comparative adjective",
    "superlative adjective",
    "list item marker",
    "modal verb",
    "singular noun",
    "plural noun",
    "singular proper noun",
    "plural proper noun",
    "predeterminer",
    "possessive ending",
    "personal pronoun",
    "possessive pronoun",
    "adverb",
    "comparative adverb",
    "superlative adverb",
    "particle",
    "symbol",
    "to",
    "interjection",
    "verb base form",
    "verb past tense",
    "verb gerund or present participle",
    "verb past participle",
    "verb non-third person singular present",
    "verb third person singular present",
    "wh-determiner",
    "wh-pronoun",
    "possessive wh-pronoun",
    "wh-adverb",
]
assert len(_PENN_POS_FULLNAMES) == 36


@register_program(
    name="P41_pos_taxonomy_36anchor_borda_fusion",
    motivation=(
        "Highest cost tier ever attempted in this loop: 37x. Encode the FULL "
        "Penn Treebank POS taxonomy (36 generic English POS category names) "
        "as document-side anchors under retrieval LoRA. For each query q, "
        "produce 36 sibling amp queries q_i = l2norm(q + w_i * pos_anchor_i) "
        "where w_i = clip(sim(q, pos_anchor_i), 0, .) is data-derived (NOT a "
        "tuned threshold). Run all 36 retrievals + 1 baseline = 37 ranked "
        "lists. Fuse via Borda count (sum of (1001 - rank) per doc across "
        "all 37 lists), final ranking = argsort. 0 hyperparam (POS set is "
        "an exhaustive taxonomy, weights are embedding-derived). "
        "Hypothesis: 36 linguistic-role projections vote out surface keyword "
        "flukes; consensus across all role-perspectives = topical match."
    ),
    parent="P32_gap_gated_tail_weighted_firstsent_amp",
    hyperparams=0,
    generation=13,
)
def p41_pos_taxonomy_36anchor_borda_fusion(variant: str, task: str) -> dict:
    queries, corpus, qrels = load_mteb_task(task)
    q_r, d_r, q_ids, d_ids = encode_query_doc(variant, "retrieval", queries, corpus, task)
    q_r = l2norm(q_r)
    d_r = l2norm(d_r)

    # Encode 36 POS taxonomy anchor texts (under retrieval-LoRA, doc-side).
    # Cached globally by content hash so repeats across cells are free.
    pos_anchors = encode_texts(
        variant, "retrieval", _PENN_POS_FULLNAMES,
        cache_tag="penn-pos-36-fullnames", role="D",
    )
    pos_anchors = l2norm(pos_anchors)                       # (36, dim)

    Nq, Nd = q_r.shape[0], d_r.shape[0]
    n_pos = pos_anchors.shape[0]
    top_k_per_list = min(1000, Nd)

    # Baseline ranked list (1x):
    sim_base = pair_sim(q_r, d_r)
    # Per-query rank vector for baseline (only top_k_per_list ranks contribute):
    base_part = np.argpartition(-sim_base, kth=top_k_per_list - 1, axis=1)[:, :top_k_per_list]
    rows = np.arange(Nq)[:, None]
    base_ord = base_part[rows, np.argsort(-sim_base[rows, base_part], axis=1)]  # (Q, top_k)

    # Borda accumulator: shape (Q, Nd). Use float32 to keep memory modest.
    borda = np.zeros((Nq, Nd), dtype=np.float32)
    # Add baseline contribution: rank 0 -> top_k points, rank top_k-1 -> 1.
    points = (top_k_per_list - np.arange(top_k_per_list, dtype=np.float32))[None, :]
    np.add.at(borda, (rows, base_ord), points)

    # Per-(q, POS) weight: sim(q, pos_anchor) clipped at 0. Embedding-derived,
    # no thresholds. (Q, 36).
    qa_sim = q_r @ pos_anchors.T
    w_qa = np.clip(qa_sim, 0.0, None).astype(np.float32)

    for i in range(n_pos):
        # 36 sibling queries: q + w_i * anchor_i, then l2norm.
        wi = w_qa[:, i:i + 1]                                  # (Q, 1)
        q_amp = l2norm(q_r + wi * pos_anchors[i:i + 1])        # (Q, dim)
        sim_i = pair_sim(q_amp, d_r)                           # 1x cost
        part_i = np.argpartition(-sim_i, kth=top_k_per_list - 1, axis=1)[:, :top_k_per_list]
        ord_i = part_i[rows, np.argsort(-sim_i[rows, part_i], axis=1)]
        np.add.at(borda, (rows, ord_i), points)
        # release per-iteration intermediates eagerly
        del sim_i, part_i, ord_i, q_amp

    # Final ranking from borda counts. Convert to a "score matrix" so we can
    # reuse rank_to_results without changing the API: just return borda as sim.
    return score_results(rank_to_results(borda, q_ids, d_ids, top_k=1000),
                         qrels, k_values=K_VALUES)
