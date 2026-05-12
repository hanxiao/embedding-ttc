"""
Generation 28 programs.

Steer from gen 27 (per PROGRAM_LOG.md):

  - **P65 IS THE NEW UNIVERSAL CHAMPION** (min=+0.0027, avg=+0.0224
    at 3x). Strictly dominates P32 on BOTH axes at +50% cost.
    Strictly dominates P52 on BOTH axes at -70% cost. The looser
    cross-LoRA top-3 overlap veto on P20 substrate works as
    predicted: kills the SciFact false-confident amps while
    keeping P20's stronger amp magnitude on easy queries.

  - P64 (top-1 exact agreement) slightly dominated by P65 on both
    axes. The strictness sweet spot for P20 lineage is the LOOSER
    top-3 overlap.

  - P67 (P61 + CL isolation veto) failed: nano-SciFact REGRESSED
    to -0.0021. CL-LoRA conjunctive filtering is officially benched.

  - Steer for gen 28 prescribes:
    1. Defend P65 — try anchor-quality variants on the P20
       substrate (P68 = first-2-sent on P20; P69 = first-2-sent
       on P65).
    2. P70 = iterative P20 substrate with cross-LoRA top-3
       overlap freeze (the proven P52 mechanism, but with P20's
       weight rule q.anchor instead of P32's tail-gap). Unexplored
       slot.

PROGRAMS THIS GEN:

- **P68_p20_with_first2sent_anchor** (parent: P20, 0 hyperparams).
  P20 substrate (gate=gap_confident, weight=clip(q.anchor, 0)) with
  anchor = first-2-sent emb of top-1 (P35 anchor). Pure ablation:
  does a longer anchor help P20? If yes, the same swap should help
  P65 (P69). Cost = 1 (baseline retrieval) + 1 (first-2-sent doc
  emb) + amp on passing queries ~= 2x. Embodies Principle 2
  (anchor quality > anchor quantity: ONE longer anchor).

- **P69_p65_with_first2sent_anchor** (parent: P65, 0 hyperparams).
  P65 substrate (gate=gap_confident + TM top-3 overlap veto,
  weight=clip(q.anchor, 0)) with anchor = first-2-sent emb of
  top-1. Combines P65's proven cross-LoRA veto with longer anchor.
  Cost ~3x. Embodies Principles 1, 2, 4.

- **P70_iterative_p65_cross_lora_freeze** (parent: P65,
  hyperparams=1 MAX_ROUNDS=1052 structural cap, same as P52).
  Iterative loop on P65 mechanism: each round (a) gap-gate, (b)
  TM top-3 overlap gate, (c) drift-rate inversion stop. Per-query
  freeze when ANY gate fails — most queries terminate fast (P52
  empirical: effective cost ~10x). High-cost slot for gen 28:
  unexplored P20-substrate iterative direction (all prior
  iteratives use P32 weight rule). Embodies Principles 1, 3, 4.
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
    first_n_sentence_texts,
    K_VALUES,
)
from .v6 import _gap_confident


# ---------------------------------------------------------------------------
# P68 : p20_with_first2sent_anchor
# ---------------------------------------------------------------------------

@register_program(
    name="P68_p20_with_first2sent_anchor",
    motivation=(
        "Pure anchor-quality ablation on P20. P20 substrate "
        "(gate=gap_confident, weight=clip(q.anchor, 0)) with anchor "
        "= first-2-sent emb of top-1 (P35 anchor) instead of "
        "first-sent. Hypothesis: P20's avg-champion status comes "
        "from amping with strong-but-short anchor; longer anchor "
        "(2 sentences vs 1) supplies more semantic signal where "
        "the first sentence is too short (e.g. SciFact one-line "
        "claims). If P68 beats P20 here, the same swap should help "
        "P65 too (P69). Anchor selection is per-query (first-2-sent "
        "of THE selected top-1), preserving Principle 2 "
        "(ONE good anchor per query, not N fused). 0 hyperparams. "
        "Cost = 1 retrieval + 1 first-2-sent doc emb + amp on "
        "passing queries ~= 2x. Embodies Principle 2."
    ),
    parent="P20_gap_gated_firstsent_amp",
    hyperparams=0,
    generation=28,
)
def p68_p20_with_first2sent_anchor(variant: str, task: str) -> dict:
    queries, corpus, qrels = load_mteb_task(task)
    q_r, d_r, q_ids, d_ids = encode_query_doc(variant, "retrieval", queries, corpus, task)
    fs2_texts = first_n_sentence_texts(corpus, d_ids, n_sents=2, cap_chars=1000)
    d_fs2 = encode_texts(variant, "retrieval", fs2_texts,
                         cache_tag=f"{task}-D-firsttwo", role="D")

    q_r = l2norm(q_r); d_r = l2norm(d_r); d_fs2 = l2norm(d_fs2)

    sim_r = pair_sim(q_r, d_r)
    confident, top1_r, _ = _gap_confident(sim_r, k=10)

    anchor = d_fs2[top1_r]
    w = (q_r * anchor).sum(axis=1).clip(min=0.0)[:, None]
    q_amp = l2norm(q_r + w * anchor)
    sim_amp = pair_sim(q_amp, d_r)

    sim_out = np.where(confident[:, None], sim_amp, sim_r)
    return score_results(rank_to_results(sim_out, q_ids, d_ids, top_k=1000),
                         qrels, k_values=K_VALUES)


# ---------------------------------------------------------------------------
# P69 : p65_with_first2sent_anchor
# ---------------------------------------------------------------------------

@register_program(
    name="P69_p65_with_first2sent_anchor",
    motivation=(
        "Stack the two best gen-27 lessons. P65 (the new universal "
        "champion: gate=gap_confident + TM top-3 overlap veto, "
        "weight=clip(q.anchor, 0), anchor=first-sent) with anchor "
        "swapped to first-2-sent (P35 anchor). Tests whether the "
        "longer anchor's larger amp magnitude can lift P65's avg "
        "above its current +0.0224 ceiling without breaking the "
        "+0.0027 min. If P68 (P20 + first2sent) beats P20 in "
        "isolation, the cross-LoRA veto layer in P65 should "
        "preserve that lift while still filtering false-confident "
        "amps. 0 hyperparams. Cost = 1 retrieval + 1 TM + 1 "
        "first-2-sent doc emb + amp on passing queries ~= 3x. "
        "Embodies Principles 1 (gated step), 2 (single longer "
        "anchor per query), 4 (TM as gate not score)."
    ),
    parent="P65_p20_with_top3_overlap_veto",
    hyperparams=0,
    generation=28,
)
def p69_p65_with_first2sent_anchor(variant: str, task: str) -> dict:
    queries, corpus, qrels = load_mteb_task(task)
    q_r, d_r, q_ids, d_ids = encode_query_doc(variant, "retrieval", queries, corpus, task)
    q_m, d_m, _, _ = encode_query_doc(variant, "text-matching", queries, corpus, task)
    fs2_texts = first_n_sentence_texts(corpus, d_ids, n_sents=2, cap_chars=1000)
    d_fs2 = encode_texts(variant, "retrieval", fs2_texts,
                         cache_tag=f"{task}-D-firsttwo", role="D")

    q_r = l2norm(q_r); d_r = l2norm(d_r); d_fs2 = l2norm(d_fs2)
    q_m = l2norm(q_m); d_m = l2norm(d_m)

    sim_r = pair_sim(q_r, d_r)
    sim_m = pair_sim(q_m, d_m)

    Nd = d_r.shape[0]
    K3 = min(3, Nd)

    confident, top1_r, _ = _gap_confident(sim_r, k=10)
    tm_top3 = np.argpartition(-sim_m, kth=K3 - 1, axis=1)[:, :K3]
    cross_lora_overlap = np.any(tm_top3 == top1_r[:, None], axis=1)

    do_amp = confident & cross_lora_overlap

    anchor = d_fs2[top1_r]
    w = (q_r * anchor).sum(axis=1).clip(min=0.0)[:, None]
    q_amp = l2norm(q_r + w * anchor)
    sim_amp = pair_sim(q_amp, d_r)

    sim_out = np.where(do_amp[:, None], sim_amp, sim_r)
    return score_results(rank_to_results(sim_out, q_ids, d_ids, top_k=1000),
                         qrels, k_values=K_VALUES)


# ---------------------------------------------------------------------------
# P70 : iterative_p65_cross_lora_freeze
# ---------------------------------------------------------------------------

# Structural cap; same as P51/P52. Per-query freeze terminates most
# queries within 2-3 rounds, so effective cost is ~10x not 1054x.
_P70_MAX_ROUNDS = 1052


@register_program(
    name="P70_iterative_p65_cross_lora_freeze",
    motivation=(
        "Unexplored slot: iterative loop over P65 mechanism. All "
        "prior iterative programs (P51/P52/P63) use P32's tail-gap "
        "weight rule; none use P20's q.anchor weight rule, even "
        "though P20-substrate (P65) is now the universal champion. "
        "Each round: (a) gap-gate, (b) TM top-3 overlap gate, "
        "(c) drift-rate inversion stop. Per-query freeze when ANY "
        "gate fails — Principle 3 divergence-protection via "
        "monotone drift check. MAX_ROUNDS=1052 nominal cap "
        "(same as P52); empirically the freezes terminate most "
        "queries in 2-3 rounds (P52's effective cost was ~10x). "
        "If iterative-P65 adds even +0.001 to P65's avg without "
        "breaking min, it becomes the new champion at higher cost. "
        "Hyperparam=1 (MAX_ROUNDS structural cap, globally fixed "
        "and inherited from P51/P52 lineage). Embodies "
        "Principle 1 (per-query gates), 3 (divergence freeze), "
        "4 (TM as gate not score)."
    ),
    parent="P65_p20_with_top3_overlap_veto",
    hyperparams=1,
    generation=28,
)
def p70_iterative_p65_cross_lora_freeze(variant: str, task: str) -> dict:
    queries, corpus, qrels = load_mteb_task(task)
    q_r, d_r, q_ids, d_ids = encode_query_doc(variant, "retrieval", queries, corpus, task)
    q_m, d_m, _, _ = encode_query_doc(variant, "text-matching", queries, corpus, task)

    fs_texts = first_sentence_texts(corpus, d_ids, cap_chars=500)
    d_fs = encode_texts(variant, "retrieval", fs_texts,
                        cache_tag=f"{task}-D-firstsent", role="D")

    q_r = l2norm(q_r); d_r = l2norm(d_r); d_fs = l2norm(d_fs)
    q_m = l2norm(q_m); d_m = l2norm(d_m)

    sim_curr = pair_sim(q_r, d_r)             # 1x baseline
    Nq, Nd = sim_curr.shape

    sim_m = pair_sim(q_m, d_m)                # 1x TM (computed once)
    K3 = min(3, Nd)
    part_m = np.argpartition(-sim_m, kth=K3 - 1, axis=1)[:, :K3]

    q_curr = q_r.copy()
    converged = np.zeros(Nq, dtype=bool)
    sim_emit = sim_curr.copy()
    last_drift = None

    for r in range(_P70_MAX_ROUNDS):
        # Gate 1: P20/P65 gap gate
        gap_confident, top1_r, _ = _gap_confident(sim_curr, k=10)

        # Gate 2: P65 TM top-3 overlap (cross-LoRA non-isolation)
        overlap = np.any(part_m == top1_r[:, None], axis=1)

        # P20 weight rule: w = clip(q . anchor, 0)  (NOT P32's tail-gap)
        anchor = d_fs[top1_r]
        w = (q_curr * anchor).sum(axis=1).clip(min=0.0)[:, None]
        q_next_all = l2norm(q_curr + w * anchor)

        do_amp = gap_confident & overlap & (~converged)
        q_next = np.where(do_amp[:, None], q_next_all, q_curr)

        # Freeze any query that didn't pass both gates this round
        newly_failed_gate = (~do_amp) & (~converged)
        converged |= newly_failed_gate

        # Drift-rate inversion stop (Principle 3 divergence protection)
        drift_curr_next = np.einsum("qd,qd->q", q_curr, q_next)
        if last_drift is not None:
            converged |= (drift_curr_next > last_drift) & (~converged)

        sim_next = pair_sim(q_next, d_r)
        active = ~converged
        sim_emit[active] = sim_next[active]

        last_drift = drift_curr_next
        q_curr = q_next
        sim_curr = sim_next

        if converged.all():
            break

    return score_results(rank_to_results(sim_emit, q_ids, d_ids, top_k=1000),
                         qrels, k_values=K_VALUES)
