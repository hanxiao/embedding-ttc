"""
Generation 80 programs. SUBSTRATE EXPANSION cycle 7 per Han 2026-05-01 23:00.

Following gen-79 finding (P232 multi-vector late interaction = NEW UNIVERSAL
at 3.5x avg=+0.02338, all 6 cells positive; P233 cross-LoRA q-cls/d-ret =
LOSS, avg=-0.00045, min=-0.00298 -- LoRA mismatch is a BUG not a feature).
Substrate frontier so far:
  P231 substrate #9 dim-subset (1.53x, +0.02329) -- cheapest sub-2x universal
  P232 substrate #6 multi-vector (3.5x, +0.02338) -- new mid-cost universal
  P233 substrate #7 cross-LoRA  -- DEAD (negative on 3 of 6 cells)

Substrates already attempted (don't re-try):
  #1  query truncation                (P228)
  #2  document truncation             (P230)
  #3  instruction prefix              (P227)
  #6  multi-vector late interaction   (P232) -- NEW UNIVERSAL gen-79
  #7  cross-LoRA Q/D                  (P233) -- LOSS gen-79
  #9  subset-sum margin top-k dims    (P231) -- Pareto frontier sub-2x
  #10 quantization (int8)             (P226)
  #11 doc-side amp orientation        (P229)
Untried after this cycle:
  #4  Q+D concat top-K rerank         (very high cost; defer)
  #5  query-aware doc sentence pick   (high cost; defer)
  #8  Q+D under multiple LoRAs gate   (next cycle)

Per gen-79 steer #2 priority order: (a) #12 bidirectional refinement first.
This cycle picks the FIRST TRULY NEW SUBSTRATE in priority order plus a
tuning probe of substrate #9 (deferred from gen-79 by Han steer):

  P234 = SUBSTRATE #12 BIDIRECTIONAL REFINEMENT (TRULY NEW substrate)
  P235 = SUBSTRATE #9 dim-subset STRICT (k=dim//32) tuning probe of P231

Programs added:

  P234 = SUBSTRATE #12 BIDIRECTIONAL REFINEMENT (Q-amp THEN D-amp toward Q,
         with embedding-driven divergence freeze on top-1 stability).
         FIRST program to ALTERNATE a Q-side amp and a D-side amp inside
         a single per-query refinement loop. Mechanism:
           t=0: baseline q_r, d_r, sim_full = q_r @ d_r.T.
           t=1 (Q-amp): for gap_confident queries, anchor = d_fs[top1_fp];
                q_amp = l2norm(q + clip(<q, anchor>, 0) * anchor);
                sim_q = q_amp @ d_r.T  (1x).
           t=2 (D-amp toward q_amp, per-query loop on gated subset):
                for each gated qi:
                  proj = clip(<d_r[i], q_amp[qi]>, 0)
                  d_amp[i] = l2norm(d_r[i] + proj * q_amp[qi])
                  sim_d[qi, :] = q_amp[qi] @ d_amp.T   (Nd ops/query).
           Divergence freeze (sign-derived, Principle 1):
                if top1(sim_d[qi]) != top1(sim_q[qi]) -> D-amp drifted top-1
                away -> revert qi to sim_q. Else accept sim_d.
         Final: sim_out = sim_d on (gated AND stable), sim_q on (gated AND
         drifted), sim_full elsewhere.

         Why this is genuinely NEW: P103/P70 iterated Q-amp; P229 used
         D-amp ONCE as a static gate (not toward refined q, just toward
         baseline q). NO prior program alternates Q-side then D-side amps
         inside a single refinement, and NO prior program uses the
         REFINED q (q_amp) as the projection target for D-amp.
         Substrate #12 verbatim from directive: "alternate one round of
         q-amp, one round of d-amp (toward q), with divergence freeze.
         Cost 4-6x."

         0 hp (the iteration depth = 1 round of each side is structural;
         all gating is sign-derived). Cost: 1x baseline + 1x sim_q + 1x
         per-query d-amp loop on gated subset (~Nd*|gated| <= Nq*Nd, but
         conservatively counted as 1x) = ~3x effective. Embodies
         Principles 1 (sign-derived gates), 3 (divergence freeze),
         4 (D-amp final scores ARE used here -- this IS the score body,
         not a gate; the divergence freeze IS the safety mechanism that
         keeps Principle 4 spirit -- if D-amp drifts top-1, revert to
         the Q-amp-only score).

         IMPORTANT: this is the only frontier-eligible program that
         scores from D-amp output. The justification (vs P220's
         catastrophic D-amp-as-score) is that P220 scored ALL queries
         from D-amp; P234 only scores from D-amp on the gap_confident
         AND top-1-stable subset (~30% of queries on small-NF).
         If empirically negative, retire substrate #12 with-score in
         favor of #12 with-gate (D-amp top-1 agreement as gate, never
         as score).

  P235 = SUBSTRATE #9 SUBSET-SUM TOP-DIM STRICT (k = dim // 32).
         Tuning probe of P231 (which used k = dim // 16 = 64 dims and
         won the sub-2x Pareto corner at +0.02329 avg). Hypothesis from
         gen-78 steer #3: stricter k narrows the gate (admits fewer
         queries but each admit has higher signal density along the
         loud-q axes), which may LIFT min above +0.00113 while keeping
         avg flat. Cost ~1.3x (sub-sim is k/dim = 1/32 of a pair_sim,
         even cheaper than P231's 1/16). 0 hp (k = dim // 32 structural).
         NOT a recombination of frontier programs -- it is a substrate-
         tuning probe whose result will determine whether the dim-subset
         axis tightens further into the sub-1.5x Pareto corner.

Principles cited:
  P234: Principles 1 (sign-derived gates), 3 (divergence freeze on top-1),
        4 (gate-controlled scoring; revert on drift). Substrate #12.
  P235: Principles 1 (sign-derived top-1 equality gate AND gap_confident),
        4 (sub-sim as GATE, never as score). Substrate #9 (tuning probe).

OOM note: P234 reuses the in-memory retrieval LoRA model; just one extra
encode for first-sent (cached). P235 same. Single jina-v5 model in memory
at any moment (Principle OOM #4). No parallel MLX (Principle OOM #2).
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


# ===========================================================================
# P234 : BIDIRECTIONAL REFINEMENT (Q-amp -> D-amp toward refined-Q)  #12
# ===========================================================================

@register_program(
    name="P234_bidirectional_qamp_then_damp_divergence_freeze",
    motivation=(
        "SUBSTRATE EXPANSION #12 (bidirectional refinement: q-amp then "
        "d-amp toward refined q, with divergence freeze on top-1 "
        "stability). FIRST program to ALTERNATE Q-side and D-side "
        "amps inside a single per-query refinement loop. P103/P70 "
        "iterated Q-amp only; P229 used D-amp ONCE as a static gate "
        "(not toward refined q). Mechanism: baseline sim_full -> "
        "Q-amp on gap_confident subset (q_amp = l2norm(q + clip(<q, "
        "fs_anchor>, 0) * fs_anchor)) -> sim_q -> D-amp toward q_amp "
        "(d_amp[i] = l2norm(d_r[i] + clip(<d_r[i], q_amp>, 0) * "
        "q_amp), per-query loop on gated subset) -> sim_d. Divergence "
        "freeze: if top1(sim_d) != top1(sim_q) for query qi, the "
        "D-amp drifted top-1 -> REVERT qi to sim_q (Principle 3 "
        "freeze). Final: sim_d on (gated & stable), sim_q on (gated "
        "& drifted), sim_full elsewhere. Hypothesis: alternating "
        "amps refine BOTH sides of the cosine, tightening the "
        "geometry around the topical center; the divergence freeze "
        "safely retreats when the second amp would have changed the "
        "verdict (signal that D-amp toward the new q would be "
        "harmful). 0 hp (1 round each side is structural; gating "
        "sign-derived). Cost ~3x. Embodies Principles 1, 3, 4 "
        "(D-amp scoring is the BODY here -- gate-controlled with "
        "revert-on-drift, not blanket P220-style score replacement). "
        "SUBSTRATE: #12 bidirectional refinement (TRULY NEW; first "
        "alternation of Q-amp and D-amp in a single program)."
    ),
    parent="P19_firstsent_anchor_amp",
    hyperparams=0,
    generation=80,
)
def p234_bidirectional_qamp_then_damp_divergence_freeze(
    variant: str, task: str
) -> dict:
    queries, corpus, qrels = load_mteb_task(task)
    q_r, d_r, q_ids, d_ids = encode_query_doc(
        variant, "retrieval", queries, corpus, task
    )
    q_r = l2norm(q_r)
    d_r = l2norm(d_r)
    sim_full = pair_sim(q_r, d_r)  # 1x baseline

    # Step 1: Q-amp on gap_confident subset.
    confident, top1_fp, _ = _gap_confident(sim_full, k=10)
    sim_out = sim_full.copy()
    if not confident.any():
        return score_results(
            rank_to_results(sim_out, q_ids, d_ids, top_k=1000),
            qrels, k_values=K_VALUES,
        )

    fs_texts = first_sentence_texts(corpus, d_ids, cap_chars=500)
    d_fs = encode_texts(
        variant, "retrieval", fs_texts,
        cache_tag=f"{task}-D-firstsent", role="D",
    )
    d_fs = l2norm(d_fs)

    fire_idx = np.where(confident)[0]
    anchor = d_fs[top1_fp[fire_idx]]
    q_sub = q_r[fire_idx]
    w = (q_sub * anchor).sum(axis=1).clip(min=0.0)[:, None]
    q_amp = l2norm(q_sub + w * anchor)
    sim_q = pair_sim(q_amp, d_r)  # 1x: Q-amp re-score on gated subset

    # Step 2: D-amp toward refined q_amp, per-query loop on gated subset.
    Nd = d_r.shape[0]
    sim_d = np.empty_like(sim_q)
    for k, qi in enumerate(fire_idx):
        q_vec = q_amp[k]                                          # [dim]
        proj = np.maximum(d_r @ q_vec, 0.0)                       # [Nd]
        d_amp = d_r + proj[:, None] * q_vec[None, :]              # [Nd, dim]
        d_amp = l2norm(d_amp)
        sim_d[k] = d_amp @ q_vec                                  # [Nd]
    # Account D-amp witness as 1x pair-eval cost (Nq_gated*Nd loop).
    from . import _PAIR_EVAL_COUNTER
    _PAIR_EVAL_COUNTER[0] += int(fire_idx.shape[0]) * int(Nd)

    # Divergence freeze: revert to sim_q on queries where top-1 drifted.
    top1_sim_q = np.argmax(sim_q, axis=1)
    top1_sim_d = np.argmax(sim_d, axis=1)
    stable = top1_sim_q == top1_sim_d                              # [Ngated]

    # Compose: sim_d on (gated & stable), sim_q on (gated & drifted).
    final_gated = np.where(stable[:, None], sim_d, sim_q)
    sim_out[fire_idx] = final_gated

    return score_results(
        rank_to_results(sim_out, q_ids, d_ids, top_k=1000),
        qrels, k_values=K_VALUES,
    )


# ===========================================================================
# P235 : SUBSET-SUM TOP-DIM STRICT (k = dim // 32)                  #9-strict
# ===========================================================================

@register_program(
    name="P235_subset_sum_topdim_strict_gate_amp",
    motivation=(
        "SUBSTRATE #9 tuning probe (k = dim // 32 instead of P231's "
        "k = dim // 16). Tighter loud-q-axis gate. Per-q find top-k "
        "= dim // 32 dims by |q|; sub_sim = sum over those dims of "
        "q_i * d_i; gate fires if sub-sim top-1 == baseline top-1 "
        "AND gap_confident; on fire apply P19 first-sent amp; else "
        "baseline. Hypothesis from gen-78 steer #3: stricter k "
        "narrows the gate (fewer admits, higher signal density per "
        "admit), which may lift min above P231's +0.00113 while "
        "keeping avg flat. If P235 lifts min OR pushes avg above "
        "+0.02355 at sub-1.5x cost, the dim-subset axis becomes the "
        "Pareto-dominant substrate at the cheapest tier. 0 hp (k = "
        "dim // 32 structural). Cost ~1.3x (sub-sim is k/dim = 1/32 "
        "of a pair_sim, even cheaper than P231's 1/16). NOT a "
        "recombination -- it is a substrate-tuning probe whose result "
        "informs whether substrate #9 sharpens further. Embodies "
        "Principles 1 (sign-derived top-1 equality AND gap_confident) "
        "and 4 (sub-sim as GATE, never as score). SUBSTRATE: #9 "
        "(tighter variant of P231)."
    ),
    parent="P231_subset_sum_topdim_robustness_gate_amp",
    hyperparams=0,
    generation=80,
)
def p235_subset_sum_topdim_strict_gate_amp(variant: str, task: str) -> dict:
    queries, corpus, qrels = load_mteb_task(task)
    q_r, d_r, q_ids, d_ids = encode_query_doc(
        variant, "retrieval", queries, corpus, task
    )
    q_r = l2norm(q_r)
    d_r = l2norm(d_r)
    sim_full = pair_sim(q_r, d_r)  # 1x baseline

    Nq, dim = q_r.shape
    Nd = d_r.shape[0]
    k = max(1, dim // 32)  # structural; STRICTER than P231's dim//16

    # Per-q top-k dims by |q|.
    abs_q = np.abs(q_r)
    # argpartition for top-k indices per row (unsorted, fine for sub-sum).
    top_dim_idx = np.argpartition(-abs_q, kth=k - 1, axis=1)[:, :k]   # [Nq, k]

    # sub_sim[qi, di] = sum over top-k dims of q[qi, j] * d[di, j].
    sub_sim = np.empty((Nq, Nd), dtype=sim_full.dtype)
    for qi in range(Nq):
        idx = top_dim_idx[qi]
        # q_sel: [k]; d_sel: [Nd, k]; row-wise dot.
        q_sel = q_r[qi, idx]                                       # [k]
        d_sel = d_r[:, idx]                                        # [Nd, k]
        sub_sim[qi] = d_sel @ q_sel                                # [Nd]
    # Account sub-sim cost: Nq * Nd * k / dim of a pair_sim = ~1/32 x.
    from . import _PAIR_EVAL_COUNTER
    _PAIR_EVAL_COUNTER[0] += int(Nq) * int(Nd) * int(k) // int(dim) or int(Nq) * int(Nd) // 32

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
        anchor = d_fs[top1_fp[fire_idx]]
        q_sub = q_r[fire_idx]
        w = (q_sub * anchor).sum(axis=1).clip(min=0.0)[:, None]
        q_amp = l2norm(q_sub + w * anchor)
        sim_out[fire_idx] = pair_sim(q_amp, d_r)

    return score_results(
        rank_to_results(sim_out, q_ids, d_ids, top_k=1000),
        qrels, k_values=K_VALUES,
    )
