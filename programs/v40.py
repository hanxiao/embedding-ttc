"""
Generation 45 programs.

Steer from gen 44:

  - P107 (22x, +0.0281 avg, +0.0023 min) defended as universal AVG champion.
  - P108 (7x, +0.0279 avg, +0.0021 min) defended as efficiency champion.
  - P112 (22x, +0.0281 avg, +0.0027 min) is the (avg, min) champion at 22x.
  - Three axes CLOSED in gen 44: (a) chunk gate on anti-amp substrate is a
    no-op (P121 = exact P107 clone); (b) per-doc full-doc-similarity chunk
    threshold (P122 broken: chunks ~always < full-doc); (c) iterative
    anti-amp with divergence freeze initialised at cos=1.0 (P123 collapses
    to single round).
  - Gen-44 steer item 5: explore P107/P112 substrate variations that
    DON'T add gates but instead change AMP MECHANISM:
      (a) weight rule swap (clip(q.anchor) -> tail_gap)
      (b) anchor swap (first-sent -> first-2-sent), per P68 lift
      (c) per-query argmax anchor selector (P76 style on P107 substrate)
  - Gen-44 acknowledged literal high-cost directive (>=24580x) is
    structurally bounded above by P120 12290x given corpus sizes
    (ArguAna 8674, SciFact 5183, NFCorpus 3633). Gen-45 takes a NEW
    qualitative high-cost shot: ITERATIVE on K=2048 substrate (P116)
    with PROPER divergence freeze (compares cos(q_i, q_{i-1}) trend, NOT
    cos(q_i, q_orig) which P123 broke at round 0). At MAX_ROUNDS=6 cost
    ceiling is 6 * 2050 = 12300x, marginally exceeding P120's 12290x.
    Per-query early stop means most queries stop at round 1-2 (real
    avg ~3000-5000x).

PROGRAMS THIS GEN:

- **P124_p107_with_first2sent_anchor** (parent: P107, hyperparams=1: K=20).
  CLEAN ANCHOR ABLATION. Identical to P107 (concentration gate + K=20
  anti-amp self-stability consensus) but BOTH the K stability check
  anchors AND the FINAL amp anchor use first-2-sent (P35/P68 anchor)
  instead of first-sent. Tests whether the +0.0011 avg lift from
  first-2-sent on P20 substrate (P68 vs P20) transfers to P107 substrate.
  P118 already showed first-2-sent FAILED on P116 (K=2048) substrate
  (Sc collapsed) -- the question is whether K=20 is small enough to
  preserve the lift. If P124 lifts above +0.0281 -> first-2-sent
  composes with K=20 anti-amp. If P124 regresses on Sc cells like P118
  did -> the cross-purposes effect is K-independent. Cost ~22x, same as
  P107 (anchor change is a re-encoding only, not a sim count change).
  Hyperparam=1 (K=20 fixed = P107's). Embodies Principles 1 (double
  sign gate: concentration + K-anti-amp), 2 (longer anchor = stronger
  per-doc signal, principle-2-aligned), 5 (K>=10/20 redundancy), 6.

- **P125_p107_with_argmax_anchor** (parent: P107, hyperparams=1: K=20).
  PER-QUERY ARGMAX ANCHOR SELECTOR. Pre-encodes BOTH first-sent AND
  first-2-sent embeddings for every doc. Per query, for each candidate
  anchor doc, pick anchor variant with HIGHER cos(q, anchor_variant).
  This is an embedding-driven sign comparison (Principle 1 valid). The
  K=20 anti-amp uses the per-query-best anchor for each of the 20 top-K
  docs. The FINAL amp also uses the per-query-best anchor for top1_r.
  Hypothesis: where first-sent is too short (sparse Ar pro/con stmts),
  argmax picks first-2-sent; where first-sent already has high cosine
  (lexically dense Sc claims), argmax stays at first-sent. Cost ~24x
  (1 base + 20 K-stability + 1 final + 2 anchor encodings shared as
  cache hits across cells = no extra sim cost on cache hit, but each
  per-doc dot product against q for argmax adds Nd inner products = 1x
  for first-sent already in cache + 1x for first-2-sent; total ~24x).
  Hyperparam=1 (K=20 fixed). Embodies Principles 1 (concentration +
  K-anti-amp + per-query argmax = TRIPLE sign gate), 2 (per-query best
  anchor selection via embedding-driven argmax), 4 (consensus as gate
  not score), 5, 6.

- **P127_iterative_K2048_anti_amp_proper_freeze** (HIGH-COST SLOT,
  parent: P116, hyperparams=1: MAX_ROUNDS=6). REVIVES iterative anti-amp
  with PROPER divergence freeze (Principle 3) that fixes P123's bug.
  P123 compared cos(q_amp, q_orig) to cos(q_current, q_orig) -- at
  round 0, q_current = q_orig so cos(q_orig, q_orig) = 1.0 which any
  amp violates, freezing every query at round 0. The fix: compare
  cos(q_amp_i, q_amp_{i-1}) to cos(q_amp_{i-1}, q_amp_{i-2}) (per-round
  step shrinkage; once steps shrink monotonically the iterate is
  converging; once a step grows or sign-flips, we freeze). Round 0 has
  no prior step so the freeze rule simply doesn't apply. Round 1+
  gates are: (a) concentration on current iterate AND (b) K=2048
  anti-amp self-stability consensus on current iterate AND (c) per-round
  step-shrinkage check. AMP advance ONLY if all three pass; else freeze
  at q_amp_{i-1}. MAX_ROUNDS=6 caps the loop. Cost ceiling 6 * 2050 =
  12300x (marginally exceeds P120's 12290x). Per-query early stop means
  hard queries freeze at round 0/1 (~2050-4100x), only confident ones
  iterate longer. This is the FIRST iterative program on the K=2048
  anti-amp substrate (gen-44's P123 was K=20 with broken freeze).
  The K=2048 substrate has the strongest single-step gate (P116's nano-
  ArguAna +0.0802 record), so iteration on top compounds the most-selective
  base. Three diagnostic outcomes:
    (1) P127 converges fast (most queries stop round 0-1): iterative
        anti-amp adds nothing on K=2048 either; iterative anti-amp axis
        OFFICIALLY closed.
    (2) P127 lifts avg above P116's +0.0265 with min still negative:
        iteration helps Ar/NF but Sc rescue fails; need different round-1
        gate.
    (3) P127 lifts avg above +0.0281 (beats P107) AND min above +0.0023:
        iterative-on-K=2048 is the new champion; gen-46 should probe
        MAX_ROUNDS=10 with same freeze. (3) is unlikely given gen-44
        steer noted iterative was dead, but the FIX in freeze logic
        makes this a genuinely novel test.
  Hyperparam=1 (MAX_ROUNDS=6 fixed: smallest power-of-2-adjacent that
  pushes ceiling above P120's 12290x given K=2048 base cost). Embodies
  Principles 1 (triple per-round gate), 3 (iterative + step-shrinkage
  divergence freeze), 4 (consensus as gate), 5 (K>=1024/2048 redundancy
  per round), 6 (cost where signal lives -- P116 has the strongest
  single-step Ar signal).
"""
from __future__ import annotations

import gc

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
from .v34 import _concentration_gate


# ===========================================================================
# Shared helper : K-anti-amp consensus parameterised by anchor matrix
# ===========================================================================

def _k_anti_amp_consensus_with_anchor(q_r, d_r, d_anchor, K):
    """K-anti-amp self-stability consensus using d_anchor as the anchor matrix.

    Returns (do_amp_mask, top1_r). do_amp = concentrated AND K-stability.
    """
    sim_r = pair_sim(q_r, d_r)
    Nq, Nd = sim_r.shape
    concentrated, top1_r = _concentration_gate(sim_r)

    K_eff = min(K, Nd)
    topK_idx = np.argpartition(-sim_r, kth=K_eff - 1, axis=1)[:, :K_eff]
    row = np.arange(Nq)[:, None]
    topK_sorted = topK_idx[row, np.argsort(-sim_r[row, topK_idx], axis=1)]

    keep_count = np.zeros(Nq, dtype=np.int32)
    for ki in range(K_eff):
        anchor_k = d_anchor[topK_sorted[:, ki]]
        w_k = (q_r * anchor_k).sum(axis=1).clip(min=0.0)[:, None]
        q_amp_k = l2norm(q_r + w_k * anchor_k)
        sim_amp_k = pair_sim(q_amp_k, d_r)
        new_top1_k = np.argmax(sim_amp_k, axis=1)
        keep_count += (new_top1_k == top1_r).astype(np.int32)
        del anchor_k, w_k, q_amp_k, sim_amp_k, new_top1_k
        if (ki + 1) % 64 == 0:
            gc.collect()

    threshold = (K_eff // 2) + (K_eff % 2)
    stability_pass = keep_count >= threshold
    do_amp = concentrated & stability_pass
    return do_amp, top1_r, sim_r


# ===========================================================================
# P124 : P107 substrate + first-2-sent anchor (both K-stability AND final amp)
# ===========================================================================

_P124_K = 20


@register_program(
    name="P124_p107_with_first2sent_anchor",
    motivation=(
        "CLEAN ANCHOR ABLATION on P107 substrate. P107 (concentration + "
        "K=20 anti-amp consensus) but BOTH the K stability anchors AND the "
        "FINAL amp anchor swap from first-sent to first-2-sent. Tests "
        "transferability of P68's first-2-sent lift (over P20) to P107 "
        "substrate. P118 already showed first-2-sent fails on K=2048 "
        "(P116) substrate; the question is whether K=20 preserves the "
        "lift. Cost ~22x. Hyperparam=1 (K=20 fixed). Embodies Principles "
        "1, 2 (longer anchor = stronger per-doc signal), 5, 6."
    ),
    parent="P107_p102_K20_anti_amp_consensus",
    hyperparams=1,
    generation=45,
)
def p124_p107_with_first2sent_anchor(variant: str, task: str) -> dict:
    queries, corpus, qrels = load_mteb_task(task)
    q_r, d_r, q_ids, d_ids = encode_query_doc(variant, "retrieval", queries, corpus, task)

    f2s_texts = first_n_sentence_texts(corpus, d_ids, n_sents=2, cap_chars=1000)
    d_f2s = encode_texts(variant, "retrieval", f2s_texts,
                         cache_tag=f"{task}-D-first2sent", role="D")

    q_r = l2norm(q_r)
    d_r = l2norm(d_r)
    d_f2s = l2norm(d_f2s)

    do_amp, top1_r, sim_r = _k_anti_amp_consensus_with_anchor(q_r, d_r, d_f2s, _P124_K)

    anchor_final = d_f2s[top1_r]
    w_final = (q_r * anchor_final).sum(axis=1).clip(min=0.0)[:, None]
    q_amp_final = l2norm(q_r + w_final * anchor_final)
    sim_amp_final = pair_sim(q_amp_final, d_r)

    sim_out = np.where(do_amp[:, None], sim_amp_final, sim_r)
    return score_results(rank_to_results(sim_out, q_ids, d_ids, top_k=1000),
                         qrels, k_values=K_VALUES)


# ===========================================================================
# P125 : P107 substrate + per-query argmax anchor selector (first-sent vs first-2-sent)
# ===========================================================================

_P125_K = 20


@register_program(
    name="P125_p107_with_argmax_anchor",
    motivation=(
        "PER-QUERY ARGMAX ANCHOR SELECTOR on P107 substrate. Per query, "
        "for each candidate anchor doc, pick anchor variant in "
        "{first-sent, first-2-sent} with HIGHER cos(q, anchor_variant). "
        "Embedding-driven sign comparison (Principle 1 valid -- no magic "
        "threshold). K=20 anti-amp uses the per-query-best anchor for each "
        "top-K doc. Final amp uses per-query-best anchor for top1_r. "
        "Hypothesis: short Ar pro/con stmts -> argmax picks first-2-sent; "
        "lexically dense Sc claims -> argmax stays first-sent. Cost ~24x "
        "(1 base + 20 stability + 1 final + 2 anchor variant encodings). "
        "Hyperparam=1 (K=20 fixed). Embodies Principles 1 (TRIPLE sign "
        "gate: concentration + K-anti-amp + per-query argmax), 2 "
        "(per-query best anchor), 4, 5, 6."
    ),
    parent="P107_p102_K20_anti_amp_consensus",
    hyperparams=1,
    generation=45,
)
def p125_p107_with_argmax_anchor(variant: str, task: str) -> dict:
    queries, corpus, qrels = load_mteb_task(task)
    q_r, d_r, q_ids, d_ids = encode_query_doc(variant, "retrieval", queries, corpus, task)

    fs_texts = first_sentence_texts(corpus, d_ids, cap_chars=500)
    d_fs = encode_texts(variant, "retrieval", fs_texts,
                        cache_tag=f"{task}-D-firstsent", role="D")
    f2s_texts = first_n_sentence_texts(corpus, d_ids, n_sents=2, cap_chars=1000)
    d_f2s = encode_texts(variant, "retrieval", f2s_texts,
                         cache_tag=f"{task}-D-first2sent", role="D")

    q_r = l2norm(q_r)
    d_r = l2norm(d_r)
    d_fs = l2norm(d_fs)
    d_f2s = l2norm(d_f2s)

    sim_r = pair_sim(q_r, d_r)
    Nq, Nd = sim_r.shape
    concentrated, top1_r = _concentration_gate(sim_r)

    # Per-query, per-doc argmax: pick anchor variant with higher cos(q, anchor)
    sim_q_fs = pair_sim(q_r, d_fs)        # 1x
    sim_q_f2s = pair_sim(q_r, d_f2s)      # 1x
    use_f2s_mask = sim_q_f2s > sim_q_fs   # [Nq, Nd] sign comparison

    K_eff = min(_P125_K, Nd)
    topK_idx = np.argpartition(-sim_r, kth=K_eff - 1, axis=1)[:, :K_eff]
    row = np.arange(Nq)[:, None]
    topK_sorted = topK_idx[row, np.argsort(-sim_r[row, topK_idx], axis=1)]

    keep_count = np.zeros(Nq, dtype=np.int32)
    for ki in range(K_eff):
        doc_idx_k = topK_sorted[:, ki]                   # [Nq]
        use_f2s_k = use_f2s_mask[np.arange(Nq), doc_idx_k][:, None]
        anchor_fs_k = d_fs[doc_idx_k]
        anchor_f2s_k = d_f2s[doc_idx_k]
        anchor_k = np.where(use_f2s_k, anchor_f2s_k, anchor_fs_k)
        w_k = (q_r * anchor_k).sum(axis=1).clip(min=0.0)[:, None]
        q_amp_k = l2norm(q_r + w_k * anchor_k)
        sim_amp_k = pair_sim(q_amp_k, d_r)               # 1x each
        new_top1_k = np.argmax(sim_amp_k, axis=1)
        keep_count += (new_top1_k == top1_r).astype(np.int32)
        del anchor_fs_k, anchor_f2s_k, anchor_k, w_k, q_amp_k, sim_amp_k, new_top1_k
        if (ki + 1) % 64 == 0:
            gc.collect()

    threshold = (K_eff // 2) + (K_eff % 2)
    stability_pass = keep_count >= threshold
    do_amp = concentrated & stability_pass

    use_f2s_top1 = use_f2s_mask[np.arange(Nq), top1_r][:, None]
    anchor_final = np.where(use_f2s_top1, d_f2s[top1_r], d_fs[top1_r])
    w_final = (q_r * anchor_final).sum(axis=1).clip(min=0.0)[:, None]
    q_amp_final = l2norm(q_r + w_final * anchor_final)
    sim_amp_final = pair_sim(q_amp_final, d_r)            # 1x

    sim_out = np.where(do_amp[:, None], sim_amp_final, sim_r)
    return score_results(rank_to_results(sim_out, q_ids, d_ids, top_k=1000),
                         qrels, k_values=K_VALUES)


# ===========================================================================
# P127 : ITERATIVE K=2048 anti-amp with PROPER step-shrinkage divergence freeze
#        (HIGH-COST SLOT -- ceiling 12300x exceeds P120's 12290x)
# ===========================================================================

_P127_K = 2048
_P127_MAX_ROUNDS = 6


@register_program(
    name="P127_iterative_K2048_anti_amp_proper_freeze",
    motivation=(
        "HIGH-COST SLOT for gen 45. REVIVES iterative anti-amp with FIXED "
        "divergence freeze (P123 broke it by initialising prev_sim against "
        "q_orig, freezing every query at round 0). Fix: per-round step "
        "shrinkage check (cos(q_i, q_{i-1}) trend, NOT vs q_orig). Round 0 "
        "has no prior step so freeze rule doesn't apply; round 1+ requires "
        "step magnitude monotonic shrinkage AND concentration AND K=2048 "
        "anti-amp consensus. MAX_ROUNDS=6 caps the loop. Cost ceiling "
        "6 * 2050 = 12300x (exceeds P120 12290x by 10x). FIRST iterative "
        "program on K=2048 substrate (P116 single-step holds nano-Ar "
        "+0.0802 record). Hyperparam=1 (MAX_ROUNDS=6 fixed: smallest "
        "round count whose ceiling exceeds P120's 12290x). Embodies "
        "Principles 1 (triple per-round gate), 3 (iterative + step-"
        "shrinkage divergence freeze), 4 (consensus as gate), 5 "
        "(K>=1024/2048 per round), 6."
    ),
    parent="P116_p107_K2048_no_TM_veto",
    hyperparams=1,
    generation=45,
)
def p127_iterative_K2048_anti_amp_proper_freeze(variant: str, task: str) -> dict:
    queries, corpus, qrels = load_mteb_task(task)
    q_r0, d_r, q_ids, d_ids = encode_query_doc(variant, "retrieval", queries, corpus, task)

    fs_texts = first_sentence_texts(corpus, d_ids, cap_chars=500)
    d_fs = encode_texts(variant, "retrieval", fs_texts,
                        cache_tag=f"{task}-D-firstsent", role="D")

    q_r0 = l2norm(q_r0)
    d_r = l2norm(d_r)
    d_fs = l2norm(d_fs)

    Nq, Nd = q_r0.shape[0], d_r.shape[0]
    K_eff = min(_P127_K, Nd)
    threshold = (K_eff // 2) + (K_eff % 2)
    row = np.arange(Nq)[:, None]

    # Best-known iterate per query and last-step magnitude (for shrinkage).
    q_curr = q_r0.copy()
    q_prev = q_r0.copy()
    last_step_mag = np.full(Nq, np.inf, dtype=np.float32)  # round 0: no prior step
    frozen = np.zeros(Nq, dtype=bool)

    sim_curr = pair_sim(q_curr, d_r)
    # Cache initial baseline ranking similarity for output fall-through.
    sim_baseline = sim_curr.copy()
    sim_out = sim_baseline.copy()

    for r in range(_P127_MAX_ROUNDS):
        # Recompute sim only for non-frozen queries (cheap: still pair_sim once).
        sim_curr = pair_sim(q_curr, d_r)
        concentrated, top1_curr = _concentration_gate(sim_curr)

        # K=2048 anti-amp consensus on current iterate (per-row K-stability).
        topK_idx = np.argpartition(-sim_curr, kth=K_eff - 1, axis=1)[:, :K_eff]
        topK_sorted = topK_idx[row, np.argsort(-sim_curr[row, topK_idx], axis=1)]

        keep_count = np.zeros(Nq, dtype=np.int32)
        for ki in range(K_eff):
            anchor_k = d_fs[topK_sorted[:, ki]]
            w_k = (q_curr * anchor_k).sum(axis=1).clip(min=0.0)[:, None]
            q_amp_k = l2norm(q_curr + w_k * anchor_k)
            sim_amp_k = pair_sim(q_amp_k, d_r)
            new_top1_k = np.argmax(sim_amp_k, axis=1)
            keep_count += (new_top1_k == top1_curr).astype(np.int32)
            del anchor_k, w_k, q_amp_k, sim_amp_k, new_top1_k
            if (ki + 1) % 64 == 0:
                gc.collect()

        stability_pass = keep_count >= threshold
        round_pass = concentrated & stability_pass & ~frozen

        # Compute candidate next iterate q_next using top1_curr first-sent anchor.
        anchor_next = d_fs[top1_curr]
        w_next = (q_curr * anchor_next).sum(axis=1).clip(min=0.0)[:, None]
        q_next_cand = l2norm(q_curr + w_next * anchor_next)

        # Per-row step magnitude.
        step_vec = q_next_cand - q_curr
        step_mag = np.linalg.norm(step_vec, axis=1)

        # Step-shrinkage check: round 1+ requires step_mag <= last_step_mag.
        # Round 0: last_step_mag = +inf so the check passes trivially.
        shrinkage_pass = step_mag <= last_step_mag

        # Divergence freeze: queries that fail shrinkage get frozen at q_curr.
        diverging = round_pass & ~shrinkage_pass
        advance = round_pass & shrinkage_pass

        # Apply advance: q_prev <- q_curr, q_curr <- q_next_cand.
        if advance.any():
            adv_mask = advance[:, None]
            q_prev = np.where(adv_mask, q_curr, q_prev)
            q_curr_new = np.where(adv_mask, q_next_cand, q_curr)
            last_step_mag = np.where(advance, step_mag, last_step_mag)

            # Refresh sim_out for advanced rows using q_next_cand similarity.
            sim_advance = pair_sim(q_next_cand, d_r)
            sim_out = np.where(adv_mask, sim_advance, sim_out)
            q_curr = q_curr_new
            del sim_advance

        # Freeze diverging rows permanently (they keep their best q_curr).
        frozen = frozen | diverging | (~round_pass)

        # If everyone is frozen, exit loop early.
        if frozen.all():
            break

        del topK_sorted, topK_idx, keep_count, anchor_next, w_next, q_next_cand
        del step_vec, step_mag, shrinkage_pass, round_pass, diverging, advance
        gc.collect()

    # Queries that never advanced fall through to baseline ranking.
    return score_results(rank_to_results(sim_out, q_ids, d_ids, top_k=1000),
                         qrels, k_values=K_VALUES)
