"""
Generation 85 programs. SUBSTRATE EXPANSION cycle 12 per Han 2026-05-01 23:00.

Per gen-84 META-LESSON 1 (substrate-witness axis still productive but
frontier-inert at 2x band) and gen-84 steers #1+#2:

  - The retrieval Q/D task-type swap surface is closed (P241 doc-as-query +
    P244 query-as-passage span the bidirectional axis).
  - The asymmetric-encoding family is the most active substrate frontier.
  - Multi-substrate consensus gates (intersection of TWO universal substrate
    witnesses) are the next natural extension; potentially sharper than any
    single witness, possibly raising min above P176 +0.0048 or admitting a
    cleaner cohort that lifts avg above P104 +0.02364 at 2-3x cost.

This cycle adds:

  P245 = QUERY TOKEN-REVERSE ROBUSTNESS GATE       (TRULY NEW SUBSTRATE,
         BEYOND list 1-12; query-side input-text mutation, distinct from
         all prior witnesses which mutate doc text, encoder config, LoRA
         family, or numerics). Encode the query with whitespace tokens
         reversed and check whether the reversed-q top-1 equals baseline
         top-1. Tests order-invariance robustness from the QUERY side.
         0 hp (deterministic reverse). Cost ~1.3x. Honors gen-84 +
         directive: every cycle must include >=1 truly new substrate.

  P246 = P241 + P244 INTERSECTION GATE             (multi-substrate
         consensus, gen-84 steer #2 PRIORITY). AND-gate over the
         bidirectional asymmetric-encoding axis: BOTH (P241 doc-as-query
         top-1 == baseline top-1) AND (P244 query-as-passage top-1 ==
         baseline top-1) AND gap_confident. P19 first-sent amp on the
         intersection cohort. 0 hp. Cost ~3x. Embodies new Principle 4.5
         "multi-substrate consensus gate"; structurally distinct from any
         2-step cascade because both witnesses gate the SAME amp body
         simultaneously rather than sequentially. Neither P241 nor P244
         is a frontier program (both Pareto-dominated by P104) so this
         does NOT violate the "no 2-step cascade of frontier programs"
         ban.

Both honor the gen-76 WIN PATTERN: substrate-derived per-q sign gate AND
gap_confident -> P19 first-sent amp body.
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
from .v73 import _firstsent_amp_on_subset


def _doc_text(d) -> str:
    if isinstance(d, dict):
        return (d.get("title", "") + " " + d.get("text", "")).strip()
    return str(d) if d is not None else ""


def _query_text(q) -> str:
    if isinstance(q, dict):
        return (q.get("text", "") or "").strip()
    return str(q) if q is not None else ""


# ===========================================================================
# P245 : QUERY TOKEN-REVERSE ROBUSTNESS GATE          (TRULY NEW SUBSTRATE)
# ===========================================================================

@register_program(
    name="P245_query_token_reverse_robustness_gate_amp",
    motivation=(
        "TRULY NEW SUBSTRATE (query-side input-text mutation, BEYOND "
        "directive list 1-12). Encode the query with whitespace tokens "
        "REVERSED (deterministic order flip; no hp); check whether the "
        "reversed-query top-1 matches the baseline top-1. The gate "
        "fires iff (top1_reversed == top1_baseline) AND gap_confident. "
        "On fire: P19 first-sent amp; else baseline. Different from ALL "
        "prior witnesses: doc-truncation (P230/P242/P243) mutates DOC "
        "text by slicing; instruction-prefix (P227) mutates query by "
        "PREPENDING; query-as-passage (P244) changes the LoRA task-type "
        "prompt; subset-sum/int8/multi-vec mutate numerics or pooling. "
        "Token-REVERSAL is a query-side ORDER mutation -- the encoder's "
        "robustness to word-order shuffling is a STRUCTURALLY ORTHOGONAL "
        "stability witness: queries whose semantics are word-order-"
        "INVARIANT (bag-of-words sufficient: 'cancer treatment side "
        "effects' reads similarly forwards or backwards under attention "
        "pooling) will agree on top-1, signaling a robust retrieval; "
        "queries whose semantics are word-order-DEPENDENT (e.g., "
        "negations, comparative phrases, multi-clause structure) will "
        "disagree -- correctly vetoing the amp. Cost ~1.3x (1 extra Q-"
        "encode + 1 extra full sim). 0 hp (reverse is deterministic). "
        "Embodies Principles 1 (sign-derived equality + gap_confident), "
        "4 (sim_rev as GATE only, never as score), 6 (sharp gate, "
        "witness adds <0.5x cost). SUBSTRATE: NEW (query-side input-"
        "order mutation). Lineage: P19 amp body; gate = novel input "
        "mutation distinct from list 1-12 and all gen-78+ universals."
    ),
    parent="P19_firstsent_anchor_amp",
    hyperparams=0,
    generation=85,
)
def p245_query_token_reverse_robustness_gate_amp(variant: str, task: str) -> dict:
    queries, corpus, qrels = load_mteb_task(task)
    q_r, d_r, q_ids, d_ids = encode_query_doc(
        variant, "retrieval", queries, corpus, task
    )
    q_r = l2norm(q_r)
    d_r = l2norm(d_r)
    sim_full = pair_sim(q_r, d_r)  # 1x baseline

    # Build reversed-query texts: deterministic whitespace token reverse.
    q_rev_texts: list[str] = []
    for qid in q_ids:
        t = _query_text(queries[qid])
        toks = t.split()
        if len(toks) <= 1:
            q_rev_texts.append(t)
        else:
            q_rev_texts.append(" ".join(toks[::-1]))

    q_rev = encode_texts(
        variant, "retrieval", q_rev_texts,
        cache_tag=f"{task}-Q-tokrev", role="Q",
    )
    q_rev = l2norm(q_rev)
    sim_rev = pair_sim(q_rev, d_r)  # 1x witness

    top1_fp = np.argmax(sim_full, axis=1)
    top1_rev = np.argmax(sim_rev, axis=1)
    robust = top1_fp == top1_rev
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
# P246 : P241 + P244 INTERSECTION GATE          (MULTI-SUBSTRATE CONSENSUS)
# ===========================================================================

@register_program(
    name="P246_p241_p244_intersection_gate_amp",
    motivation=(
        "MULTI-SUBSTRATE CONSENSUS GATE (gen-84 steer #2 PRIORITY). AND-"
        "gate over the bidirectional asymmetric-encoding axis: BOTH "
        "(P241 doc-as-query top-1 == baseline top-1) AND (P244 query-as-"
        "passage top-1 == baseline top-1) AND gap_confident. P19 first-"
        "sent amp on intersection. Hypothesis: if EITHER asymmetric "
        "swap direction agrees with baseline, the (q, top-1) pair is "
        "ALREADY robust under retrieval encoding; if BOTH swap "
        "directions agree, the pair is doubly-robust under the full "
        "Q/D task-type swap surface -- the strictest stability witness "
        "yet from the substrate-witness axis. Predicted effect: gate "
        "admits a SMALLER cohort (~30% * 0.7 ~ 21% fire rate vs ~30% "
        "for either single witness) with HIGHER per-fire amp precision "
        "-> potentially exceeds P176 +0.0048 min and/or P104 +0.02364 "
        "avg at the 2.5-3x cost band. Cost ~3x (1 baseline + 1 doc-as-"
        "query encode/sim + 1 query-as-passage encode/sim + amp). 0 hp. "
        "Structurally distinct from a 2-step CASCADE: both witnesses "
        "gate the SAME amp body simultaneously (intersection AND), not "
        "sequentially (P246 is NOT a cascade; cascades route different "
        "queries through different amp bodies). Neither P241 nor P244 "
        "is a frontier program (both Pareto-dominated by P104) -- this "
        "does NOT violate the 'no 2-step cascade of frontier programs' "
        "ban. Embodies new Principle 4.5 'multi-substrate consensus "
        "gate' first introduced in gen-83 steer #2. Embodies Principles "
        "1 (sign-derived equality on each leg + gap_confident), 4 (each "
        "witness as GATE only), 6 (sharper gate justifies modest cost "
        "growth)."
    ),
    parent="P241_pseudo_query_from_top1_robustness_gate_amp",
    hyperparams=0,
    generation=85,
)
def p246_p241_p244_intersection_gate_amp(variant: str, task: str) -> dict:
    queries, corpus, qrels = load_mteb_task(task)
    q_r, d_r, q_ids, d_ids = encode_query_doc(
        variant, "retrieval", queries, corpus, task
    )
    q_r = l2norm(q_r)
    d_r = l2norm(d_r)
    sim_full = pair_sim(q_r, d_r)  # 1x baseline

    confident, top1_fp, _ = _gap_confident(sim_full, k=10)

    # ---- P244 leg: query-as-passage top-1 (full N_q x N_d sim, cheap) ----
    q_texts = [_query_text(queries[qid]) for qid in q_ids]
    q_p = encode_texts(
        variant, "retrieval", q_texts,
        cache_tag=f"{task}-Q-as-passage", role="D",
    )
    q_p = l2norm(q_p)
    sim_qp = pair_sim(q_p, d_r)  # 1x witness
    top1_qp = np.argmax(sim_qp, axis=1)
    robust_qp = top1_qp == top1_fp  # [Nq]

    # Pre-narrow to (confident AND robust_qp) before paying the P241
    # encode+sim cost (P241 is the more expensive leg; encoding only the
    # surviving subset preserves the intersection semantics exactly while
    # keeping cost amortized at ~3x).
    pre_gate = confident & robust_qp
    sim_out = sim_full.copy()

    if not pre_gate.any():
        return score_results(
            rank_to_results(sim_out, q_ids, d_ids, top_k=1000),
            qrels, k_values=K_VALUES,
        )

    fire_pre = np.where(pre_gate)[0]

    # ---- P241 leg: encode top-1 doc as pseudo-query, restricted to pre_gate ----
    CAP = 800
    pseudo_q_texts: list[str] = []
    for qi in fire_pre:
        di = int(top1_fp[qi])
        dtxt = _doc_text(corpus[d_ids[di]])
        pseudo_q_texts.append(dtxt[:CAP] if len(dtxt) > CAP else dtxt)
    pseudo_q_emb = encode_texts(
        variant, "retrieval", pseudo_q_texts,
        cache_tag=f"{task}-Pseudo-Qfromtop1", role="Q",
    )
    pseudo_q_emb = l2norm(pseudo_q_emb)
    sim_pseudo = pair_sim(pseudo_q_emb, d_r)  # [Npre, Nd]
    pseudo_top1 = np.argmax(sim_pseudo, axis=1)

    # Account for P241's extra pair-eval cost on the narrowed cohort.
    from . import _PAIR_EVAL_COUNTER
    _PAIR_EVAL_COUNTER[0] += int(fire_pre.size * d_r.shape[0])

    base_top1_pre = top1_fp[fire_pre]
    robust_pseudo = pseudo_top1 == base_top1_pre  # [Npre]

    # Final intersection cohort: confident AND robust_qp AND robust_pseudo.
    amp_fire_pos = np.where(robust_pseudo)[0]
    if amp_fire_pos.size > 0:
        amp_qi = fire_pre[amp_fire_pos]
        fs_texts = first_sentence_texts(corpus, d_ids, cap_chars=500)
        d_fs = encode_texts(
            variant, "retrieval", fs_texts,
            cache_tag=f"{task}-D-firstsent", role="D",
        )
        d_fs = l2norm(d_fs)
        sim_out[amp_qi] = _firstsent_amp_on_subset(
            q_r, d_r, d_fs, sim_full, top1_fp, amp_qi
        )

    return score_results(
        rank_to_results(sim_out, q_ids, d_ids, top_k=1000),
        qrels, k_values=K_VALUES,
    )
