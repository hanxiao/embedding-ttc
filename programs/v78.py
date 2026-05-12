"""
Generation 83 programs. SUBSTRATE EXPANSION cycle 10 per Han 2026-05-01 23:00.

Gen-82 META-LESSON: directive substrate list 1-12 EXHAUSTED. Final tally:
  9 universal (#2 mild, #3, #4, #6, #8, #9, #10, #11, #12),
  3 dead (#1 P228 marginal, #5 dead under both score and gate uses, #7 dead).
Future work must either (a) recombine, or (b) find substrate variants that
were not actually probed inside the directive's list 1-12 envelope, or
(c) propose substrates BEYOND list 1-12 in the same spirit.

This cycle takes path (b)+(c):

  P241 = PSEUDO-QUERY-FROM-TOP1 ROBUSTNESS GATE (truly NEW substrate beyond
         list 1-12; HyDE-without-LLM by re-encoding the baseline top-1 doc
         text under retrieval.query LoRA and asking whether the doc retrieves
         ITSELF as top-1; self-confirmation is a per-query stability witness).
         Different from substrate #4 (Q+D concat -- joint encoding of q+d) and
         substrate #11 (doc-side amp -- modifies docs not queries) and P164
         (q-projection onto top-3 subspace -- linear algebra, not re-encoding).

  P242 = DOC TAIL TRUNCATION (last-N tokens) ROBUSTNESS GATE. Substrate #2
         variant. P230 probed FIRST-128-tokens (head); the directive list #2
         explicitly enumerates "first/middle/last N tokens" -- LAST-N is
         untried. Tail-truncated witness vs head-truncated witness produces
         a DIFFERENT admit set (head captures topical intro, tail captures
         conclusions/key terms in long docs). Not a recombination -- it
         introduces a new D-side text mutation surface.

Both honor the gen-76 WIN PATTERN (substrate-derived per-q sign gate AND
gap_confident -> P19 first-sent amp body). Each has 0-1 hp.

----------------------------------------------------------------------------

P241 = HyDE-VIA-TOP1 PSEUDO-QUERY ROBUSTNESS GATE (truly NEW SUBSTRATE).

  Mechanism:
    q_r, d_r       = baseline retrieval encodings, l2norm.
    sim_full       = q_r @ d_r.T                                   (1x baseline)
    confident      = gap_12 > gap_2_10                             (Principle 1)
    top1_fp        = argmax_j sim_full[i,j]                        (per query)

    For each gated query qi:
      pseudo_q_text(qi) = doc_text(corpus[d_ids[top1_fp[qi]]])      capped 800 chars
      pseudo_q_emb(qi) = encode(pseudo_q_text, retrieval.QUERY LoRA)
      pseudo_top1(qi) = argmax_j pseudo_q_emb(qi) @ d_r[j]
      robust(qi)     = (pseudo_top1(qi) == top1_fp[qi])             (sign-derived)

    GATE fires iff robust AND confident.
    On fire: P19 first-sent amp on the gated subset.
    Else: baseline.

  Why TRULY NEW (vs all prior programs):
    - Substrate #4 (P238) encodes f"{q} [SEP] {d}" -- a JOINT pseudo-passage
      under retrieval.PASSAGE. It rerankSby joint_sim against the original q.
    - Substrate #11 (P229) re-encodes the doc-side and uses it for amp
      orientation, not as a pseudo-query.
    - P164 projects q onto the top-3 doc subspace; linear-algebraic, no
      re-encoding under any LoRA.
    - HyDE classically generates a HYPOTHETICAL doc from the q via an LLM.
      We forbid LLMs (Hard rule 1). This program flips HyDE: use a REAL
      retrieved doc as a synthetic QUERY. The doc is encoded under the
      QUERY task type (not the passage task type it's normally encoded
      under), producing an asymmetric self-retrieval check. If the doc
      "retrieves itself" as the top-1 doc when treated as a query, the
      original (q, top1) pair is doubly-anchored: q->d AND d_as_q->d.
      That's a strictly stronger top-1 stability witness than any prior
      gate (which all check structural/precision/orientation perturbations
      on q's side or d's side WITHIN the same retrieval.passage encoding).

  Cost analysis:
    - Encode N_gated pseudo-queries under retrieval.query LoRA: ~0.3 * Nq
      query encodings (~0.3x of the baseline Q encode, which is itself a
      tiny fraction of pair_sim cost).
    - N_gated extra full sim rows: 0.3 * Nq * Nd dot products = 0.3x.
    - Total: cost_x ~1.3-1.5x. SHARP gate (Principle 6).

  Hyperparams: 0 (cap_chars=800 is structural envelope to bound encoder
    input; not a tuning knob).

  Embodies Principles 1 (sign-derived equality + gap_confident),
    4 (pseudo_top1 as GATE never as score), 6 (gated subset cost-bounded).

P242 = DOC TAIL TRUNCATION (last-N tokens) ROBUSTNESS GATE  (SUBSTRATE #2).

  Mechanism:
    q_r, d_r       = baseline retrieval encodings, l2norm.
    sim_full       = q_r @ d_r.T                                   (1x baseline)
    For each doc d:
      tail_text(d) = " ".join(tokens(d)[-N:])  with N=128
      d_tail       = encode(tail_text, retrieval.passage)
    sim_tail       = q_r @ d_tail.T                                (1x witness)
    top1_fp        = argmax sim_full
    top1_tail      = argmax sim_tail
    robust         = (top1_fp == top1_tail)                        (sign-derived)
    confident      = gap_12 > gap_2_10                             (Principle 1)
    gate           = robust AND confident
    On fire: P19 first-sent amp.
    Else: baseline.

  Why DIFFERENT from P230 (same substrate #2, head):
    Head and tail capture different document content. Many corpora have
    abstract-first structure (NFCorpus, SciFact medical abstracts) where
    head dominates topical signal; ArguAna in contrast tends to deliver
    the strongest argumentation in the BODY/TAIL after introducing the
    counterargument. A tail-witness will admit/veto a DIFFERENT cohort
    than head-witness; the two are structurally orthogonal D-side text
    mutations on the same substrate.

  Cost analysis: ~3x (one extra D-side encode + one extra full sim).

  Hyperparams: 1 (N=128 token cap, identical to P230 for ablation parity).

  Embodies Principles 1, 4, 6. SUBSTRATE #2 variant (tail position; the
    directive's substrate #2 explicitly enumerates first/middle/last).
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


def _doc_text(d) -> str:
    if isinstance(d, dict):
        return (d.get("title", "") + " " + d.get("text", "")).strip()
    return str(d) if d is not None else ""


# ===========================================================================
# P241 : HyDE-VIA-TOP1 PSEUDO-QUERY ROBUSTNESS GATE     (NEW SUBSTRATE)
# ===========================================================================

@register_program(
    name="P241_pseudo_query_from_top1_robustness_gate_amp",
    motivation=(
        "TRULY NEW SUBSTRATE beyond directive list 1-12 (which is "
        "exhausted per gen-82 meta-lesson). HyDE-without-LLM: re-encode "
        "the baseline top-1 doc text under the retrieval.QUERY LoRA "
        "(asymmetric vs its normal retrieval.PASSAGE encoding) and ask "
        "whether the doc retrieves ITSELF as top-1. Self-confirmation "
        "is a per-query top-1 stability witness strictly stronger than "
        "any prior gate -- prior gates check structural/precision/"
        "orientation perturbations within the same retrieval.passage "
        "encoding; this gate cross-checks via the asymmetric query-side "
        "encoding. Different from substrate #4 (P238 joint Q+D encode) "
        "and substrate #11 (P229 doc-side amp orientation) and P164 (q-"
        "projection onto top-3 subspace; pure linear algebra). On gated "
        "fire: P19 first-sent amp; else baseline. Sharp gate keeps cost "
        "~1.3-1.5x: ~0.3*Nq pseudo-q encodes + 0.3*Nq*Nd extra sims. "
        "0 hp (cap_chars=800 is structural input envelope, not tunable). "
        "Embodies Principle 1 (sign-derived equality + gap_confident), "
        "Principle 4 (pseudo_top1 as GATE not score), Principle 6 (cost "
        "lives where signal lives: only gated_q pay extra cost). "
        "SUBSTRATE: NEW (HyDE-via-top1 self-retrieval). Lineage: P19 "
        "amp body; gate concept inspired by P226/P227/P229/P238 robustness-"
        "witness family but uses a WHOLE NEW witness shape -- asymmetric "
        "doc-as-query re-encoding."
    ),
    parent="P19_firstsent_anchor_amp",
    hyperparams=0,
    generation=83,
)
def p241_pseudo_query_from_top1_robustness_gate_amp(variant: str, task: str) -> dict:
    queries, corpus, qrels = load_mteb_task(task)
    q_r, d_r, q_ids, d_ids = encode_query_doc(
        variant, "retrieval", queries, corpus, task
    )
    q_r = l2norm(q_r)
    d_r = l2norm(d_r)
    sim_full = pair_sim(q_r, d_r)  # 1x baseline

    confident, top1_fp, _ = _gap_confident(sim_full, k=10)
    sim_out = sim_full.copy()

    if not confident.any():
        return score_results(
            rank_to_results(sim_out, q_ids, d_ids, top_k=1000),
            qrels, k_values=K_VALUES,
        )

    fire_idx = np.where(confident)[0]
    # Build pseudo-query texts: top-1 doc text per gated query, capped.
    CAP = 800
    pseudo_q_texts: list[str] = []
    for qi in fire_idx:
        di = int(top1_fp[qi])
        dtxt = _doc_text(corpus[d_ids[di]])
        pseudo_q_texts.append(dtxt[:CAP] if len(dtxt) > CAP else dtxt)

    # Encode pseudo-queries under retrieval.QUERY LoRA (asymmetric: doc
    # text encoded as if it were a query). Cache tag includes the gated
    # qids so deterministic; we instead key by the doc text content via
    # the standard cache. For uniqueness across cells, prefix with task.
    pseudo_q_emb = encode_texts(
        variant, "retrieval", pseudo_q_texts,
        cache_tag=f"{task}-Pseudo-Qfromtop1", role="Q",
    )
    pseudo_q_emb = l2norm(pseudo_q_emb)

    # For each gated query, compute pseudo_top1 = argmax over d_r.
    sim_pseudo = pair_sim(pseudo_q_emb, d_r)  # [Ngated, Nd]
    pseudo_top1 = np.argmax(sim_pseudo, axis=1)

    # Account extra cost: Ngated * Nd dot products.
    from . import _PAIR_EVAL_COUNTER
    _PAIR_EVAL_COUNTER[0] += int(fire_idx.size * d_r.shape[0])

    base_top1_gated = top1_fp[fire_idx]
    robust = pseudo_top1 == base_top1_gated  # [Ngated]

    amp_fire_pos = np.where(robust)[0]
    if amp_fire_pos.size > 0:
        amp_qi = fire_idx[amp_fire_pos]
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


# ===========================================================================
# P242 : DOC TAIL TRUNCATION (LAST-N) ROBUSTNESS GATE    (SUBSTRATE #2 var)
# ===========================================================================

@register_program(
    name="P242_doc_last128tok_robustness_gate_amp",
    motivation=(
        "SUBSTRATE #2 variant (doc TAIL truncation, last-N tokens). "
        "P230 tested HEAD (first-128); the directive list #2 explicitly "
        "enumerates 'first/middle/last N tokens' -- LAST is untried. "
        "Encode each doc as last-128-whitespace-tokens under retrieval "
        "LoRA; check whether tail-truncated top-1 matches baseline top-1 "
        "per query. Tail captures conclusions/key terms in long docs "
        "(esp ArguAna where strongest argumentation often follows the "
        "intro). Different ADMIT SET than P230's head witness on the "
        "same substrate -- two structurally orthogonal D-side text "
        "mutations. Combined with gap_confident gate, fires P19 first-"
        "sent amp on the agreement set. Cost ~3x (1 extra D-encode + "
        "1 extra full sim). 1 hp (N=128 for ablation parity with P230). "
        "Embodies Principles 1, 4, 6. SUBSTRATE: #2 variant (tail position)."
    ),
    parent="P19_firstsent_anchor_amp",
    hyperparams=1,
    generation=83,
)
def p242_doc_last128tok_robustness_gate_amp(variant: str, task: str) -> dict:
    queries, corpus, qrels = load_mteb_task(task)
    q_r, d_r, q_ids, d_ids = encode_query_doc(
        variant, "retrieval", queries, corpus, task
    )
    q_r = l2norm(q_r)
    d_r = l2norm(d_r)
    sim_full = pair_sim(q_r, d_r)  # 1x baseline

    N = 128  # SOLE hp; tail paragraph token cap (parity with P230).
    d_tail_texts = []
    for did in d_ids:
        t = _doc_text(corpus[did])
        toks = t.split()
        d_tail_texts.append(" ".join(toks[-N:]) if toks else t)

    d_tail = encode_texts(
        variant, "retrieval", d_tail_texts,
        cache_tag=f"{task}-D-last{N}tok", role="D",
    )
    d_tail = l2norm(d_tail)
    sim_tail = pair_sim(q_r, d_tail)  # 1x witness

    top1_fp = np.argmax(sim_full, axis=1)
    top1_tail = np.argmax(sim_tail, axis=1)
    robust = top1_fp == top1_tail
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
