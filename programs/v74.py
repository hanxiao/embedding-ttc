"""
Generation 79 programs. SUBSTRATE EXPANSION cycle 6 per Han 2026-05-01 23:00.

Following gen-78 finding (P231 subset-sum-top-dim broke the gen-77 "intrinsic
admit-set ceiling" -- substrate-expansion is productive again):
  - P231 enters Pareto at sub-2x cost (1.53x) +0.02329 avg.
  - Gen-78 steer: try MORE substrates whose admit set is structurally
    different from int8/prefix/doc-amp/q-trunc/doc-trunc/dim-subset.

This cycle picks two TRULY NEW substrates from the directive list 1-12
(NEITHER previously used; NEITHER a recombination):
  - SUBSTRATE #6 multi-vector / late interaction          <-- P232
  - SUBSTRATE #7 cross-LoRA Q/D pair (q-cls vs d-ret)     <-- P233

Substrates already attempted (don't re-try):
  #1  query truncation                (P228)
  #2  document truncation             (P230)
  #3  instruction prefix              (P227)
  #9  subset-sum margin top-k dims    (P231) -- now Pareto frontier sub-2x
  #10 quantization (int8)             (P226)
  #11 doc-side amp orientation        (P229)
Untried after this cycle:
  #4  Q+D concat top-K rerank         (very high cost; defer)
  #5  query-aware doc sentence pick   (high cost; defer)
  #8  Q+D under multiple LoRAs gate   (next cycle)
  #12 bidirectional refinement        (next cycle)

Both apply the gen-76 WIN PATTERN (substrate-derived per-q sign gate AND
gap_confident -> P19 first-sent amp body). Each cites a single new substrate
from the directive list. Each has 0 or 1 hp.

Programs added:

  P232 = SUBSTRATE #6 MULTI-VECTOR LATE INTERACTION as ROBUSTNESS WITNESS GATE.
         Split each doc text into 2 halves (head/tail = char-bisect on the
         deepest sentence boundary near mid). Encode each half under retrieval
         LoRA. Per (q, d): late_sim(q, d) = max(sim(q, d_head), sim(q, d_tail)).
         Per query: gate fires if late_sim top-1 == baseline top-1 AND
         gap_confident. On gate fire, apply P19 first-sent amp; else baseline.

         Different from P77's chunk-K=2 redundancy gate (which COUNTS chunks
         in top-100 = binary set-intersection gate). This is MAX-POOL late
         interaction at the SCORE level, used purely as a WITNESS for top-1
         stability under the assumption "doc topic concentrated in best
         half". Chunk count = 2 (Principle 5: K>=2 redundancy honored, but
         the SHAPE is max-pool not count). 0 hp (K=2 structural; halving
         is the smallest non-trivial chunk count).

         Cost: 1x baseline + 1x late-sim witness (= 2 chunk pair_sim's, each
         on Nq*Nd) + 1x amp on gated subset = ~3-4x. Adds 2 D-encode passes
         (cached). No LoRA switch (still retrieval LoRA throughout).

  P233 = SUBSTRATE #7 CROSS-LoRA Q/D PAIR as ROBUSTNESS WITNESS GATE.
         Encode q under CLASSIFICATION LoRA, d under RETRIEVAL LoRA (the
         baseline d encoding -- reuse from cache). Per (q, d):
         xlora_sim(q, d) = sim(q_cls, d_ret). Per query: gate fires if
         xlora_sim top-1 == baseline top-1 AND gap_confident. On gate
         fire, apply P19 first-sent amp; else baseline.

         Cross-LoRA pair tests "is the top-1 verdict robust to using a
         DIFFERENT geometric orientation for the query?" Classification
         LoRA pushes queries toward semantic-class centroids; retrieval
         LoRA pushes them toward topical-passage matches. If both
         orientations agree on the top-1 doc, the verdict is robust to
         the LoRA choice itself (a STRONG orthogonal property to all prior
         witnesses, none of which vary the LoRA on q).

         Why this is NEW: prior cross-LoRA programs (e.g. CL-LoRA family,
         OR-quad gates) used MULTIPLE LoRAs HOMOGENEOUSLY (q AND d both
         re-encoded). This is the FIRST HETEROGENEOUS Q/D LORA PAIR. The
         directive lists this explicitly as substrate #7 ("Tests whether
         LoRA mismatch is feature or bug"). Used purely as a GATE
         (Principle 4); xlora_sim NEVER enters score.

         Why max 2 LoRAs (Han constraint): retrieval (already loaded for
         baseline) + classification (loaded once for q-encode). Single
         model in memory at any moment via embed_with_cache's
         load-evict-load pattern (Principle OOM #4).

         0 hp (LoRA pair is a structural choice: classification is the
         most semantically distinct of the 4 LoRAs from retrieval on
         these tasks; text-matching and clustering are closer
         orientations).

         Cost: 1x baseline + 1x q_cls encode + 1x xlora witness sim +
         1x amp on gated subset = ~3x effective. Adds 1 Q-encode pass
         under classification LoRA (cached). Requires loading the
         classification LoRA model once (cached on disk).

Principles cited:
- P232: Principle 1 (per-q top-1 equality gate AND gap_confident).
        Principle 4 (max-pool late-sim as GATE, never as score).
        Principle 5 (K=2 chunk redundancy honored).
        Substrate #6.
- P233: Principle 1 (per-q top-1 equality gate AND gap_confident).
        Principle 4 (xlora_sim as GATE, never as score blend).
        Substrate #7.

OOM note: P232 reuses the in-memory retrieval LoRA model; just two extra
encode passes for d_head and d_tail texts. P233 needs the classification
LoRA loaded for one q-encode pass; embed_with_cache handles the
load-evict cycle. Single jina-v5 model in memory at any moment (Principle
OOM #4). No parallel MLX (Principle OOM #2).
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


# ---------------------------------------------------------------------------
# Shared P19 first-sent amp body, restricted to a query subset.
# ---------------------------------------------------------------------------

def _firstsent_amp_on_subset(
    q_r: np.ndarray,
    d_r: np.ndarray,
    d_fs: np.ndarray,
    sim_full: np.ndarray,
    top1_fp: np.ndarray,
    fire_idx: np.ndarray,
) -> np.ndarray:
    """Apply P19 first-sent anchor amp on `fire_idx` query subset."""
    anchor = d_fs[top1_fp[fire_idx]]
    q_sub = q_r[fire_idx]
    w = (q_sub * anchor).sum(axis=1).clip(min=0.0)[:, None]
    q_amp = l2norm(q_sub + w * anchor)
    return pair_sim(q_amp, d_r)


def _doc_text(d) -> str:
    if isinstance(d, dict):
        return (d.get("title", "") + " " + d.get("text", "")).strip()
    return str(d) if d is not None else ""


def _half_split(text: str) -> tuple[str, str]:
    """Split text into (head, tail) at deepest sentence boundary near mid.

    Falls back to char-midpoint if no sentence boundary found in window.
    """
    if not text:
        return ("", "")
    n = len(text)
    if n < 4:
        return (text, text)
    mid = n // 2
    # Look for sentence boundary in [n//4, 3n//4] window.
    lo, hi = n // 4, (3 * n) // 4
    best = mid
    best_d = n
    for i in range(lo, hi):
        if text[i] in ".!?" and i + 1 < n and text[i + 1] in " \t\n":
            d = abs(i - mid)
            if d < best_d:
                best = i + 1
                best_d = d
    head = text[:best].strip() or text[:mid]
    tail = text[best:].strip() or text[mid:]
    return (head, tail)


# ===========================================================================
# P232 : MULTI-VECTOR LATE INTERACTION ROBUSTNESS GATE   (SUBSTRATE #6)
# ===========================================================================
#
# Lineage: P19 first-sent amp body inside; substrate #6 (multi-vector late
# interaction with K=2 head/tail chunks) as the OUTER per-query gate.
# Truly new -- no prior program uses MAX-POOL chunk sim as a witness.
#
# Different from P77 chunk-K=2 redundancy: P77 counts how many chunks of
# a doc land in top-100 (binary set-intersection gate). P232 takes the
# MAX score over chunks per (q, d) -- a SCORE-level late interaction --
# and uses the resulting top-1 as a robustness witness. Different
# decision axis.
#
# Why K=2 (head/tail half-split): smallest non-trivial K satisfying
# Principle 5 (K>=2 redundancy). Larger K (4, 8) approaches per-sentence
# encoding (substrate #5 territory; cost balloons). Half-split is the
# minimal-cost late-interaction shape. 0 hp (K=2 structural).

@register_program(
    name="P232_multivector_late_interaction_gate_amp",
    motivation=(
        "SUBSTRATE EXPANSION #6 (multi-vector / late interaction as "
        "robustness witness gate). FIRST max-pool late-interaction "
        "witness; structurally orthogonal to prior gen-76/77/78 "
        "witnesses (none use max-pool over doc chunks at the SCORE "
        "level). Split each doc into 2 halves (head/tail at deepest "
        "sentence boundary near mid). Encode each half under retrieval "
        "LoRA. Per (q, d): late_sim = max(sim(q, d_head), sim(q, "
        "d_tail)). Per query: gate fires if late_sim top-1 == baseline "
        "top-1 AND gap_confident. On gate fire, apply P19 first-sent "
        "amp; else baseline. Hypothesis: max-pool late interaction "
        "admits a DIFFERENT subset of queries -- specifically queries "
        "where the relevant material is concentrated in ONE half of "
        "the doc (head OR tail). If late-sim and baseline agree on "
        "top-1, the topical alignment survives losing the unrelated "
        "half. Different from P77 (binary count gate) -- P232 uses "
        "score-level max-pool. 0 hp (K=2 head/tail = smallest non-"
        "trivial chunk count satisfying Principle 5; larger K = "
        "substrate #5 cost territory). Cost ~3-4x. Embodies Principle "
        "1 (per-q equality gate AND gap_confident, both sign-derived), "
        "Principle 4 (late_sim as GATE, never as score blend), "
        "Principle 5 (K=2 chunk redundancy honored). SUBSTRATE: #6 "
        "multi-vector / late interaction (TRULY NEW; first max-pool "
        "score-level witness)."
    ),
    parent="P19_firstsent_anchor_amp",
    hyperparams=0,
    generation=79,
)
def p232_multivector_late_interaction_gate_amp(variant: str, task: str) -> dict:
    queries, corpus, qrels = load_mteb_task(task)
    q_r, d_r, q_ids, d_ids = encode_query_doc(
        variant, "retrieval", queries, corpus, task
    )
    q_r = l2norm(q_r)
    d_r = l2norm(d_r)
    sim_full = pair_sim(q_r, d_r)  # 1x baseline

    # Build head/tail half-split doc texts.
    d_head_texts: list[str] = []
    d_tail_texts: list[str] = []
    for did in d_ids:
        t = _doc_text(corpus[did])
        h, ta = _half_split(t)
        d_head_texts.append(h or t)
        d_tail_texts.append(ta or t)

    d_head = encode_texts(
        variant, "retrieval", d_head_texts,
        cache_tag=f"{task}-D-half-head", role="D",
    )
    d_tail = encode_texts(
        variant, "retrieval", d_tail_texts,
        cache_tag=f"{task}-D-half-tail", role="D",
    )
    d_head = l2norm(d_head)
    d_tail = l2norm(d_tail)

    sim_head = pair_sim(q_r, d_head)  # 1x
    sim_tail = pair_sim(q_r, d_tail)  # 1x
    late_sim = np.maximum(sim_head, sim_tail)  # max-pool late interaction

    top1_fp = np.argmax(sim_full, axis=1)
    top1_late = np.argmax(late_sim, axis=1)
    robust = top1_fp == top1_late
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
# P233 : CROSS-LoRA Q/D PAIR ROBUSTNESS GATE              (SUBSTRATE #7)
# ===========================================================================
#
# Lineage: P19 first-sent amp body; substrate #7 (heterogeneous Q-LoRA /
# D-LoRA pair) as the OUTER per-query gate. Truly new -- no prior program
# encodes q and d under DIFFERENT LoRAs and uses the cross-LoRA sim as
# a per-query gate.
#
# Mechanism:
#   q_r, d_r       = baseline retrieval encodings           (1x baseline sim)
#   q_cls          = encode queries under CLASSIFICATION LoRA, l2norm
#                    (1 extra Q-encode pass; LoRA load + evict)
#   xlora_sim      = q_cls @ d_r.T                          (1x witness)
#   top1_xlora     = argmax(xlora_sim, axis=1)
#   robust         = top1_fp == top1_xlora                  (sign-derived)
#   confident      = gap_confident(sim_full, k=10)
#   gate           = robust & confident
#   On gate fire: apply P19 first-sent amp (+1x).
#
# Why classification-on-q (vs text-matching or clustering): of the 4
# available LoRAs, classification is the most semantically DISTINCT from
# retrieval on these tasks (text-matching = topical similarity, clustering
# = corpus-level grouping; both are close to retrieval orientation).
# Classification trains the model to project to class-discriminative axes,
# orthogonal to query-passage matching. Maximum geometric orientation
# difference within the constraint "max 2 LoRAs". Structural choice.
# 0 hp.
#
# Why xlora_sim has meaningful top-1 (despite different LoRA orientations):
# all 4 LoRAs share the same backbone embedding dim and base parameters;
# LoRA is a low-rank perturbation. The cross-LoRA dot product is
# computable and topologically meaningful; agreement on top-1 indicates
# the verdict is robust to this perturbation direction. (If geometrically
# meaningless, top-1 agreement rate would be ~1/N_d ~ 0; we will observe
# the actual rate and decide.)
#
# Cost: 1x baseline + 1x xlora witness sim + 1x amp on gated subset
# = ~3x effective. Adds 1 Q-encode under classification LoRA (cached
# on disk). LoRA load handled by embed_with_cache (single model in
# memory at any moment).

@register_program(
    name="P233_cross_lora_qcls_dret_gate_amp",
    motivation=(
        "SUBSTRATE EXPANSION #7 (cross-LoRA Q/D pair as robustness "
        "witness gate). FIRST HETEROGENEOUS Q/D LoRA PAIR; structurally "
        "orthogonal to all prior gen-76/77/78 witnesses (none vary "
        "the Q-LoRA orientation while keeping D-LoRA fixed). Encode "
        "queries under CLASSIFICATION LoRA, docs under retrieval LoRA "
        "(reused from baseline). Per query: gate fires if xlora_sim "
        "top-1 == baseline top-1 AND gap_confident. On gate fire, "
        "apply P19 first-sent amp; else baseline. Hypothesis: cross-"
        "LoRA top-1 agreement gates queries whose verdict survives "
        "an ORTHOGONAL geometric reorientation of the query side. "
        "This is a STRONGER robustness signal than precision/text-"
        "mutation/dim-subset witnesses (which all keep the LoRA "
        "constant). Directive: 'Tests whether LoRA mismatch is "
        "feature or bug.' Max 2 LoRAs (retrieval + classification) "
        "per Han constraint. Single model in memory at any moment "
        "via embed_with_cache load-evict cycle (Principle OOM #4). "
        "0 hp (LoRA pair = structural; classification is the most "
        "semantically distinct of the 4 LoRAs from retrieval). Cost "
        "~3x effective. Embodies Principle 1 (per-q equality gate "
        "AND gap_confident) and Principle 4 (xlora_sim as GATE, "
        "never as score). SUBSTRATE: #7 cross-LoRA Q/D pair (TRULY "
        "NEW; first heterogeneous Q-LoRA / D-LoRA witness)."
    ),
    parent="P19_firstsent_anchor_amp",
    hyperparams=0,
    generation=79,
)
def p233_cross_lora_qcls_dret_gate_amp(variant: str, task: str) -> dict:
    queries, corpus, qrels = load_mteb_task(task)
    q_r, d_r, q_ids, d_ids = encode_query_doc(
        variant, "retrieval", queries, corpus, task
    )
    q_r = l2norm(q_r)
    d_r = l2norm(d_r)
    sim_full = pair_sim(q_r, d_r)  # 1x baseline

    # Encode queries under classification LoRA (1 extra Q-encode pass).
    q_texts = [queries[i] for i in q_ids]
    q_cls = encode_texts(
        variant, "classification", q_texts,
        cache_tag=f"{task}-Q-cls", role="Q",
    )
    q_cls = l2norm(q_cls)

    xlora_sim = pair_sim(q_cls, d_r)  # 1x witness; cross-LoRA cosine

    top1_fp = np.argmax(sim_full, axis=1)
    top1_xlora = np.argmax(xlora_sim, axis=1)
    robust = top1_fp == top1_xlora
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
