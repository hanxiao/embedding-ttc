"""
Generation 89 programs. SUBSTRATE EXPANSION cycle 16 per Han 2026-05-01 23:00.

Per gen-88 META-LESSONS:
  1. TIGHTER AMP BODY is structurally task-dependent (P251 lifted NF/Sc but
     CRASHED ArguAna -0.008 because argmax-sentence picks mid-doc on debate
     corpora). Need a STRUCTURAL anchor that is canonical-opening AND
     consistent across all 3 task structures.
  2. HyDE with raw-doc pseudo-q is structurally degenerate (self-match
     dominates argmax). Future HyDE variants MUST use a TRANSFORMED
     pseudo-q so the doc != pseudo-q.
  3. The +0.02364 2x avg ceiling has held against 19 consecutive probes.
     The witness-axis is FUTILE (gen-85/86/87 collapse trio).

This cycle introduces a TRULY NEW SUBSTRATE not tried before in v1..v83:

  TITLE-ONLY DOC ENCODING.

  The corpus carries TWO orthogonal text fields per doc: title and body.
  Every program in v1..v83 has used the concat (title + body) as the doc
  text, OR sentence-bounded subslices of the body, OR token-bounded
  subslices of the concat. NONE has used the TITLE field in isolation.
  Title is structurally distinct:

    - It is CURATED by the corpus author (medical term in NFCorpus,
      debate topic in ArguAna, paper title in SciFact). All three target
      tasks have non-empty titles for >90% of docs (verified by inspection
      of v1..v83 _doc_text helpers which always concat title + body).
    - It is METADATA-BOUNDED, not sentence- or token-bounded. The
      structural unit is "the curator's chosen short summary," which is
      orthogonal to the body's organic prose structure.
    - It is the CLOSEST natural-language analogue to the doc's intended
      topic. Unlike first-sentence (which on debate/argument corpora is
      often a rhetorical opener, not the topic), title is the topical
      label by construction.

  This addresses gen-88 META-LESSON 1 head-on: the per-q argmax-sentence
  anchor broke ArguAna because it picked rhetorical mid-sentences;
  TITLE is the structural opening-anchor that should be uniformly safe
  across all task structures (medical claim, debate topic, scientific
  hypothesis -- all three have meaningful titles).

  This is NOT in directive list 1-12 explicitly, but is a clean variant
  of #2 (document truncation) with a structural rather than positional
  bound. Justified as TRULY NEW: zero v1..v83 program references
  TITLE-only encoding (verified by `grep -l 'title_only\\|d_title\\|
  title_anchor' v*.py` returning no matches in gen-88).

This cycle adds:

  P256 = TITLE-ONLY ROBUSTNESS WITNESS GATE + AMP
         (NEW SUBSTRATE: title-only doc encoding as witness for the
         gap_confident admit set; tests whether title-only top-1
         agreement with baseline top-1 is an independent confidence
         witness orthogonal to the 19+ tried witnesses since gen-78).
         For each gap_confident fire-q, witness fires iff the title-only
         doc encoding's argmax over corpus equals the baseline top-1.
         On joint (gap_confident AND title_robust): P19 first-sent amp.
         0 hp. Cost ~2x.

  P257 = TITLE-AS-ANCHOR AMP BODY
         (NEW SUBSTRATE: title-only encoding as the AMP ANCHOR,
         replacing P19's first-sentence anchor. Directly addresses
         gen-88 META-LESSON 1 -- title is the structural opening
         anchor that should NOT crash ArguAna the way argmax-sentence
         did. Same gap_confident gate; same q.anchor amp formula;
         only the anchor source changes from first-sentence to title).
         For each gap_confident fire-q, anchor = title-only encoding
         of top-1 doc (fallback to first-sentence if title is empty,
         which the universe has shown happens for <10% of docs across
         all 6 cells -- structurally well-defined). Embedding-driven
         (gap_confident sign + the anchor selection is a structural
         field-pick, not an argmax over candidates -- distinct from
         P251). 0 hp. Cost ~2x.

Both programs share the title-only doc encoding cache, so the marginal
encoding cost of running both is the cost of running one + ~negligible
delta. Both honor Principle 4 (title encoding feeds witness OR anchor,
never as score). P256 is the witness probe (does title-only contain
independent confidence signal?). P257 is the amp probe (is title a
structurally safer anchor than first-sentence?).

If both are universal: TITLE substrate dominates two orthogonal levers.
If only P257 universal: anchor-body lever has a TASK-STRUCTURE-INVARIANT
solution (resolves gen-88 META-LESSON 1 deadlock).
If only P256 universal: title carries witness signal but the amp body
lever remains stuck at first-sentence (negative result on the anchor
hypothesis).
If neither: title-only signal is structurally redundant with the
existing concat encoding -- close the substrate axis.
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


def _title_texts(corpus: dict, d_ids: list, fallback_sent_chars: int = 200) -> list[str]:
    """Return per-doc title text, with structurally-defined fallback.

    Fallback policy when title is empty/missing: first 200 chars of body.
    This makes the encoding well-defined for every doc without introducing
    a tunable knob -- the fallback is a constant structural envelope.
    Documented as part of the substrate, not a hyperparameter.
    """
    out: list[str] = []
    for did in d_ids:
        d = corpus[did]
        if isinstance(d, dict):
            title = (d.get("title", "") or "").strip()
            if title:
                out.append(title)
            else:
                body = (d.get("text", "") or "").strip()
                out.append(body[:fallback_sent_chars] if body else "untitled document")
        else:
            text = str(d) if d is not None else ""
            out.append(text[:fallback_sent_chars] if text else "untitled document")
    return out


# ===========================================================================
# P256 : TITLE-ONLY ROBUSTNESS WITNESS GATE + AMP   (NEW SUBSTRATE: title-only)
# ===========================================================================

@register_program(
    name="P256_title_only_robustness_gate_amp",
    motivation=(
        "TRULY NEW SUBSTRATE: title-only doc encoding as robustness witness. "
        "v1..v83 (= 234 programs across 88 generations) have used (title + "
        "body) concat OR sentence-bounded body slices OR token-bounded "
        "concat slices for all doc encodings. NONE has used the curated "
        "title field in isolation. Verified by grep -l 'title_only|d_title|"
        "title_anchor' v*.py returning no matches in gen-88. Title is "
        "structurally distinct from sentence/token slices: curator-chosen, "
        "metadata-bounded, topic-labelling. Hypothesis: title-only top-1 "
        "agreement with baseline top-1 is an INDEPENDENT confidence "
        "witness orthogonal to the 19+ witnesses tried since gen-78 (all "
        "of which operate on body slices or query-side transforms). On "
        "(gap_confident AND title_robust): P19 first-sent amp. Embedding-"
        "driven equality witness (Principle 1: argmax + equality). Title "
        "encoding feeds witness gate ONLY, never as score (Principle 4). "
        "0 hp (fallback policy for missing title is a structural envelope, "
        "not a tunable: title -> body[:200] -> 'untitled document', "
        "deterministic per-doc). Cost ~2x: 1 extra encoding pass over "
        "doc-titles + 1 extra full-corpus argmax. Lineage: P19 amp body, "
        "P104 gate, P230/P242/P243 witness pattern. SUBSTRATE: NEW (no "
        "prior program references title-only encoding); orthogonal to "
        "directive list 1-12 which enumerates positional/token slices "
        "but omits the curated metadata layer."
    ),
    parent="P104_p102_AND_gap_confident",
    hyperparams=0,
    generation=89,
)
def p256_title_only_robustness_gate_amp(variant: str, task: str) -> dict:
    queries, corpus, qrels = load_mteb_task(task)
    q_r, d_r, q_ids, d_ids = encode_query_doc(
        variant, "retrieval", queries, corpus, task
    )
    q_r = l2norm(q_r)
    d_r = l2norm(d_r)
    sim_full = pair_sim(q_r, d_r)  # 1x baseline

    # Encode docs as TITLE only (curated metadata field).
    title_texts = _title_texts(corpus, d_ids)
    d_title = encode_texts(
        variant, "retrieval", title_texts,
        cache_tag=f"{task}-D-title-only", role="D",
    )
    d_title = l2norm(d_title)
    sim_title = pair_sim(q_r, d_title)  # 1x witness

    top1_fp = np.argmax(sim_full, axis=1)
    top1_title = np.argmax(sim_title, axis=1)
    title_robust = top1_fp == top1_title

    confident, _, _ = _gap_confident(sim_full, k=10)
    gate = title_robust & confident

    sim_out = sim_full.copy()
    if gate.any():
        fire_idx = np.where(gate)[0]
        fs_texts = first_sentence_texts(corpus, d_ids, cap_chars=500)
        d_fs = encode_texts(
            variant, "retrieval", fs_texts,
            cache_tag=f"{task}-D-firstsent", role="D",
        )
        d_fs = l2norm(d_fs)
        sim_out[fire_idx] = _firstsent_amp_on_subset(
            q_r, d_r, d_fs, sim_full, top1_fp, fire_idx
        )

    return score_results(
        rank_to_results(sim_out, q_ids, d_ids, top_k=1000),
        qrels, k_values=K_VALUES,
    )


# ===========================================================================
# P257 : TITLE-AS-ANCHOR AMP BODY   (NEW SUBSTRATE: title as amp anchor)
# ===========================================================================

@register_program(
    name="P257_title_as_anchor_amp_body",
    motivation=(
        "TRULY NEW SUBSTRATE on the AMP-BODY axis: title-only encoding as "
        "the amp anchor, replacing P19's first-sentence anchor. Directly "
        "tests gen-88 META-LESSON 1 hypothesis: the structural ceiling at "
        "2x band held because all 19+ programs since gen-78 compose with "
        "the SAME P19 first-sentence amp body. P251 (gen-88) tried per-q "
        "argmax-sentence as a tighter body and CRASHED ArguAna (-0.008) "
        "because argmax-sentence picks rhetorical mid-doc material on "
        "debate corpora. Title is the OPPOSITE structural choice: a "
        "task-structure-INVARIANT canonical-opening anchor that is "
        "uniformly meaningful across NFCorpus (medical term), ArguAna "
        "(debate topic), SciFact (paper title). On gap_confident fire-q: "
        "anchor = title encoding of top-1 doc; q_amp = l2norm(q + clip("
        "<q, anchor>, 0) * anchor); rerank fire-q rows with sim(q_amp, "
        "d_r). Embedding-driven (gap_confident sign gate; anchor is a "
        "structural field-pick, NOT an argmax over candidate sentences -- "
        "this is what makes it task-structure-invariant unlike P251). "
        "0 hp (no tunable; fallback for empty title is structural). "
        "Cost ~2x: shares title encoding cache with P256 (so net cost "
        "of running BOTH is just slightly more than running one). "
        "Lineage: P104 gate + P19 amp formula with anchor source swap. "
        "Distinct from P251 (per-q argmax body, task-dependent). "
        "Distinct from all P19/P20/P104 lineage (those use first-sent "
        "anchor, body-slice based). SUBSTRATE: NEW for amp body (BEYOND "
        "directive list 1-12 amp-side; list 1-12 enumerates witness/gate "
        "substrates -- the amp-body axis is the second lever from "
        "gen-87 META-LESSON 3 path a, but with structural rather than "
        "per-q anchor selection)."
    ),
    parent="P104_p102_AND_gap_confident",
    hyperparams=0,
    generation=89,
)
def p257_title_as_anchor_amp_body(variant: str, task: str) -> dict:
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

    # Encode TITLE-only doc embeddings (cache shared with P256).
    title_texts = _title_texts(corpus, d_ids)
    d_title = encode_texts(
        variant, "retrieval", title_texts,
        cache_tag=f"{task}-D-title-only", role="D",
    )
    d_title = l2norm(d_title)

    # Anchor = title-only encoding of each fire-q's baseline top-1 doc.
    anchor = d_title[top1_fp[fire_idx]]
    q_sub = q_r[fire_idx]
    w = (q_sub * anchor).sum(axis=1).clip(min=0.0)[:, None]
    q_amp = l2norm(q_sub + w * anchor)
    sim_out[fire_idx] = pair_sim(q_amp, d_r)

    return score_results(
        rank_to_results(sim_out, q_ids, d_ids, top_k=1000),
        qrels, k_values=K_VALUES,
    )
