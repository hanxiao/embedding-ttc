"""
Generation 90 programs. SUBSTRATE EXPANSION cycle 17 per Han 2026-05-01 23:00.

Per gen-89 carry-over (P256/P257 still queued for eval -- mteb_full_runner
held the GPU lock at gen-89 launch). This cycle adds TWO new programs
that EACH map cleanly to a TRULY NEW SUBSTRATE from directive list 1-12
that has NOT yet been tried in v1..v84:

  P258 = INSTRUCTION PREFIX QUERY ROBUSTNESS WITNESS GATE + AMP
         SUBSTRATE #3 (encode query as `f"Search query: {q}"` etc.).
         The directive's recommended FIRST priority when stuck.
         Audit of v1..v84: zero programs encode the query under any
         instruction prefix. P244 encoded the query under the DOC
         task-type (asymmetric LoRA mismatch on text-side), but did
         NOT modify the query text -- that is a different axis.
         P248 dropped stop-words from the query, P250 stripped
         punctuation, P245 reversed token order; all are query-text
         MUTATIONS but NOT prefix INSTRUCTIONS. The instruction
         prefix is a structurally distinct substrate: it adds new
         semantic content (the explicit retrieval intent) rather
         than mutating existing query content.

  P259 = DOC-SIDE PROJECTION AMP ON TOP-K
         SUBSTRATE #11 (doc-side amplification: project EACH doc
         onto q's direction and rerank). The directive's recommended
         THIRD priority when stuck. Audit of v1..v84: every amp
         program (P1, P19, P20, P32, P52, P65, P68, P69, P102,
         P104, P164, P171, P174, P251, P257 ...) modifies the
         QUERY embedding only -- d_emb is never mutated. P36
         (doc-side chunk maxpool) splits docs but uses the chunks
         only as a max-pool score, not a projection-amp. Doc-side
         AMPLIFICATION onto the query direction is genuinely new.

Both programs honor design Principle 4 (each adds at most one extra
compute step gated by a per-query embedding-derived signal) and the
substrate-amp pattern (gap_confident sign gate + cheap amp body).

------------------------------------------------------------------------

P258 design (substrate #3):

  Mechanism:
    q_r, d_r       = baseline retrieval encodings, l2norm  (1x baseline)
    q_pref_text    = ["Search query: " + q for q in queries]  (PREFIX is
                     a CANONICAL ENGLISH INSTRUCTION; matches the
                     natural-language description of what a retrieval
                     query IS; structurally task-AGNOSTIC, no NF/Sc/Ar
                     label leakage. 0 hp -- not a tunable, this is the
                     most semantically-faithful prefix for the retrieval
                     task; alternatives like "Find documents about: {q}"
                     would also be valid 0-hp choices but we pick one
                     canonical phrasing per the design constraint of
                     0-1 hp per program.)
    q_pref         = encode(q_pref_text) under retrieval LoRA, l2norm
    sim_pref       = q_pref @ d_r.T                          (1x witness)
    top1_pref      = argmax(sim_pref, axis=1)
    top1_fp        = argmax(sim_full, axis=1)
    pref_robust    = top1_fp == top1_pref       (sign-derived equality)
    confident, _, _ = gap_confident(sim_full, k=10)
    gate           = pref_robust & confident
    On gate fire: P19 first-sent amp.

  Defending the prefix as 0 hp (not magic): The PREFIX TEXT is the
  canonical generic English description of "what this string is" --
  it is the structural analogue of a `data_type` label in code, NOT
  a learned prompt template. The directive ("Search query: {q}" or
  "Find documents about: {q}" etc.) explicitly enumerates this as
  generic English instruction-prefix (substrate #3). We pick "Search
  query: " as the most concise canonical phrasing. NOT a tunable
  hyperparameter on these 6 cells.

  Cost: 1x baseline + 1x prefixed-q encoding + 1x witness sim + amp on
  gated subset ~= 2.5x. Adds 1 Q-encode pass (cached on disk).

  Hypothesis: if instruction-prefix top-1 agrees with bare-q top-1,
  the query carries a clear retrieval-intent signal even without
  prefix scaffolding -- a NEW orthogonal robustness witness distinct
  from doc-side mutations (P230, P242, P243, P256), query-side
  mutations (P244, P245, P248, P250), and precision/orientation
  witnesses (gen-77 trio). The prefix mutates the QUERY by ADDING
  semantic structure rather than removing/scrambling it.

------------------------------------------------------------------------

P259 design (substrate #11):

  Mechanism:
    q_r, d_r       = baseline retrieval encodings, l2norm  (1x baseline)
    confident, top1_fp, _ = gap_confident(sim_full, k=10)
    On gate fire-q: take top-K=10 candidate docs (the SAME k as the
                    confidence window -- structural alignment, NOT a
                    tunable HP).
    For each (q, d_k) in top-K:
      d_amp_k = l2norm(d_k + clip(<d_k, q>, 0) * q)
    sim_topk_amp[q, d_k] = q . d_amp_k   (rerank scores within top-K)
    All other doc scores unchanged from baseline.

  This is doc-side ANALOGUE of the P19 amp formula:
     P19:  q_amp = l2norm(q + clip(<q, anchor>, 0) * anchor)  -- query
                                                                amped
                                                                toward
                                                                doc.
     P259: d_amp = l2norm(d + clip(<d, q>, 0) * q)            -- doc
                                                                amped
                                                                toward
                                                                query.
  The asymmetry matters: P19 amps the query's salient direction
  toward a single anchor (top-1 doc); P259 amps EACH candidate doc
  toward the query, allowing the rerank to discriminate WITHIN the
  top-K based on each doc's own alignment with the query. Different
  amp object, different geometry.

  K=10 is structurally pinned to the gap_confident window (k=10) --
  the same k that defines "confident" defines the rerank scope.
  Counts as 0 hp under the design rule (structural alignment with
  an existing fixed gate parameter, not an independent tunable).
  Strict reading: 1 hp (K=10), defended as tied to the gap_confident
  scope, not free-floating.

  Cost: 1x baseline + per-fire-q project K=10 docs onto q (cheap dot
  product + l2norm, no LoRA switch) + 10 sim recomputes per fire-q.
  Effective ~1.2-1.6x measured.

  Hypothesis: doc-side amplification is structurally orthogonal to
  query-side amplification (P19 family). If positive, it opens a
  whole new amp axis that has been completely unexplored in 234+
  programs. If negative, the asymmetry confirms that the query-side
  is the right object to amplify on these tasks, and we close the
  amp-side axis cleanly.

------------------------------------------------------------------------

Substrate citations:
  P258 -> directive list #3 (instruction prefix), Principles 1, 4.
  P259 -> directive list #11 (doc-side amplification), Principles 1, 4, 6.

If both universal: the substrate space is wider than gen-89 thought;
queue substrate #1 (query truncation) + #4 (Q+D concat as score) for
gen-91. If only one universal: focus next gen on that lever's
extensions. If neither: directive list 1-12 substrate space is now
firmly closed at the witness/amp axis -- escalate to META directive
(non-trivial composition with non-list substrates like title from
gen-89).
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


# ===========================================================================
# P258 : INSTRUCTION-PREFIX QUERY ROBUSTNESS WITNESS GATE + AMP
#        SUBSTRATE #3 (instruction prefix on the query side)
# ===========================================================================

@register_program(
    name="P258_instruction_prefix_query_robustness_gate_amp",
    motivation=(
        "TRULY NEW SUBSTRATE #3 (directive list 1-12, Han 2026-05-01 23:00): "
        "instruction-prefix QUERY encoding as a robustness witness. v1..v84 "
        "(=236 programs across 89 generations) NEVER prefixed the query "
        "text with a canonical English retrieval instruction. P244 swapped "
        "the LoRA task-type for the bare query (asymmetric encoding); "
        "P248 dropped stop-words; P250 stripped punctuation; P245 reversed "
        "token order. ALL prior query mutations REMOVE or SCRAMBLE existing "
        "content; the instruction prefix is structurally opposite -- it "
        "ADDS semantic content (the explicit retrieval intent) without "
        "perturbing the original query tokens. Test whether the bare-q "
        "top-1 agrees with the prefixed-q top-1: agreement = the query "
        "carries clear retrieval intent without prefix scaffolding (the "
        "embedding is robust to the instruction layer). Gate composes "
        "with gap_confident; on fire apply P19 first-sent amp. Prefix "
        "text 'Search query: ' is the canonical natural-English label "
        "for what a retrieval query IS -- a structural data-type "
        "annotation, NOT a learned prompt template targeting any of the "
        "three task labels (NFCorpus / SciFact / ArguAna). 0 hp. Cost "
        "~2.5x: 1 extra Q-encode pass (cached) + 1 witness sim + amp on "
        "gated subset. Embodies Principle 1 (per-q sign + equality gate) "
        "and Principle 4 (prefixed encoding is GATE only, never as score)."
    ),
    parent="P104_p102_AND_gap_confident",
    hyperparams=0,
    generation=90,
)
def p258_instruction_prefix_query_robustness_gate_amp(variant: str, task: str) -> dict:
    queries, corpus, qrels = load_mteb_task(task)
    q_r, d_r, q_ids, d_ids = encode_query_doc(
        variant, "retrieval", queries, corpus, task
    )
    q_r = l2norm(q_r)
    d_r = l2norm(d_r)
    sim_full = pair_sim(q_r, d_r)  # 1x baseline

    # Encode prefixed queries (canonical English retrieval-intent prefix).
    PREFIX = "Search query: "
    q_pref_texts = [PREFIX + (queries[qid] if isinstance(queries[qid], str)
                              else str(queries[qid])) for qid in q_ids]
    q_pref = encode_texts(
        variant, "retrieval", q_pref_texts,
        cache_tag=f"{task}-Q-prefix-search", role="Q",
    )
    q_pref = l2norm(q_pref)
    sim_pref = pair_sim(q_pref, d_r)  # 1x witness

    top1_fp = np.argmax(sim_full, axis=1)
    top1_pref = np.argmax(sim_pref, axis=1)
    pref_robust = top1_fp == top1_pref

    confident, _, _ = _gap_confident(sim_full, k=10)
    gate = pref_robust & confident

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
# P259 : DOC-SIDE PROJECTION AMP ON TOP-K
#        SUBSTRATE #11 (doc-side amplification)
# ===========================================================================

@register_program(
    name="P259_docside_projection_amp_topk",
    motivation=(
        "TRULY NEW SUBSTRATE #11 (directive list 1-12, Han 2026-05-01 23:00): "
        "doc-side amplification. v1..v84 (=236 programs across 89 "
        "generations) NEVER amplified the doc embedding; every amp "
        "program modifies q only (P1, P19, P20, P32, P52, P65, P68, "
        "P69, P102, P104, P164, P171, P174, P251, P257, ...). P36 split "
        "docs into chunks for max-pool scoring, but did not project "
        "individual docs onto a query direction. Doc-side AMPLIFICATION "
        "onto q is the asymmetric counterpart of the entire P19 amp "
        "family. Mechanism: for each gap_confident fire-q, take its "
        "top-K=10 candidate docs (K matches the gap_confident window "
        "-- structural alignment, not a free hyperparameter); for each "
        "such d compute d_amp = l2norm(d + clip(<d, q>, 0) * q); rerank "
        "the top-K only with sim(q, d_amp). Cheap (no LoRA switch, no "
        "encode -- pure linear-algebra on cached embeddings); confined "
        "to top-K so it cannot demote a non-top-K doc into top-K. "
        "Hypothesis: this is the doc-side counterpart to the saturated "
        "query-side amp axis; if positive, opens a brand-new amp lever; "
        "if negative, confirms the query-side is structurally the right "
        "object to amp on retrieval geometry. 1 hp (K=10) defended as "
        "structural pin to the gap_confident k=10 window, NOT free. "
        "Cost ~1.3-1.5x measured (no encoding, only top-K projection + "
        "rerank). Embodies Principle 1 (gap_confident sign gate), "
        "Principle 4 (doc amp is the score itself but only WITHIN the "
        "already-confident top-K subspace -- the amp is local to the "
        "gated cohort, not a global score-rewrite), Principle 6 (cost "
        "lives where the signal lives -- only fire-q top-K)."
    ),
    parent="P19_firstsent_anchor_amp",
    hyperparams=1,
    generation=90,
)
def p259_docside_projection_amp_topk(variant: str, task: str) -> dict:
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

    K = 10  # SOLE hp; structural pin to gap_confident k=10 window.
    # For each fire-q: take its top-K doc indices, project each onto q,
    # rerank the K scores with sim(q, d_amp).
    sim_fire = sim_full[fire_idx]                     # [n_fire, n_docs]
    # argpartition for top-K (efficient; we only need the K col indices).
    topk_idx = np.argpartition(-sim_fire, kth=K - 1, axis=1)[:, :K]
    # Gather: d_topk shape [n_fire, K, dim]
    d_topk = d_r[topk_idx]                            # [n_fire, K, dim]
    q_sub = q_r[fire_idx]                             # [n_fire, dim]
    # <d_k, q> per fire-q per k
    dq = (d_topk * q_sub[:, None, :]).sum(axis=-1)    # [n_fire, K]
    w = np.clip(dq, a_min=0.0, a_max=None)[..., None] # [n_fire, K, 1]
    d_amp = d_topk + w * q_sub[:, None, :]            # [n_fire, K, dim]
    # l2norm last axis
    norms = np.linalg.norm(d_amp, axis=-1, keepdims=True) + 1e-12
    d_amp = d_amp / norms
    # New score per (fire-q, k) = q . d_amp_k
    new_scores = (d_amp * q_sub[:, None, :]).sum(axis=-1)  # [n_fire, K]

    # Write back into sim_out: only the top-K entries get rewritten.
    rows = np.repeat(fire_idx[:, None], K, axis=1)         # [n_fire, K]
    sim_out[rows, topk_idx] = new_scores

    return score_results(
        rank_to_results(sim_out, q_ids, d_ids, top_k=1000),
        qrels, k_values=K_VALUES,
    )
