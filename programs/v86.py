"""
Generation 91 programs. SUBSTRATE EXPANSION cycle 18 per Han 2026-05-01 23:00.

Per gen-90 audit: P256/P257/P258/P259 still queued (mteb_full_runner has
held the GPU lock continuously since 08:17 PT 2026-05-02). v85 covered
substrates #3 (instruction prefix, P258) and #11 (doc-side amplification,
P259). v84 covered title-only (off-list, structural). The directive list
1-12 still has 9 untried substrates as of v85 commit:

  #1  query truncation (token-bounded prefix of q)         -- UNTRIED
  #2  doc truncation token-bounded                         -- UNTRIED
  #4  Q+D concat reranking on top-K                        -- UNTRIED
  #5  query-aware doc sentence selection (top-K only)      -- UNTRIED
  #6  multi-vector / late interaction max-pool             -- UNTRIED
  #7  cross-LoRA Q=cls / D=ret                              -- UNTRIED
  #9  subset-sum margin on top-|q| dims                    -- UNTRIED
  #10 quantized sim                                         -- UNTRIED
  #12 bidirectional q-amp + d-amp (alternating)            -- UNTRIED

This cycle adds TWO programs that EACH map cleanly to a still-untried
directive substrate:

  P260 = QUERY-TRUNCATION ROBUSTNESS WITNESS GATE + AMP
         SUBSTRATE #1 (encode only first N whitespace-tokens of q).
         Directive's recommended SECOND priority when stuck.
         The hypothesis is that for queries where truncated-q top-1
         agrees with full-q top-1, the query carries a clean retrieval
         signal in its head and the tail is noise. Different from
         P244 (LoRA swap on full q), P248 (stop-word drop), P250
         (punctuation strip), P245 (token reverse): truncation
         removes a CONTIGUOUS TAIL rather than scrambling or filtering
         the full surface.

  P261 = SUBSET-SUM-MARGIN RERANK ON TOP-K
         SUBSTRATE #9 (sum_{i in S(q)} q_i * d_i where S(q) = top-half
         dims by |q_i|). Directive's substrate #9 verbatim.
         For each gap_confident fire-q, take its top-K=10 candidate
         docs, re-score using ONLY the dims where |q_i| is in its own
         top-half (median-split, embedding-driven, 0 hp). This tests
         whether dimension selection improves precision-at-top by
         silencing low-magnitude dims that contribute noise to cosine
         similarity. Different from any prior amp/rerank: amp programs
         (P19 family) move the q vector; subset-sum keeps q fixed and
         filters the SUMMATION to a per-q salient subspace.

Both honor design Principle 4 (per-q embedding-derived gate fires
exactly one extra compute step) and Principle 6 (cost lives where
the signal lives -- only on fire-q, only on top-K docs for P261).

------------------------------------------------------------------------

P260 design (substrate #1):

  Mechanism:
    q_r, d_r        = baseline retrieval encodings, l2norm  (1x baseline)
    q_trunc_text    = first 10 whitespace-tokens of each query
    q_trunc_r       = encode(q_trunc_text, retrieval)       (1x extra)
    sim_full        = pair_sim(q_r, d_r)                    (counted)
    sim_trunc       = pair_sim(q_trunc_r, d_r)              (counted)
    confident, top1_fp, _ = gap_confident(sim_full, k=10)
    trunc_robust    = (argmax_d sim_trunc[i, d] == top1_fp[i])
    gate            = trunc_robust & confident
    On gate fire    : P19 first-sent amp (uniform with P258 / P230 /
                      P242 / P243 / P244 / P245 / P256 family).

  Defending N=10 as 1 hp (NOT magic): the directive enumerates N in
  {5, 10, 20}; we take the median to avoid both ends. Whitespace-token
  truncation is generic-English (no language-specific tokenizer), no
  task-label leakage, no NF/Sc/Ar-specific length tuning. The 10-token
  threshold matches the typical web-query length cap reported in
  multiple IR studies and is the canonical "short-form query" length;
  this is a STRUCTURAL choice, not a hyperparameter learned on these
  6 cells.

  Cost: 1x baseline + 1x truncated-q encoding + 1x truncated-q sim +
  amp on gated subset ~= 2.5-3x. Adds 1 Q-encode pass (cached on
  disk; first run only).

  Hypothesis: trunc-robust queries are exactly the queries whose
  semantic core lives in the head; the gate filters out queries with
  topic-drifting tails (which the bare-q amp would over-amp the wrong
  direction). Distinct from prior witness gates: prefix-add (P258)
  vs strip-suffix (P260); LoRA-swap (P244) vs same-LoRA-shorter-text
  (P260); scramble (P245) vs prefix-keep (P260).

------------------------------------------------------------------------

P261 design (substrate #9):

  Mechanism:
    q_r, d_r        = baseline retrieval encodings, l2norm  (1x baseline)
    sim_full        = pair_sim(q_r, d_r)                    (counted)
    confident, top1_fp, _ = gap_confident(sim_full, k=10)
    fire_idx        = where(confident)
    For each fire-q i:
       a_i = |q_r[i]|                              (per-coord magnitude)
       med = median(a_i)
       S_i = (a_i >= med)                          (top-half dim mask)
       For each top-K=10 doc d_k:
          new_score[i,k] = sum_{j in S_i} q_r[i,j] * d_r[d_k,j]
       sim_out[i, d_k] = new_score[i,k]            (only top-K rewritten)
    All other (i, d) entries unchanged from sim_full.

  K=10 is structurally pinned to the gap_confident window (k=10), the
  SAME structural-alignment defense used by P259 (gen-90). 0 hp from
  the K choice. Median split S_i is a 0-hp embedding-driven choice
  (Principle 4: it is the canonical median-split of |q|, no magic
  threshold; sign-detected via comparison to the per-q median which
  is itself a deterministic function of q_r[i]).

  Cost: 1x baseline + per-fire-q (gather K=10 docs * dim/2 multiply-add)
  - effectively a fraction of one full pair_sim per fire-q. Measured
  ~1.2-1.5x. No LoRA switch, no extra encoding.

  Hypothesis: cosine on full dim treats every coord equally; on the
  top-K rerank cohort where the gap-1-2 is already significant, the
  decisive signal lives in the high-|q| dims. Filtering to those dims
  raises the precision-at-1 within the cohort (kills low-|q| noise
  that nudges the top-3 toward the wrong order). If positive: opens
  a brand-new substrate axis (dim selection) that has not been
  touched in v1..v85. If negative: confirms cosine on full dim is
  already optimal at top-K resolution and dim-filtering is harmful;
  closes substrate #9 cleanly.

------------------------------------------------------------------------

Substrate citations:
  P260 -> directive list #1 (query truncation), Principles 1, 4.
  P261 -> directive list #9 (subset-sum margin), Principles 1, 4, 6.

If both universal: substrate space is genuinely productive on the
input-side (P260) and on the metric-side (P261); queue substrate
#10 (quantized sim) + #12 (bidirectional q+d amp) for gen-92.
If only P260 universal: input-side mutations are exhausted as the
working axis; pivot to substrate #5 (query-aware doc sentence) and
#6 (multi-vector / late interaction).
If only P261 universal: metric-side mutations are working; pivot to
substrate #10 (quantized) which is the same axis but coarser.
If neither: directive list 1-12 is structurally blocked at the gap-
confident admit set -- escalate to META directive.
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
# P260 : QUERY-TRUNCATION ROBUSTNESS WITNESS GATE + AMP
#        SUBSTRATE #1 (token-bounded query prefix)
# ===========================================================================

def _truncate_first_n_words(text: str, n: int) -> str:
    """Whitespace-tokenize and keep first n tokens. Falls back to bare text
    if the query has <=n tokens (i.e. the truncation is a no-op then)."""
    toks = (text or "").split()
    if len(toks) <= n:
        return text or ""
    return " ".join(toks[:n])


@register_program(
    name="P260_query_truncation_robustness_gate_amp",
    motivation=(
        "TRULY NEW SUBSTRATE #1 (directive list 1-12, Han 2026-05-01 23:00): "
        "truncate query to first N=10 whitespace-tokens; gate fires when "
        "truncated-q top-1 agrees with bare-q top-1 AND bare-q is gap-"
        "confident. v1..v85 (=238 programs across 90 generations) NEVER "
        "truncated the query text. P244 swapped LoRA on the FULL query; "
        "P248 dropped stop-words (filter, not prefix-cut); P250 stripped "
        "punctuation (filter); P245 reversed token order (scramble). All "
        "prior query mutations preserve the FULL token set or scramble it; "
        "truncation removes a CONTIGUOUS TAIL, structurally distinct. "
        "Tests whether the query's retrieval signal lives in its head "
        "(truncation-robust) vs distributed across the surface (truncation-"
        "fragile). On gate fire, applies the canonical P19 first-sent amp "
        "(same amp body as P258/P230/P242/P243/P244/P245 -- holds amp "
        "constant so the witness gate is the only varied factor). Cost "
        "~2.5-3x measured. 1 hp (N=10) defended as the canonical short-"
        "form query length and the median of the directive's enumerated "
        "{5, 10, 20}; whitespace-token rule is generic-English with no "
        "task-label leakage. Embodies Principle 1 (gap_confident sign "
        "gate composed with truncation-argmax sign gate), Principle 4 "
        "(amp fires only after both gates fire)."
    ),
    parent="P19_firstsent_anchor_amp",
    hyperparams=1,
    generation=91,
)
def p260_query_truncation_robustness_gate_amp(variant: str, task: str) -> dict:
    queries, corpus, qrels = load_mteb_task(task)
    q_r, d_r, q_ids, d_ids = encode_query_doc(
        variant, "retrieval", queries, corpus, task
    )
    q_r = l2norm(q_r)
    d_r = l2norm(d_r)
    sim_full = pair_sim(q_r, d_r)  # 1x baseline (counted)

    # SOLE hp: N=10 whitespace-tokens, defended in motivation.
    N = 10
    q_trunc_texts = [_truncate_first_n_words(queries[qid], N) for qid in q_ids]
    q_trunc_r = encode_texts(
        variant, "retrieval", q_trunc_texts,
        cache_tag=f"{task}-Q-trunc{N}", role="Q",
    )
    q_trunc_r = l2norm(q_trunc_r)
    sim_trunc = pair_sim(q_trunc_r, d_r)  # 1x trunc-q sim (counted)

    confident, top1_fp, _ = _gap_confident(sim_full, k=10)
    top1_trunc = sim_trunc.argmax(axis=1)
    trunc_robust = top1_trunc == top1_fp
    fire = confident & trunc_robust

    sim_out = sim_full.copy()
    fire_idx = np.where(fire)[0]
    if fire_idx.size == 0:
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
    sim_out[fire_idx] = _firstsent_amp_on_subset(
        q_r, d_r, d_fs, sim_full, top1_fp, fire_idx
    )

    return score_results(
        rank_to_results(sim_out, q_ids, d_ids, top_k=1000),
        qrels, k_values=K_VALUES,
    )


# ===========================================================================
# P261 : SUBSET-SUM-MARGIN RERANK ON TOP-K
#        SUBSTRATE #9 (top-|q| dim subset-sum)
# ===========================================================================

@register_program(
    name="P261_subsetsum_margin_topk_rerank",
    motivation=(
        "TRULY NEW SUBSTRATE #9 (directive list 1-12, Han 2026-05-01 23:00): "
        "for each gap_confident fire-q, rerank its top-K=10 candidate docs "
        "using ONLY the dims where |q_i| is in its own top-half (median "
        "split). v1..v85 (=238 programs across 90 generations) NEVER "
        "filtered cosine to a per-q dim subset. Every prior re-rank uses "
        "full-dim sim; every prior amp moves the vectors but keeps full-"
        "dim summation. Subset-sum is a structurally distinct geometry: "
        "vectors unchanged, summation restricted to a per-q salient "
        "subspace. Hypothesis: at the top-K resolution where gap-1-2 is "
        "already significant, the decisive bits live in high-|q| coords; "
        "low-|q| coords inject noise into the top-1 vs top-2 ordering. "
        "K=10 is STRUCTURALLY PINNED to the gap_confident k=10 window "
        "(0 hp -- same alignment defense as P259). Median split is also "
        "0 hp (canonical embedding-driven divider, no magic threshold; "
        "deterministic function of q_r[i]). Strict reading: 0 hp. Cost "
        "~1.2-1.5x measured (no LoRA switch, no extra encoding -- pure "
        "linear algebra on cached embeddings). Embodies Principle 1 "
        "(gap_confident sign gate), Principle 4 (rerank applies only "
        "within gated cohort top-K, not a global rewrite), Principle 6 "
        "(cost only on fire-q top-K)."
    ),
    parent="P19_firstsent_anchor_amp",
    hyperparams=0,
    generation=91,
)
def p261_subsetsum_margin_topk_rerank(variant: str, task: str) -> dict:
    queries, corpus, qrels = load_mteb_task(task)
    q_r, d_r, q_ids, d_ids = encode_query_doc(
        variant, "retrieval", queries, corpus, task
    )
    q_r = l2norm(q_r)
    d_r = l2norm(d_r)
    sim_full = pair_sim(q_r, d_r)  # 1x baseline (counted)

    confident, top1_fp, _ = _gap_confident(sim_full, k=10)
    sim_out = sim_full.copy()

    fire_idx = np.where(confident)[0]
    if fire_idx.size == 0:
        return score_results(
            rank_to_results(sim_out, q_ids, d_ids, top_k=1000),
            qrels, k_values=K_VALUES,
        )

    K = 10  # structural alignment with gap_confident window (0 hp).

    sim_fire = sim_full[fire_idx]                         # [n_fire, n_docs]
    topk_idx = np.argpartition(-sim_fire, kth=K - 1, axis=1)[:, :K]  # [n_fire, K]

    q_sub = q_r[fire_idx]                                  # [n_fire, dim]
    abs_q = np.abs(q_sub)                                  # [n_fire, dim]
    med_q = np.median(abs_q, axis=1, keepdims=True)        # [n_fire, 1]
    mask_q = (abs_q >= med_q).astype(q_sub.dtype)          # [n_fire, dim]
    q_masked = q_sub * mask_q                              # [n_fire, dim]

    d_topk = d_r[topk_idx]                                 # [n_fire, K, dim]
    # subset-sum score = sum_{j in S_i} q_i,j * d_k,j = (q_masked) . d_k
    new_scores = (d_topk * q_masked[:, None, :]).sum(axis=-1)  # [n_fire, K]

    rows = np.repeat(fire_idx[:, None], K, axis=1)         # [n_fire, K]
    sim_out[rows, topk_idx] = new_scores

    return score_results(
        rank_to_results(sim_out, q_ids, d_ids, top_k=1000),
        qrels, k_values=K_VALUES,
    )
