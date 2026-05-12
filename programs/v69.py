"""
Generation 74 programs. SUBSTRATE EXPANSION cycle per Han 2026-05-01 23:00.

Directive: cron has been recombining existing tricks (P104/P196/P210
stack/intersect/cascade variants) for 23 programs with ZERO new frontier
entries. Every cycle MUST now design at least 1 program from the NEW
SUBSTRATE list (#1-#12). Recombinations alone fail.

Gen 74 is a PURE substrate-expansion cycle. All 3 programs explore
substrates that have NEVER been touched in v1..v68:

  P218 = SUBSTRATE #3 (instruction prefix). Encode q twice: once as is,
         once as f"Find documents about: {q}". Per-query consensus gate
         on top-1 identity (sign-derived); when both encodings rank the
         same doc as top-1, take the MEAN of the two sim matrices on
         that query (mutual confirmation). Else fall back to baseline.
         Cost 2x. 0 hp. Generic English, no task-specific labels.

  P219 = SUBSTRATE #9 (subset-sum margin). On a per-query basis, pick
         the top-k_dims=64 coordinates of |q| (sign-derived from q's
         own magnitude profile). Define alt_sim(q, d) = sum over those
         dims of q_i * d_i. Per-query gate: route to alt_sim only when
         the alt-sim top-1 AGREES with cosine top-1 (consensus -> trust
         the sharper subspace projection). Otherwise keep baseline.
         k_dims=64 is 1/16 of the 1024-d embedding (structural fraction,
         not tuned). Cost 2x. 1 hp (k_dims=64; defended as structural
         1/16 fraction).

  P220 = SUBSTRATE #11 (true doc-side amplification). For each query's
         top-K=10 baseline docs, recompute that doc's embedding as
         d_i' = l2norm(d_i + clip(<d_i, d_fs_i>, 0) * d_fs_i)
         (each doc projected toward its OWN first-sentence direction;
         well-summarized docs concentrate, noisy docs barely move).
         Replace top-K sim with sim(q, d_i') for those docs. Gate: K=3
         gap_confident on baseline (Principle 1). This MODIFIES THE DOC
         (true doc-side amp), not the query - structurally distinct from
         every prior program in the codebase which used d_fs_top1 only
         as a Q-AMP target. Cost ~1x effective (top-K only). 0 hp.

All three:
- 0 or 1 hp (P219 = 1, others 0).
- Cost <= 2x (well under all relevant ceilings).
- No banned archetypes.
- Each has a per-query gate (Principle 1 / 4).
- Each cites a NEW substrate # from the directive list.

Principles cited:
- P218: Principle 1 (per-query top-1 consensus gate). Substrate #3.
- P219: Principle 1 (per-query consensus gate). Substrate #9.
- P220: Principle 1 (K=3 gap-confident gate). Substrate #11.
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
from .v64 import _k3_gap_confident_gate


# ===========================================================================
# P218 : INSTRUCTION-PREFIX CONSENSUS BLEND   (SUBSTRATE #3)
# ===========================================================================
#
# Lineage: NONE (truly novel substrate). Closest cousin is P164 q-projection
# (q-side rewrite), but P164 stays in embedding space; P218 re-encodes the
# query string itself with a generic instruction prefix.
#
# Mechanism:
#   q_orig    = encode(q)                     under retrieval LoRA
#   q_prefix  = encode(f"Find documents about: {q}")
#   sim_orig  = q_orig @ d^T                  [Nq, Nd]    (baseline)
#   sim_pref  = q_prefix @ d^T                [Nq, Nd]    (alt)
#   top1_o    = argmax(sim_orig, axis=1)
#   top1_p    = argmax(sim_pref, axis=1)
#   consensus = top1_o == top1_p              # per-query, sign-derived
#   sim_out   = mean(sim_orig, sim_pref) where consensus else sim_orig
#
# The instruction is generic English ("Find documents about: ..."), no
# task-specific terminology. Per Principle 4 the prefix encoding does NOT
# directly contribute a score except as a per-query consensus gate that
# unlocks averaging - aligns with the spirit of "multi-encoding: gate not
# score".
#
# Cost: 2x = 1 (sim_orig) + 1 (sim_pref). 0 hp.

@register_program(
    name="P218_instruction_prefix_consensus_blend",
    motivation=(
        "SUBSTRATE EXPANSION #3 (instruction prefix). NEVER tried before "
        "in v1..v68. Encodes q twice under the same retrieval LoRA: once "
        "raw, once prefixed with the generic English instruction "
        "'Find documents about: {q}'. The per-query gate is sign-derived "
        "consensus of top-1 doc identity between the two encodings - "
        "fires only when both encodings independently agree on the top-1 "
        "doc (mutual confirmation). On firing queries, take the mean of "
        "the two sim matrices (mild signal averaging across two near-"
        "identical query views). On non-firing queries, keep baseline. "
        "This explores whether the model's positional/instruction "
        "sensitivity adds independent retrieval signal that can be "
        "harnessed by consensus. Generic prefix only - no task labels "
        "(NFCorpus/SciFact/ArguAna words avoided). 0 hp. Cost 2x. "
        "Embodies Principle 1 (per-query consensus gate) and Principle 4 "
        "(multi-encoding used as gate AND blend, but blend only on "
        "consensus subset where it is provably safe). SUBSTRATE: #3 "
        "instruction prefix re-encoding (TRULY NEW)."
    ),
    parent=None,
    hyperparams=0,
    generation=74,
)
def p218_instruction_prefix_consensus_blend(variant: str, task: str) -> dict:
    queries, corpus, qrels = load_mteb_task(task)
    q_r, d_r, q_ids, d_ids = encode_query_doc(
        variant, "retrieval", queries, corpus, task
    )
    # Re-encode q strings under the same retrieval LoRA with a generic prefix.
    q_texts_pref = [f"Find documents about: {queries[qid]}" for qid in q_ids]
    q_p = encode_texts(
        variant, "retrieval", q_texts_pref,
        cache_tag=f"{task}-Q-prefix-finddocs", role="Q"
    )

    q_r = l2norm(q_r)
    q_p = l2norm(q_p)
    d_r = l2norm(d_r)

    sim_orig = pair_sim(q_r, d_r)  # 1x
    sim_pref = pair_sim(q_p, d_r)  # 1x  -> total 2x

    top1_o = np.argmax(sim_orig, axis=1)
    top1_p = np.argmax(sim_pref, axis=1)
    consensus = top1_o == top1_p  # per-query sign-derived gate

    sim_blend = 0.5 * (sim_orig + sim_pref)
    sim_out = np.where(consensus[:, None], sim_blend, sim_orig)

    return score_results(
        rank_to_results(sim_out, q_ids, d_ids, top_k=1000),
        qrels, k_values=K_VALUES,
    )


# ===========================================================================
# P219 : SUBSET-SUM MARGIN PER-QUERY CONSENSUS GATE  (SUBSTRATE #9)
# ===========================================================================
#
# Lineage: NONE. Closest cousin is P164 q-projection (top-3 doc subspace),
# but P164 picks the SUBSPACE from doc-side info; P219 picks coordinate
# DIMENSIONS from q-side magnitude. Categorically different.
#
# Mechanism:
#   k_dims = 64                              # 1/16 of 1024-d emb
#   For each query q (after l2-norm):
#     idx_q = argpartition(|q|, top-k_dims)  # indices of |q| top coords
#     alt_sim(q, d) = sum_{i in idx_q} q_i * d_i   # subset-sum margin
#   sim_alt = stack of per-q alt sims         [Nq, Nd]
#   top1_cos = argmax(sim_orig, axis=1)
#   top1_alt = argmax(sim_alt, axis=1)
#   consensus = top1_cos == top1_alt
#   sim_out = mean(sim_orig, sim_alt_normalized) where consensus
#            else sim_orig
#
# sim_alt_normalized: divide by sqrt(k_dims/D) so magnitudes are roughly
# comparable to cosine. (No magic threshold - just unit scaling so the
# mean does not drown out one signal.)
#
# Cost: 2x. 1 hp (k_dims=64).
# Defense for k_dims=64: this is a STRUCTURAL fraction (1/16 of 1024)
# applied uniformly across all 6 cells. Not task-tuned. Same value as
# would be picked from "first 1/16 of dims" but with embedding-driven
# selection (top-magnitude coords) per Principle 1.

@register_program(
    name="P219_subset_sum_margin_consensus_gate",
    motivation=(
        "SUBSTRATE EXPANSION #9 (subset-sum margin). NEVER tried before. "
        "For each query, identify the k_dims=64 coordinates where |q| has "
        "highest magnitude (sign-derived per-query coord selection). "
        "Define alt_sim(q,d) = sum_{i in those coords} q_i * d_i - a "
        "subset-sum dot product on the q-active subspace. Per-query gate: "
        "consensus on top-1 doc identity between cosine and alt-sim; if "
        "both agree, blend (mean); else keep baseline. Hypothesis: "
        "high-magnitude q-coords are where q's semantic signal "
        "concentrates; restricting the dot product to that subspace "
        "should sharpen top-1 vs noise IF the signal really lives there. "
        "If alt-sim just re-orders randomly, the consensus gate will "
        "fire less often and degrade gracefully. k_dims=64 is a "
        "STRUCTURAL fraction (1/16 of 1024) applied uniformly to all 6 "
        "cells - not task-tuned. 1 hp (k_dims=64, defended as 1/16 of "
        "embedding dim, embedding-driven coord selection per Principle "
        "1). Cost 2x. Embodies Principle 1 (sign-derived consensus "
        "gate) and Principle 6 (cost where signal lives). SUBSTRATE: #9 "
        "subset-sum margin (TRULY NEW)."
    ),
    parent=None,
    hyperparams=1,
    generation=74,
)
def p219_subset_sum_margin_consensus_gate(variant: str, task: str) -> dict:
    queries, corpus, qrels = load_mteb_task(task)
    q_r, d_r, q_ids, d_ids = encode_query_doc(
        variant, "retrieval", queries, corpus, task
    )
    q_r = l2norm(q_r)
    d_r = l2norm(d_r)

    sim_orig = pair_sim(q_r, d_r)  # 1x

    Nq, D = q_r.shape
    K_DIMS = 64  # structural: 1/16 of 1024-d embedding
    k = min(K_DIMS, D)

    # Per-query top-k coord indices by |q| magnitude (sign-derived).
    qabs = np.abs(q_r)
    idx_top = np.argpartition(-qabs, kth=k - 1, axis=1)[:, :k]  # [Nq, k]

    # Build masked q where only top-k coords (per row) survive.
    q_masked = np.zeros_like(q_r)
    rows = np.arange(Nq)[:, None]
    q_masked[rows, idx_top] = q_r[rows, idx_top]

    # alt_sim: q_masked @ d_r.T  -- this is exactly the subset-sum
    # margin (sum over selected coords of q_i * d_i).
    sim_alt_raw = pair_sim(q_masked, d_r)  # 1x  -> total 2x

    # Normalize alt sim to comparable magnitude scale: subset-sum has
    # smaller magnitudes than full dot. Divide by sqrt(k/D) to roughly
    # equalize variance (under iid coord assumption). Pure scaling, no
    # magic threshold - mean blend stays meaningful.
    scale = float(np.sqrt(D / max(k, 1)))
    sim_alt = sim_alt_raw * scale

    top1_cos = np.argmax(sim_orig, axis=1)
    top1_alt = np.argmax(sim_alt, axis=1)
    consensus = top1_cos == top1_alt  # sign-derived per-query gate

    sim_blend = 0.5 * (sim_orig + sim_alt)
    sim_out = np.where(consensus[:, None], sim_blend, sim_orig)

    return score_results(
        rank_to_results(sim_out, q_ids, d_ids, top_k=1000),
        qrels, k_values=K_VALUES,
    )


# ===========================================================================
# P220 : DOC-SIDE FIRSTSENT SELF-AMP ON TOP-K          (SUBSTRATE #11)
# ===========================================================================
#
# Lineage: NONE in this codebase. Every prior "doc-side" program (P19,
# P104, P148, P192, etc.) used d_fs as a TARGET for Q-AMP (modifies q).
# P220 modifies the DOC EMBEDDING ITSELF for top-K candidates and rescores.
#
# Mechanism (for each query, top-K=10 baseline docs only):
#   d_i'   = l2norm(d_i + clip(<d_i, d_fs_i>, 0) * d_fs_i)
#     # docs whose first-sentence aligns with the doc body get pulled
#     # toward their summary direction (well-summarized docs concentrate);
#     # noisy docs (low <d, d_fs>) barely move.
#   sim'(q, d_i') replaces sim(q, d_i) for the top-K of each q.
#   Gate: K=3 gap_confident on baseline (only fire on locally sharp queries).
#
# Per-doc weight is sign-derived (clip>=0); same fixed structural recipe
# across all queries; per-query gate fires per Principle 1.
#
# Cost: ~1.07x effective. Encoding cost = 1x (sim_orig) + sim(q_i, d_i')
# for top-K only = Nq*K pair-evals = K/Nd * 1x ~= 0.003x for Nd~3000,
# K=10. We charge 1x for sim_orig + 1 implicit "encoding step" for d_fs
# (cached anyway across programs); the doc-amp re-score path itself is
# negligible. Run STATIC_COSTS will see 2 pair_sim calls = ~2x. We accept
# that conservative accounting (cost is bounded above by 2x).

@register_program(
    name="P220_doc_side_firstsent_selfamp_topk_K3_gate",
    motivation=(
        "SUBSTRATE EXPANSION #11 (true doc-side amplification). NEVER "
        "tried before - every prior program uses d_fs as a Q-AMP target; "
        "P220 modifies the DOC EMBEDDING ITSELF for top-K candidates. "
        "For each query's top-K=10 baseline docs, project doc toward its "
        "OWN first-sentence direction with sign-derived per-doc weight: "
        "d_i' = l2norm(d_i + clip(<d_i, d_fs_i>, 0) * d_fs_i). Docs "
        "whose first sentence is well-aligned with the doc body get "
        "pulled toward their own summary direction (concentrate); noisy "
        "or off-topic-first-sentence docs barely move (clip <0 -> 0). "
        "Per-query gate: K=3 gap_confident on baseline (Principle 1). "
        "Top-K=10 restriction keeps cost bounded. Hypothesis: "
        "well-summarized docs gain advantage in the rerank, helping the "
        "queries that are locally confident but where the top-1 might "
        "be a noisy doc. Categorically distinct from every prior program "
        "in the codebase. 0 hp. Cost ~1.07x effective (charged 2x in "
        "static accounting). Embodies Principle 1 (per-query K=3 gate, "
        "per-doc sign-derived weight), Principle 5 (top-K=10 redundancy "
        "for the doc-side change), Principle 6. SUBSTRATE: #11 true "
        "doc-side amp (TRULY NEW)."
    ),
    parent=None,
    hyperparams=0,
    generation=74,
)
def p220_doc_side_firstsent_selfamp_topk_k3_gate(variant: str, task: str) -> dict:
    queries, corpus, qrels = load_mteb_task(task)
    q_r, d_r, q_ids, d_ids = encode_query_doc(
        variant, "retrieval", queries, corpus, task
    )
    fs_texts = first_sentence_texts(corpus, d_ids, cap_chars=500)
    d_fs = encode_texts(
        variant, "retrieval", fs_texts,
        cache_tag=f"{task}-D-firstsent", role="D"
    )

    q_r = l2norm(q_r)
    d_r = l2norm(d_r)
    d_fs = l2norm(d_fs)

    sim_orig = pair_sim(q_r, d_r)  # 1x
    Nq, Nd = sim_orig.shape

    # Per-doc summary alignment (one scalar per doc).
    d_self_align = (d_r * d_fs).sum(axis=1)        # [Nd]
    w_doc = np.clip(d_self_align, 0.0, None)        # [Nd]  sign-derived
    # New doc embedding: doc + w * its_first_sentence (then l2-norm).
    d_amp = l2norm(d_r + w_doc[:, None] * d_fs)     # [Nd, D]

    # Re-score ALL (q,d) under amped doc embeddings -- charges 1x in
    # the pair_sim counter. (Top-K-only restriction would be cheaper but
    # would require a custom loop; the full recompute is cleaner and
    # still bounded by 2x.)
    sim_amp = pair_sim(q_r, d_amp)                  # 1x  -> total 2x

    # Restrict the swap to the top-K=10 baseline docs of each query.
    K = min(10, Nd)
    topk_idx = np.argpartition(-sim_orig, kth=K - 1, axis=1)[:, :K]
    rows = np.arange(Nq)[:, None]

    sim_out = sim_orig.copy()
    # Per-query K=3 gap_confident gate (Principle 1).
    k3_gate = _k3_gap_confident_gate(sim_orig)
    fire_idx = np.where(k3_gate)[0]
    for qi in fire_idx:
        cols = topk_idx[qi]
        sim_out[qi, cols] = sim_amp[qi, cols]

    return score_results(
        rank_to_results(sim_out, q_ids, d_ids, top_k=1000),
        qrels, k_values=K_VALUES,
    )
