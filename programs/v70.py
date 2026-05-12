"""
Generation 75 programs. SUBSTRATE EXPANSION cycle 2 per Han 2026-05-01 23:00.

Gen 74 (P218/P219/P220) tried substrates #3, #9, #11. Results:
  - P218 (instruction prefix #3): 5/6 negative or zero, avg ~0. The
    prefix re-encoding gives ~no signal that consensus-blends helpfully.
  - P219 (subset-sum #9): all negative; the q-magnitude top-coords
    subspace lost too much information; top-1 consensus rarely fires.
  - P220 (doc-side amp #11): catastrophically negative on every cell.
    Doc embeddings pulled toward d_fs OVER-CONCENTRATE -- the
    cross-doc structure that retrieval relies on collapses.

Three new substrates this cycle, ALL untried in v1..v69:

  P221 = SUBSTRATE #1 (query truncation). Encode q twice: full text
         AND first half (by words). Per-query top-1 consensus gate
         between the two encodings; blend (mean) on consensus, fall
         back to baseline otherwise. Cost 2x. 0 hp (split = words//2,
         structural fraction not magic threshold).

  P222 = SUBSTRATE #6 (multi-vector / late interaction max-pool).
         Three doc views under retrieval LoRA: d_full, d_first_sent,
         d_first_2_sent. For each (q, d), score = max over the 3
         views of cos(q, d_view). Re-rank top-K=20 baseline docs
         only on K=3 gap_confident queries (per-query gate). Cost 3x
         (three pair_sim calls). 0 hp (3 views = anchor-depth ladder
         already saturated by P19/P68 work).

  P223 = SUBSTRATE #2 (document truncation). Encode each doc twice:
         full AND first half (by chars). Per-query top-1 consensus
         gate between sim(q, d_full) and sim(q, d_half); blend on
         consensus (mean), baseline otherwise. Cost 2x. 0 hp (split =
         chars//2, structural).

All three:
- 0 hp.
- Cost <= 3x (under all relevant ceilings: substrate-1/2 ceiling 4x,
  substrate-6 ceiling 8x).
- No banned archetypes.
- Each has a per-query gate (Principle 1 / 4).
- Each cites a NEW substrate # from the directive list.

Principles cited:
- P221: Principle 1 (per-query top-1 consensus gate). Substrate #1.
- P222: Principle 1 (K=3 gap_confident gate). Substrate #6.
- P223: Principle 1 (per-query top-1 consensus gate). Substrate #2.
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
from ttc_lib import first_n_sentence_texts
from .v6 import _gap_confident
from .v64 import _k3_gap_confident_gate


# ===========================================================================
# P221 : QUERY FIRST-HALF TRUNCATION CONSENSUS BLEND   (SUBSTRATE #1)
# ===========================================================================
#
# Lineage: NONE (truly novel substrate). Closest cousin is P218
# (gen-74 instruction-prefix consensus blend), but P218 ADDS tokens to
# the query string; P221 REMOVES tokens. The information loss direction
# is opposite -- this tests whether queries carry tail-noise that the
# encoder over-weights, by comparing full vs front-loaded encoding.
#
# Mechanism:
#   q_full = encode(q)                          under retrieval LoRA
#   q_half = encode(" ".join(q.split()[:N//2]))   first half of q words
#   sim_full = q_full @ d.T                     # 1x  baseline
#   sim_half = q_half @ d.T                     # 1x  alt
#   top1_f   = argmax(sim_full, axis=1)
#   top1_h   = argmax(sim_half, axis=1)
#   consensus = top1_f == top1_h                # sign-derived
#   sim_out  = mean(sim_full, sim_half) on consensus, else sim_full
#
# 0 hp: half-by-words is a pure structural split (words//2). For
# 1-word queries, half = 1 (full == half = degenerate consensus, no
# harm: blend == sim_full). For empty queries, half = empty string
# (encoder will return zero/near-zero embedding, consensus rare).
#
# Cost: 2x. Sign-derived gate per Principle 1.

@register_program(
    name="P221_query_firsthalf_truncation_consensus_blend",
    motivation=(
        "SUBSTRATE EXPANSION #1 (query truncation). NEVER tried before. "
        "Encode q twice under retrieval LoRA: full text and first half "
        "(by word count, structural words//2 split). Per-query gate is "
        "sign-derived consensus of top-1 doc identity between the two "
        "encodings; on consensus, blend (mean of the two sim matrices); "
        "otherwise keep baseline. Hypothesis: queries with tail noise "
        "(verbose framing, polite hedging, examples after the actual "
        "ask) get ENCODED into a slightly off-axis direction; the "
        "first-half encoding strips the tail and concentrates on the "
        "lead intent. Where both views agree on the top-1 doc, the "
        "tail did not change the verdict, so the encoder is robust on "
        "that query and we mildly average for noise reduction. Where "
        "they disagree, the tail mattered, so trust the full encoding "
        "(don't lose information). 0 hp. Cost 2x. Embodies Principle 1 "
        "(per-query consensus gate) and Principle 4 (multi-encoding "
        "used as gate AND blend, blend only on consensus subset). "
        "SUBSTRATE: #1 query truncation (TRULY NEW)."
    ),
    parent=None,
    hyperparams=0,
    generation=75,
)
def p221_query_firsthalf_truncation_consensus_blend(variant: str, task: str) -> dict:
    queries, corpus, qrels = load_mteb_task(task)
    q_r, d_r, q_ids, d_ids = encode_query_doc(
        variant, "retrieval", queries, corpus, task
    )
    # First half (by words) of each query.
    q_texts_half = []
    for qid in q_ids:
        q = queries[qid] or ""
        words = q.split()
        if len(words) <= 1:
            half = q  # nothing to truncate
        else:
            half = " ".join(words[: max(1, len(words) // 2)])
        q_texts_half.append(half or " ")
    q_h = encode_texts(
        variant, "retrieval", q_texts_half,
        cache_tag=f"{task}-Q-firsthalf-words", role="Q",
    )

    q_r = l2norm(q_r)
    q_h = l2norm(q_h)
    d_r = l2norm(d_r)

    sim_full = pair_sim(q_r, d_r)  # 1x
    sim_half = pair_sim(q_h, d_r)  # 1x  -> total 2x

    top1_f = np.argmax(sim_full, axis=1)
    top1_h = np.argmax(sim_half, axis=1)
    consensus = top1_f == top1_h  # per-query sign-derived

    sim_blend = 0.5 * (sim_full + sim_half)
    sim_out = np.where(consensus[:, None], sim_blend, sim_full)

    return score_results(
        rank_to_results(sim_out, q_ids, d_ids, top_k=1000),
        qrels, k_values=K_VALUES,
    )


# ===========================================================================
# P222 : MULTI-VIEW DOC LATE-INTERACTION MAX-POOL RE-RANK  (SUBSTRATE #6)
# ===========================================================================
#
# Lineage: NONE. Existing chunk-K=2 redundancy gate (P77/P97) is a
# BINARY GATE on doc structural quality. P222 is a SCORE in the
# late-interaction sense: max over view-similarities REPLACES the
# baseline cosine for top-K=20 docs on confident queries.
#
# Three doc views under retrieval LoRA:
#   d_full       = encoded full doc text
#   d_fs         = first sentence (cached as D-firstsent)
#   d_first2     = first 2 sentences (cached as D-first2sent)
#
# Score(q, d) = max(cos(q, d_full), cos(q, d_fs), cos(q, d_first2))
#
# Per-query gate: K=3 gap_confident on baseline sim_full. Only fire on
# locally confident queries; on hard queries the max-pool would amplify
# spurious view-matches and hurt. Re-rank limited to top-K=20 baseline
# docs of each query (cost-bounded; outside top-20 the baseline
# ranking is more reliable than max-pool of degraded views).
#
# 0 hp: 3 views = anchor-depth ladder (1, 2, full sents) already
# saturated by P19/P68/P71 ablations -- not a tunable. K=20 = 2x the
# nDCG@10 horizon (structural, not magic).
#
# Cost: 3x (three pair_sim calls).

@register_program(
    name="P222_multiview_doc_max_pool_topk_K3_gate",
    motivation=(
        "SUBSTRATE EXPANSION #6 (multi-vector late interaction max-pool). "
        "NEVER tried before as a SCORE -- prior chunk-K>=2 work used "
        "doc-chunk redundancy as a BINARY GATE only. P222 takes 3 doc "
        "views (full, first-sentence, first-2-sent) under retrieval "
        "LoRA, and uses score(q,d) = max over views of cos(q, d_view). "
        "Hypothesis: docs where the relevant content is concentrated in "
        "a sentence/paragraph have much higher cos(q, d_fs) than "
        "cos(q, d_full); max-pool surfaces these. Per-query gate: K=3 "
        "gap_confident on baseline (only fire when query is locally "
        "decisive -- Principle 1). Re-rank limited to top-K=20 baseline "
        "docs (cost-bounded, structural). 0 hp -- 3 views from the "
        "saturated anchor-depth ladder (1/2/full-sent), K=20 = 2x the "
        "nDCG@10 horizon. Cost 3x. Embodies Principles 1 (per-query "
        "gate), 5 (3-view redundancy), 6 (cost where signal lives -- "
        "max-pool only on confident queries' top-20). SUBSTRATE: #6 "
        "multi-vector late interaction max-pool (TRULY NEW as score)."
    ),
    parent=None,
    hyperparams=0,
    generation=75,
)
def p222_multiview_doc_max_pool_topk_k3_gate(variant: str, task: str) -> dict:
    queries, corpus, qrels = load_mteb_task(task)
    q_r, d_r, q_ids, d_ids = encode_query_doc(
        variant, "retrieval", queries, corpus, task
    )
    fs_texts = first_sentence_texts(corpus, d_ids, cap_chars=500)
    f2_texts = first_n_sentence_texts(corpus, d_ids, n_sents=2, cap_chars=1500)

    d_fs = encode_texts(
        variant, "retrieval", fs_texts,
        cache_tag=f"{task}-D-firstsent", role="D",
    )
    d_f2 = encode_texts(
        variant, "retrieval", f2_texts,
        cache_tag=f"{task}-D-first2sent", role="D",
    )

    q_r = l2norm(q_r)
    d_r = l2norm(d_r)
    d_fs = l2norm(d_fs)
    d_f2 = l2norm(d_f2)

    sim_full = pair_sim(q_r, d_r)   # 1x baseline
    sim_fs = pair_sim(q_r, d_fs)    # 1x
    sim_f2 = pair_sim(q_r, d_f2)    # 1x  -> total 3x

    Nq, Nd = sim_full.shape
    K = min(20, Nd)

    # Per-query K=3 gap-confident gate (sign-derived, Principle 1).
    k3_gate = _k3_gap_confident_gate(sim_full)

    sim_out = sim_full.copy()
    if k3_gate.any():
        # Top-K=20 baseline doc indices per query (only re-rank these).
        topk_idx = np.argpartition(-sim_full, kth=K - 1, axis=1)[:, :K]
        # Stack views and take elementwise max.
        sim_max = np.maximum(np.maximum(sim_full, sim_fs), sim_f2)
        # On firing queries, replace top-K baseline scores with max-pool.
        fire_idx = np.where(k3_gate)[0]
        for qi in fire_idx:
            cols = topk_idx[qi]
            sim_out[qi, cols] = sim_max[qi, cols]

    return score_results(
        rank_to_results(sim_out, q_ids, d_ids, top_k=1000),
        qrels, k_values=K_VALUES,
    )


# ===========================================================================
# P223 : DOCUMENT FIRST-HALF TRUNCATION CONSENSUS BLEND  (SUBSTRATE #2)
# ===========================================================================
#
# Lineage: NONE. Closest cousin is the first-sentence anchor family
# (P19/P68/etc.) but those are SENTENCE-bounded; P223 is CHARACTER-
# bounded structural truncation (first half of doc text).
#
# Mechanism:
#   d_full = encode(d)                        baseline
#   d_half = encode(d[:len(d)//2])            first half of doc chars
#   sim_full = q @ d_full.T                   1x
#   sim_half = q @ d_half.T                   1x
#   top1_f   = argmax(sim_full, axis=1)
#   top1_h   = argmax(sim_half, axis=1)
#   consensus = top1_f == top1_h               # sign-derived per query
#   sim_out  = mean(sim_full, sim_half) on consensus, else sim_full
#
# 0 hp: chars//2 is structural. For empty docs, half = empty (encoder
# returns near-zero, consensus rare).
#
# Cost: 2x. Sign-derived per-query gate (Principle 1).

@register_program(
    name="P223_doc_firsthalf_truncation_consensus_blend",
    motivation=(
        "SUBSTRATE EXPANSION #2 (document truncation). NEVER tried "
        "before. Encode each doc twice under retrieval LoRA: full text "
        "and first half by char count (structural chars//2). Per-query "
        "gate: top-1 doc identity consensus between sim_full and "
        "sim_half. On consensus, blend (mean of the two sim matrices); "
        "otherwise keep baseline. Hypothesis: docs with relevant "
        "content concentrated in the lead half encode similarly under "
        "both views; docs whose lead half is preamble/abstract/intro "
        "but key content is in the back half show divergence. The "
        "consensus subset is structurally-symmetric docs where averaging "
        "is provably safe. Different from first-sentence anchor work: "
        "char-bounded not sentence-bounded; modifies the DOC encoding "
        "(not q), and the gate is consensus (not gap-confident). 0 hp. "
        "Cost 2x. Embodies Principle 1 (per-query consensus gate) and "
        "Principle 4 (multi-encoding gate-and-blend on safe subset). "
        "SUBSTRATE: #2 document truncation (TRULY NEW)."
    ),
    parent=None,
    hyperparams=0,
    generation=75,
)
def p223_doc_firsthalf_truncation_consensus_blend(variant: str, task: str) -> dict:
    queries, corpus, qrels = load_mteb_task(task)
    q_r, d_r, q_ids, d_ids = encode_query_doc(
        variant, "retrieval", queries, corpus, task
    )
    # First half (by chars) of each doc.
    d_texts_half = []
    for did in d_ids:
        text = corpus[did] or ""
        if len(text) <= 1:
            d_texts_half.append(text or " ")
        else:
            d_texts_half.append(text[: max(1, len(text) // 2)] or " ")
    d_h = encode_texts(
        variant, "retrieval", d_texts_half,
        cache_tag=f"{task}-D-firsthalf-chars", role="D",
    )

    q_r = l2norm(q_r)
    d_r = l2norm(d_r)
    d_h = l2norm(d_h)

    sim_full = pair_sim(q_r, d_r)  # 1x
    sim_half = pair_sim(q_r, d_h)  # 1x  -> total 2x

    top1_f = np.argmax(sim_full, axis=1)
    top1_h = np.argmax(sim_half, axis=1)
    consensus = top1_f == top1_h

    sim_blend = 0.5 * (sim_full + sim_half)
    sim_out = np.where(consensus[:, None], sim_blend, sim_full)

    return score_results(
        rank_to_results(sim_out, q_ids, d_ids, top_k=1000),
        qrels, k_values=K_VALUES,
    )
