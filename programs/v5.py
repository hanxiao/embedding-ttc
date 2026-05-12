"""
Generation 5 programs.

Reasoning (gen-4 outcomes; full notes in PROGRAM_LOG.md):
- P13 corpus-centering amplifies amp variance: ArguAna soared, NFCorpus regressed.
  Centering moves geometry but the amp action is still too aggressive.
- P15 gap-squared: monotonically positive on 5 of 6 cells but small magnitudes.
  Squaring the gap kills it for the median query, leaving little to amp.
- P16 max-doc-view (per-pair max of full vs first-sent): NEUTRAL/MISS. Same-LoRA
  max-fusion fails for the same reason cross-LoRA max fails: introducing a "best
  view" creates a fictitious score that helps neither rank order nor calibration.

Generation 5 explores three NEW geometric primitives:
- P17 negative_top2: instead of amplifying top-1, *subtract* the top-2 component
  from the query (Rocchio-negative). Sharpens top-1 vs top-2 without touching
  geometric scale.
- P18 dual_round_stable_amp: P1 amp ONLY when the amp's new top-1 equals the
  original top-1 (self-stability fixed point). Removes amp on the queries where
  amp would shift rank wildly (a sign of low confidence).
- P19 firstsent_anchor_amp: amp anchor = first-sentence embedding of top-1 doc
  (cleaner signal than full doc). Always-on, no gating. Cache-amortized.
"""
from __future__ import annotations

import numpy as np

from . import (
    register_program,
    encode_query_doc,
    encode_texts,
    load_mteb_task,
    l2norm,
    rank_to_results,
    score_results,
    first_sentence_texts,
    K_VALUES,
)


# ---------------------------------------------------------------------------
# P17 : negative_top2  (Rocchio with negative top-2 feedback)
# ---------------------------------------------------------------------------

@register_program(
    name="P17_negative_top2",
    motivation=(
        "q_new = q - sim(q, top2) * top2_emb (then renorm). Push q AWAY from "
        "the second-best doc to widen the top-1/top-2 separation. The cosine "
        "itself sets the subtraction magnitude (no hyperparam). Should help "
        "ranking-bound tasks like SciFact where the difference between top-1 "
        "and top-2 is the dominant nDCG@10 signal."
    ),
    parent=None,
    hyperparams=0,
    generation=5,
)
def p17_negative_top2(variant: str, task: str) -> dict:
    queries, corpus, qrels = load_mteb_task(task)
    q_r, d_r, q_ids, d_ids = encode_query_doc(variant, "retrieval", queries, corpus, task)
    sim1 = q_r @ d_r.T
    N = sim1.shape[1]
    k = min(2, N)
    top2_idx = np.argpartition(-sim1, kth=k - 1, axis=1)[:, :k]
    row_idx = np.arange(sim1.shape[0])[:, None]
    top2_sorted = top2_idx[row_idx, np.argsort(-sim1[row_idx, top2_idx], axis=1)]
    top2 = top2_sorted[:, 1] if k >= 2 else top2_sorted[:, 0]
    s_top2 = sim1[row_idx[:, 0], top2]
    top2_emb = d_r[top2]
    w = s_top2[:, None].clip(min=0.0)
    q_new = l2norm(q_r - w * top2_emb)
    sim2 = q_new @ d_r.T
    return score_results(rank_to_results(sim2, q_ids, d_ids, top_k=1000),
                         qrels, k_values=K_VALUES)


# ---------------------------------------------------------------------------
# P18 : dual_round_stable_amp  (amp gated by self-stability)
# ---------------------------------------------------------------------------

@register_program(
    name="P18_dual_round_stable_amp",
    motivation=(
        "Compute baseline top-1. Apply P1 amp -> get q_amp -> compute new top-1. "
        "If new_top_1 == orig_top_1 (amp doesn't change the choice), use the "
        "amp's full ranking (we're STABLE: trust the rerank). If amp shifts "
        "the top-1, revert to baseline (amp is unstable, don't trust). Pure "
        "equality routing, 0 hyperparams."
    ),
    parent="P1_self_amplify",
    hyperparams=0,
    generation=5,
)
def p18_dual_round_stable_amp(variant: str, task: str) -> dict:
    queries, corpus, qrels = load_mteb_task(task)
    q_r, d_r, q_ids, d_ids = encode_query_doc(variant, "retrieval", queries, corpus, task)
    sim1 = q_r @ d_r.T
    top1_orig = sim1.argmax(axis=1)
    s_top1 = sim1[np.arange(sim1.shape[0]), top1_orig]
    top1_emb = d_r[top1_orig]
    w = s_top1[:, None].clip(min=0.0)
    q_amp = l2norm(q_r + w * top1_emb)
    sim_amp = q_amp @ d_r.T
    top1_new = sim_amp.argmax(axis=1)
    stable = top1_new == top1_orig
    sim_out = np.where(stable[:, None], sim_amp, sim1)
    return score_results(rank_to_results(sim_out, q_ids, d_ids, top_k=1000),
                         qrels, k_values=K_VALUES)


# ---------------------------------------------------------------------------
# P19 : firstsent_anchor_amp  (amp by first-sentence emb of top-1 doc)
# ---------------------------------------------------------------------------

@register_program(
    name="P19_firstsent_anchor_amp",
    motivation=(
        "P1 amp but the anchor is the FIRST-SENTENCE embedding of top-1 doc, "
        "not the full doc. First sentence of a SciFact abstract / NFCorpus "
        "summary is the cleanest claim signal. The retrieval is still the "
        "full-doc top-1 (so no signal lost in selection). Cost 2x but cache-"
        "amortized for 7/8 cells; nano-FiQA pays the only fresh encoding cost."
    ),
    parent="P1_self_amplify",
    hyperparams=0,
    generation=5,
)
def p19_firstsent_anchor_amp(variant: str, task: str) -> dict:
    queries, corpus, qrels = load_mteb_task(task)
    q_r, d_r, q_ids, d_ids = encode_query_doc(variant, "retrieval", queries, corpus, task)
    fs_texts = first_sentence_texts(corpus, d_ids, cap_chars=500)
    d_fs = encode_texts(variant, "retrieval", fs_texts,
                        cache_tag=f"{task}-D-firstsent", role="D")
    sim1 = q_r @ d_r.T
    top1 = sim1.argmax(axis=1)
    anchor = d_fs[top1]  # first-sentence emb of top-1 doc; NOT renormed (already L2)
    w = (q_r * anchor).sum(axis=1).clip(min=0.0)[:, None]
    q_new = l2norm(q_r + w * anchor)
    sim2 = q_new @ d_r.T
    return score_results(rank_to_results(sim2, q_ids, d_ids, top_k=1000),
                         qrels, k_values=K_VALUES)
