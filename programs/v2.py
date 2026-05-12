"""
Generation 2 programs.

Lineage and design hooks (full reasoning in PROGRAM_LOG.md):
- P5 was the closest-to-universal gen-1 program; it gates correctly but its
  PRF *action* on the unconfident branch amps the wrong top-1.
- The 7000-experiment evidence shows c1pseudo (full pseudo-doc replacement)
  is the strongest 1x trick on symmetric tasks but task-blind everywhere else.
  Gating it on a high-precision signal (LoRA consensus) is unexplored.
- LoRA agreement (retrieval-top1 == text-matching-top1) is rare on hard
  asymmetric corpora but very high-precision when it occurs.
"""
from __future__ import annotations

import numpy as np

from . import (
    register_program,
    encode_query_doc,
    load_mteb_task,
    l2norm,
    rank_to_results,
    score_results,
    K_VALUES,
)


# ---------------------------------------------------------------------------
# P7 : amp_when_confident  (inverse of P5: amp only when gap_12 > gap_2_10)
# ---------------------------------------------------------------------------

@register_program(
    name="P7_amp_when_confident",
    motivation=(
        "Inverse of P5. Only amplify (P1-style) when gap_12 > gap_2_10; otherwise "
        "do nothing. Hypothesis: confident top-1 is usually correct, leaning in is "
        "safe; unconfident top-1 is exactly the wrong anchor to amplify, so leave "
        "the baseline rank alone. Pure inequality routing, 0 hyperparams."
    ),
    parent="P5_confidence_gate",
    hyperparams=0,
    generation=2,
)
def p7_amp_when_confident(variant: str, task: str) -> dict:
    queries, corpus, qrels = load_mteb_task(task)
    q_r, d_r, q_ids, d_ids = encode_query_doc(variant, "retrieval", queries, corpus, task)
    sim1 = q_r @ d_r.T
    N = sim1.shape[1]
    k = min(10, N)
    topk_idx = np.argpartition(-sim1, kth=k - 1, axis=1)[:, :k]
    row_idx = np.arange(sim1.shape[0])[:, None]
    topk_sorted = topk_idx[row_idx, np.argsort(-sim1[row_idx, topk_idx], axis=1)]
    s_top1 = sim1[row_idx[:, 0], topk_sorted[:, 0]]
    s_top2 = sim1[row_idx[:, 0], topk_sorted[:, 1]] if k >= 2 else s_top1
    s_top10 = sim1[row_idx[:, 0], topk_sorted[:, k - 1]]
    confident = (s_top1 - s_top2) > (s_top2 - s_top10)
    top1 = topk_sorted[:, 0]
    top1_emb = d_r[top1]
    w = s_top1[:, None].clip(min=0.0)
    q_amp = l2norm(q_r + w * top1_emb)
    sim_amp = q_amp @ d_r.T
    sim_out = np.where(confident[:, None], sim_amp, sim1)
    return score_results(rank_to_results(sim_out, q_ids, d_ids, top_k=1000),
                         qrels, k_values=K_VALUES)


# ---------------------------------------------------------------------------
# P8 : consensus_pseudo_doc (replace q with top-1 doc emb when LoRAs agree)
# ---------------------------------------------------------------------------

@register_program(
    name="P8_consensus_pseudo_doc",
    motivation=(
        "Equality-routed c1pseudo. When retrieval-top1 == text-matching-top1, "
        "replace q with that doc embedding (the gen-1 7000-exp leader on "
        "symmetric retrieval, +0.071 on ArguAna). Else, baseline. The agreement "
        "across two independently-trained LoRAs is a high-precision oracle that "
        "the doc actually IS the answer the query is looking for."
    ),
    parent=None,
    hyperparams=0,
    generation=2,
)
def p8_consensus_pseudo_doc(variant: str, task: str) -> dict:
    queries, corpus, qrels = load_mteb_task(task)
    q_r, d_r, q_ids, d_ids = encode_query_doc(variant, "retrieval", queries, corpus, task)
    q_m, d_m, _, _ = encode_query_doc(variant, "text-matching", queries, corpus, task)
    sim_r = q_r @ d_r.T
    sim_m = q_m @ d_m.T
    top_r = sim_r.argmax(axis=1)
    top_m = sim_m.argmax(axis=1)
    agree = top_r == top_m
    # pseudo-doc replacement (in retrieval space) when consensus
    q_pseudo = l2norm(d_r[top_r])
    sim_pseudo = q_pseudo @ d_r.T
    sim_out = np.where(agree[:, None], sim_pseudo, sim_r)
    return score_results(rank_to_results(sim_out, q_ids, d_ids, top_k=1000),
                         qrels, k_values=K_VALUES)


# ---------------------------------------------------------------------------
# P9 : mutual_top3_centroid_prf
# ---------------------------------------------------------------------------

@register_program(
    name="P9_mutual_top3_centroid_prf",
    motivation=(
        "PRF anchor = centroid of docs in mutual top-3 of (retrieval ∩ "
        "text-matching). Mutual top-K is a high-precision filter (intersection "
        "of two retrievers) without any threshold. If intersection is empty, "
        "baseline. The centroid lift inherits c1-PRF's robustness while shedding "
        "its hyperparameter."
    ),
    parent=None,
    hyperparams=0,
    generation=2,
)
def p9_mutual_top3_centroid_prf(variant: str, task: str) -> dict:
    queries, corpus, qrels = load_mteb_task(task)
    q_r, d_r, q_ids, d_ids = encode_query_doc(variant, "retrieval", queries, corpus, task)
    q_m, d_m, _, _ = encode_query_doc(variant, "text-matching", queries, corpus, task)
    sim_r = q_r @ d_r.T
    sim_m = q_m @ d_m.T
    N = sim_r.shape[1]
    k = min(3, N)
    # top-3 indices per query for each LoRA
    top_r_idx = np.argpartition(-sim_r, kth=k - 1, axis=1)[:, :k]
    top_m_idx = np.argpartition(-sim_m, kth=k - 1, axis=1)[:, :k]
    n_q = sim_r.shape[0]
    out_sim = sim_r.copy()
    for i in range(n_q):
        r_set = set(int(j) for j in top_r_idx[i])
        m_set = set(int(j) for j in top_m_idx[i])
        inter = list(r_set & m_set)
        if not inter:
            continue  # baseline already in out_sim
        anchor = l2norm(d_r[inter].mean(axis=0))
        # self-amplify weight = cos(q, anchor); no hyperparam
        w = float(max(0.0, q_r[i] @ anchor))
        q_new = q_r[i] + w * anchor
        q_new = q_new / (np.linalg.norm(q_new) + 1e-12)
        out_sim[i] = q_new @ d_r.T
    return score_results(rank_to_results(out_sim, q_ids, d_ids, top_k=1000),
                         qrels, k_values=K_VALUES)
