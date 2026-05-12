"""
Generation 9 programs.

Reasoning (gen-8 outcomes; full notes in PROGRAM_LOG.md):
- P26 gap-gated pseudo-doc: pseudo-doc REPLACEMENT (vs amp) overshoots even on
  the safest gated subset; loses ArguAna/SciFact.
- P27 dual-view intersect: full+first-sent intersection is too coarse on
  SciFact (-0.03), helps NFCorpus.
- P28 norm-convergence amp: convergence reverses early on most queries;
  effectively reduces to single-round amp with a small mass that diverges.
  Catastrophic SciFact.

P20 (gap-gated first-sent amp) remains the best universal-direction program:
all 6 screen cells positive, min Δ +0.0013 on small SciFact.

Plateau signs:
- 24 programs across 8 generations, no universal HIT.
- The recurring blocker is SciFact (both variants) - baseline 0.76/0.76 leaves
  almost no room for amp-style perturbation; the 7000-experiment evidence saw
  the same wall at +0.0047 (nano) and +0.012 (small, with 4x cost or z-score).
- FiQA never even reached because no program HITs all 3 screen tasks.

Generation 9 explores three final near-P20 variants before declaring plateau:
- P29: even stricter gap gate (double inequality); should be very safe on
  SciFact while keeping confident-query gains.
- P30: anchor = first principal component of top-3 (not just top-1). PCA
  direction is data-derived, no hyperparam.
- P31: gap-gated amp with the cosine of (q -> first-sent) sharpened by
  rank-based weight - amp weight = sim_top1 - sim_top10 (the natural "stand-out"
  range). Pure rank-induced weight, no thresholds.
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
# P29 : double_inequality_gate_amp
# ---------------------------------------------------------------------------

@register_program(
    name="P29_double_inequality_gate_amp",
    motivation=(
        "Stricter gate than P7. Amp only when BOTH gap_12 > gap_2_10 AND "
        "gap_2_10 > gap_10_100. The double inequality requires the rank tail "
        "to be heavier than the head, indicating a true 'top-1 stands out' "
        "geometry. Pure inequality routing, 0 hyperparams. First-sent anchor."
    ),
    parent="P20_gap_gated_firstsent_amp",
    hyperparams=0,
    generation=9,
)
def p29_double_inequality_gate_amp(variant: str, task: str) -> dict:
    queries, corpus, qrels = load_mteb_task(task)
    q_r, d_r, q_ids, d_ids = encode_query_doc(variant, "retrieval", queries, corpus, task)
    fs_texts = first_sentence_texts(corpus, d_ids, cap_chars=500)
    d_fs = encode_texts(variant, "retrieval", fs_texts,
                        cache_tag=f"{task}-D-firstsent", role="D")
    sim_full = q_r @ d_r.T
    N = sim_full.shape[1]
    k = min(100, N)
    topk_idx = np.argpartition(-sim_full, kth=k - 1, axis=1)[:, :k]
    row = np.arange(sim_full.shape[0])[:, None]
    topk_sorted = topk_idx[row, np.argsort(-sim_full[row, topk_idx], axis=1)]
    s1 = sim_full[row[:, 0], topk_sorted[:, 0]]
    s2 = sim_full[row[:, 0], topk_sorted[:, 1]]
    s10 = sim_full[row[:, 0], topk_sorted[:, min(9, k - 1)]]
    s100 = sim_full[row[:, 0], topk_sorted[:, k - 1]]
    confident = ((s1 - s2) > (s2 - s10)) & ((s2 - s10) > (s10 - s100))
    top1 = topk_sorted[:, 0]
    anchor = d_fs[top1]
    w = (q_r * anchor).sum(axis=1).clip(min=0.0)[:, None]
    q_amp = l2norm(q_r + w * anchor)
    sim_amp = q_amp @ d_r.T
    sim_out = np.where(confident[:, None], sim_amp, sim_full)
    return score_results(rank_to_results(sim_out, q_ids, d_ids, top_k=1000),
                         qrels, k_values=K_VALUES)


# ---------------------------------------------------------------------------
# P30 : top3_pca_amp
# ---------------------------------------------------------------------------

@register_program(
    name="P30_top3_pca_amp",
    motivation=(
        "Anchor = first principal component of top-3 doc embeddings (sign-aligned "
        "with q). PCA-1 captures the dominant shared direction across the most "
        "relevant docs - more robust than centroid (which can drift toward the "
        "outlier) and zero-hyperparam (PCA dim is fixed at 1)."
    ),
    parent="P9_mutual_top3_centroid_prf",
    hyperparams=0,
    generation=9,
)
def p30_top3_pca_amp(variant: str, task: str) -> dict:
    queries, corpus, qrels = load_mteb_task(task)
    q_r, d_r, q_ids, d_ids = encode_query_doc(variant, "retrieval", queries, corpus, task)
    sim1 = q_r @ d_r.T
    n_q, N = sim1.shape
    k = min(3, N)
    top_idx = np.argpartition(-sim1, kth=k - 1, axis=1)[:, :k]
    out_sim = sim1.copy()
    for i in range(n_q):
        idxs = top_idx[i]
        E = d_r[idxs]                  # [3, D]
        E_centered = E - E.mean(axis=0, keepdims=True)
        # PCA-1 via SVD
        try:
            _, _, vt = np.linalg.svd(E_centered, full_matrices=False)
            pc1 = vt[0]
        except Exception:
            pc1 = E.mean(axis=0)
        # sign-align with q
        if q_r[i] @ pc1 < 0:
            pc1 = -pc1
        anchor = pc1 / (np.linalg.norm(pc1) + 1e-12)
        w = float(max(0.0, q_r[i] @ anchor))
        q_new = q_r[i] + w * anchor
        q_new = q_new / (np.linalg.norm(q_new) + 1e-12)
        out_sim[i] = q_new @ d_r.T
    return score_results(rank_to_results(out_sim, q_ids, d_ids, top_k=1000),
                         qrels, k_values=K_VALUES)


# ---------------------------------------------------------------------------
# P31 : tail_gap_weighted_firstsent_amp
# ---------------------------------------------------------------------------

@register_program(
    name="P31_tail_gap_weighted_firstsent_amp",
    motivation=(
        "Always-on amp; weight = max(0, sim_top1 - sim_top10). The 'standoff' "
        "between top-1 and the 10th rank measures how far above the tail top-1 "
        "sits. Smooth - no gate. First-sent anchor (P19). Should saturate to 0 "
        "on flat distributions and grow on confident queries."
    ),
    parent="P20_gap_gated_firstsent_amp",
    hyperparams=0,
    generation=9,
)
def p31_tail_gap_weighted_firstsent_amp(variant: str, task: str) -> dict:
    queries, corpus, qrels = load_mteb_task(task)
    q_r, d_r, q_ids, d_ids = encode_query_doc(variant, "retrieval", queries, corpus, task)
    fs_texts = first_sentence_texts(corpus, d_ids, cap_chars=500)
    d_fs = encode_texts(variant, "retrieval", fs_texts,
                        cache_tag=f"{task}-D-firstsent", role="D")
    sim_full = q_r @ d_r.T
    N = sim_full.shape[1]
    k = min(10, N)
    topk_idx = np.argpartition(-sim_full, kth=k - 1, axis=1)[:, :k]
    row = np.arange(sim_full.shape[0])[:, None]
    topk_sorted = topk_idx[row, np.argsort(-sim_full[row, topk_idx], axis=1)]
    s_top1 = sim_full[row[:, 0], topk_sorted[:, 0]]
    s_top10 = sim_full[row[:, 0], topk_sorted[:, k - 1]]
    w = np.clip(s_top1 - s_top10, 0.0, None)[:, None]
    top1 = topk_sorted[:, 0]
    anchor = d_fs[top1]
    q_new = l2norm(q_r + w * anchor)
    sim2 = q_new @ d_r.T
    return score_results(rank_to_results(sim2, q_ids, d_ids, top_k=1000),
                         qrels, k_values=K_VALUES)
