"""
Generation 6 programs.

Reasoning (gen-5 outcomes; full notes in PROGRAM_LOG.md):
- P17 negative_top2: catastrophic. Pushing q away from top-2 also pulls it from
  similar relevant docs. Negative feedback in cosine space without a proper
  null-space projection wrecks geometry. Killed.
- P18 dual_round_stable_amp: numerically identical to P1. Self-amp is a
  contractive operator on cosine space - top-1 essentially never changes after
  one round, so the "stability" gate never reverts. Useless.
- P19 firstsent_anchor_amp (always-on first-sent amp): HIT on 4 cells, NEUTRAL
  on both SciFact cells (-0.001 / -0.004). Cleaner anchor than full doc but
  still over-perturbs SciFact's tight 0.76 baseline.

Pattern across 5 generations: gate-based programs (P5, P7) avoid harm; amp
programs (P1, P19) extract gains. The next move is to MARRY them: P7's safe
gate with P19's cleaner anchor.

Generation 6 programs:
- P20: P7 gate (gap_12 > gap_2_10) + P19 anchor (first-sentence of top-1).
- P21: double-gated first-sent amp - both P7's gap gate AND first-sent==full-doc
  consensus must hold. Tightest gate; should be safest on SciFact.
- P22: 4-LoRA intersection top-3 PRF anchor. Highest-precision multi-LoRA signal
  we haven't tried; if non-empty intersection, amp; else baseline.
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
# Helper: gap gate
# ---------------------------------------------------------------------------

def _gap_confident(sim: np.ndarray, k: int = 10):
    """Return (confident_mask, top1_idx, s_top1) where confident = gap_12 > gap_2_k."""
    N = sim.shape[1]
    k = min(k, N)
    topk_idx = np.argpartition(-sim, kth=k - 1, axis=1)[:, :k]
    row = np.arange(sim.shape[0])[:, None]
    topk_sorted = topk_idx[row, np.argsort(-sim[row, topk_idx], axis=1)]
    s1 = sim[row[:, 0], topk_sorted[:, 0]]
    s2 = sim[row[:, 0], topk_sorted[:, 1]] if k >= 2 else s1
    sk = sim[row[:, 0], topk_sorted[:, k - 1]]
    confident = (s1 - s2) > (s2 - sk)
    return confident, topk_sorted[:, 0], s1


# ---------------------------------------------------------------------------
# P20 : gap_gated_firstsent_amp  (P7 gate + P19 anchor)
# ---------------------------------------------------------------------------

@register_program(
    name="P20_gap_gated_firstsent_amp",
    motivation=(
        "Marry P7's safest gate with P19's cleanest anchor. Amp ONLY when "
        "gap_12 > gap_2_10 (top-1 stands out), AND amp anchor = first-sentence "
        "emb of top-1. Should preserve SciFact's high baseline and still gain "
        "on the easy ArguAna/NFCorpus wins."
    ),
    parent="P7_amp_when_confident",
    hyperparams=0,
    generation=6,
)
def p20_gap_gated_firstsent_amp(variant: str, task: str) -> dict:
    queries, corpus, qrels = load_mteb_task(task)
    q_r, d_r, q_ids, d_ids = encode_query_doc(variant, "retrieval", queries, corpus, task)
    fs_texts = first_sentence_texts(corpus, d_ids, cap_chars=500)
    d_fs = encode_texts(variant, "retrieval", fs_texts,
                        cache_tag=f"{task}-D-firstsent", role="D")
    sim1 = q_r @ d_r.T
    confident, top1, s_top1 = _gap_confident(sim1, k=10)
    anchor = d_fs[top1]
    w = (q_r * anchor).sum(axis=1).clip(min=0.0)[:, None]
    q_amp = l2norm(q_r + w * anchor)
    sim_amp = q_amp @ d_r.T
    sim_out = np.where(confident[:, None], sim_amp, sim1)
    return score_results(rank_to_results(sim_out, q_ids, d_ids, top_k=1000),
                         qrels, k_values=K_VALUES)


# ---------------------------------------------------------------------------
# P21 : double_gated_firstsent_amp
# ---------------------------------------------------------------------------

@register_program(
    name="P21_double_gated_firstsent_amp",
    motivation=(
        "Tightest gate to date: amp only if (gap_confident) AND (first-sentence "
        "view's top-1 == full-doc top-1). Both conditions are pure inequalities. "
        "Anchor = first-sentence emb. Aims to preserve SciFact while keeping "
        "ArguAna/NFCorpus gains."
    ),
    parent="P20_gap_gated_firstsent_amp",
    hyperparams=0,
    generation=6,
)
def p21_double_gated_firstsent_amp(variant: str, task: str) -> dict:
    queries, corpus, qrels = load_mteb_task(task)
    q_r, d_r, q_ids, d_ids = encode_query_doc(variant, "retrieval", queries, corpus, task)
    fs_texts = first_sentence_texts(corpus, d_ids, cap_chars=500)
    d_fs = encode_texts(variant, "retrieval", fs_texts,
                        cache_tag=f"{task}-D-firstsent", role="D")
    sim_full = q_r @ d_r.T
    sim_fs = q_r @ d_fs.T
    confident, top1, s_top1 = _gap_confident(sim_full, k=10)
    top1_fs = sim_fs.argmax(axis=1)
    fs_consensus = top1 == top1_fs
    do_amp = confident & fs_consensus
    anchor = d_fs[top1]
    w = (q_r * anchor).sum(axis=1).clip(min=0.0)[:, None]
    q_amp = l2norm(q_r + w * anchor)
    sim_amp = q_amp @ d_r.T
    sim_out = np.where(do_amp[:, None], sim_amp, sim_full)
    return score_results(rank_to_results(sim_out, q_ids, d_ids, top_k=1000),
                         qrels, k_values=K_VALUES)


# ---------------------------------------------------------------------------
# P22 : 4lora_intersect_amp
# ---------------------------------------------------------------------------

@register_program(
    name="P22_4lora_intersect_amp",
    motivation=(
        "Take top-3 docs under each of the 4 LoRAs (retrieval, text-matching, "
        "clustering, classification). Their intersection is the highest-"
        "precision multi-LoRA candidate set. If non-empty, PRF anchor = "
        "centroid of intersection (in retrieval space). Else baseline. Pure "
        "set-intersection routing."
    ),
    parent="P9_mutual_top3_centroid_prf",
    hyperparams=0,
    generation=6,
)
def p22_4lora_intersect_amp(variant: str, task: str) -> dict:
    queries, corpus, qrels = load_mteb_task(task)
    q_r, d_r, q_ids, d_ids = encode_query_doc(variant, "retrieval", queries, corpus, task)
    q_m, d_m, _, _ = encode_query_doc(variant, "text-matching", queries, corpus, task)
    q_c, d_c, _, _ = encode_query_doc(variant, "clustering", queries, corpus, task)
    q_l, d_l, _, _ = encode_query_doc(variant, "classification", queries, corpus, task)
    sim_r = q_r @ d_r.T
    sim_m = q_m @ d_m.T
    sim_c = q_c @ d_c.T
    sim_l = q_l @ d_l.T
    n_q, N = sim_r.shape
    k = min(3, N)
    top_r = np.argpartition(-sim_r, kth=k - 1, axis=1)[:, :k]
    top_m = np.argpartition(-sim_m, kth=k - 1, axis=1)[:, :k]
    top_c = np.argpartition(-sim_c, kth=k - 1, axis=1)[:, :k]
    top_l = np.argpartition(-sim_l, kth=k - 1, axis=1)[:, :k]
    out_sim = sim_r.copy()
    for i in range(n_q):
        inter = set(int(j) for j in top_r[i]) & set(int(j) for j in top_m[i]) \
              & set(int(j) for j in top_c[i]) & set(int(j) for j in top_l[i])
        if not inter:
            continue
        idxs = list(inter)
        anchor = l2norm(d_r[idxs].mean(axis=0))
        w = float(max(0.0, q_r[i] @ anchor))
        q_new = q_r[i] + w * anchor
        q_new = q_new / (np.linalg.norm(q_new) + 1e-12)
        out_sim[i] = q_new @ d_r.T
    return score_results(rank_to_results(out_sim, q_ids, d_ids, top_k=1000),
                         qrels, k_values=K_VALUES)
