"""
Generation 8 programs.

Reasoning (gen-7 outcomes; full notes in PROGRAM_LOG.md):
- P23 (intersect+gap gate): tightening 4-LoRA intersection with the gap gate
  silenced both the SciFact gain (now 0) and the NFCorpus baseline (now 0).
  Two gates compounded -> almost-no-op. Lesson: stacking gates kills the lift.
- P24 (argmax anchor choice): SciFact MISS. Picking max-cos anchor encourages
  the very over-amp behavior we wanted to avoid.
- P25 (pair lora pseudo): ArguAna +0.07, SciFact -0.026. Pure pseudo-doc gated
  by ANY 2-of-4 LoRA agreement is too liberal a gate.

Generation 8 explores:
- P26: gap-gated pseudo-doc with first-sent anchor (full replacement, not amp).
  P20 + pseudo-doc semantics. Should boost gain magnitude on confident queries.
- P27: dual-view (full + first-sent) top-3 intersection PRF. Smaller signal
  than 4-LoRA but uses a coherent same-LoRA two-view geometry.
- P28: convergence-of-PRF q-vector. Iterate amp; track ||delta||. Stop when
  ||delta_{i+1}|| > ||delta_i|| (the convergence reverses) - pure norm
  inequality, no thresholds.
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
from .v6 import _gap_confident


# ---------------------------------------------------------------------------
# P26 : gap_gated_firstsent_pseudo
# ---------------------------------------------------------------------------

@register_program(
    name="P26_gap_gated_firstsent_pseudo",
    motivation=(
        "When gap_confident, REPLACE q with first-sent emb of top-1 (full "
        "pseudo-doc). Else baseline. Combines P7's gate with P19's anchor in "
        "the more aggressive pseudo-doc form. Should beat P20's amp on the "
        "high-confidence subset where the first-sent IS the answer."
    ),
    parent="P20_gap_gated_firstsent_amp",
    hyperparams=0,
    generation=8,
)
def p26_gap_gated_firstsent_pseudo(variant: str, task: str) -> dict:
    queries, corpus, qrels = load_mteb_task(task)
    q_r, d_r, q_ids, d_ids = encode_query_doc(variant, "retrieval", queries, corpus, task)
    fs_texts = first_sentence_texts(corpus, d_ids, cap_chars=500)
    d_fs = encode_texts(variant, "retrieval", fs_texts,
                        cache_tag=f"{task}-D-firstsent", role="D")
    sim_full = q_r @ d_r.T
    confident, top1, _ = _gap_confident(sim_full, k=10)
    q_pseudo = l2norm(d_fs[top1])
    sim_pseudo = q_pseudo @ d_r.T
    sim_out = np.where(confident[:, None], sim_pseudo, sim_full)
    return score_results(rank_to_results(sim_out, q_ids, d_ids, top_k=1000),
                         qrels, k_values=K_VALUES)


# ---------------------------------------------------------------------------
# P27 : dual_view_intersect_amp
# ---------------------------------------------------------------------------

@register_program(
    name="P27_dual_view_intersect_amp",
    motivation=(
        "Top-3 docs under full-doc retrieval and under first-sent retrieval "
        "(same LoRA, two doc views). Their intersection is a coherent high-"
        "precision signal. PRF anchor = centroid of intersection (full-doc "
        "embs); else baseline. Smaller signal than 4-LoRA intersect but "
        "geometrically consistent."
    ),
    parent="P22_4lora_intersect_amp",
    hyperparams=0,
    generation=8,
)
def p27_dual_view_intersect_amp(variant: str, task: str) -> dict:
    queries, corpus, qrels = load_mteb_task(task)
    q_r, d_r, q_ids, d_ids = encode_query_doc(variant, "retrieval", queries, corpus, task)
    fs_texts = first_sentence_texts(corpus, d_ids, cap_chars=500)
    d_fs = encode_texts(variant, "retrieval", fs_texts,
                        cache_tag=f"{task}-D-firstsent", role="D")
    sim_full = q_r @ d_r.T
    sim_fs = q_r @ d_fs.T
    n_q, N = sim_full.shape
    k = min(3, N)
    top_full = np.argpartition(-sim_full, kth=k - 1, axis=1)[:, :k]
    top_fs = np.argpartition(-sim_fs, kth=k - 1, axis=1)[:, :k]
    out_sim = sim_full.copy()
    for i in range(n_q):
        inter = set(int(j) for j in top_full[i]) & set(int(j) for j in top_fs[i])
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


# ---------------------------------------------------------------------------
# P28 : norm_convergence_amp
# ---------------------------------------------------------------------------

@register_program(
    name="P28_norm_convergence_amp",
    motivation=(
        "Iterative amp. Track ||q_{i+1} - q_i||. Continue while ||delta_{i+1}|| "
        "<= ||delta_i|| (convergence still tightening); stop the moment it "
        "increases (instability detected). Safety cap = 6 (same fixed cap as "
        "P4, defensible across all 8 cells). Pure norm-inequality stop "
        "criterion."
    ),
    parent="P4_self_consistency",
    hyperparams=1,  # safety cap, defended above
    generation=8,
)
def p28_norm_convergence_amp(variant: str, task: str) -> dict:
    queries, corpus, qrels = load_mteb_task(task)
    q_r, d_r, q_ids, d_ids = encode_query_doc(variant, "retrieval", queries, corpus, task)
    SAFETY_CAP = 6
    q_cur = q_r.copy()
    prev_delta = np.full(len(q_cur), np.inf)
    active = np.ones(len(q_cur), dtype=bool)
    for _ in range(SAFETY_CAP):
        if not active.any():
            break
        sim = q_cur @ d_r.T
        top1 = sim.argmax(axis=1)
        top1_emb = d_r[top1]
        s_top1 = sim[np.arange(len(q_cur)), top1]
        w = s_top1[:, None].clip(min=0.0)
        q_next = l2norm(q_cur + w * top1_emb)
        delta = np.linalg.norm(q_next - q_cur, axis=1)
        diverging = delta > prev_delta
        # only apply update where active and not diverging
        update_mask = active & ~diverging
        for idx in np.where(update_mask)[0]:
            q_cur[idx] = q_next[idx]
        # mark diverging as inactive (stop iterating)
        active = active & ~diverging
        prev_delta = delta
    sim_final = q_cur @ d_r.T
    return score_results(rank_to_results(sim_final, q_ids, d_ids, top_k=1000),
                         qrels, k_values=K_VALUES)
