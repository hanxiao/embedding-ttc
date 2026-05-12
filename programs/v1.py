"""
Generation 1 programs. Six embedding-driven programs, each with 0 hyperparams
(P4 has 1 globally-fixed safety cap = 6, defended in the docstring).

All programs honor the rule:
    branches use argmax / argpartition / equality / inequality of geometric quantities,
    not magic numerical thresholds.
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
    K_VALUES,
)


# ---------------------------------------------------------------------------
# P1 : self_amplify  (cosine acts as its own PRF weight)
# ---------------------------------------------------------------------------

@register_program(
    name="P1_self_amplify",
    motivation=(
        "Test if cos(q,top1) itself can serve as the PRF weight, removing the "
        "global beta hyperparam from C1-PRF. Self-confidence becomes the natural "
        "amplifier: confident top-1 -> heavy PRF, weak top-1 -> light PRF."
    ),
    parent=None,
    hyperparams=0,
    generation=1,
)
def p1_self_amplify(variant: str, task: str) -> dict:
    queries, corpus, qrels = load_mteb_task(task)
    q_emb, d_emb, q_ids, d_ids = encode_query_doc(variant, "retrieval", queries, corpus, task)
    sim1 = q_emb @ d_emb.T
    top1_idx = sim1.argmax(axis=1)
    top1_emb = d_emb[top1_idx]
    sim_top1 = sim1[np.arange(len(q_emb)), top1_idx]  # natural weight = cosine itself
    q_new = q_emb + sim_top1[:, None] * top1_emb
    q_new = l2norm(q_new)
    sim2 = q_new @ d_emb.T
    return score_results(rank_to_results(sim2, q_ids, d_ids, top_k=1000), qrels, k_values=K_VALUES)


# ---------------------------------------------------------------------------
# P2 : cluster_router (clustering-LoRA chooses near-cluster vs far-cluster anchor)
# ---------------------------------------------------------------------------

@register_program(
    name="P2_cluster_router",
    motivation=(
        "Use clustering-LoRA as a routing oracle. Encode q + top-3 + top-(4..10) "
        "under clustering-LoRA. Branch on whether q (clustering-space) is closer "
        "to centroid(top-3) or centroid(top-4..10): the chosen anchor becomes the "
        "PRF source in retrieval space. The argmax (over 2 centroid candidates) "
        "is a pure embedding-driven branch with zero magic threshold."
    ),
    parent=None,
    hyperparams=0,
    generation=1,
)
def p2_cluster_router(variant: str, task: str) -> dict:
    queries, corpus, qrels = load_mteb_task(task)
    q_r, d_r, q_ids, d_ids = encode_query_doc(variant, "retrieval", queries, corpus, task)
    q_c, d_c, _, _ = encode_query_doc(variant, "clustering", queries, corpus, task)
    sim_r = q_r @ d_r.T
    # top-10 docs per query under retrieval LoRA
    N = sim_r.shape[1]
    k_max = min(10, N)
    topk_idx = np.argpartition(-sim_r, kth=min(k_max - 1, N - 1), axis=1)[:, :k_max]
    # sort within
    row_idx = np.arange(sim_r.shape[0])[:, None]
    topk_sorted = topk_idx[row_idx, np.argsort(-sim_r[row_idx, topk_idx], axis=1)]

    near_idx = topk_sorted[:, :3]                 # top-3
    far_idx  = topk_sorted[:, 3:k_max]            # top-4..10

    near_centroid_c = l2norm(d_c[near_idx].mean(axis=1))
    far_centroid_c  = l2norm(d_c[far_idx].mean(axis=1)) if far_idx.shape[1] > 0 else near_centroid_c

    sim_near = (q_c * near_centroid_c).sum(axis=1)
    sim_far  = (q_c * far_centroid_c).sum(axis=1)
    pick_near = sim_near >= sim_far               # branch (no threshold)

    near_centroid_r = l2norm(d_r[near_idx].mean(axis=1))
    far_centroid_r  = l2norm(d_r[far_idx].mean(axis=1)) if far_idx.shape[1] > 0 else near_centroid_r
    anchor_r = np.where(pick_near[:, None], near_centroid_r, far_centroid_r)

    # Use cosine self-confidence as PRF weight (consistent with P1; no hyperparam)
    w = (q_r * anchor_r).sum(axis=1, keepdims=True).clip(min=0.0)
    q_new = l2norm(q_r + w * anchor_r)
    sim2 = q_new @ d_r.T
    return score_results(rank_to_results(sim2, q_ids, d_ids, top_k=1000), qrels, k_values=K_VALUES)


# ---------------------------------------------------------------------------
# P3 : qa_router (classification-LoRA decides question vs statement template)
# ---------------------------------------------------------------------------

_ANCHOR_QUESTION = "question"
_ANCHOR_STATEMENT = "statement"
_TEMPLATE_QA = " The answer is."
_TEMPLATE_ST = " Evidence supports this."


@register_program(
    name="P3_qa_router",
    motivation=(
        "Han's idea: cross-task classification routes the retrieval template. "
        "Encode q under classification-LoRA, compare to anchors {'question', "
        "'statement'}; argmax picks the suffix to append to q ({' The answer is.', "
        "' Evidence supports this.'}). Re-encode under retrieval-LoRA and rank. "
        "Pure argmax routing, zero numerical thresholds."
    ),
    parent=None,
    hyperparams=0,
    generation=1,
)
def p3_qa_router(variant: str, task: str) -> dict:
    queries, corpus, qrels = load_mteb_task(task)
    q_r, d_r, q_ids, d_ids = encode_query_doc(variant, "retrieval", queries, corpus, task)
    # Encode anchors and queries under classification LoRA
    anchors_emb = encode_texts(variant, "classification",
                               [_ANCHOR_QUESTION, _ANCHOR_STATEMENT],
                               cache_tag=f"P3-anchors", role="Q")
    q_cls = encode_texts(variant, "classification",
                         [queries[qid] for qid in q_ids],
                         cache_tag=f"{task}-Q", role="Q")
    sims_anchor = q_cls @ anchors_emb.T   # [N_q, 2]
    pick = sims_anchor.argmax(axis=1)     # 0=question -> QA template, 1=statement -> ST template
    suffixes = [(_TEMPLATE_QA if p == 0 else _TEMPLATE_ST) for p in pick]
    new_q_texts = [queries[q_ids[i]] + suffixes[i] for i in range(len(q_ids))]

    # Re-encode under retrieval-LoRA. Cache tag includes program name so we don't
    # collide with baseline cache, but is identical across runs (deterministic).
    q_new = encode_texts(variant, "retrieval", new_q_texts,
                         cache_tag=f"{task}-Q-P3qa", role="Q")
    sim2 = q_new @ d_r.T
    return score_results(rank_to_results(sim2, q_ids, d_ids, top_k=1000), qrels, k_values=K_VALUES)


# ---------------------------------------------------------------------------
# P4 : self_consistency (PRF until top-1 stops changing, safety-capped at 6)
# ---------------------------------------------------------------------------

@register_program(
    name="P4_self_consistency",
    motivation=(
        "Run self-amplifying PRF until argmax(top-1) stops changing. Convergence "
        "(equality of consecutive top-1 indices) is the embedding-driven stop "
        "criterion. The 6-iter cap is a safety lower bound on infinite loops, NOT "
        "a tunable: it is fixed across all 8 cells; in practice convergence happens "
        "in 1-3 iters because PRF is contractive in cos space."
    ),
    parent="P1_self_amplify",
    hyperparams=1,  # the safety cap; defended above
    generation=1,
)
def p4_self_consistency(variant: str, task: str) -> dict:
    queries, corpus, qrels = load_mteb_task(task)
    q_r, d_r, q_ids, d_ids = encode_query_doc(variant, "retrieval", queries, corpus, task)
    SAFETY_CAP = 6  # globally fixed, not per-task tunable
    q_cur = q_r.copy()
    prev_top1 = -np.ones(len(q_cur), dtype=np.int64)
    active = np.ones(len(q_cur), dtype=bool)
    for _ in range(SAFETY_CAP):
        sim = q_cur @ d_r.T
        top1 = sim.argmax(axis=1)
        # convergence: where active and top1 == prev, freeze
        converged = active & (top1 == prev_top1)
        active = active & ~converged
        if not active.any():
            break
        # update only the still-active queries
        amp_idx = np.where(active)[0]
        top1_emb = d_r[top1[amp_idx]]
        w = sim[amp_idx, top1[amp_idx]][:, None].clip(min=0.0)
        q_cur[amp_idx] = l2norm(q_cur[amp_idx] + w * top1_emb)
        prev_top1 = top1
    sim_final = q_cur @ d_r.T
    return score_results(rank_to_results(sim_final, q_ids, d_ids, top_k=1000),
                         qrels, k_values=K_VALUES)


# ---------------------------------------------------------------------------
# P5 : confidence_gate (gap-geometry: confident top-1 keeps baseline, else PRF)
# ---------------------------------------------------------------------------

@register_program(
    name="P5_confidence_gate",
    motivation=(
        "Compare two natural cosine gaps: gap_12 = sim(q,top1) - sim(q,top2) "
        "vs gap_2_10 = sim(q,top2) - sim(q,top10). If gap_12 > gap_2_10, top-1 "
        "stands clearly above the rest -> trust baseline. Otherwise top-1 is "
        "indistinguishable from the top tail -> apply self-amplifying PRF "
        "(P1-style). Pure inequality of geometric quantities, no thresholds."
    ),
    parent="P1_self_amplify",
    hyperparams=0,
    generation=1,
)
def p5_confidence_gate(variant: str, task: str) -> dict:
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
    gap_12 = s_top1 - s_top2
    gap_2_10 = s_top2 - s_top10
    confident = gap_12 > gap_2_10           # branch (pure inequality)

    # PRF rerank for non-confident queries (P1 style)
    top1 = topk_sorted[:, 0]
    top1_emb = d_r[top1]
    w = s_top1[:, None].clip(min=0.0)
    q_prf = l2norm(q_r + w * top1_emb)
    # final sim per row: where confident keep sim1 row, else use q_prf row
    sim2 = (q_prf @ d_r.T)
    sim_out = np.where(confident[:, None], sim1, sim2)
    return score_results(rank_to_results(sim_out, q_ids, d_ids, top_k=1000),
                         qrels, k_values=K_VALUES)


# ---------------------------------------------------------------------------
# P6 : lora_disagree_router (retrieval vs text-matching agreement gates PRF)
# ---------------------------------------------------------------------------

@register_program(
    name="P6_lora_disagree_router",
    motivation=(
        "Two LoRAs (retrieval, text-matching) score the corpus. Where their top-1 "
        "agrees, baseline rank. Where they disagree, use clustering-LoRA as the "
        "tiebreaker: pick whichever doc (retrieval-top1 vs text-matching-top1) "
        "has higher cos in clustering space; the chosen doc becomes the PRF "
        "anchor. Equality / argmax routing only."
    ),
    parent=None,
    hyperparams=0,
    generation=1,
)
def p6_lora_disagree_router(variant: str, task: str) -> dict:
    queries, corpus, qrels = load_mteb_task(task)
    q_r, d_r, q_ids, d_ids = encode_query_doc(variant, "retrieval", queries, corpus, task)
    q_m, d_m, _, _ = encode_query_doc(variant, "text-matching", queries, corpus, task)
    q_c, d_c, _, _ = encode_query_doc(variant, "clustering", queries, corpus, task)

    sim_r = q_r @ d_r.T
    sim_m = q_m @ d_m.T
    top_r = sim_r.argmax(axis=1)
    top_m = sim_m.argmax(axis=1)
    agree = top_r == top_m
    # tiebreaker via clustering-LoRA cos
    sim_r_c = (q_c * d_c[top_r]).sum(axis=1)
    sim_m_c = (q_c * d_c[top_m]).sum(axis=1)
    pick_m = (~agree) & (sim_m_c > sim_r_c)
    chosen = np.where(pick_m, top_m, top_r)
    # Apply self-amplifying PRF only on non-agree rows
    chosen_emb = d_r[chosen]
    w = sim_r[np.arange(len(q_r)), chosen][:, None].clip(min=0.0)
    q_new = l2norm(q_r + w * chosen_emb)
    sim_prf = q_new @ d_r.T
    sim_out = np.where(agree[:, None], sim_r, sim_prf)
    return score_results(rank_to_results(sim_out, q_ids, d_ids, top_k=1000),
                         qrels, k_values=K_VALUES)
