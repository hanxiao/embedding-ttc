"""
Generation 7 programs.

Reasoning (gen-6 outcomes; full notes in PROGRAM_LOG.md):
- P20 (gap_gated_firstsent_amp) is the new leader: ALL 6 screen cells positive,
  min Δ = +0.0013. Combining P7's safest gate with P19's first-sent anchor
  works.
- P22 (4-LoRA intersect amp) is the ONLY program to flirt with the SciFact
  +0.005 bar (small +0.0049, nano +0.0000) but loses NFCorpus.
- P21 (double-gated): tightening the gate hurts the gain on the easy tasks
  more than it saves SciFact.

Generation 7 explores:
- P23: 4-LoRA intersection PRF gated by P7's confidence (intersection only
  helps when top-1 also dominates retrieval) -> aim to keep SciFact's +0.0049
  while restoring NFCorpus.
- P24: per-query argmax over two anchor candidates (full-doc-top1 vs
  firstsent-doc-top1). Pure embedding-driven choice.
- P25: 4-LoRA pseudo-doc - when ANY pair of the 4 LoRAs agrees on top-1, use
  that doc as pseudo-query. Argmax-of-pair-agreement vote.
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
# P23 : intersect_amp_when_confident
# ---------------------------------------------------------------------------

@register_program(
    name="P23_intersect_amp_when_confident",
    motivation=(
        "Apply P22's 4-LoRA intersection PRF only on queries that ALSO satisfy "
        "P7's gap-confidence (gap_12 > gap_2_10). The intersection-anchor "
        "amplification helps SciFact-style queries with multi-LoRA consensus, "
        "but on flat NFCorpus distributions the intersection injects noise. "
        "Combining gates should keep SciFact's gain and restore NFCorpus."
    ),
    parent="P22_4lora_intersect_amp",
    hyperparams=0,
    generation=7,
)
def p23_intersect_amp_when_confident(variant: str, task: str) -> dict:
    queries, corpus, qrels = load_mteb_task(task)
    q_r, d_r, q_ids, d_ids = encode_query_doc(variant, "retrieval", queries, corpus, task)
    q_m, d_m, _, _ = encode_query_doc(variant, "text-matching", queries, corpus, task)
    q_c, d_c, _, _ = encode_query_doc(variant, "clustering", queries, corpus, task)
    q_l, d_l, _, _ = encode_query_doc(variant, "classification", queries, corpus, task)
    sim_r = q_r @ d_r.T
    sim_m = q_m @ d_m.T
    sim_c = q_c @ d_c.T
    sim_l = q_l @ d_l.T
    confident, _, _ = _gap_confident(sim_r, k=10)
    n_q, N = sim_r.shape
    k = min(3, N)
    top_r = np.argpartition(-sim_r, kth=k - 1, axis=1)[:, :k]
    top_m = np.argpartition(-sim_m, kth=k - 1, axis=1)[:, :k]
    top_c = np.argpartition(-sim_c, kth=k - 1, axis=1)[:, :k]
    top_l = np.argpartition(-sim_l, kth=k - 1, axis=1)[:, :k]
    out_sim = sim_r.copy()
    for i in range(n_q):
        if not confident[i]:
            continue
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


# ---------------------------------------------------------------------------
# P24 : argmax_anchor_choice
# ---------------------------------------------------------------------------

@register_program(
    name="P24_argmax_anchor_choice",
    motivation=(
        "Two anchor candidates: full-doc emb of full-top-1, and first-sent emb "
        "of firstsent-top-1. Choose whichever has higher cos(q, anchor) - pure "
        "argmax over 2 candidates. Then P1-style amp. Adaptive per-query "
        "anchor without any threshold."
    ),
    parent="P19_firstsent_anchor_amp",
    hyperparams=0,
    generation=7,
)
def p24_argmax_anchor_choice(variant: str, task: str) -> dict:
    queries, corpus, qrels = load_mteb_task(task)
    q_r, d_r, q_ids, d_ids = encode_query_doc(variant, "retrieval", queries, corpus, task)
    fs_texts = first_sentence_texts(corpus, d_ids, cap_chars=500)
    d_fs = encode_texts(variant, "retrieval", fs_texts,
                        cache_tag=f"{task}-D-firstsent", role="D")
    sim_full = q_r @ d_r.T
    sim_fs = q_r @ d_fs.T
    top_full = sim_full.argmax(axis=1)
    top_fs = sim_fs.argmax(axis=1)
    n = sim_full.shape[0]
    anchor_full = d_r[top_full]
    anchor_fs = d_fs[top_fs]
    cos_full = (q_r * anchor_full).sum(axis=1)
    cos_fs = (q_r * anchor_fs).sum(axis=1)
    pick_fs = cos_fs > cos_full
    anchor = np.where(pick_fs[:, None], anchor_fs, anchor_full)
    w = np.maximum(cos_full, cos_fs)[:, None].clip(min=0.0)
    q_new = l2norm(q_r + w * anchor)
    sim2 = q_new @ d_r.T
    return score_results(rank_to_results(sim2, q_ids, d_ids, top_k=1000),
                         qrels, k_values=K_VALUES)


# ---------------------------------------------------------------------------
# P25 : pairwise_lora_consensus_pseudo
# ---------------------------------------------------------------------------

@register_program(
    name="P25_pairwise_lora_consensus_pseudo",
    motivation=(
        "For each query, examine the top-1 across 4 LoRAs (R/M/C/L). Find the "
        "doc that appears as top-1 in the MOST LoRAs (mode of 4 votes; ties "
        "broken by retrieval LoRA). If that doc's vote count >= 2 (consensus), "
        "use it as pseudo-doc query (q <- d_r[chosen]). Else baseline. Pure "
        "vote-counting routing; no thresholds beyond the natural >= 2/4 "
        "majority of a 4-element vote, which is the smallest non-trivial "
        "majority and is fixed across all cells."
    ),
    parent="P8_consensus_pseudo_doc",
    hyperparams=0,
    generation=7,
)
def p25_pairwise_lora_consensus_pseudo(variant: str, task: str) -> dict:
    queries, corpus, qrels = load_mteb_task(task)
    q_r, d_r, q_ids, d_ids = encode_query_doc(variant, "retrieval", queries, corpus, task)
    q_m, d_m, _, _ = encode_query_doc(variant, "text-matching", queries, corpus, task)
    q_c, d_c, _, _ = encode_query_doc(variant, "clustering", queries, corpus, task)
    q_l, d_l, _, _ = encode_query_doc(variant, "classification", queries, corpus, task)
    sim_r = q_r @ d_r.T
    top_r = sim_r.argmax(axis=1)
    top_m = (q_m @ d_m.T).argmax(axis=1)
    top_c = (q_c @ d_c.T).argmax(axis=1)
    top_l = (q_l @ d_l.T).argmax(axis=1)
    n_q = sim_r.shape[0]
    out_sim = sim_r.copy()
    for i in range(n_q):
        votes = [int(top_r[i]), int(top_m[i]), int(top_c[i]), int(top_l[i])]
        # mode count
        from collections import Counter
        c = Counter(votes)
        most_doc, most_count = c.most_common(1)[0]
        if most_count < 2:
            continue
        # If retrieval LoRA agrees with mode OR mode wins outright
        chosen = most_doc
        # pseudo-doc replacement
        q_pseudo = d_r[chosen]
        q_pseudo = q_pseudo / (np.linalg.norm(q_pseudo) + 1e-12)
        out_sim[i] = q_pseudo @ d_r.T
    return score_results(rank_to_results(out_sim, q_ids, d_ids, top_k=1000),
                         qrels, k_values=K_VALUES)
