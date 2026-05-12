"""
Generation 4 programs.

Reasoning (gen-3 outcome):
- P10 smoothed P7's gate too far; gained safety but lost alpha (min Δ +0.00001).
- P11 z-self-amp is dual-edged: massive ArguAna lift (+0.071), catastrophic on
  SciFact (-0.026). Z-rescaling magnifies signal-or-noise based on corpus shape.
- P12 first-sent-consensus amp helped NFCorpus/ArguAna nicely but slipped on
  SciFact: amping into a 0.76 baseline overshoots even when the consensus is
  right.
- The 7000-experiment evidence keeps pointing at SciFact's structural ceiling:
  the trick must (a) leave the high-confidence majority alone, (b) help the
  long tail of hard queries, OR (c) enrich the doc representation rather than
  perturb the query.

Generation 4 explores three new geometric primitives:
- P13: corpus-centered amp (anisotropy correction = D1, then P7-style gate).
- P15: gap-squared amp (more aggressive than P10 on truly confident queries).
- P16: per-pair max over doc views (full-doc vs first-sentence) - same-LoRA
  fusion that's structurally different from the failed cross-LoRA MAX trick.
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
# P13 : corpus_centered_amp (anisotropy correction + P7-style gate)
# ---------------------------------------------------------------------------

@register_program(
    name="P13_corpus_centered_amp",
    motivation=(
        "First subtract the corpus mean from queries and docs (D1 centering / "
        "anisotropy correction), then apply P7-style amp_when_confident. The "
        "centering removes globally common directions so 'confident' is measured "
        "against the corpus-relative geometry, not raw cosine. Cost 1x, no "
        "extra encoder pass."
    ),
    parent="P7_amp_when_confident",
    hyperparams=0,
    generation=4,
)
def p13_corpus_centered_amp(variant: str, task: str) -> dict:
    queries, corpus, qrels = load_mteb_task(task)
    q_r, d_r, q_ids, d_ids = encode_query_doc(variant, "retrieval", queries, corpus, task)
    d_mu = d_r.mean(axis=0, keepdims=True)
    q_c = l2norm(q_r - d_mu)
    d_c = l2norm(d_r - d_mu)
    sim1 = q_c @ d_c.T
    N = sim1.shape[1]
    k = min(10, N)
    topk_idx = np.argpartition(-sim1, kth=k - 1, axis=1)[:, :k]
    row_idx = np.arange(sim1.shape[0])[:, None]
    topk_sorted = topk_idx[row_idx, np.argsort(-sim1[row_idx, topk_idx], axis=1)]
    s_top1 = sim1[row_idx[:, 0], topk_sorted[:, 0]]
    s_top2 = sim1[row_idx[:, 0], topk_sorted[:, 1]] if k >= 2 else s_top1
    s_top10 = sim1[row_idx[:, 0], topk_sorted[:, k - 1]]
    confident = (s_top1 - s_top2) > (s_top2 - s_top10)
    top1_emb = d_c[topk_sorted[:, 0]]
    w = s_top1[:, None].clip(min=0.0)
    q_amp = l2norm(q_c + w * top1_emb)
    sim_amp = q_amp @ d_c.T
    sim_out = np.where(confident[:, None], sim_amp, sim1)
    return score_results(rank_to_results(sim_out, q_ids, d_ids, top_k=1000),
                         qrels, k_values=K_VALUES)


# ---------------------------------------------------------------------------
# P15 : gap_squared_amp
# ---------------------------------------------------------------------------

@register_program(
    name="P15_gap_squared_amp",
    motivation=(
        "Amp weight = max(0, gap_12)^2. Squared gap saturates near zero for "
        "uncertain queries (no harm) and grows fast for clearly-separated top-1s "
        "(strong amp). More aggressive than P10's linear-gap weight; should "
        "preserve baseline on the hard cases that hurt P11/P12."
    ),
    parent="P10_gap_weighted_amp",
    hyperparams=0,
    generation=4,
)
def p15_gap_squared_amp(variant: str, task: str) -> dict:
    queries, corpus, qrels = load_mteb_task(task)
    q_r, d_r, q_ids, d_ids = encode_query_doc(variant, "retrieval", queries, corpus, task)
    sim1 = q_r @ d_r.T
    N = sim1.shape[1]
    k = min(2, N)
    top2_idx = np.argpartition(-sim1, kth=k - 1, axis=1)[:, :k]
    row_idx = np.arange(sim1.shape[0])[:, None]
    top2_sorted = top2_idx[row_idx, np.argsort(-sim1[row_idx, top2_idx], axis=1)]
    s_top1 = sim1[row_idx[:, 0], top2_sorted[:, 0]]
    s_top2 = sim1[row_idx[:, 0], top2_sorted[:, 1]] if k >= 2 else s_top1
    gap = (s_top1 - s_top2)
    w = np.clip(gap, 0.0, None) ** 2
    w = w[:, None]
    top1_emb = d_r[top2_sorted[:, 0]]
    q_new = l2norm(q_r + w * top1_emb)
    sim2 = q_new @ d_r.T
    return score_results(rank_to_results(sim2, q_ids, d_ids, top_k=1000),
                         qrels, k_values=K_VALUES)


# ---------------------------------------------------------------------------
# P16 : max_doc_view  (per-pair max over full-doc and first-sentence views)
# ---------------------------------------------------------------------------

@register_program(
    name="P16_max_doc_view",
    motivation=(
        "Per-pair max over two valid retrieval-LoRA views of the SAME doc: "
        "full-doc emb and first-sentence emb. Score(q,d) = max(cos(q, d_full), "
        "cos(q, d_fs)). Structurally different from cross-LoRA MAX (which "
        "failed): both candidates share the same query, same LoRA, same doc; "
        "we just allow the truncation that best matches the query to win. "
        "Should help SciFact (first-sent often = key claim of abstract)."
    ),
    parent=None,
    hyperparams=0,
    generation=4,
)
def p16_max_doc_view(variant: str, task: str) -> dict:
    queries, corpus, qrels = load_mteb_task(task)
    q_r, d_r, q_ids, d_ids = encode_query_doc(variant, "retrieval", queries, corpus, task)
    fs_texts = first_sentence_texts(corpus, d_ids, cap_chars=500)
    d_fs = encode_texts(variant, "retrieval", fs_texts,
                        cache_tag=f"{task}-D-firstsent", role="D")
    sim_full = q_r @ d_r.T
    sim_fs = q_r @ d_fs.T
    sim_out = np.maximum(sim_full, sim_fs)
    return score_results(rank_to_results(sim_out, q_ids, d_ids, top_k=1000),
                         qrels, k_values=K_VALUES)
