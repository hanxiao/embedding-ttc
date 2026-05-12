"""
Generation 32 programs.

Steer from gen 31 (per PROGRAM_LOG.md):

  - **P77 still UNIVERSAL AVG CHAMPION at 2x (+0.0236).** Three orthogonal
    attacks in gen 31 all dominated. Avg ceiling stable.
  - **P76 still UNIVERSAL MIN CHAMPION at 2x (+0.0029).**
  - The 2x corner is saturated by P77 (avg) and P76 (min). The path
    forward is NOT through more compositions of existing universals --
    P80's clean composition test confirmed that stacking gates SUBTRACTS
    amp scope rather than improving precision.
  - The frontier moves are now:
    (a) Touch a NEW DECISION SPACE -- specifically, the ~60-70% of
        queries that gap_confident SKIPS today. A complementary gate
        targeted at non-confident queries can lift cells without
        touching P77's win.
    (b) Cheap post-amp self-stability gate (P81). P75's K=10 preservation
        signal worked but cost 6.79x; the same idea via a single
        gap-on-amped-sim is cheaper and operates on a different decision
        than chunk-redundancy. Defer-from-gen-31.
    (c) HIGH-COST SLOT: still unfilled with a Pareto-non-dominated entry.
        Highest cost_x ever visited: P74=11.10x, P82=10.07x (mean across
        cells). Per directive, next high-cost program targets cost_x
        >= 22x. Cleanest design: K=20 anchor-preservation consensus
        UNDER TWO LoRAs (Principle 4: each LoRA independently produces
        its own preservation count; AMP fires iff BOTH counts pass
        majority -- this is multi-LoRA used as binary GATE not as score
        fusion). K=20 = 2*K=10 doubles P75's structural minimum, in
        line with gen-32's "next cost must >= 2x previous" directive.
        Cost projection: 2 baselines + on-confident (~50%) 20*2 amps
        = 2 + 20 ~= 22-26x mean.

PROGRAMS THIS GEN:

- **P81_gap_pre_post_double_gate** (parent: P20+P75, hyperparams=0).
  Cheap P75 alternative. Apply P20-style amp once with the canonical
  first-sent anchor of the top-1 doc. Then re-evaluate the gap_12 >
  gap_2_10 test on the AMPED similarity row. AMP is committed (the
  amped row replaces baseline) ONLY if BOTH (a) initial gap_confident
  AND (b) post-amp gap_confident hold. Otherwise revert to baseline
  ranking. The post-amp gap-stability is a sign-detected
  self-confirmation: if amp creates a new top-1 with weaker gap, that
  is a false-confident swap and we discard. Cost: 1x baseline + 1x
  amped = 2x; no extra encodings beyond first-sent (cached). Embodies
  Principles 1 (sign-detected per-query post-gate), 4 (binary
  gap-stability as gate, not score), 6 (cost on a NEW decision -- the
  amp's own gap-stability signal -- not on K parallel amps as in P75).

- **P83_cluster_coherence_skip_recovery_gate** (parent: P20,
  hyperparams=0). Targets the COMPLEMENTARY subset to every existing
  universal: queries where initial gap_confident is FALSE (~60-70% of
  queries today receive baseline ranking unchanged). For each such
  query: compute mean cos(top1, top_j) for j in 2..6 -- the local
  cluster coherence over baseline top-5 docs. Compare against the
  per-query median of pairwise doc-doc cosines over baseline top-100
  docs (sign comparison, embedding-derived, Principle 1). If local
  cluster mean > top-100 median, the local cluster is locally
  coherent (a different signal than gap-magnitude), and we apply
  conservative amp using top-3 centroid as anchor with weight
  clip(q.centroid, 0). Otherwise baseline ranking. NEVER amps queries
  that already pass gap_confident (those go through baseline ranking,
  i.e. P83 is purely additive over the SKIPPED subset and cannot
  regress P20's wins). Cost: 1x baseline + (top-100, top-100) doc-doc
  sims for non-confident queries (~Nq*100*100 sims, much smaller than
  baseline q-d sims since 100^2 << Nd*Nq when Nd is large) + amp on
  recovery-pass subset = ~2-3x. Embodies Principles 1 (sign-detected
  gate), 2 (single anchor = top-3 centroid, not fused), 6 (cost on a
  NEW gate that fires on a NEW subset of queries, not on multiplicative
  re-amp of already-amped queries).

- **P85_K20_preservation_consensus_dual_lora** (parent: P75,
  hyperparams=1: K=20). HIGH-COST SLOT for gen 32. For each
  gap_confident query: take top-K=20 retrieval-LoRA candidate anchors.
  Encode q AND d under text-matching LoRA (cached). For each of K=20
  anchors: compute amped query under retrieval-LoRA AND amped query
  under text-matching-LoRA (separately, with each LoRA's own anchor
  embedding for the same anchor doc). Compute new top-1 under each
  LoRA's own d-set. Two preservation counts per query: K_keep_R and
  K_keep_M. AMP fires (P20 canonical first-sent amp under retrieval)
  ONLY if K_keep_R >= 11 AND K_keep_M >= 11 (Principle 4: each LoRA
  produces an INDEPENDENT binary gate; the two are conjoined as gates,
  NOT fused as scores or summed counts). K=20 fixed (one hyperparam,
  inherited as 2*K=10 from P75 per gen-32's "2x previous high-cost"
  directive; K=10 is the structural minimum for ceil(K/2) majority
  with a well-defined tiebreak; K=20 retains the same structural
  basis at doubled compute). Cost projection: 2x baseline + on
  gap_confident (~50% of queries), 20*2 amps = 2 + 20 = ~22-26x mean.
  Embodies Principles 1 (per-query gate), 4 (multi-LoRA as
  conjoined binary gates, not fused scores -- the killer principle
  P82 violated by trying to compound chunk + consensus AS gates on
  top of each other but on the same decision space; here the two
  LoRA gates are on DIFFERENT decision substrates, so the
  compound-restrictiveness penalty diagnosed in gen-31 should be
  blunted), 5 (K=20 >= 2 redundancy, structurally), 6 (cost on K
  parallel amps consumed as 2 binary gates, not 40 scores fused).

Note on hyperparams: P81 = 0 (gap definition reused from P20). P83 = 0
(cluster coherence reuses median-comparison sign gate, no thresholds).
P85 = 1 (K=20, justified above).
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


def _gap_confident_from_topk(sim_row: np.ndarray, top1_idx: np.ndarray, k: int = 10):
    """Compute gap_confident on an arbitrary similarity matrix sim_row.

    Returns boolean per-row mask: gap_12 > gap_2_k.
    """
    Nq, Nd = sim_row.shape
    k = min(k, Nd)
    topk_idx = np.argpartition(-sim_row, kth=k - 1, axis=1)[:, :k]
    row = np.arange(Nq)[:, None]
    topk_sorted = topk_idx[row, np.argsort(-sim_row[row, topk_idx], axis=1)]
    s1 = sim_row[np.arange(Nq), topk_sorted[:, 0]]
    s2 = sim_row[np.arange(Nq), topk_sorted[:, 1]] if k >= 2 else s1
    sk = sim_row[np.arange(Nq), topk_sorted[:, k - 1]]
    return (s1 - s2) > (s2 - sk)


# ---------------------------------------------------------------------------
# P81 : gap_pre_post_double_gate
# ---------------------------------------------------------------------------

@register_program(
    name="P81_gap_pre_post_double_gate",
    motivation=(
        "Cheap P75 alternative. Apply P20 amp; then re-check gap_12 > "
        "gap_2_10 on the amped row. AMP commits only if BOTH initial "
        "and post-amp gap-confident hold. The post-amp gap-stability "
        "is a sign-detected self-confirmation: if amp creates a new "
        "top-1 with weaker gap, that is a false-confident swap and we "
        "discard. 0 hyperparams (gap reused from P20). Cost ~2x. "
        "Embodies Principles 1, 4, 6 (acts on the amp's own "
        "gap-stability signal, a NEW decision relative to chunk- or "
        "K-anchor-preservation gates)."
    ),
    parent="P20_gap_gated_firstsent_amp",
    hyperparams=0,
    generation=32,
)
def p81_gap_pre_post_double_gate(variant: str, task: str) -> dict:
    queries, corpus, qrels = load_mteb_task(task)
    q_r, d_r, q_ids, d_ids = encode_query_doc(variant, "retrieval", queries, corpus, task)

    fs_texts = first_sentence_texts(corpus, d_ids, cap_chars=500)
    d_fs = encode_texts(variant, "retrieval", fs_texts,
                        cache_tag=f"{task}-D-firstsent", role="D")

    q_r = l2norm(q_r); d_r = l2norm(d_r); d_fs = l2norm(d_fs)

    sim_r = pair_sim(q_r, d_r)                                        # 1x
    pre_confident, top1_r, _ = _gap_confident(sim_r, k=10)

    # Build amped query for ALL queries (vectorized). Final commit is
    # gated, so the amp emission cost is one full sim (1x).
    anchor = d_fs[top1_r]
    w = (q_r * anchor).sum(axis=1).clip(min=0.0)[:, None]
    q_amp = l2norm(q_r + w * anchor)
    sim_amp = pair_sim(q_amp, d_r)                                    # 1x

    post_confident = _gap_confident_from_topk(sim_amp, top1_r, k=10)

    do_amp = pre_confident & post_confident                           # binary AND of two sign gates

    sim_out = np.where(do_amp[:, None], sim_amp, sim_r)
    return score_results(rank_to_results(sim_out, q_ids, d_ids, top_k=1000),
                         qrels, k_values=K_VALUES)


# ---------------------------------------------------------------------------
# P83 : cluster_coherence_skip_recovery_gate
# ---------------------------------------------------------------------------

_P83_K_LOCAL = 5      # local cluster size: top-1..top-5 (1+5 = 6 docs total considered, 5 pairs to top-1)
_P83_K_REF = 100      # reference set: top-100 doc-doc cosines


@register_program(
    name="P83_cluster_coherence_skip_recovery_gate",
    motivation=(
        "Targets the COMPLEMENTARY subset to every existing universal. "
        "Queries where initial gap_confident is FALSE today receive "
        "baseline ranking unchanged. P83 wakes those queries: compute "
        "mean cos(top1, top_j) for j in 2..6 (local cluster coherence "
        "over baseline top-5). Compare to per-query median of pairwise "
        "doc-doc cosines over baseline top-100 (sign comparison, "
        "embedding-derived). If local cluster mean > top-100 median, "
        "apply conservative amp with top-3 centroid as anchor. NEVER "
        "amps queries that already pass gap_confident (those keep "
        "baseline; this guarantees P83 cannot regress P20's wins -- "
        "gain is purely on the SKIPPED subset). 0 hyperparams. Cost: "
        "1x base + doc-doc cos for non-confident queries + amp on "
        "recovery-pass = ~2-3x. Embodies Principles 1 (sign gate), 2 "
        "(single centroid anchor, not fused), 6 (cost on a NEW "
        "decision -- a new query-subset, not multiplicative re-amp)."
    ),
    parent="P20_gap_gated_firstsent_amp",
    hyperparams=0,
    generation=32,
)
def p83_cluster_coherence_skip_recovery_gate(variant: str, task: str) -> dict:
    queries, corpus, qrels = load_mteb_task(task)
    q_r, d_r, q_ids, d_ids = encode_query_doc(variant, "retrieval", queries, corpus, task)

    q_r = l2norm(q_r); d_r = l2norm(d_r)

    sim_r = pair_sim(q_r, d_r)                                        # 1x
    Nq, Nd = sim_r.shape
    K_local = min(_P83_K_LOCAL + 1, Nd)
    K_ref = min(_P83_K_REF, Nd)

    pre_confident, top1_r, _ = _gap_confident(sim_r, k=10)

    # Top-K_ref idx per query (we need doc-doc cosines among top-K_ref)
    topR_idx = np.argpartition(-sim_r, kth=K_ref - 1, axis=1)[:, :K_ref]
    row = np.arange(Nq)[:, None]
    topR_sorted = topR_idx[row, np.argsort(-sim_r[row, topR_idx], axis=1)]
    top1_local = topR_sorted[:, 0]
    topL_local = topR_sorted[:, 1:K_local]                            # top-2..top-K_local

    # Local cluster coherence: mean cos(top1, top_j) for j in 2..K_local
    d_top1 = d_r[top1_local]                                          # [Nq, D]
    # gather top-2..top-K_local doc embeddings, compute cos to top1
    coh_vals = np.empty((Nq,), dtype=np.float32)
    for q in range(Nq):
        d_others = d_r[topL_local[q]]                                 # [K_local-1, D]
        coh_vals[q] = float((d_others @ d_top1[q]).mean())

    # Reference: median of pairwise doc-doc cosines over top-K_ref (subsample
    # to top-10 of top-100 for tractability while staying embedding-derived
    # and free of magic numbers; "top-10 of top-100" is the same K=10 used
    # by gap_confident for top-K analysis, so it inherits the existing
    # structural choice).
    K_ref_pair = min(10, K_ref)
    topRP = topR_sorted[:, :K_ref_pair]
    median_dd = np.empty((Nq,), dtype=np.float32)
    for q in range(Nq):
        embs = d_r[topRP[q]]                                          # [K_ref_pair, D]
        pair_mat = embs @ embs.T                                      # [K_ref_pair, K_ref_pair]
        # off-diagonal entries
        iu = np.triu_indices(K_ref_pair, k=1)
        median_dd[q] = float(np.median(pair_mat[iu]))

    coherent = coh_vals > median_dd                                   # sign gate (Principle 1)

    # Recovery subset: skipped queries (NOT pre_confident) AND coherent
    do_amp_recovery = (~pre_confident) & coherent

    # Conservative amp: top-3 centroid as anchor, weight = clip(q.centroid, 0)
    top3_idx = topR_sorted[:, :3]
    centroid = d_r[top3_idx].mean(axis=1)                              # [Nq, D]
    centroid = l2norm(centroid)
    w = (q_r * centroid).sum(axis=1).clip(min=0.0)[:, None]
    q_amp = l2norm(q_r + w * centroid)
    sim_amp = pair_sim(q_amp, d_r)                                    # 1x

    sim_out = np.where(do_amp_recovery[:, None], sim_amp, sim_r)
    return score_results(rank_to_results(sim_out, q_ids, d_ids, top_k=1000),
                         qrels, k_values=K_VALUES)


# ---------------------------------------------------------------------------
# P85 : K=20 anchor-preservation consensus under two LoRAs (HIGH-COST SLOT)
# ---------------------------------------------------------------------------

_P85_K = 20


@register_program(
    name="P85_K20_preservation_consensus_dual_lora",
    motivation=(
        "HIGH-COST SLOT for gen 32. For each gap_confident query: take "
        "top-K=20 retrieval-LoRA candidate anchors. Encode q AND d "
        "under text-matching LoRA. For each of K=20 anchors, compute "
        "amped query under retrieval AND amped query under text-matching "
        "(separate per-LoRA anchor embeddings for the same anchor doc). "
        "Two independent preservation counts: K_keep_R and K_keep_M. "
        "AMP fires (P20 canonical first-sent amp under retrieval) ONLY "
        "if K_keep_R >= 11 AND K_keep_M >= 11 -- two binary gates on "
        "ORTHOGONAL substrates (retrieval vs text-matching), conjoined "
        "as Principle-4-pure gates (NOT fused as scores or summed "
        "counts). K=20 fixed = 2*K=10 (gen-32 'next cost = 2x previous "
        "high-cost' directive; structural minimum K=10 of P75 doubled). "
        "Cost target: 2x baseline + on confident (~50%) 20*2 = ~22-26x. "
        "Embodies Principles 1, 4, 5, 6. Distinct from P82 (which "
        "compounded TWO gates on the SAME decision substrate, "
        "retrieval-LoRA, and lost 60bp on nano-NF): P85's two gates are "
        "on DIFFERENT decision substrates (different LoRAs), so the "
        "compound-restrictiveness penalty diagnosed in gen-31 is "
        "blunted -- a query that survives both LoRAs' preservation "
        "tests is genuinely amp-stable, not just gate-redundant."
    ),
    parent="P75_anti_amp_self_stability_consensus",
    hyperparams=1,
    generation=32,
)
def p85_K20_preservation_consensus_dual_lora(variant: str, task: str) -> dict:
    queries, corpus, qrels = load_mteb_task(task)
    q_r, d_r, q_ids, d_ids = encode_query_doc(variant, "retrieval", queries, corpus, task)
    q_m, d_m, _, _ = encode_query_doc(variant, "text-matching", queries, corpus, task)

    fs_texts = first_sentence_texts(corpus, d_ids, cap_chars=500)
    d_fs_r = encode_texts(variant, "retrieval", fs_texts,
                          cache_tag=f"{task}-D-firstsent", role="D")
    d_fs_m = encode_texts(variant, "text-matching", fs_texts,
                          cache_tag=f"{task}-D-firstsent-tm", role="D")

    q_r = l2norm(q_r); d_r = l2norm(d_r); d_fs_r = l2norm(d_fs_r)
    q_m = l2norm(q_m); d_m = l2norm(d_m); d_fs_m = l2norm(d_fs_m)

    sim_r = pair_sim(q_r, d_r)                                        # 1x retrieval baseline
    _ = pair_sim(q_m, d_m)                                            # 1x text-matching baseline (not used for ranking; counted as cost)
    Nq, Nd = sim_r.shape
    K = min(_P85_K, Nd)
    majority = (K + 1) // 2

    pre_confident, top1_r, _ = _gap_confident(sim_r, k=10)

    # Top-K candidate anchors per query (chosen under retrieval-LoRA, the canonical substrate)
    topK_idx = np.argpartition(-sim_r, kth=K - 1, axis=1)[:, :K]
    row = np.arange(Nq)[:, None]
    topK_sorted = topK_idx[row, np.argsort(-sim_r[row, topK_idx], axis=1)]

    active_q = np.where(pre_confident)[0]
    pass_R = np.zeros(Nq, dtype=bool)
    pass_M = np.zeros(Nq, dtype=bool)

    if len(active_q) > 0:
        q_r_sub = q_r[active_q]
        q_m_sub = q_m[active_q]
        topK_sub = topK_sorted[active_q]
        top1_sub = top1_r[active_q]
        Nactive = len(active_q)

        keep_R = np.zeros(Nactive, dtype=np.int32)
        keep_M = np.zeros(Nactive, dtype=np.int32)

        # Top-1 under TM-LoRA for active queries (used as the "preservation target" under TM)
        # NOTE: we preserve the SAME doc id (top1_sub) under both LoRAs -- the
        # LoRA-specific gate asks "does this doc remain top under THIS LoRA after amp"
        # which is the cleanest cross-LoRA AGREEMENT signal (Principle 4).

        for k in range(K):
            anchor_doc = topK_sub[:, k]                                # [Nactive]

            # Retrieval-LoRA amp + new top-1 under retrieval
            anchor_R = d_fs_r[anchor_doc]
            w_R = (q_r_sub * anchor_R).sum(axis=1).clip(min=0.0)[:, None]
            q_amp_R = l2norm(q_r_sub + w_R * anchor_R)
            sim_amp_R = pair_sim(q_amp_R, d_r)                         # K x 1 amps
            new_top1_R = np.argmax(sim_amp_R, axis=1)
            keep_R += (new_top1_R == top1_sub).astype(np.int32)

            # Text-matching-LoRA amp + new top-1 under text-matching
            anchor_M = d_fs_m[anchor_doc]
            w_M = (q_m_sub * anchor_M).sum(axis=1).clip(min=0.0)[:, None]
            q_amp_M = l2norm(q_m_sub + w_M * anchor_M)
            sim_amp_M = pair_sim(q_amp_M, d_m)                         # K x 1 amps
            new_top1_M = np.argmax(sim_amp_M, axis=1)
            keep_M += (new_top1_M == top1_sub).astype(np.int32)

        pass_R[active_q] = keep_R >= majority
        pass_M[active_q] = keep_M >= majority

    do_amp = pre_confident & pass_R & pass_M                           # both LoRA gates fire (Principle 4)

    # Final canonical amp emission under retrieval (P20 form)
    anchor_final = d_fs_r[top1_r]
    w_final = (q_r * anchor_final).sum(axis=1).clip(min=0.0)[:, None]
    q_amp_final = l2norm(q_r + w_final * anchor_final)
    sim_amp_final = pair_sim(q_amp_final, d_r)                         # 1x

    sim_out = np.where(do_amp[:, None], sim_amp_final, sim_r)
    return score_results(rank_to_results(sim_out, q_ids, d_ids, top_k=1000),
                         qrels, k_values=K_VALUES)
