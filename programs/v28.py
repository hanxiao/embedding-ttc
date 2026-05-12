"""
Generation 33 programs.

Steer from gen 32 (per PROGRAM_LOG.md):

  - **P77 still UNIVERSAL AVG CHAMPION at 2x (+0.0236), defended 4 attacks deep.**
  - **P76 still UNIVERSAL MIN CHAMPION at 2x (+0.0029).**
  - Gen 32 lessons:
      (a) Query-side gap-stability double-gates (P81) are REDUNDANT
          with chunk-redundancy (P77). No more single-substrate
          double-gates.
      (b) P83's cluster-coherence recovery WORKS on 4/6 cells but
          FAILS on ArguAna (-0.0008/-0.0001) because pro/con
          counter-arguments form locally coherent clusters whose
          centroid is equidistant from both semantic camps. Need a
          DIRECTIONAL rescue: only fire recovery if the centroid
          favours top-1 over a more distant doc (sign-comparison,
          embedding-derived, Principle 1).
      (c) P85's K=20 dual-LoRA preservation AND-conjoined gate
          OVER-RESTRICTS small-NF (-0.0001). The OR-composition was
          flagged as the structural fix: Principle 7 (proposed).
          OR widens amp scope by taking the UNION of confident-amped
          queries from each gate substrate.
      (d) HIGH-COST PARETO STILL EMPTY: P85 at 22.15x +0.0203 is
          dominated by P70 at 5.5x +0.0225. Doubling cost to ~44x via
          OR-composition (broader, not narrower) is the next probe.

PROGRAMS THIS GEN:

- **P86_directional_coherence_recovery** (parent: P83, hyperparams=0).
  P83 with a DIRECTIONAL veto. Same skip-recovery substrate (queries
  failing initial gap_confident), same local-coherence sign-gate
  (cos(top1, top2..topK_local).mean() vs median pairwise top-10
  cos), same top-3-centroid amp -- BUT add a second sign-gate before
  emitting the amp:
      cos(centroid, d_top1) > cos(centroid, d_topK_local_far)
  where d_topK_local_far is the K_local-th doc (most distant from top-1
  inside the local cluster). This sign-comparison is fully
  embedding-derived and free of magic numbers; it asks "does the
  centroid lean toward top-1 more than toward a peripheral cluster
  doc?" When the cluster is bipolar (ArguAna pro/con), the centroid is
  equidistant from both poles and the sign gate FAILS (no amp). When
  the cluster is unipolar (NFCorpus / SciFact), the centroid leans to
  top-1 and the gate PASSES. Cost ~2-3x. Embodies Principles 1
  (two sign-gates), 2 (single centroid anchor with quality check),
  6 (cost on a NEW per-query subset filter, not multiplicative re-amp).

- **P87_K20_preservation_OR_dual_lora** (parent: P85, hyperparams=1: K=20).
  Direct fix for P85's gen-32 failure. SAME K=20, SAME two LoRAs
  (retrieval + text-matching), SAME per-query preservation counts
  K_keep_R and K_keep_M, SAME canonical P20 amp emission -- BUT
  composition flips from AND to OR:
      do_amp = pre_confident & (pass_R | pass_M)
  Embodies the new Principle-7 conjecture: when two orthogonal
  embedding gates target DIFFERENT failure modes (lexical-bias under
  retrieval-LoRA vs text-matching's stricter token overlap signal),
  OR-composition recovers the UNION of confident-amped queries
  without compounding restrictiveness. K=20 (one hyperparam, inherited
  from P85 for direct A/B comparability with AND variant). Cost
  identical to P85 (~22x). Embodies Principles 1, 4, 6, and the
  proposed Principle 7.

- **P88_K40_preservation_OR_dual_lora** (parent: P87, hyperparams=1: K=40).
  HIGH-COST SLOT for gen 33. SAME OR-composition as P87, SAME two
  LoRAs, SAME canonical amp emission -- but K doubles from 20 to 40.
  K=40 = 2*K=20 (gen-33's "next high-cost = 2x previous high-cost"
  directive: previous high-cost was P85 at 22.15x; doubling K doubles
  the per-query amp count which doubles the dominant cost term, so
  projected cost ~42-46x mean across cells). Doubling K with OR
  composition tests whether MORE candidate anchors per LoRA actually
  matter when the gates are union-composed: at K=20, each LoRA had
  ~50% pass rate among gap_confident queries, so OR widened to ~75%;
  at K=40 the per-LoRA pass rate increases (more anchors = more
  chances to preserve top-1) which SHOULD push the union pass rate
  toward saturation. If P88 saturates at the same avg as P87,
  K-doubling is exhausted; if it lifts, K=80 is the next probe.
  Embodies Principles 1 (per-query gate), 4 (multi-LoRA as
  conjoined binary gates, not fused scores), 5 (K=40 redundancy >>
  K=2 minimum), 6 (cost on K parallel amps consumed as 2 binary
  gates, not 80 scores fused), and the proposed Principle 7
  (OR-composition over different substrates).

Note on hyperparams: P86 = 0 (directional check reuses cos sign-comparison,
no thresholds). P87 = 1 (K=20, inherited from P85 for direct comparability).
P88 = 1 (K=40, justified by the doubling directive).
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


# ---------------------------------------------------------------------------
# P86 : directional coherence recovery (P83 fix for ArguAna)
# ---------------------------------------------------------------------------

_P86_K_LOCAL = 5      # local cluster size: top-1..top-5 (5 neighbours of top-1)
_P86_K_REF = 100      # reference set: top-100 doc-doc cosines


@register_program(
    name="P86_directional_coherence_recovery",
    motivation=(
        "P83 with a DIRECTIONAL veto. Same skip-recovery substrate (queries "
        "failing initial gap_confident), same local-coherence sign-gate, "
        "same top-3-centroid amp -- BUT add a second sign-gate before "
        "emitting: cos(centroid, top-1) > cos(centroid, topK_local_far). "
        "When the cluster is bipolar (ArguAna pro/con), the centroid is "
        "equidistant from both poles and the directional sign gate FAILS "
        "(no amp). When unipolar (NFCorpus / SciFact), the centroid leans "
        "to top-1 and the gate PASSES. 0 hyperparams. Cost ~2-3x. "
        "Embodies Principles 1 (two sign-gates), 2 (centroid + quality "
        "check), 6 (new per-query subset filter)."
    ),
    parent="P83_cluster_coherence_skip_recovery_gate",
    hyperparams=0,
    generation=33,
)
def p86_directional_coherence_recovery(variant: str, task: str) -> dict:
    queries, corpus, qrels = load_mteb_task(task)
    q_r, d_r, q_ids, d_ids = encode_query_doc(variant, "retrieval", queries, corpus, task)

    q_r = l2norm(q_r); d_r = l2norm(d_r)

    sim_r = pair_sim(q_r, d_r)                                        # 1x
    Nq, Nd = sim_r.shape
    K_local = min(_P86_K_LOCAL + 1, Nd)                               # +1 to include top-1 in the slice
    K_ref = min(_P86_K_REF, Nd)

    pre_confident, top1_r, _ = _gap_confident(sim_r, k=10)

    # Top-K_ref idx per query (sorted)
    topR_idx = np.argpartition(-sim_r, kth=K_ref - 1, axis=1)[:, :K_ref]
    row = np.arange(Nq)[:, None]
    topR_sorted = topR_idx[row, np.argsort(-sim_r[row, topR_idx], axis=1)]
    top1_local = topR_sorted[:, 0]                                    # [Nq]
    topL_local = topR_sorted[:, 1:K_local]                            # top-2..top-K_local
    far_doc = topR_sorted[:, K_local - 1]                             # most distant doc in local cluster

    # Local cluster coherence: mean cos(top1, top_j) for j in 2..K_local
    d_top1 = d_r[top1_local]                                          # [Nq, D]
    coh_vals = np.empty((Nq,), dtype=np.float32)
    for q in range(Nq):
        d_others = d_r[topL_local[q]]                                 # [K_local-1, D]
        coh_vals[q] = float((d_others @ d_top1[q]).mean())

    # Reference: median of pairwise cosines over top-10 of top-100
    K_ref_pair = min(10, K_ref)
    topRP = topR_sorted[:, :K_ref_pair]
    median_dd = np.empty((Nq,), dtype=np.float32)
    for q in range(Nq):
        embs = d_r[topRP[q]]
        pair_mat = embs @ embs.T
        iu = np.triu_indices(K_ref_pair, k=1)
        median_dd[q] = float(np.median(pair_mat[iu]))

    coherent = coh_vals > median_dd                                   # sign gate 1 (Principle 1)

    # Top-3 centroid (P83 amp anchor)
    top3_idx = topR_sorted[:, :3]
    centroid = d_r[top3_idx].mean(axis=1)                             # [Nq, D]
    centroid = l2norm(centroid)

    # Directional sign gate 2 (Principle 1): centroid leans to top-1
    # rather than to a peripheral cluster doc.
    d_far = d_r[far_doc]                                              # [Nq, D]
    cos_c_top1 = (centroid * d_top1).sum(axis=1)
    cos_c_far = (centroid * d_far).sum(axis=1)
    directional_pass = cos_c_top1 > cos_c_far                         # bipolar clusters fail here

    # Recovery subset: skipped queries AND coherent AND directional-pass
    do_amp_recovery = (~pre_confident) & coherent & directional_pass

    # Conservative amp: top-3 centroid as anchor, weight = clip(q.centroid, 0)
    w = (q_r * centroid).sum(axis=1).clip(min=0.0)[:, None]
    q_amp = l2norm(q_r + w * centroid)
    sim_amp = pair_sim(q_amp, d_r)                                    # 1x

    sim_out = np.where(do_amp_recovery[:, None], sim_amp, sim_r)
    return score_results(rank_to_results(sim_out, q_ids, d_ids, top_k=1000),
                         qrels, k_values=K_VALUES)


# ---------------------------------------------------------------------------
# P87 : K=20 anchor-preservation OR-consensus under two LoRAs
# ---------------------------------------------------------------------------

_P87_K = 20


@register_program(
    name="P87_K20_preservation_OR_dual_lora",
    motivation=(
        "Direct fix for P85's gen-32 failure. SAME K=20, SAME two LoRAs "
        "(retrieval + text-matching), SAME per-query preservation counts "
        "K_keep_R and K_keep_M, SAME canonical P20 amp emission -- BUT "
        "composition flips from AND to OR: do_amp = pre_confident & "
        "(pass_R | pass_M). Embodies the proposed Principle 7: when two "
        "orthogonal embedding gates target DIFFERENT failure modes, "
        "OR-composition recovers the UNION of confident-amped queries "
        "without compounding restrictiveness. K=20 (one hyperparam, "
        "inherited from P85 for direct A/B comparability). Cost ~22x "
        "(same as P85). Embodies Principles 1, 4, 6, and proposed 7."
    ),
    parent="P85_K20_preservation_consensus_dual_lora",
    hyperparams=1,
    generation=33,
)
def p87_K20_preservation_OR_dual_lora(variant: str, task: str) -> dict:
    return _preservation_or_dual_lora(variant, task, K_target=_P87_K)


# ---------------------------------------------------------------------------
# P88 : K=40 anchor-preservation OR-consensus under two LoRAs (HIGH-COST SLOT)
# ---------------------------------------------------------------------------

_P88_K = 40


@register_program(
    name="P88_K40_preservation_OR_dual_lora",
    motivation=(
        "HIGH-COST SLOT for gen 33. SAME OR-composition as P87, SAME two "
        "LoRAs, SAME canonical amp emission -- K doubles from 20 to 40. "
        "K=40 = 2*K=20 per gen-33's high-cost doubling directive "
        "(previous high-cost = P85 at 22.15x; doubling K doubles per-query "
        "amp count, projecting ~42-46x mean cost). Tests whether MORE "
        "candidate anchors per LoRA matter under union composition. "
        "Embodies Principles 1, 4, 5 (K=40 >> K=2 minimum), 6, and "
        "proposed 7."
    ),
    parent="P87_K20_preservation_OR_dual_lora",
    hyperparams=1,
    generation=33,
)
def p88_K40_preservation_OR_dual_lora(variant: str, task: str) -> dict:
    return _preservation_or_dual_lora(variant, task, K_target=_P88_K)


def _preservation_or_dual_lora(variant: str, task: str, K_target: int) -> dict:
    """Shared implementation for P87 (K=20) and P88 (K=40).

    Both LoRAs run an independent K-anchor preservation count; AMP fires
    when EITHER count passes majority (OR-composition).
    """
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
    _ = pair_sim(q_m, d_m)                                            # 1x text-matching baseline
    Nq, Nd = sim_r.shape
    K = min(K_target, Nd)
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

        for k in range(K):
            anchor_doc = topK_sub[:, k]                               # [Nactive]

            # Retrieval-LoRA amp + new top-1 under retrieval
            anchor_R = d_fs_r[anchor_doc]
            w_R = (q_r_sub * anchor_R).sum(axis=1).clip(min=0.0)[:, None]
            q_amp_R = l2norm(q_r_sub + w_R * anchor_R)
            sim_amp_R = pair_sim(q_amp_R, d_r)                        # K x 1 amps
            new_top1_R = np.argmax(sim_amp_R, axis=1)
            keep_R += (new_top1_R == top1_sub).astype(np.int32)

            # Text-matching-LoRA amp + new top-1 under text-matching
            anchor_M = d_fs_m[anchor_doc]
            w_M = (q_m_sub * anchor_M).sum(axis=1).clip(min=0.0)[:, None]
            q_amp_M = l2norm(q_m_sub + w_M * anchor_M)
            sim_amp_M = pair_sim(q_amp_M, d_m)                        # K x 1 amps
            new_top1_M = np.argmax(sim_amp_M, axis=1)
            keep_M += (new_top1_M == top1_sub).astype(np.int32)

        pass_R[active_q] = keep_R >= majority
        pass_M[active_q] = keep_M >= majority

    # OR-composition: AMP fires when EITHER LoRA passes preservation majority.
    do_amp = pre_confident & (pass_R | pass_M)

    # Final canonical amp emission under retrieval (P20 form)
    anchor_final = d_fs_r[top1_r]
    w_final = (q_r * anchor_final).sum(axis=1).clip(min=0.0)[:, None]
    q_amp_final = l2norm(q_r + w_final * anchor_final)
    sim_amp_final = pair_sim(q_amp_final, d_r)                        # 1x

    sim_out = np.where(do_amp[:, None], sim_amp_final, sim_r)
    return score_results(rank_to_results(sim_out, q_ids, d_ids, top_k=1000),
                         qrels, k_values=K_VALUES)
