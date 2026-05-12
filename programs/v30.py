"""
Generation 35 programs.

Steer from gen 34 (per PROGRAM_LOG.md):

  - **OR-COMPOSITION HAS A CEILING AT +0.0234.** Both K-axis (P89 K=80)
    and LoRA-axis (P91 K=20 quad) saturate near +0.0232-+0.0234, 2bp
    shy of P77's +0.0236 cheap champ. Pure preservation-OR mechanics
    are exhausted. Further high-cost work must COMBINE OR-gate with a
    structurally different mechanism to break the ceiling.
  - **P77 STILL UNIVERSAL AVG CHAMPION at 2x (+0.0236).**
    **P76 STILL UNIVERSAL MIN CHAMPION at 2x (+0.0029).**
    **P69 STILL ALL-COST MIN CHAMPION (+0.0031).**
  - **GEN-35 HIGH-COST MUST TARGET cost_x >= 159x** (= 2x P89's 79.59x).
  - **min CEILING +0.0014 STICKY**: every OR-gate program saturates at
    nano-Sc +0.0014. Lifting nano-Sc further requires a different lever
    than OR-gate broadening.

PROGRAMS THIS GEN:

- **P92_OR_quad_AND_chunk_redundancy** (parent: P91 + P77,
  hyperparams=1: K=20). AND-composes P91's OR-quad-LoRA preservation
  gate with P77's doc-chunk K>=2 redundancy gate. Two ORTHOGONAL gates
  targeting DIFFERENT failure modes:
    * OR-quad-LoRA = QUERY-side confidence (does the amp direction
      preserve top-1 across multiple substrates?)
    * chunk-K2 = DOC-side structural filter (do at least 2 of 4 disjoint
      doc chunks have above-median similarity to q?)
  Per-query: do_amp = pre_confident & (pass_R | pass_M | pass_C | pass_Cl)
                                     & (k_red >= 2)
  Different failure modes -> AND-composition narrows precision without
  the redundancy-vetoes-redundancy pathology that killed gen-31's P82
  (which AND-composed two SAME-decision-space gates: K=10 preservation
  AND chunk-redundancy, both filtering query-side confidence). Here
  the chunk gate operates on DIFFERENT axis (doc-side structure) than
  the OR-quad gate (query-side preservation). Predicted cost ~45x
  (P91 ~43x base + chunk dot products are scalar, negligible in
  pair_evals). If avg climbs above P77 +0.0236, the AND-composition of
  orthogonal-decision gates breaks the OR-ceiling. Embodies Principles
  1, 4, 5, 6, 7 (with 7 broadened: AND-compose only when gates
  decide on different axes).

- **P93_K160_preservation_OR_dual_lora** (parent: P89, hyperparams=1:
  K=160). HIGH-COST SLOT for gen 35. SAME OR-composition + two LoRAs
  (retrieval + text-matching) + canonical P20 amp emission as P88/P89,
  K doubled 80 -> 160 per gen-34's "next high-cost = 2x previous"
  directive (previous high-cost = P89 at 79.59x, projecting ~159x
  mean). Tests whether K-doubling has positive marginal returns past
  K=80, OR whether the OR-union pass rate has saturated. If P93's
  avg lifts cleanly above P89 +0.0234 with no other-cell regression,
  K-doubling still works and K=320 is next. If P93 plateaus at
  ~+0.0234, K-axis is officially exhausted at K=80 and future high-cost
  levers must come from structural recombination (see P92, P94).
  Embodies Principles 1, 4, 5 (K=160 >> minimum), 6, 7.

- **P94_stratified_chunk_then_OR_quad** (parent: P77 + P91,
  hyperparams=1: K=20). STRATIFIED CASCADE. Two-stage per-query gate:
    * Stage 1 = P77 chunk-redundancy: amp fires when (gap_confident
      AND k_red >= 2). For these queries, emit canonical first-sent
      amp.
    * Stage 2 = P91 OR-quad-LoRA preservation gate: ON STAGE-1
      SKIPPED queries (those where stage-1 didn't amp), apply
      OR-quad gate. AMP fires when (gap_confident AND
      (pass_R | pass_M | pass_C | pass_Cl)). Emit canonical amp.
  Each stage gated independently, no fusion. Stage 1 is the cheap
  high-precision path; stage 2 catches confident queries that stage-1
  vetoed structurally. Predicted cost: P77 (~2x) + P91 (~43x scaled
  by stage-1-skip-rate ~0.7) = ~32x mean. If avg climbs above P77
  +0.0236 with min at +0.0014, stratified composition WINS via
  per-query lever selection -- a NEW Pareto corner at mid cost.
  Embodies Principles 1 (per-query gates at both stages), 4 (LoRAs
  as gates), 5 (chunk K>=2), 6, 7 (compose two structurally
  different gates, but ON DISJOINT QUERY SUBSETS, not
  intersected on the same subset).

Hyperparams: each program has 1 hyperparam (K for P92/P93, K for
P94's stage-2). LoRA list and chunk count are fixed per the
gen-30/gen-34 saturation findings (4 chunks, 4 LoRAs).

Memory notes: P92 and P94 sequentially load 4 LoRAs (the OR-quad
substrate); each LoRA is unloaded before the next per the helper's
del-and-loop pattern. Worst-case RSS is bounded above by the larger
of (q_R + d_R + d_fs_R + d_chunks * 4) and (q_L + d_L + d_fs_L)
since they don't overlap. Pre-flight memory check at runner start
already enforces 80GB free.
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
from .v25 import _doc_chunk_texts
from .v29 import _preservation_or_multi_lora


# ===========================================================================
# Shared helper: chunk-redundancy gate (K>=2 of 4 chunks above per-query
# median over baseline top-100 cosines). Returns boolean array per query.
# ===========================================================================

def _chunk_redundancy_pass(
    variant: str,
    task: str,
    corpus: dict,
    d_ids: list[str],
    q_r: np.ndarray,
    d_r: np.ndarray,
    sim_r: np.ndarray,
    top1_r: np.ndarray,
    n_chunks: int = 4,
    k_red_threshold: int = 2,
    top_n_for_median: int = 100,
) -> np.ndarray:
    """Compute the chunk-redundancy boolean per query (P77 mechanism).

    For each doc, encode 4 disjoint sentence-window chunks. For each
    query, take baseline-top-100 median cos as per-query threshold,
    then count how many of top-1's 4 chunks beat that median. Pass
    iff k_red >= 2.
    """
    chunk_texts_per_chunk = _doc_chunk_texts(corpus, d_ids,
                                              n_chunks=n_chunks,
                                              cap_chars=800)
    d_chunks = []
    for ci in range(n_chunks):
        d_ci = encode_texts(variant, "retrieval", chunk_texts_per_chunk[ci],
                            cache_tag=f"{task}-D-chunk{ci+1}of{n_chunks}",
                            role="D")
        d_chunks.append(l2norm(d_ci))

    Nq, Nd = sim_r.shape
    top_n = min(top_n_for_median, Nd)
    topN_idx = np.argpartition(-sim_r, kth=top_n - 1, axis=1)[:, :top_n]
    row = np.arange(Nq)[:, None]
    topN_vals = sim_r[row, topN_idx]
    median_per_q = np.median(topN_vals, axis=1)

    k_red = np.zeros(Nq, dtype=np.int32)
    for ci in range(n_chunks):
        chunk_emb_top1 = d_chunks[ci][top1_r]
        chunk_cos_top1 = (q_r * chunk_emb_top1).sum(axis=1)
        k_red += (chunk_cos_top1 > median_per_q).astype(np.int32)

    return k_red >= k_red_threshold


# ===========================================================================
# OR-quad preservation gate that exposes its do_amp boolean (instead of
# emitting amp directly). Mirrors v29._preservation_or_multi_lora but
# returns the per-query gates so we can AND/OR-compose with another gate.
# ===========================================================================

def _or_multi_lora_pass(
    variant: str,
    task: str,
    K_target: int,
    lora_list: list[str],
    queries: dict,
    corpus: dict,
    q_r: np.ndarray,
    d_r: np.ndarray,
    d_ids: list[str],
    sim_r: np.ndarray,
    top1_r: np.ndarray,
    pre_confident: np.ndarray,
    d_fs_r: np.ndarray,
) -> np.ndarray:
    """Compute the OR-multi-LoRA preservation pass per query (P91 gate).

    Returns boolean array of length Nq: True iff (pre_confident) AND
    (any of K_keep_L >= ceil(K/2) for L in lora_list).
    """
    Nq, Nd = sim_r.shape
    K = min(K_target, Nd)
    majority = (K + 1) // 2

    topK_idx = np.argpartition(-sim_r, kth=K - 1, axis=1)[:, :K]
    row = np.arange(Nq)[:, None]
    topK_sorted = topK_idx[row, np.argsort(-sim_r[row, topK_idx], axis=1)]

    fs_texts = first_sentence_texts(corpus, d_ids, cap_chars=500)

    active_q = np.where(pre_confident)[0]
    Nactive = len(active_q)

    pass_per_lora: dict[str, np.ndarray] = {}
    pass_per_lora["retrieval"] = np.zeros(Nq, dtype=bool)

    if Nactive > 0 and "retrieval" in lora_list:
        q_sub = q_r[active_q]
        topK_sub = topK_sorted[active_q]
        top1_sub = top1_r[active_q]
        keep = np.zeros(Nactive, dtype=np.int32)
        for k in range(K):
            anchor = d_fs_r[topK_sub[:, k]]
            w = (q_sub * anchor).sum(axis=1).clip(min=0.0)[:, None]
            q_amp = l2norm(q_sub + w * anchor)
            sim_amp = pair_sim(q_amp, d_r)
            new_top1 = np.argmax(sim_amp, axis=1)
            keep += (new_top1 == top1_sub).astype(np.int32)
        pass_per_lora["retrieval"][active_q] = keep >= majority

    other_loras = [L for L in lora_list if L != "retrieval"]
    for L in other_loras:
        q_L, d_L, _, _ = encode_query_doc(variant, L, queries, corpus, task)
        q_L = l2norm(q_L); d_L = l2norm(d_L)
        d_fs_L = l2norm(
            encode_texts(variant, L, fs_texts,
                         cache_tag=f"{task}-D-firstsent-{L}", role="D")
        )
        _ = pair_sim(q_L, d_L)  # 1x baseline under L (counted)

        pass_arr = np.zeros(Nq, dtype=bool)
        if Nactive > 0:
            q_sub_L = q_L[active_q]
            top1_sub = top1_r[active_q]
            topK_sub = topK_sorted[active_q]
            keep_L = np.zeros(Nactive, dtype=np.int32)
            for k in range(K):
                anchor_L = d_fs_L[topK_sub[:, k]]
                w_L = (q_sub_L * anchor_L).sum(axis=1).clip(min=0.0)[:, None]
                q_amp_L = l2norm(q_sub_L + w_L * anchor_L)
                sim_amp_L = pair_sim(q_amp_L, d_L)
                new_top1_L = np.argmax(sim_amp_L, axis=1)
                keep_L += (new_top1_L == top1_sub).astype(np.int32)
            pass_arr[active_q] = keep_L >= majority
        pass_per_lora[L] = pass_arr
        del q_L, d_L, d_fs_L

    pass_any = np.zeros(Nq, dtype=bool)
    for L in lora_list:
        pass_any = pass_any | pass_per_lora[L]
    return pre_confident & pass_any


# ===========================================================================
# P92 : OR-quad-LoRA AND chunk-redundancy (orthogonal-decision AND)
# ===========================================================================

_P92_K = 20


@register_program(
    name="P92_OR_quad_AND_chunk_redundancy",
    motivation=(
        "AND-composition of TWO ORTHOGONAL-DECISION gates. Combines "
        "P91's OR-quad-LoRA preservation gate (QUERY-side confidence "
        "across 4 substrates) with P77's doc-chunk K>=2 redundancy gate "
        "(DOC-side structural filter on top-1 candidate). Per-query: "
        "do_amp = pre_confident & or_quad_pass & chunk_K2_pass. The two "
        "gates target different failure modes (preservation across "
        "substrates vs structural agreement within doc), so AND "
        "narrows precision without the redundancy-vetoes-redundancy "
        "pathology that killed P82 (which AND-composed two SAME-axis "
        "filters). If avg climbs above P77 +0.0236 (the OR-ceiling-busting "
        "lever), this validates Principle 7 broadening: AND only when "
        "gates decide on different axes, OR when same axis. Hyperparam=1 "
        "(K=20 fixed; matches P91 to isolate the chunk-AND lift). "
        "Predicted cost ~45x (P91 base + chunk dot products are scalar "
        "in pair_evals). Embodies Principles 1, 4, 5, 6, 7."
    ),
    parent="P91_K20_preservation_OR_quad_lora",
    hyperparams=1,
    generation=35,
)
def p92_OR_quad_AND_chunk_redundancy(variant: str, task: str) -> dict:
    queries, corpus, qrels = load_mteb_task(task)
    q_r, d_r, q_ids, d_ids = encode_query_doc(variant, "retrieval", queries, corpus, task)
    q_r = l2norm(q_r); d_r = l2norm(d_r)

    sim_r = pair_sim(q_r, d_r)  # 1x retrieval baseline
    Nq, Nd = sim_r.shape
    pre_confident, top1_r, _ = _gap_confident(sim_r, k=10)

    fs_texts = first_sentence_texts(corpus, d_ids, cap_chars=500)
    d_fs_r = l2norm(
        encode_texts(variant, "retrieval", fs_texts,
                     cache_tag=f"{task}-D-firstsent", role="D")
    )

    # Chunk-redundancy gate (doc-side, P77 mechanism).
    chunk_pass = _chunk_redundancy_pass(
        variant, task, corpus, d_ids,
        q_r, d_r, sim_r, top1_r,
        n_chunks=4, k_red_threshold=2, top_n_for_median=100,
    )

    # OR-quad-LoRA preservation gate (query-side, P91 mechanism).
    or_pass = _or_multi_lora_pass(
        variant, task, _P92_K,
        lora_list=["retrieval", "text-matching", "classification", "clustering"],
        queries=queries, corpus=corpus,
        q_r=q_r, d_r=d_r, d_ids=d_ids,
        sim_r=sim_r, top1_r=top1_r,
        pre_confident=pre_confident, d_fs_r=d_fs_r,
    )

    do_amp = pre_confident & or_pass & chunk_pass

    # Final canonical amp emission (P20 form, retrieval-LoRA, first-sent anchor).
    anchor_final = d_fs_r[top1_r]
    w_final = (q_r * anchor_final).sum(axis=1).clip(min=0.0)[:, None]
    q_amp_final = l2norm(q_r + w_final * anchor_final)
    sim_amp_final = pair_sim(q_amp_final, d_r)  # 1x

    sim_out = np.where(do_amp[:, None], sim_amp_final, sim_r)
    return score_results(rank_to_results(sim_out, q_ids, d_ids, top_k=1000),
                         qrels, k_values=K_VALUES)


# ===========================================================================
# P93 : K=160 OR dual-LoRA (HIGH-COST SLOT, K-doubled from P89)
# ===========================================================================

_P93_K = 160


@register_program(
    name="P93_K160_preservation_OR_dual_lora",
    motivation=(
        "HIGH-COST SLOT for gen 35. SAME OR-composition + two LoRAs "
        "(retrieval + text-matching) + canonical P20 amp emission as "
        "P88/P89, K doubled 80 -> 160 per gen-34's high-cost doubling "
        "directive (previous high-cost = P89 at 79.59x, projecting "
        "~159x mean). Tests whether K-doubling has positive marginal "
        "returns past K=80 OR whether OR-union pass rate has saturated. "
        "Definitive K-axis closure point: if P93 ties P89 at +0.0234, "
        "K-axis is exhausted at K=80 and the avg-ceiling lever is "
        "officially structural recombination (P92, P94), NOT K-scaling. "
        "If P93 lifts above +0.0234 cleanly, K=320 is next gen's "
        "high-cost. Embodies Principles 1 (per-query OR gate), 4 (multi-"
        "LoRA as binary gates not fused scores), 5 (K=160 >> minimum), "
        "6 (cost on parallel amps consumed as 2 OR-binary gates), 7 "
        "(OR-composition over orthogonal LoRA substrates)."
    ),
    parent="P89_K80_preservation_OR_dual_lora",
    hyperparams=1,
    generation=35,
)
def p93_K160_preservation_OR_dual_lora(variant: str, task: str) -> dict:
    return _preservation_or_multi_lora(
        variant, task, K_target=_P93_K,
        lora_list=["retrieval", "text-matching"],
    )


# ===========================================================================
# P94 : stratified P77 -> P91 cascade (per-query lever selection)
# ===========================================================================

_P94_K = 20


@register_program(
    name="P94_stratified_chunk_then_OR_quad",
    motivation=(
        "STRATIFIED CASCADE per gen-34 steer item 3. Two-stage per-query "
        "gate, per-query lever selection (NOT fusion). Stage 1: P77 "
        "chunk-redundancy gate -- amp fires when (pre_confident AND "
        "k_red >= 2 of 4 chunks above per-query top-100 median). Stage "
        "2 (on stage-1 SKIPPED queries): P91 OR-quad-LoRA preservation "
        "gate -- amp fires when (pre_confident AND (pass_R | pass_M | "
        "pass_C | pass_Cl)). For each query, AT MOST ONE stage emits an "
        "amp (cascade is mutually exclusive). Stage 1 is the cheap "
        "high-precision path (P77 won +0.0236 avg at 2x); stage 2 "
        "catches confident queries where chunk gate vetoes structurally "
        "but OR-quad confidence still survives (different failure "
        "mechanism). Predicted cost: P77 (~2x) + P91 (~43x scaled by "
        "stage-1-skip-rate ~0.7) = ~32x mean. If avg climbs above P77 "
        "+0.0236 with min at +0.0014, stratified composition wins: "
        "different gates work on different queries, NOT on the same "
        "query. Hyperparam=1 (K=20 stage-2; matches P91). Embodies "
        "Principles 1 (per-query gates at both stages), 4 (LoRAs as "
        "gates), 5 (K>=2), 6, 7 (compose structurally-different gates "
        "ON DISJOINT QUERY SUBSETS)."
    ),
    parent="P77_doc_chunk_K2_redundancy_gate",
    hyperparams=1,
    generation=35,
)
def p94_stratified_chunk_then_OR_quad(variant: str, task: str) -> dict:
    queries, corpus, qrels = load_mteb_task(task)
    q_r, d_r, q_ids, d_ids = encode_query_doc(variant, "retrieval", queries, corpus, task)
    q_r = l2norm(q_r); d_r = l2norm(d_r)

    sim_r = pair_sim(q_r, d_r)  # 1x
    Nq, Nd = sim_r.shape
    pre_confident, top1_r, _ = _gap_confident(sim_r, k=10)

    fs_texts = first_sentence_texts(corpus, d_ids, cap_chars=500)
    d_fs_r = l2norm(
        encode_texts(variant, "retrieval", fs_texts,
                     cache_tag=f"{task}-D-firstsent", role="D")
    )

    # ----- Stage 1: P77 chunk-redundancy gate -----
    chunk_pass = _chunk_redundancy_pass(
        variant, task, corpus, d_ids,
        q_r, d_r, sim_r, top1_r,
        n_chunks=4, k_red_threshold=2, top_n_for_median=100,
    )
    stage1_amp = pre_confident & chunk_pass

    # ----- Stage 2: P91 OR-quad-LoRA preservation gate on STAGE-1 SKIPPED -----
    # Restrict OR-quad to queries that did NOT amp in stage 1, AND were
    # pre_confident (otherwise neither stage applies).
    stage2_eligible = pre_confident & (~chunk_pass)

    or_pass = _or_multi_lora_pass(
        variant, task, _P94_K,
        lora_list=["retrieval", "text-matching", "classification", "clustering"],
        queries=queries, corpus=corpus,
        q_r=q_r, d_r=d_r, d_ids=d_ids,
        sim_r=sim_r, top1_r=top1_r,
        # Limit OR-quad's expensive amp loop to stage-2-eligible queries
        # only (cost reduction: ~30% of queries instead of 100%).
        pre_confident=stage2_eligible, d_fs_r=d_fs_r,
    )
    stage2_amp = stage2_eligible & or_pass

    do_amp = stage1_amp | stage2_amp

    # Final canonical amp emission (same form for both stages: first-sent
    # of retrieval-LoRA top-1).
    anchor_final = d_fs_r[top1_r]
    w_final = (q_r * anchor_final).sum(axis=1).clip(min=0.0)[:, None]
    q_amp_final = l2norm(q_r + w_final * anchor_final)
    sim_amp_final = pair_sim(q_amp_final, d_r)  # 1x

    sim_out = np.where(do_amp[:, None], sim_amp_final, sim_r)
    return score_results(rank_to_results(sim_out, q_ids, d_ids, top_k=1000),
                         qrels, k_values=K_VALUES)
