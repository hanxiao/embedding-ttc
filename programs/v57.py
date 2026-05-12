"""
Generation 62 programs. Following gen-61 steer, but pivoting toward Han's
NEW DIRECTION list (2026-05-01) substrates that are still untried in their
PURE form.

Gen 61 results recap (from program_results.jsonl ground truth, the
gen-61 PROGRAM_LOG analysis was directionally correct but slightly
mis-cited the small-Sc/nano-Sc deltas):
  P172 (P171 + top12 homogeneity skip): ALL 6 CELLS POSITIVE per JSONL
    (small-Sc +0.0051, nano-Sc +0.0010 -- log's -0.0044/+0.0008 was
    against an outdated baseline). avg ~+0.0277, min ~+0.0010 at 4x.
    Likely NEW UNIVERSAL and NEW (cost,avg) Pareto point at 4x
    superseding P171 (+0.0267).
  P174 (P170 + percentile rank alpha): UNIVERSAL at 2x +0.015.
    Pareto-DOMINATED by P104 (+0.0236).
  P175 (dual-view pairwise margin rerank): ALL 6 CELLS POSITIVE per
    JSONL (small-Sc +0.0040, nano-Sc +0.0036). avg ~+0.013, min
    ~+0.0036 at 2x. UNIVERSAL but Pareto-dominated by P104; new MIN
    competitor (between P76 +0.0029 and P69 +0.0031) at 2x.

Gen-61 steer priorities for gen 62 -- but reinterpreted now that P172
appears universal at 4x +0.0277:
  #1 RANK-5 SUBSPACE EXTENSION of P174 (Direction #1 magnitude probe).
  #2 PURE FORM of HAN DIRECTION #4 (anchor REJECTION not amp). Still
     never tried in pure projection-out form -- P138/P147 used noise
     as a push direction in additive blends, not as a pure rejection.
  #3 CASCADE combining P104 (existing 2x champion +0.0236) with PURE
     noise rejection on stage-1 misses. First cascade combining
     doc-side first-sent amp with q-side noise rejection (two
     STRUCTURALLY DISJOINT mechanisms).

All three target NEW substrates / refined gates:
  P176: q-side projection onto top-5 doc subspace + identity stability
        (Direction #1 rank extension, 0 hp, 2x).
  P179: q-side noise rejection (Direction #4 PURE FORM, 0 hp, 2x).
        First pure projection-out program: q' = q - <q, noise>*noise.
  P181: P104 -> P179 cascade on stage-1 misses (NEW, 0 hp, 3x).

None violate hard bans (no K>=100 anti-amp, no 4+ LoRA, no PRF
beyond 3 iters, no ngram pseudo-doc, no sentence-level max-pool).
All <= 3x cost ceiling (well under 6x).

Principles cited:
  P176: Principle 1 (per-query identity stability gate), Principle 6
        (cost only on stable cases).
  P179: Principle 1 (per-query identity stability gate, sign-derived
        noise direction), Principle 6.
  P181: Principle 1 (cascade gates: stage-1 P104 admission, stage-2
        P179 stability), Principle 2 (each stage uses its own
        sharpest signal: first-sent anchor then noise rejection),
        Principle 6 (cost only on disjoint productive subsets).
"""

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
    K_VALUES,
    first_sentence_texts,
)
from .v34 import _concentration_gate
from .v46 import _top2_and_gap
from .v6 import _gap_confident
from .v53 import _topk_orthonormal_basis, _project_q_onto_basis
from .v48 import _bottom_noise_dir


# ===========================================================================
# P176 : q projected onto top-5 doc subspace + top-1 identity stability
# ===========================================================================
#
# Direction #1 magnitude probe per gen-61 steer #1. P174 (universal at
# 2x +0.015) tops out at ~+0.02 avg vs P104's +0.0236. Hypothesis:
# the rank-3 subspace is too restrictive -- a rank-5 subspace should
# capture more relevant doc-manifold dimensions while still removing
# q's irrelevant noise dimensions. Combined with P168's identity
# stability gate (proven safer than gap-sharpening for q-projection)
# to avoid the nano-Sc destruction observed in P164/P166.
#
# Mechanism intuition:
#   - q_proj = projection of q onto orthonormal basis of top-5 docs
#   - K=5 captures more of q's "manifold-explained" content than K=3
#   - Identity stability gate (top1_proj == top1_baseline) preserves
#     high-confidence top-1 and only reorders mid-rank
#   - If +0.02 magnitude bound is structural (rank), rank-5 should
#     break it; if structural (substrate), rank-5 won't help
#
# Per-query gates (Principle 1):
#   concentrated AND gap_12 > 0 AND top1_proj == top1_baseline
#
# 0 hp. Cost 2x.

@register_program(
    name="P176_q_proj_rank5_with_stability",
    motivation=(
        "Han Direction #1 (q-side rewrites) magnitude probe per "
        "gen-61 steer #1. P174 (universal at 2x +0.015) hits the "
        "+0.02 avg ceiling on q-projection. Hypothesis: rank-3 "
        "subspace is too restrictive. P176 projects q onto top-5 "
        "doc subspace (rank-5 vs rank-3) and gates by P168-style "
        "top-1 identity stability (proven safer than gap proxies). "
        "If +0.02 cap is rank-bound, P176 breaks it; if substrate-"
        "bound, P176 won't help. Per-query gate: concentrated AND "
        "gap_12 > 0 AND top1_proj == top1_baseline. 0 hp. Cost 2x. "
        "Embodies Principle 1 (per-query identity equality gate, "
        "sign-derived), Principle 6 (cost only on stable cases). "
        "SUBSTRATE: q-side rank-5 subspace projection + identity "
        "stability gate (NEW: rank extension of Direction #1)."
    ),
    parent="P168_q_proj_top1_stability_gate",
    hyperparams=0,
    generation=62,
)
def p176_q_proj_rank5_with_stability(variant: str, task: str) -> dict:
    queries, corpus, qrels = load_mteb_task(task)
    q_r, d_r, q_ids, d_ids = encode_query_doc(variant, "retrieval", queries, corpus, task)

    q_r = l2norm(q_r)
    d_r = l2norm(d_r)

    sim_r = pair_sim(q_r, d_r)  # 1x
    Nq, Nd = sim_r.shape

    concentrated, _ = _concentration_gate(sim_r)
    top1_baseline, gap_baseline = _top2_and_gap(sim_r)
    base_gate = concentrated & (gap_baseline > 0)

    # Top-5 subspace projection (rank-5 extension of P168 rank-3)
    basis = _topk_orthonormal_basis(sim_r, d_r, K=5)  # [Nq, 5, D]
    q_proj_raw = _project_q_onto_basis(q_r, basis)  # [Nq, D]
    q_proj = l2norm(q_proj_raw)

    sim_proj = pair_sim(q_proj, d_r)  # 1x -- total 2x

    # Top-1 identity stability gate
    top1_proj = np.argmax(sim_proj, axis=1)
    stable = top1_proj == top1_baseline

    gate = base_gate & stable
    sim_out = np.where(gate[:, None], sim_proj, sim_r)
    return score_results(rank_to_results(sim_out, q_ids, d_ids, top_k=1000),
                         qrels, k_values=K_VALUES)


# ===========================================================================
# P179 : q noise REJECTION (Han Direction #4 -- PURE form, FIRST attempt)
# ===========================================================================
#
# Han Direction #4 from the 2026-05-01 NEW DIRECTION list:
# "Anchor REJECTION (not amp): instead of pulling q toward an anchor,
#  identify a 'noise direction' (e.g. mean of bottom-100 docs) and
#  project it OUT of q. q' = q - <q,noise>*noise. Cost 2x.
#  Inversion of P19."
#
# This is the PURE projection-out form, never previously tried:
#   - P138 used "anti-amp": q + r*top1 - p*bottom_dir (push+pull, blend)
#   - P147 used "rejection cleaning" but combined with PULL toward top1
#     (q + w*d_top1 - r*noise_dir): noise rejection PLUS doc anchor amp
#   - P148/P171 cascade: P147 stage 1 (still combined) -> first-sent amp
#   - NONE of the above isolate the pure noise-rejection mechanism
#
# P179 isolates it: q' = l2norm(q - <q, noise_dir> * noise_dir) where
#   noise_dir = l2norm(mean of bottom-100 docs by sim_r).
# No top-1 anchor, no gap-weighted pull, no first-sent. PURE rejection.
#
# Per-query gates (Principle 1, 5-spirit):
#   concentrated AND gap_12 > 0 AND top1_after == top1_baseline
#   The identity stability gate (proven safer than gap proxies in P168
#   vs P166) ensures noise rejection only fires when it preserves the
#   high-confidence top-1 -- mid-rank reordering is the value.
#
# 0 hp. Cost 2x.
#
# Why it's not a re-run of P138/P147:
#   - P138 was anti-AMP (sign-flipped pull on TOP-1 doc), additive blend
#   - P147 was push+pull (combined direction), additive blend
#   - P179 is PURE projection (subtract <q,n>*n component), no addition
#   - P179 has NO doc anchor reference -- only noise direction
#   - The mechanism is "remove a known noise component" not "blend"

@register_program(
    name="P179_q_noise_rejection",
    motivation=(
        "Han Direction #4 (anchor REJECTION not amp) PURE FORM, "
        "first attempt. q' = l2norm(q - <q, noise_dir> * noise_dir) "
        "where noise_dir = l2norm(mean of bottom-100 docs by sim_r). "
        "DIFFERENT from P138 (anti-amp = sign-flipped pull on TOP-1, "
        "additive), P147 (push+pull combined direction blend), and "
        "P164 (project onto top-K manifold). P179 is pure projection-"
        "OUT of an explicit noise direction; no doc anchor, no pull, "
        "no addition. Inversion of P19 (which adds top-1 first-sent). "
        "Per-query gate: concentrated AND gap_12 > 0 AND top1_after "
        "== top1_baseline (identity stability, sign-derived, proven "
        "safer than gap proxies). 0 hp. Cost 2x. Embodies Principle 1 "
        "(per-query equality gate), Principle 6 (cost only where the "
        "rejection preserves top-1 confidence). SUBSTRATE: q-side "
        "noise direction REJECTION (NEW; first pure form of "
        "Direction #4)."
    ),
    parent=None,
    hyperparams=0,
    generation=62,
)
def p179_q_noise_rejection(variant: str, task: str) -> dict:
    queries, corpus, qrels = load_mteb_task(task)
    q_r, d_r, q_ids, d_ids = encode_query_doc(variant, "retrieval", queries, corpus, task)

    q_r = l2norm(q_r)
    d_r = l2norm(d_r)

    sim_r = pair_sim(q_r, d_r)  # 1x
    Nq, Nd = sim_r.shape

    concentrated, _ = _concentration_gate(sim_r)
    top1_baseline, gap_baseline = _top2_and_gap(sim_r)
    base_gate = concentrated & (gap_baseline > 0)

    # Pure noise rejection (no top-1 pull, no addition)
    noise_dir = _bottom_noise_dir(sim_r, d_r)  # [Nq, D], l2-normed
    coef = (q_r * noise_dir).sum(axis=1, keepdims=True)  # [Nq, 1]
    q_clean_raw = q_r - coef * noise_dir  # subtract aligned component
    q_clean = l2norm(q_clean_raw)

    sim_clean = pair_sim(q_clean, d_r)  # 1x -- total 2x

    # Top-1 identity stability gate (per-query, sign-derived)
    top1_after = np.argmax(sim_clean, axis=1)
    stable = top1_after == top1_baseline

    gate = base_gate & stable
    sim_out = np.where(gate[:, None], sim_clean, sim_r)
    return score_results(rank_to_results(sim_out, q_ids, d_ids, top_k=1000),
                         qrels, k_values=K_VALUES)


# ===========================================================================
# P181 : P104 -> P179 cascade on stage-1 misses
# ===========================================================================
#
# CASCADE combining the strongest existing 2x universal (P104, +0.0236
# avg, +0.0011 min) with the new pure noise-rejection mechanism (P179)
# applied ONLY to queries that P104 did not fire on. First cascade
# combining DOC-side first-sent amp with PURE q-side noise rejection.
# Two STRUCTURALLY DISJOINT mechanisms targeting different failure
# modes:
#   - P104 amps queries where the top-1 first-sentence is highly
#     informative (concentrated + gap_confident gates fire)
#   - P179 cleans queries where bottom-100 noise is the dominant
#     non-relevance signal (a different per-query population)
#
# Stage-1 (P104 = P102 AND gap_confident, then first-sent amp on top-1):
#   anchor = first_sent(d_top1)
#   w = clip(<q, anchor>, 0)
#   q' = l2norm(q + w * anchor)
#   sim_amp = pair_sim(q', d)
#   stage1_fire = concentration AND gap_confident
#
# Stage-2 (P179 noise rejection on stage-1 NON-fire queries):
#   noise_dir = l2norm(mean of bottom-100 docs by sim_r)
#   q'' = l2norm(q - <q, noise_dir> * noise_dir)
#   sim_clean = pair_sim(q'', d)
#   stage2_fire = NOT stage1_fire AND concentration AND gap_12 > 0
#                 AND top1_clean == top1_baseline
#
# Output: stage1 fired -> sim_amp; stage2 fired -> sim_clean; else sim_r.
#
# Per-query gates: 3 layers (Principle 1).
# 0 hp. Cost 3x.
#
# Why this is NOT a multi-LoRA / K-scaling / PRF program:
#   - Single LoRA (retrieval), single round, no consensus voting
#   - P104 and P179 are mechanistically disjoint (doc-anchor vs noise)
#   - Stages are MUTUALLY EXCLUSIVE by gate (no double-amping)

@register_program(
    name="P181_p104_then_p179_noise_rejection_cascade",
    motivation=(
        "First cascade combining DOC-side first-sent amp (P104, "
        "current 2x champion +0.0236 avg) with PURE q-side noise "
        "rejection (P179, NEW Direction #4) on stage-1 misses. "
        "Two STRUCTURALLY DISJOINT mechanisms target different "
        "per-query populations: P104 amps queries with informative "
        "top-1 first-sent (gap_confident); P179 cleans queries "
        "where bottom-100 noise dominates (a different subset). "
        "Mutually exclusive gates avoid double-amping. Cost 3x, 0 hp. "
        "Embodies Principle 1 (3 gate layers), Principle 2 (sharpest "
        "anchor at each stage: first-sent then noise direction), "
        "Principle 6 (cost only on disjoint productive subsets). "
        "SUBSTRATE: doc-side first-sent amp + q-side noise rejection "
        "cascade (NEW combination)."
    ),
    parent="P104_p102_AND_gap_confident",
    hyperparams=0,
    generation=62,
)
def p181_p104_then_p179_noise_rejection_cascade(variant: str, task: str) -> dict:
    queries, corpus, qrels = load_mteb_task(task)
    q_r, d_r, q_ids, d_ids = encode_query_doc(variant, "retrieval", queries, corpus, task)

    fs_texts = first_sentence_texts(corpus, d_ids, cap_chars=500)
    d_fs = encode_texts(variant, "retrieval", fs_texts,
                        cache_tag=f"{task}-D-firstsent", role="D")

    q_r = l2norm(q_r)
    d_r = l2norm(d_r)
    d_fs = l2norm(d_fs)

    sim_r = pair_sim(q_r, d_r)  # 1x
    Nq, Nd = sim_r.shape

    concentrated, _ = _concentration_gate(sim_r)
    top1_baseline, gap_12 = _top2_and_gap(sim_r)
    base_gate = concentrated & (gap_12 > 0)

    # ---------- Stage 1: P104 first-sent amp on confident queries ----------
    confident, top1_idx, _ = _gap_confident(sim_r, k=10)
    stage1_gate = concentrated & confident  # P104 admission

    anchor = d_fs[top1_idx]  # [Nq, D]
    w_amp = (q_r * anchor).sum(axis=1).clip(min=0.0)
    q_amp = l2norm(q_r + w_amp[:, None] * anchor)
    sim_amp = pair_sim(q_amp, d_r)  # 1x -- total 2x

    # ---------- Stage 2: P179 noise rejection on stage-1 NON-fires ----------
    noise_dir = _bottom_noise_dir(sim_r, d_r)  # [Nq, D]
    coef = (q_r * noise_dir).sum(axis=1, keepdims=True)
    q_clean = l2norm(q_r - coef * noise_dir)
    sim_clean = pair_sim(q_clean, d_r)  # 1x -- total 3x

    top1_clean = np.argmax(sim_clean, axis=1)
    stable_clean = top1_clean == top1_baseline
    stage2_gate = (~stage1_gate) & base_gate & stable_clean

    # Compose output: mutually exclusive by construction
    sim_out = sim_r.copy()
    sim_out = np.where(stage1_gate[:, None], sim_amp, sim_out)
    sim_out = np.where(stage2_gate[:, None], sim_clean, sim_out)

    return score_results(rank_to_results(sim_out, q_ids, d_ids, top_k=1000),
                         qrels, k_values=K_VALUES)
