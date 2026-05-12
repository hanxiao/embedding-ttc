"""
Generation 72 programs. Following gen-71 steer:

  - Steer #1(b): P212_p210_with_chunk_subgate -- P210 substrate (weight-
    decoupled l2-mix, qd_top1 weight, K=3 gap-confident gate) AND-composed
    with P77's doc-chunk K>=2 redundancy gate as Sc-protective sub-gate.
    P210 ties P104 on avg (+0.0236 @ 2x) but fails universality on
    nano-Sc -0.0030. The chunk redundancy gate successfully Sc-protects
    P77 (universal) by vetoing top-1 docs where only 1 of 4 chunks
    matches -- exactly the SciFact false-positive signature (single-
    passage evidence in a long doc). AND-composing on DIFFERENT decision
    axes (query-side gap confidence AND doc-side chunk redundancy) should
    NOT degenerate to a no-op (unlike P92 gen-35 where both gates were
    query-side and hierarchically nested). Cost 2x pair_evals. 0 hp.
    SUBSTRATE: weight-decoupled Direction #1 l2-mix + doc-side chunk
    redundancy sub-gate (NEW gate composition on l2-mix substrate).

  - Steer #2: P213_post_p104_pseudo_doc_rank_clip -- P211 substrate
    (post-P104 pseudo-doc rerank) but RANK-CLIPPED: pseudo-doc only
    reranks positions 2-K, NEVER touches top-1. P211 was 5/6 positive
    at +0.0183 avg, blocked by nano-Sc -0.0001 (1bp). The failure mode:
    the pseudo-doc rerank subtly shifted secondary docs enough to nudge
    nDCG@5 for the 1bp nano-Sc loss even though top-1 was correct. By
    PINNING top-1 from P104 and only letting pseudo-doc refine the rest,
    we preserve P104's correct top-1 decisions while extracting the
    secondary-position lift. Cost 3x. 0 hp. SUBSTRATE: rank-clipped
    post-stage pseudo-doc (NEW; categorically distinct from P211 which
    allows full rerank including top-1).

  - Steer #3: P214_p104_p210_intersection_gate -- DUAL-SUBSTRATE
    intersection gate at cost 3x. Run BOTH P104 anchor-amp AND P210
    l2-mix; fire ONLY when both substrates AGREE on top-1 doc identity.
    Final score = sim from whichever substrate has higher gap_12 on the
    agreed top-1 (per-query substrate selector, sign-derived). If they
    disagree, fall back to baseline. The disagreement-veto is a
    STRUCTURAL Sc-protector: P210's nano-Sc failures happen precisely
    when P210's l2-mix pulls q toward a different top-1 than P104's
    anchor-amp -- the intersection gate catches these. Cost 3x = sim_r
    + sim_amp + sim_proj. 0 hp. SUBSTRATE: dual-substrate intersection
    with per-query substrate selector (NEW; no prior program fuses
    P104 + P210 via agreement gate).

All three programs:
- 0 hp
- cost <= 3x (within ceiling of 6x)
- No banned archetypes
- Each has a per-query gate (Principle 1)
- Each explores a NEW substrate/gate composition

Principles cited:
- P212: Principle 1 (per-query K=3 gap + chunk K>=2 AND-gate),
        Principle 2 (full d_top1 weighted by qd_top1, same as P210),
        Principle 5 (K>=2 chunk redundancy),
        Principle 6 (cost 2x pair_evals).
- P213: Principle 1 (cross-stage agreement + rank-clip gate),
        Principle 2 (POST-AMP top-3 centroid as pseudo-doc anchor),
        Principle 6 (cost 3x).
- P214: Principle 1 (cross-substrate top-1 AGREEMENT sign gate),
        Principle 4 (dual-substrate as gate, not score-fusion),
        Principle 6 (cost 3x).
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
    first_sentence_texts,
    K_VALUES,
)
from .v25 import _doc_chunk_texts
from .v34 import _concentration_gate
from .v6 import _gap_confident
from .v64 import _k3_gap_confident_gate


# ===========================================================================
# P212 : P210 L2-MIX (WEIGHT-DECOUPLED) + P77 CHUNK REDUNDANCY SUB-GATE
# ===========================================================================
#
# Lineage: P210 (gen-71, avg +0.0236 @ 2x, 5/6 positive, nano-Sc -0.0030)
#        + P77  (gen-30, avg +0.0236 @ 2x, universal, chunk K>=2 gate)
#
# P210 matches P104 avg ceiling at 2x but fails on nano-Sc. The K=3
# gap-confident gate admits a destructive nano-Sc subset that doesn't
# appear on the anchor-amp substrate. P77's chunk redundancy gate
# operates on a DIFFERENT decision axis (doc-side: does the top-1 doc
# have K>=2 chunks matching q above per-query median?) and successfully
# protects Sc on the anchor-amp substrate. AND-composing these two gates
# (query-side gap confidence AND doc-side chunk redundancy) should veto
# the P210 nano-Sc destructive admits without removing productive
# NF/Ar admits.
#
# Key distinction from P92 (gen-35): P92 AND-composed OR-quad (query-side)
# with chunk-redundancy (doc-side) and got a STRICT CLONE of OR-quad
# because the chunk-pass set CONTAINED the OR-quad-pass set. Here, the
# l2-mix substrate is structurally different from anchor-amp: the pass
# sets may NOT be hierarchically nested because l2-mix moves q toward
# d_top1 in embedding space (changing the effective query direction)
# while anchor-amp moves q toward the first-sentence extract (different
# direction). The chunk gate's behavior on the l2-mix pass set is
# therefore unpredictable from prior data.
#
# Cost: 2x pair_evals (sim_r + sim_proj). Chunk dot products are
# per-query scalars, not full (q,d) pair evaluations. 0 hp.

_P212_N_CHUNKS = 4

@register_program(
    name="P212_p210_with_chunk_subgate",
    motivation=(
        "Gen-71 steer #1(b): P210 ties P104 avg (+0.0236) at 2x but "
        "fails universality on nano-Sc -0.0030. The K=3 gap-confident "
        "gate admits a destructive nano-Sc subset on the l2-mix substrate "
        "that doesn't appear on anchor-amp. P77's doc-chunk K>=2 "
        "redundancy gate (doc-side) successfully Sc-protects on the "
        "anchor-amp substrate. AND-composing P210's query-side K=3 gate "
        "with P77's doc-side chunk gate targets DIFFERENT decision axes "
        "(gap confidence vs doc structural redundancy) -- the two gates "
        "should have independent error sets, so AND narrows the destructive "
        "admits without killing productive ones. Cost 2x pair_evals. "
        "0 hp. Embodies Principles 1 (per-query AND-gate on two "
        "orthogonal axes), 2 (full d_top1 weighted by qd_top1), "
        "5 (K>=2 chunk redundancy), 6 (cost 2x). "
        "SUBSTRATE: weight-decoupled Direction #1 l2-mix with doc-side "
        "chunk redundancy sub-gate (NEW gate composition; categorically "
        "distinct from standalone P210 or P77)."
    ),
    parent="P210_l2mix_qd_top1_weight_K3_gate",
    hyperparams=0,
    generation=72,
)
def p212_p210_with_chunk_subgate(variant: str, task: str) -> dict:
    queries, corpus, qrels = load_mteb_task(task)
    q_r, d_r, q_ids, d_ids = encode_query_doc(
        variant, "retrieval", queries, corpus, task
    )

    # Encode doc chunks for redundancy gate
    chunk_texts_per_chunk = _doc_chunk_texts(
        corpus, d_ids, n_chunks=_P212_N_CHUNKS, cap_chars=800
    )
    d_chunks = []
    for ci in range(_P212_N_CHUNKS):
        d_ci = encode_texts(
            variant, "retrieval", chunk_texts_per_chunk[ci],
            cache_tag=f"{task}-D-chunk{ci+1}of{_P212_N_CHUNKS}", role="D"
        )
        d_chunks.append(l2norm(d_ci))

    q_r = l2norm(q_r)
    d_r = l2norm(d_r)

    sim_r = pair_sim(q_r, d_r)  # 1x
    Nq, Nd = sim_r.shape

    # --- P210 substrate: l2-mix with qd_top1 weight ---
    top1_idx = np.argmax(sim_r, axis=1)
    d_top1 = d_r[top1_idx]
    qd_top1 = sim_r[np.arange(Nq), top1_idx]

    w = np.clip(qd_top1, 0, None)[:, None]
    q_mix = l2norm(q_r + w * d_top1)
    sim_proj = pair_sim(q_mix, d_r)  # 1x -- total 2x

    # --- Gate 1: K=3 gap-confident + concentration (P210's gate) ---
    concentrated, _ = _concentration_gate(sim_r)
    k3_gate = _k3_gap_confident_gate(sim_r)
    gate_p210 = concentrated & k3_gate

    # --- Gate 2: P77's chunk K>=2 redundancy (doc-side) ---
    # Per-query top-100 baseline median cos
    top_n = min(100, Nd)
    topN_idx = np.argpartition(-sim_r, kth=top_n - 1, axis=1)[:, :top_n]
    rows = np.arange(Nq)[:, None]
    topN_vals = sim_r[rows, topN_idx]
    median_per_q = np.median(topN_vals, axis=1)

    # Count top-1 doc's chunks above per-query median
    k_red = np.zeros(Nq, dtype=np.int32)
    for ci in range(_P212_N_CHUNKS):
        chunk_emb_top1 = d_chunks[ci][top1_idx]
        chunk_cos = (q_r * chunk_emb_top1).sum(axis=1)
        k_red += (chunk_cos > median_per_q).astype(np.int32)
    chunk_pass = k_red >= 2

    # --- AND-compose both gates ---
    do_amp = gate_p210 & chunk_pass

    sim_out = np.where(do_amp[:, None], sim_proj, sim_r)
    return score_results(
        rank_to_results(sim_out, q_ids, d_ids, top_k=1000),
        qrels, k_values=K_VALUES,
    )


# ===========================================================================
# P213 : POST-P104 PSEUDO-DOC RERANK WITH RANK-CLIP (TOP-1 PINNED)
# ===========================================================================
#
# Lineage: P211 (gen-71, avg +0.0183 @ 3x, 5/6 positive, nano-Sc -0.0001)
#
# P211 uses pseudo-doc to fully re-rank ALL positions. The nano-Sc
# -0.0001 failure comes from subtle secondary-position shifts that nudge
# nDCG@5 even though top-1 is correct. Fix: PIN top-1 from P104's
# output and only let pseudo-doc refine ranks 2+.
#
# Mechanism:
#   Stage 1 (P104): compute sim_p104 (gated anchor-amp). Identical.
#   Stage 2 (pseudo-doc): build softmax-weighted centroid of POST-AMP
#   top-3 docs. Compute sim_pseudo. But instead of using sim_pseudo
#   directly, construct sim_out as:
#     - For queries where fire_p104 AND AGREE: set sim_out[q, top1_p104]
#       = max(sim_pseudo) + 1.0 (pin top-1 at the highest position),
#       then for all OTHER docs use sim_pseudo scores. This guarantees
#       top-1 identity is preserved while positions 2+ are reranked by
#       the pseudo-doc.
#     - For non-firing queries: sim_r (baseline).
#
# Cost: 3x = sim_r + sim_amp + sim_pseudo. 0 hp.

@register_program(
    name="P213_post_p104_pseudo_doc_rank_clip",
    motivation=(
        "Gen-71 steer #2: P211 (post-P104 pseudo-doc rerank) was 5/6 "
        "positive at +0.0183 avg, blocked by nano-Sc -0.0001 (1bp shy). "
        "The failure mode: pseudo-doc rerank subtly shifted secondary "
        "positions enough to nudge nDCG@5 negative on 1 query even "
        "though top-1 was correct. Fix: PIN top-1 from P104's output "
        "and only let pseudo-doc refine ranks 2+. The agreement gate "
        "validates top-1; pseudo-doc should ONLY operate on secondary "
        "positions. By construction, top-1 identity is preserved, so "
        "the failure mode where secondary shifts cost nDCG is isolated "
        "to rank-2+ movements which have lower nDCG@5 weight. If nano-Sc "
        "crosses to +0 (or positive), this becomes universal. "
        "0 hp. Cost 3x. Embodies Principles 1 (cross-stage agreement "
        "gate + rank-clip), 2 (POST-AMP top-3 centroid anchor), "
        "6 (cost 3x). SUBSTRATE: rank-clipped post-stage pseudo-doc "
        "(NEW; categorically distinct from P211 full rerank)."
    ),
    parent="P211_post_p104_pseudo_doc_rerank",
    hyperparams=0,
    generation=72,
)
def p213_post_p104_pseudo_doc_rank_clip(variant: str, task: str) -> dict:
    queries, corpus, qrels = load_mteb_task(task)
    q_r, d_r, q_ids, d_ids = encode_query_doc(
        variant, "retrieval", queries, corpus, task
    )

    # First-sentence anchor (P104 stage-1)
    fs_texts = first_sentence_texts(corpus, d_ids, cap_chars=500)
    d_fs = encode_texts(
        variant, "retrieval", fs_texts,
        cache_tag=f"{task}-D-firstsent", role="D"
    )

    q_r = l2norm(q_r)
    d_r = l2norm(d_r)
    d_fs = l2norm(d_fs)

    sim_r = pair_sim(q_r, d_r)  # 1x
    Nq, Nd = sim_r.shape

    # ---- Stage 1: P104 anchor amp ----
    concentrated, top1_r = _concentration_gate(sim_r)
    confident, _, _ = _gap_confident(sim_r, k=10)
    fire_p104 = concentrated & confident

    anchor = d_fs[top1_r]
    w_amp = (q_r * anchor).sum(axis=1).clip(min=0.0)[:, None]
    q_amp = l2norm(q_r + w_amp * anchor)
    sim_amp = pair_sim(q_amp, d_r)  # 1x -- total 2x

    sim_p104 = np.where(fire_p104[:, None], sim_amp, sim_r)

    # ---- Stage 2: pseudo-doc from POST-AMP top-3 ----
    K3 = min(3, Nd)
    top3_idx_all = np.argpartition(-sim_p104, kth=K3 - 1, axis=1)[:, :K3]
    rows_k = np.arange(Nq)[:, None]
    sims_top3 = sim_p104[rows_k, top3_idx_all]

    # Softmax-weighted centroid
    smax = sims_top3 - sims_top3.max(axis=1, keepdims=True)
    w_centroid = np.exp(smax)
    w_centroid = w_centroid / w_centroid.sum(axis=1, keepdims=True)

    d_top3 = d_r[top3_idx_all]  # [Nq, K3, dim]
    pseudo_doc = (w_centroid[:, :, None] * d_top3).sum(axis=1)
    pseudo_doc = l2norm(pseudo_doc)

    sim_pseudo = pair_sim(pseudo_doc, d_r)  # 1x -- total 3x

    # ---- Cross-stage AGREEMENT gate ----
    top1_p104 = np.argmax(sim_p104, axis=1)
    top1_pseudo = np.argmax(sim_pseudo, axis=1)
    agree = top1_p104 == top1_pseudo
    fire_p213 = fire_p104 & agree

    # ---- Rank-clip: pin top-1 from P104, rerank 2+ by pseudo-doc ----
    sim_out = sim_p104.copy()
    for qi in range(Nq):
        if fire_p213[qi]:
            # Use pseudo-doc scores for all docs
            sim_out[qi, :] = sim_pseudo[qi, :]
            # Pin top-1: set its score above all others
            sim_out[qi, top1_p104[qi]] = sim_pseudo[qi].max() + 1.0

    return score_results(
        rank_to_results(sim_out, q_ids, d_ids, top_k=1000),
        qrels, k_values=K_VALUES,
    )


# ===========================================================================
# P214 : P104 + P210 DUAL-SUBSTRATE INTERSECTION GATE
# ===========================================================================
#
# Lineage: P104 (universal avg champion @ 2x +0.0236)
#        + P210 (near-miss @ 2x +0.0236, nano-Sc -0.0030)
#
# Both substrates achieve +0.0236 avg at 2x independently. P104 is
# universal (all 6 cells positive); P210 fails only on nano-Sc. The
# failure mode: P210's l2-mix pulls q toward d_top1 in embedding space,
# and on certain nano-Sc queries this pulls q TOWARD a false-positive
# doc. P104's anchor-amp pulls q toward the first-sentence EXTRACT,
# which is structurally different (a sub-document anchor vs the full
# doc embedding).
#
# Intersection gate: fire ONLY when P104 and P210 AGREE on top-1 doc
# identity (after their respective amps). Disagreement = one substrate
# is pulling q in a destructive direction = veto. On agreement, use
# the substrate with higher post-amp gap_12 (stronger signal), per-
# query sign-derived selector.
#
# The Sc-protective argument: P210's nano-Sc failures are cases where
# l2-mix top-1 != anchor-amp top-1. The intersection gate catches
# exactly these. P104's nano-Sc is +0.0017 (positive), so when they
# agree, the outcome should be P104-quality or better.
#
# Cost: 3x = sim_r (1) + sim_amp (1) + sim_proj (1). 0 hp.

@register_program(
    name="P214_p104_p210_intersection_gate",
    motivation=(
        "Gen-71 steer #3: P104 (universal @ 2x +0.0236) and P210 "
        "(near-miss @ 2x +0.0236, nano-Sc -0.0030) both reach the avg "
        "ceiling independently. P104 uses anchor-amp (first-sentence "
        "extract); P210 uses l2-mix (full doc embedding). The two "
        "substrates pull q in DIFFERENT directions. When they AGREE on "
        "top-1, both substrates validate the same answer -- high "
        "confidence. When they DISAGREE, one is pulling destructively -- "
        "veto. The intersection gate fires only on agreement; per-query "
        "substrate selector picks the sim with higher post-amp gap_12. "
        "Sc-protective argument: P210 nano-Sc failures are precisely "
        "the queries where l2-mix top-1 != anchor-amp top-1. Gate "
        "catches these. 0 hp. Cost 3x. Embodies Principles 1 (cross-"
        "substrate top-1 agreement gate, sign-derived), 4 (dual-"
        "substrate as gate, not score-fusion), 6 (cost 3x). "
        "SUBSTRATE: dual-substrate (P104+P210) intersection with "
        "per-query selector (NEW; no prior program composes these)."
    ),
    parent="P104_p102_AND_gap_confident",
    hyperparams=0,
    generation=72,
)
def p214_p104_p210_intersection_gate(variant: str, task: str) -> dict:
    queries, corpus, qrels = load_mteb_task(task)
    q_r, d_r, q_ids, d_ids = encode_query_doc(
        variant, "retrieval", queries, corpus, task
    )

    # First-sentence anchor for P104
    fs_texts = first_sentence_texts(corpus, d_ids, cap_chars=500)
    d_fs = encode_texts(
        variant, "retrieval", fs_texts,
        cache_tag=f"{task}-D-firstsent", role="D"
    )

    q_r = l2norm(q_r)
    d_r = l2norm(d_r)
    d_fs = l2norm(d_fs)

    sim_r = pair_sim(q_r, d_r)  # 1x
    Nq, Nd = sim_r.shape

    # Shared upstream gate: concentration AND gap_confident
    concentrated, top1_r = _concentration_gate(sim_r)
    confident, _, _ = _gap_confident(sim_r, k=10)
    base_gate = concentrated & confident

    # ---- Substrate A: P104 anchor-amp ----
    anchor = d_fs[top1_r]
    w_amp = (q_r * anchor).sum(axis=1).clip(min=0.0)[:, None]
    q_amp = l2norm(q_r + w_amp * anchor)
    sim_amp = pair_sim(q_amp, d_r)  # 1x -- total 2x

    # ---- Substrate B: P210 l2-mix (qd_top1 weight) ----
    d_top1 = d_r[top1_r]
    qd_top1 = sim_r[np.arange(Nq), top1_r]

    # Additional gate for P210: K=3 gap-confident
    k3_gate = _k3_gap_confident_gate(sim_r)

    w_mix = np.clip(qd_top1, 0, None)[:, None]
    q_mix = l2norm(q_r + w_mix * d_top1)
    sim_proj = pair_sim(q_mix, d_r)  # 1x -- total 3x

    # ---- Cross-substrate AGREEMENT gate ----
    # Apply each substrate's gate to get their respective top-1
    sim_a = np.where(base_gate[:, None], sim_amp, sim_r)
    sim_b_gate = concentrated & k3_gate  # P210's gate
    sim_b = np.where(sim_b_gate[:, None], sim_proj, sim_r)

    top1_a = np.argmax(sim_a, axis=1)
    top1_b = np.argmax(sim_b, axis=1)
    agree = top1_a == top1_b

    # Fire only when both upstream gates fire AND substrates agree
    fire = base_gate & sim_b_gate & agree

    # Per-query substrate selector: pick the sim with higher gap_12
    # (stronger per-query signal), sign-derived
    def _gap12(sim: np.ndarray) -> np.ndarray:
        top2 = np.argpartition(-sim, kth=1, axis=1)[:, :2]
        r = np.arange(sim.shape[0])[:, None]
        vals = sim[r, top2]
        vals_sorted = np.sort(vals, axis=1)[:, ::-1]
        return vals_sorted[:, 0] - vals_sorted[:, 1]

    gap_a = _gap12(sim_amp)
    gap_b = _gap12(sim_proj)
    prefer_a = gap_a >= gap_b  # tie-break: anchor-amp (proven universal)

    # Construct output: fire -> pick best substrate; else -> sim_r
    sim_out = sim_r.copy()
    fire_a = fire & prefer_a
    fire_b = fire & ~prefer_a
    sim_out[fire_a] = sim_amp[fire_a]
    sim_out[fire_b] = sim_proj[fire_b]

    return score_results(
        rank_to_results(sim_out, q_ids, d_ids, top_k=1000),
        qrels, k_values=K_VALUES,
    )
