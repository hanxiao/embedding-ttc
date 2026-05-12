#!/usr/bin/env python3
"""E82: Reviewer baseline comparisons.

Implements 4 sub-experiments under frozen encoder + no LLM + no new params:
  a: Non-softmax weighting variants (linear, cosine^gamma, top-1 hard, uniform)
  b: Rocchio with negative centroids (q' = alpha*q + beta*pos_centroid - gamma*neg_centroid)
  c: Iterative query refinement (Refine Thought style, fresh retrieval each round)
  d: Dimension masking / reweighting (ECLIPSE/DIME style)

Output JSON: {sub_experiment, encoder, task, method, params, ndcg10,
              delta_vs_baseline, delta_vs_sc, p_value_vs_baseline, ci_95_vs_baseline,
              p_value_vs_sc, ci_95_vs_sc}

Usage:
  python e82_reviewer_baselines.py --sub all --out ~/results/E82_results.json
  python e82_reviewer_baselines.py --sub a,b  --out ~/results/E82_results.json
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import traceback
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ttc_lib_hf import (
    load_mteb_task, embed_with_cache, rank_to_results, score_results,
    model_id_for, task_ignore_identical_ids,
)

K_VALUES = [1, 3, 5, 10, 100, 1000]

TASKS = ["NFCorpus", "ArguAna", "SciFact", "FiQA2018"]
ENCODERS = [
    ("e5-base",   "retrieval"),    # intfloat/e5-base-v2
    ("small",     "retrieval"),    # jinaai/jina-embeddings-v5-text-small-retrieval
    ("bge-large", "retrieval"),    # BAAI/bge-large-en-v1.5
]
ENCODER_DISPLAY = {
    "intfloat/e5-base-v2":                              "e5-base-v2",
    "jinaai/jina-embeddings-v5-text-small-retrieval":   "jina-v5-small",
    "BAAI/bge-large-en-v1.5":                           "bge-large-en-v1.5",
}


# ---------------------------------------------------------------------------
# Core utilities
# ---------------------------------------------------------------------------

def l2norm(x: np.ndarray, axis: int = -1, eps: float = 1e-12) -> np.ndarray:
    n = np.linalg.norm(x, axis=axis, keepdims=True)
    return x / (n + eps)


def encode_q_d(model_id: str, queries: dict, corpus: dict, task: str):
    q_ids = sorted(queries.keys())
    d_ids = sorted(corpus.keys())
    q_emb = l2norm(embed_with_cache(model_id, [queries[i] for i in q_ids],
                                    "retrieval.query", f"{task}-Q"))
    d_emb = l2norm(embed_with_cache(model_id, [corpus[i]  for i in d_ids],
                                    "retrieval.passage", f"{task}-D"))
    return q_emb, d_emb, q_ids, d_ids


def ndcg_at_k_per_query(results: dict, qrels: dict, k: int = 10) -> dict:
    """Compute per-query nDCG@k; returns {qid: float}."""
    out: dict[str, float] = {}
    for qid, doc_scores in results.items():
        relevant = qrels.get(qid, {})
        if not relevant:
            continue
        ranked = sorted(doc_scores.items(), key=lambda x: -x[1])[:k]
        dcg  = sum(float(relevant.get(did, 0)) / np.log2(i + 2)
                   for i, (did, _) in enumerate(ranked))
        ideal = sorted((float(v) for v in relevant.values()), reverse=True)[:k]
        idcg  = sum(r / np.log2(i + 2) for i, r in enumerate(ideal))
        out[qid] = dcg / idcg if idcg > 0 else 0.0
    return out


def paired_bootstrap_test(scores_a: dict, scores_b: dict,
                           n_resamples: int = 10000,
                           rng=None):
    """Paired bootstrap significance test.
    H0: mean(b) - mean(a) == 0.
    Returns (p_value, (ci_low, ci_high)) for the difference (b - a).
    """
    common = sorted(set(scores_a) & set(scores_b))
    if len(common) < 2:
        return 1.0, (0.0, 0.0)
    a = np.array([scores_a[q] for q in common], dtype=np.float64)
    b = np.array([scores_b[q] for q in common], dtype=np.float64)
    observed = b.mean() - a.mean()
    n = len(common)
    rng = rng or np.random.default_rng(42)
    idx = rng.integers(0, n, size=(n_resamples, n))
    boot_diffs = b[idx].mean(axis=1) - a[idx].mean(axis=1)
    centered = boot_diffs - boot_diffs.mean()    # center under H0
    p_val = float(np.mean(np.abs(centered) >= np.abs(observed)))
    ci_low  = float(np.percentile(boot_diffs, 2.5))
    ci_high = float(np.percentile(boot_diffs, 97.5))
    return p_val, (ci_low, ci_high)


def make_record(sub: str, encoder: str, task: str, method: str, params: dict,
                ndcg10: float,
                delta_base: float, delta_sc: float,
                p_base: float, ci_base: tuple,
                p_sc:   float, ci_sc:   tuple) -> dict:
    return {
        "sub_experiment":        sub,
        "encoder":               encoder,
        "task":                  task,
        "method":                method,
        "params":                params,
        "ndcg10":                round(float(ndcg10),      6),
        "delta_vs_baseline":     round(float(delta_base),  6),
        "delta_vs_sc":           round(float(delta_sc),    6),
        "p_value_vs_baseline":   round(float(p_base),      4),
        "ci_95_vs_baseline":    [round(float(ci_base[0]),  6),
                                  round(float(ci_base[1]), 6)],
        "p_value_vs_sc":         round(float(p_sc),        4),
        "ci_95_vs_sc":          [round(float(ci_sc[0]),    6),
                                  round(float(ci_sc[1]),   6)],
    }


def eval_and_record(sub, encoder, task, method, params,
                    sim_new, q_ids, d_ids, qrels, ignore_ids,
                    base_ndcg, sc_ndcg, base_per_q, sc_per_q, rng,
                    verbose: str = ""):
    """Score sim_new; run bootstrap vs baseline and SC; return a record dict."""
    res = rank_to_results(sim_new, q_ids, d_ids, top_k=1000,
                          ignore_identical_ids=ignore_ids)
    agg    = score_results(res, qrels, K_VALUES)
    ndcg10 = agg["ndcg_at_10"]
    per_q  = ndcg_at_k_per_query(res, qrels, k=10)
    p_b,  ci_b  = paired_bootstrap_test(base_per_q, per_q, rng=rng)
    p_sc, ci_sc = paired_bootstrap_test(sc_per_q,   per_q, rng=rng)
    delta_b  = ndcg10 - base_ndcg
    delta_sc = ndcg10 - sc_ndcg
    label = verbose or f"{sub} {method}"
    print(f"  [{sub}] {label}: nDCG@10={ndcg10:.4f}  "
          f"Dbase={delta_b*100:+.2f}%  Dsc={delta_sc*100:+.2f}%  "
          f"p_base={p_b:.3f}  p_sc={p_sc:.3f}", flush=True)
    return make_record(sub, encoder, task, method, params,
                       ndcg10, delta_b, delta_sc,
                       p_b, ci_b, p_sc, ci_sc)


# ---------------------------------------------------------------------------
# Sub-experiment A: Non-softmax weighting
# ---------------------------------------------------------------------------

def run_e82a(sub, encoder_name, task, q, d, q_ids, d_ids, sim, qrels, ignore_ids,
             base_ndcg, sc_ndcg, base_per_q, sc_per_q, rng) -> list[dict]:
    """Compare SoftCentroid vs alternative PRF weightings (K=3, alpha=0.5)."""
    records = []
    K, alpha = 3, 0.5
    Kc = min(K, sim.shape[1])

    # Get top-K indices and their sim values (unsorted within K, that's fine)
    topk     = np.argpartition(-sim, Kc - 1, axis=1)[:, :Kc]  # [Q, K]
    topk_sim = np.take_along_axis(sim, topk, axis=1)            # [Q, K]

    def _eval(method, params, w):
        """w: [Q, K] weights (must be non-negative, will use as-is for centroid)."""
        # Normalize weights so they sum to 1 along K axis
        w_sum = w.sum(axis=1, keepdims=True)
        w_sum = np.where(w_sum < 1e-12, 1.0, w_sum)
        w_norm = w / w_sum
        centroid = l2norm((w_norm[..., None] * d[topk]).sum(axis=1))  # [Q, D]
        q_new = l2norm(q + alpha * centroid)
        return eval_and_record(sub, encoder_name, task, method, params,
                               q_new @ d.T, q_ids, d_ids, qrels, ignore_ids,
                               base_ndcg, sc_ndcg, base_per_q, sc_per_q, rng,
                               verbose=f"{method} {params}")

    # 1. Uniform (= classical Rocchio, no temperature)
    records.append(_eval("Uniform", {"K": K, "alpha": alpha},
                         np.ones_like(topk_sim)))

    # 2. Linear: w_i = max(sim_i, 0) / sum
    records.append(_eval("Linear", {"K": K, "alpha": alpha},
                         np.maximum(topk_sim, 0)))

    # 3. Top-1 hard: only use the most-similar doc
    w_top1 = np.zeros_like(topk_sim)
    best_in_topk = np.argmax(topk_sim, axis=1)
    w_top1[np.arange(len(q)), best_in_topk] = 1.0
    records.append(_eval("Top1Hard", {"K": K, "alpha": alpha}, w_top1))

    # 4. Cosine^gamma for gamma in {0.5, 1.0, 2.0, 4.0}
    for gamma in [0.5, 1.0, 2.0, 4.0]:
        records.append(_eval("CosineGamma",
                             {"K": K, "alpha": alpha, "gamma": gamma},
                             np.maximum(topk_sim, 0) ** gamma))

    return records


# ---------------------------------------------------------------------------
# Sub-experiment B: Rocchio with negative centroids
# ---------------------------------------------------------------------------

def run_e82b(sub, encoder_name, task, q, d, q_ids, d_ids, sim, qrels, ignore_ids,
             base_ndcg, sc_ndcg, base_per_q, sc_per_q, rng) -> list[dict]:
    """q' = normalize(alpha*q + beta*mean(top-K) - gamma*mean(bottom-N))."""
    records = []
    K_top = 3
    alpha, beta = 1.0, 0.5
    Kc = min(K_top, sim.shape[1])

    topk  = np.argpartition(-sim, Kc - 1, axis=1)[:, :Kc]  # [Q, K] best docs
    centroid_pos = d[topk].mean(axis=1)                      # [Q, D]

    for gamma in [0.05, 0.1, 0.2]:
        for N_bot in [10, 50]:
            Nb = min(N_bot, sim.shape[1] - K_top)
            Nb = max(1, Nb)
            # Bottom-Nb docs (smallest similarity)
            bottomk = np.argpartition(sim, Nb - 1, axis=1)[:, :Nb]
            centroid_neg = d[bottomk].mean(axis=1)           # [Q, D]
            q_new  = l2norm(alpha * q + beta * centroid_pos - gamma * centroid_neg)
            params = {"K_top": K_top, "alpha": alpha, "beta": beta,
                      "gamma": gamma, "N_bottom": N_bot}
            records.append(eval_and_record(
                sub, encoder_name, task, "RocchioNeg", params,
                q_new @ d.T, q_ids, d_ids, qrels, ignore_ids,
                base_ndcg, sc_ndcg, base_per_q, sc_per_q, rng,
                verbose=f"RocchioNeg gamma={gamma} N={N_bot}"))

    return records


# ---------------------------------------------------------------------------
# Sub-experiment C: Iterative query refinement (Refine Thought style)
# ---------------------------------------------------------------------------

def run_e82c(sub, encoder_name, task, q, d, q_ids, d_ids, qrels, ignore_ids,
             base_ndcg, sc_ndcg, base_per_q, sc_per_q, rng) -> list[dict]:
    """Multi-round iterative SC. Each round retrieves fresh top-K using current q.
    Round 1 = standard SC.  Round R means R applications of SC.
    """
    records = []
    K, alpha, tau = 3, 0.5, 0.05
    Kc = min(K, d.shape[0])

    q_cur = q.copy()
    for round_idx in range(1, 5):   # 1..4
        sim_cur  = q_cur @ d.T
        topk     = np.argpartition(-sim_cur, Kc - 1, axis=1)[:, :Kc]
        topk_sim = np.take_along_axis(sim_cur, topk, axis=1)
        z   = topk_sim / tau;  z -= z.max(axis=1, keepdims=True)
        w   = np.exp(z);       w /= w.sum(axis=1, keepdims=True)
        centroid = l2norm((w[..., None] * d[topk]).sum(axis=1))
        q_cur = l2norm(q_cur + alpha * centroid)

        params = {"rounds": round_idx, "K": K, "alpha": alpha, "tau": tau}
        records.append(eval_and_record(
            sub, encoder_name, task, f"IterRefine_R{round_idx}", params,
            q_cur @ d.T, q_ids, d_ids, qrels, ignore_ids,
            base_ndcg, sc_ndcg, base_per_q, sc_per_q, rng,
            verbose=f"IterRefine Round {round_idx}"))

    return records


# ---------------------------------------------------------------------------
# Sub-experiment D: Dimension masking / importance reweighting
# ---------------------------------------------------------------------------

def run_e82d(sub, encoder_name, task, q, d, q_ids, d_ids, sim, qrels, ignore_ids,
             base_ndcg, sc_ndcg, base_per_q, sc_per_q, rng) -> list[dict]:
    """ECLIPSE/DIME-style dimension importance based on top-K doc variance."""
    records = []
    K = 3
    Kc = min(K, sim.shape[1])
    topk  = np.argpartition(-sim, Kc - 1, axis=1)[:, :Kc]  # [Q, K]

    # Per-query, per-dim statistics from top-K doc embeddings
    d_topk   = d[topk]                         # [Q, K, D]
    var_dims = d_topk.var(axis=1)              # [Q, D]
    std_dims = np.sqrt(var_dims + 1e-12)       # [Q, D]

    def _eval_q(method, params, q_masked):
        """q_masked: [Q, D] (before normalisation, per-query weights applied)."""
        q_norm = l2norm(q_masked)
        return eval_and_record(sub, encoder_name, task, method, params,
                               q_norm @ d.T, q_ids, d_ids, qrels, ignore_ids,
                               base_ndcg, sc_ndcg, base_per_q, sc_per_q, rng,
                               verbose=f"{method} {params}")

    # 1. Variance masking: zero out bottom-p% dimensions in q
    for p_pct in [10, 25, 50]:
        threshold = np.percentile(var_dims, p_pct, axis=1, keepdims=True)  # [Q, 1]
        mask = (var_dims >= threshold).astype(np.float32)                   # [Q, D]
        records.append(_eval_q("VarMask",
                               {"K": K, "mask_bottom_pct": p_pct},
                               q * mask))

    # 2. Variance reweighting: multiply q dims by sigma^alpha
    for a_exp in [0.5, 1.0, 2.0]:
        w_dim = std_dims ** a_exp  # [Q, D]
        records.append(_eval_q("VarReweight",
                               {"K": K, "alpha": a_exp},
                               q * w_dim))

    # 3. Contrastive subtraction: subtract mean(bottom-K docs) per dim from q
    K_bot = K
    Kb = min(K_bot, sim.shape[1])
    bottomk = np.argpartition(sim, Kb - 1, axis=1)[:, :Kb]  # [Q, K_bot]
    neg_centroid = d[bottomk].mean(axis=1)                    # [Q, D]
    records.append(_eval_q("ContrastSub",
                           {"K_top": K, "K_bottom": K_bot},
                           q - neg_centroid))

    return records


# ---------------------------------------------------------------------------
# Main driver
# ---------------------------------------------------------------------------

def compute_sc(q, d, sim, K=3, alpha=0.5, tau=0.05):
    """SoftCentroid: q' = l2norm(q + alpha * softmax_centroid(top-K))."""
    Kc = min(K, sim.shape[1])
    topk = np.argpartition(-sim, Kc - 1, axis=1)[:, :Kc]
    topk_sim = np.take_along_axis(sim, topk, axis=1)
    z = topk_sim / tau;  z -= z.max(axis=1, keepdims=True)
    w = np.exp(z);       w /= w.sum(axis=1, keepdims=True)
    centroid = l2norm((w[..., None] * d[topk]).sum(axis=1))
    return l2norm(q + alpha * centroid)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sub",   default="all",
                    help="Comma-separated subset: a,b,c,d or 'all'")
    ap.add_argument("--tasks", default=",".join(TASKS))
    ap.add_argument("--out",   default="~/results/E82_results.json")
    ap.add_argument("--bootstrap-n", type=int, default=10000,
                    dest="bootstrap_n")
    args = ap.parse_args()

    if args.sub.strip().lower() == "all":
        subs = {"a", "b", "c", "d"}
    else:
        subs = {s.strip().lower() for s in args.sub.split(",") if s.strip()}

    task_list = [t.strip() for t in args.tasks.split(",") if t.strip()]
    out_path  = Path(args.out).expanduser()
    out_path.parent.mkdir(parents=True, exist_ok=True)

    all_records: list[dict] = []
    rng = np.random.default_rng(42)

    t_total = time.time()
    for variant, lora in ENCODERS:
        model_id     = model_id_for(variant, lora)
        encoder_name = ENCODER_DISPLAY.get(model_id, model_id.split("/")[-1])

        for task in task_list:
            print(f"\n{'='*65}", flush=True)
            print(f"  Encoder={encoder_name}   Task={task}", flush=True)
            print(f"{'='*65}", flush=True)

            # --- Load data ---
            try:
                queries, corpus, qrels = load_mteb_task(task)
                ignore_ids = task_ignore_identical_ids(task)
                print(f"  Loaded: {len(queries)} queries x {len(corpus)} docs",
                      flush=True)
            except Exception as e:
                print(f"FAIL load {task}: {e}", flush=True)
                traceback.print_exc()
                continue

            # --- Embed (cached) ---
            try:
                q, d, q_ids, d_ids = encode_q_d(model_id, queries, corpus, task)
                sim = q @ d.T                       # [Q, Nd]
            except Exception as e:
                print(f"FAIL embed {task}/{encoder_name}: {e}", flush=True)
                traceback.print_exc()
                continue

            # --- Baseline ---
            try:
                res_base  = rank_to_results(sim, q_ids, d_ids, top_k=1000,
                                            ignore_identical_ids=ignore_ids)
                base_agg  = score_results(res_base, qrels, K_VALUES)
                base_ndcg = base_agg["ndcg_at_10"]
                base_per_q = ndcg_at_k_per_query(res_base, qrels, k=10)
                print(f"  baseline nDCG@10={base_ndcg:.4f}", flush=True)
            except Exception as e:
                print(f"FAIL baseline {task}/{encoder_name}: {e}", flush=True)
                traceback.print_exc()
                continue

            # --- SC reference (K=3, alpha=0.5, tau=0.05) ---
            try:
                q_sc      = compute_sc(q, d, sim)
                sim_sc    = q_sc @ d.T
                res_sc    = rank_to_results(sim_sc, q_ids, d_ids, top_k=1000,
                                            ignore_identical_ids=ignore_ids)
                sc_agg    = score_results(res_sc, qrels, K_VALUES)
                sc_ndcg   = sc_agg["ndcg_at_10"]
                sc_per_q  = ndcg_at_k_per_query(res_sc, qrels, k=10)
                print(f"  SC nDCG@10={sc_ndcg:.4f}  "
                      f"delta={sc_ndcg-base_ndcg:+.4f}", flush=True)
            except Exception as e:
                print(f"FAIL SC {task}/{encoder_name}: {e}", flush=True)
                traceback.print_exc()
                continue

            # Shared args tuple for sub-experiment calls
            shared = dict(
                q=q, d=d, q_ids=q_ids, d_ids=d_ids, sim=sim,
                qrels=qrels, ignore_ids=ignore_ids,
                base_ndcg=base_ndcg, sc_ndcg=sc_ndcg,
                base_per_q=base_per_q, sc_per_q=sc_per_q,
                rng=rng,
            )

            # --- Run sub-experiments ---
            if "a" in subs:
                try:
                    recs = run_e82a("E82a", encoder_name, task, **shared)
                    all_records.extend(recs)
                except Exception:
                    print("FAIL E82a", flush=True); traceback.print_exc()

            if "b" in subs:
                try:
                    recs = run_e82b("E82b", encoder_name, task, **shared)
                    all_records.extend(recs)
                except Exception:
                    print("FAIL E82b", flush=True); traceback.print_exc()

            if "c" in subs:
                try:
                    # E82c doesn't use pre-computed sim (it re-retrieves each round)
                    recs = run_e82c("E82c", encoder_name, task,
                                    q, d, q_ids, d_ids, qrels, ignore_ids,
                                    base_ndcg, sc_ndcg, base_per_q, sc_per_q, rng)
                    all_records.extend(recs)
                except Exception:
                    print("FAIL E82c", flush=True); traceback.print_exc()

            if "d" in subs:
                try:
                    recs = run_e82d("E82d", encoder_name, task, **shared)
                    all_records.extend(recs)
                except Exception:
                    print("FAIL E82d", flush=True); traceback.print_exc()

            # Incremental save after each (encoder, task) cell
            with open(out_path, "w") as f:
                json.dump(all_records, f, indent=2, default=str)
            print(f"  Saved {len(all_records)} records so far -> {out_path}",
                  flush=True)

    elapsed = time.time() - t_total
    print(f"\nDone. {len(all_records)} total records  |  elapsed {elapsed:.0f}s",
          flush=True)
    print(f"Results -> {out_path}", flush=True)

    # Print summary table
    if all_records:
        print("\n--- Summary (nDCG@10, delta vs SC) ---", flush=True)
        print(f"{'sub':<6} {'encoder':<20} {'task':<15} {'method':<22} {'nDCG@10':>8} {'Dbase':>8} {'Dsc':>8} {'p_sc':>7}")
        for r in all_records:
            print(f"{r['sub_experiment']:<6} {r['encoder']:<20} {r['task']:<15} "
                  f"{r['method']:<22} {r['ndcg10']:>8.4f} "
                  f"{r['delta_vs_baseline']*100:>+7.2f}% "
                  f"{r['delta_vs_sc']*100:>+7.2f}% "
                  f"{r['p_value_vs_sc']:>7.3f}")


if __name__ == "__main__":
    main()
