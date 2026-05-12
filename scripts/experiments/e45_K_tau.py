"""E45: K and tau sensitivity sweeps for SoftCentroid on e5-base full-BEIR.
Completes the e5-base parameter ablation triad (alpha was E44)."""
from __future__ import annotations
import json, sys, time
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from ttc_lib_hf import load_mteb_task, embed_with_cache, model_id_for, task_ignore_identical_ids


def l2(x, eps=1e-12):
    return x / (np.linalg.norm(x, axis=-1, keepdims=True) + eps)


def softcentroid_vec(q_emb, d_emb, K, alpha, tau, chunk=64):
    n_q = q_emb.shape[0]
    out = np.zeros((n_q, d_emb.shape[0]), dtype=np.float32)
    for start in range(0, n_q, chunk):
        end = min(start + chunk, n_q)
        q_c = q_emb[start:end]
        s = q_c @ d_emb.T
        Kc = min(K, d_emb.shape[0])
        topk_idx = np.argpartition(-s, Kc - 1, axis=1)[:, :Kc]
        topk_d = d_emb[topk_idx]
        topk_sim = np.einsum('bd,bkd->bk', q_c, topk_d)
        z = topk_sim / tau; z -= z.max(axis=1, keepdims=True)
        w = np.exp(z); w /= w.sum(axis=1, keepdims=True)
        centroid = (w[..., None] * topk_d).sum(axis=1)
        centroid = centroid / (np.linalg.norm(centroid, axis=1, keepdims=True) + 1e-12)
        q_new = (1 - alpha) * q_c + alpha * centroid
        q_new = q_new / (np.linalg.norm(q_new, axis=1, keepdims=True) + 1e-12)
        out[start:end] = q_new @ d_emb.T
    return out


def per_q_ndcg10(scores, q_ids, d_ids, qrels, ignore_ids=False):
    out = np.zeros(len(q_ids))
    for qi, qid in enumerate(q_ids):
        rel = qrels.get(qid, {})
        if not rel:
            continue
        s = scores[qi].copy()
        if ignore_ids:
            for di, did in enumerate(d_ids):
                if did == qid:
                    s[di] = -np.inf
        top_idx = np.argpartition(-s, 9)[:10]
        order = top_idx[np.argsort(-s[top_idx])]
        gains = [rel.get(d_ids[j], 0) for j in order]
        dcg = sum(g / np.log2(i + 2) for i, g in enumerate(gains))
        ideal = sorted(rel.values(), reverse=True)[:10]
        idcg = sum(g / np.log2(i + 2) for i, g in enumerate(ideal))
        out[qi] = dcg / idcg if idcg > 0 else 0.0
    return out


def bootstrap_p(deltas, n=10000, seed=42):
    rng = np.random.default_rng(seed)
    nq = len(deltas)
    idx = rng.integers(0, nq, size=(n, nq))
    means = deltas[idx].mean(axis=1)
    obs = float(deltas.mean())
    centered = means - obs
    p = float((centered >= obs).mean()) * 2 if obs >= 0 else float((centered <= obs).mean()) * 2
    return obs, max(min(p, 1.0), 1.0 / n)


def main():
    variant, lora = "e5-base", "retrieval"
    tasks = ["NFCorpus", "ArguAna", "SciFact", "FiQA2018"]
    Ks = [2, 3, 5, 8, 10]
    taus = [0.02, 0.05, 0.1, 0.2, 0.5]
    out = {"variant": variant, "Ks": Ks, "taus": taus, "tasks": {}}

    # Pre-embed all tasks
    embeddings = {}
    for task in tasks:
        queries, corpus, qrels = load_mteb_task(task)
        q_ids = sorted(queries.keys()); d_ids = sorted(corpus.keys())
        ig = task_ignore_identical_ids(task)
        model_id = model_id_for(variant, lora)
        q = embed_with_cache(model_id, [queries[i] for i in q_ids], "retrieval.query", f"{task}-Q")
        d = embed_with_cache(model_id, [corpus[i] for i in d_ids], "retrieval.passage", f"{task}-D")
        q = l2(q).astype(np.float32); d = l2(d).astype(np.float32)
        base_scores = q @ d.T
        base_pq = per_q_ndcg10(base_scores, q_ids, d_ids, qrels, ig)
        embeddings[task] = (q, d, q_ids, d_ids, qrels, ig, base_pq)
        print(f"  {task}: baseline {base_pq.mean():.4f}", flush=True)

    # K sweep (alpha=0.5, tau=0.05 fixed)
    print("\n=== K sweep (α=0.5, τ=0.05) ===", flush=True)
    out["K_sweep"] = {}
    for task in tasks:
        q, d, q_ids, d_ids, qrels, ig, base_pq = embeddings[task]
        out["K_sweep"][task] = {}
        for K in Ks:
            scores = softcentroid_vec(q, d, K=K, alpha=0.5, tau=0.05)
            pq = per_q_ndcg10(scores, q_ids, d_ids, qrels, ig)
            deltas = pq - base_pq
            obs, p = bootstrap_p(deltas)
            sig = "***" if p<0.001 else ("**" if p<0.01 else ("*" if p<0.05 else "ns"))
            print(f"  {task:10s} K={K:2d}  Δ={obs*100:+.2f}  p={p:.4g} {sig}", flush=True)
            out["K_sweep"][task][f"K={K}"] = {"delta": float(obs), "p": float(p), "sig": sig}

    # tau sweep (K=3, alpha=0.5 fixed)
    print("\n=== τ sweep (K=3, α=0.5) ===", flush=True)
    out["tau_sweep"] = {}
    for task in tasks:
        q, d, q_ids, d_ids, qrels, ig, base_pq = embeddings[task]
        out["tau_sweep"][task] = {}
        for tau in taus:
            scores = softcentroid_vec(q, d, K=3, alpha=0.5, tau=tau)
            pq = per_q_ndcg10(scores, q_ids, d_ids, qrels, ig)
            deltas = pq - base_pq
            obs, p = bootstrap_p(deltas)
            sig = "***" if p<0.001 else ("**" if p<0.01 else ("*" if p<0.05 else "ns"))
            print(f"  {task:10s} τ={tau:.2f}  Δ={obs*100:+.2f}  p={p:.4g} {sig}", flush=True)
            out["tau_sweep"][task][f"tau={tau}"] = {"delta": float(obs), "p": float(p), "sig": sig}

    with open("results/E45_K_tau.json", "w") as f:
        json.dump(out, f, indent=2)
    print("\nWritten results/E45_K_tau.json", flush=True)


if __name__ == "__main__":
    main()
