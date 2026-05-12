# Test-Time Compute for Dense Retrieval: Agentic Program Generation with Frozen Embedding Models

**Paper:** [arXiv link TBD]

A frozen single-vector embedding model admits a structured, model-family-agnostic class of test-time interventions. This repo contains the code for discovering them via agentic program synthesis over 90 generations, producing 259 programs evaluated on MTEB/BEIR benchmarks.

## Key Result

Programs in the `SoftCentroid` family achieve statistically significant nDCG@10 gains across 7 embedding-model families at full-BEIR scale, by moving the query toward the local document centroid at retrieval time - no model fine-tuning or retraining required.

## Install

```bash
pip install mteb transformers torch sentence-transformers
```

## Repository Structure

```
embedding-ttc/
├── programs/          # 87 versioned program files (v1.py ... v87.py) + search log
│   ├── v1.py
│   ├── ...
│   ├── v87.py
│   └── PROGRAM_LOG.md
├── scripts/
│   ├── ttc_lib_hf.py          # Core TTC library (HuggingFace/CUDA port)
│   ├── run_experiments_hf.py  # Experiment runner
│   └── experiments/           # Key experiment scripts
│       ├── e44_alpha.py        # Alpha sweep (SoftCentroid)
│       ├── e45_K_tau.py        # K/tau hyperparameter sweep
│       ├── e82_reviewer_baselines.py  # E82 baseline comparison
│       └── e83_heatmap.py      # Heatmap generation
└── results/           # Experiment result JSONs (E1 - E83)
```

## Quick Start

Run a specific program on a BEIR task:

```python
import sys
sys.path.insert(0, "scripts")

from ttc_lib_hf import load_mteb_task, embed_with_cache, rank_to_results, score_results

# Load task
task = load_mteb_task("SciFact", split="test")

# Run with a model
model_id = "jinaai/jina-embeddings-v3"

# Embed queries and corpus
q_embs = embed_with_cache(model_id, list(task.queries.values()), "query", cache_tag="demo")
d_embs = embed_with_cache(model_id, list(task.corpus.values()), "doc", cache_tag="demo")

# Score
results = rank_to_results(q_embs, d_embs, task)
score = score_results(results, task)
print(score)
```

Run the E44 alpha sweep:

```bash
cd embedding-ttc
python scripts/experiments/e44_alpha.py
```

## Programs

The `programs/` directory contains the full registry of 259 programs discovered across 90 generations of agentic search. Each versioned file (`v{gen}.py`) introduces programs for one generation. `PROGRAM_LOG.md` documents the complete 90-generation search trajectory including hypotheses, meta-lessons, and Pareto frontier evolution.

## Results

`results/` contains JSON files for each experiment (E1-E83), recording per-cell baseline and program metrics. Key files:

- `E82_results.json` - Final reviewer baseline comparison
- `E44_alpha.json` / `E45_K_tau.json` - Hyperparameter sensitivity

## Citation

```bibtex
@article{xiao2025ttc,
  title={Test-Time Compute for Dense Retrieval: Agentic Program Generation with Frozen Embedding Models},
  author={Xiao, Han},
  journal={arXiv preprint},
  year={2025}
}
```
