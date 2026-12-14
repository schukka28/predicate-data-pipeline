# Fine-tuned BAAI/bge-m3 on the fdasearch v2 bundle

An isolated runner: it reads the v2 bundle (`gs://coms4705-510k-data-515500/v2/`) and does not import or change anything in
`fdasearch/scripts/`. The evaluation code is copied from `run_baselines.py`, and `tests/test_parity.py` proves the copy is
identical to the original.

## Protocol

| step | data used | what is decided |
|---|---|---|
| train | train split (decision dates 2010-2023), 25,847 subjects | model weights |
| validate | dev split (2024), 2,445 subjects | training-data config, epoch, search length |
| test | test split (2025 - Oct 2026), 4,912 subjects, **scored once, after selection** | nothing |

- **Model:** `BAAI/bge-m3` (XLM-RoBERTa large, 568M parameters, CLS pooling, normalised), no prompts, as in the zero-shot baseline.
- **Loss:** `CachedMultipleNegativesRankingLoss` (in-batch negatives plus 1 TF-IDF hard negative per row, scale 20).
  - Batch 64, no-duplicate batches, learning rate 1e-5, 10% warmup then linear decay, weight decay 0.01.
  - 3 epochs, 512 tokens, bf16, seed 4705.
- **Hard negatives:**
  - Taken from TF-IDF ranks 6-30 among the subject's own candidates, i.e. devices cleared before it.
  - Never a device the subject cites: positives, all extracted predicates and references.
  - Never a device with the same text or device name as one of its predicates.
- **Training-data configs, both trained:**
  - `primary`: one row per subject with its primary predicate, as in the existing `bge-base-primary-1ep` model.
  - `allgold`: one row per (subject, in-corpus cited predicate).
- **Selection rule, fixed before any test number exists:**
  1. Highest dev primary Hit@10 across all checkpoints (2 configs × 3 epochs). Ties go to dev Recall@10, then to fewer epochs.
  2. The search length (512 or 1,024 tokens) is chosen by the same rule on dev.
- **Leakage guards, asserted in code:**
  - Every training document predates its subject.
  - The train, dev and test windows do not overlap.
  - Dev and test subjects never enter training.

## Integrity gates (before any training)

1. **TF-IDF** is rebuilt exactly as in `run_baselines.py`. Its dev numbers must equal the published v2 `metrics.csv` to 1e-4. This proves the corpus, queries, candidate sets and metrics are the same.
2. **Zero-shot bge-m3** dev numbers must be within 1 point of the published ones. This proves model loading, pooling, length and evaluation.
3. **Smoke test:** a few optimizer steps on the longest training rows to find the largest GradCache mini-batch that fits the GPU. Then a save → reload → encode round trip, and a timing that feeds the time budget.

## Running

On the VM, `vm/launch.sh` uploads the code to `gs://BUCKET/runs/bge-m3-ft/RUN/code/` and creates one `g2-standard-8` (1× L4) that runs `vm/startup.sh`. The startup script:
- installs `requirements.txt`, which uses the same versions as the team's earlier fine-tune;
- checks the GPU and the data checksums against `v2/manifest.json`;
- runs the stages, resuming them after a reboot;
- syncs logs to `runs/bge-m3-ft/RUN/`;
- uploads the selected model to `models/bge-m3-ft/` and the results to `results/` without overwriting existing objects;
- deletes the VM on every exit path. `--max-run-duration` deletes it after 16 h regardless.

```bash
PROJECT=coms-4705-final-project-515500 BUCKET=coms4705-510k-data-515500 vm/launch.sh
```

Locally (CPU, tiny random model with bge-m3's structure; checks the plumbing, not the scores):

```bash
V2_DATA=/path/to/v2 python tests/test_parity.py
python tests/make_tiny_model.py /path/to/v2 /tmp/tiny
python runner.py --data /path/to/v2 --ref-metrics /path/to/v2/reference_results/metrics.csv --out /tmp/run \
  --base-model /tmp/tiny --cpu --limit-eval 300 --limit-train 256 --batch 32 --epochs 2 --max-len 64 --eval-lens 64,128
tests/sim_startup.sh /tmp /path/to/v2 cpu-tiny /tmp/tiny   # the real startup.sh against a fake bucket
```

## Outputs (bucket)

- **`models/bge-m3-ft/`:** sentence-transformers layout (as `models/bge-base-primary-1ep/`) plus `train_config.json`.
- **`results/ft_bge_m3.json`, `results/zeroshot_bge_m3.json`:** dev, in the layout of `results/ft_bge.json`.
- **`results/ft_bge_m3_test.json`, `results/zeroshot_bge_m3_test.json`:** test.
- **`results/bge_m3_ft/`**, which contains:
  - `metrics.csv` (the `run_baselines.py` columns with bootstrap CIs) and `REPORT.md` (tables plus the per-panel and same-code breakdowns);
  - per-query ranks, the selection record, training logs and the stage states.
