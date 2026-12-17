# Three task-shaped retrieval models for 510(k) predicate search

**Results and analysis for the final paper:** [`analysis/README.md`](analysis/README.md) has every dev and test number, the ensemble and fusion choices, the error analysis and how to reproduce each table.

An isolated runner, kept apart from `fdasearch/scripts/`:
- It reads the v2 bundle (`gs://coms4705-510k-data-515500/v2/`).
- It trains three models built on fully open base models.
- It picks every setting on dev, then scores test once.
- The evaluation code, `evallib.py`, was parity-tested line for line against the milestone's baseline script (`run_baselines.py`, now only in git history).

## Why these designs

TF-IDF beats every off-the-shelf dense model on this task. That includes bge-m3, EmbeddingGemma, Qwen3 and fine-tuned bge-base: on dev, TF-IDF's primary Hit@10 is 76.1, against 68–75 for the dense models.

The data shows why:
- **Text reuse.** A 510(k) summary re-uses its predicates' wording, such as the indications for use and the device description.
- **Named predicates.** About 24% of subjects name their primary predicate verbatim; the K-number is removed, but the name stays.
- **Short documents.** The median is 226 words and the 95th percentile is about 850 tokens. Long context is not the bottleneck: exact, token-level overlap is, and a single pooled vector blurs it.

Each design keeps a strong open embedding model and adds a way to use that overlap:

| design | base (licence, openness) | what is added | why it should help here |
|---|---|---|---|
| `splade` | opensearch-neural-sparse-encoding-v2-distill (Apache-2.0, 67M) | A learned **sparse head**: SPLADE, `w_v = max_t log(1+ReLU(MLM logit))`, scored by dot product over a 30k vocabulary. Long texts are cut into 512-token windows and max-pooled, which is SPLADE's own pooling over the whole text. | Weighted exact term matching like TF-IDF, but the weights are learned for this task, and the model can add related terms (vocabulary expansion). |
| `nomic_li` | nomic-embed-text-v1.5 (Apache-2.0; weights, code and training data open; 137M; trained context 2,048) | A **late-interaction head** next to the dense head: each token also gets a 128-d vector. **MaxSim** matches each query token to its best document token. Score = `(1-w)·cos + w·MaxSim`, trained jointly; `w` is chosen on dev. | Token-level matching catches re-used phrases and device names that mean pooling averages away, while the dense part keeps the semantics. It reads up to 1,024 tokens, which covers about 98% of documents, where bge-base reads only 512. |
| `f2llm` | F2LLM-v2-0.6B (Apache-2.0; weights, data and code released; Qwen3 decoder) | Full fine-tune with last-token pooling and a **task instruction** on the query side. The instruction (generic or task-specific) is chosen zero-shot on dev. | The strongest open decoder embedder that fits a full fine-tune on one 24 GB L4. Its 1,024-token window covers whole documents. |

The final stage fuses the models by RRF (k = 60, as in the milestone baselines). It considers every subset of {TF-IDF and the three selected models}, and the subset is chosen on dev.

## Shared training recipe

- **Rows:** one per (train subject, in-corpus cited predicate), about 47.8k per epoch, each with one TF-IDF hard negative. The hard negatives:
  - come from TF-IDF ranks 6–30 among the subject's own candidates;
  - are never a device the subject cites;
  - never have the same text or device name as one of its predicates.
- **Loss:** InfoNCE against every document in the batch, 64 subjects and 128 documents.
  - **False negatives are masked:** a document is not counted as a negative for a subject that cites it. Many subjects share predicates, so without the mask a batch often teaches that a true predicate is wrong.
  - **SPLADE** adds FLOPS sparsity regularisation, ramped in over the first third of training.
  - **nomic_li** sums three InfoNCE terms: dense, MaxSim and their average.
- **GradCache** gives full-batch gradients with the memory of one mini-batch. The largest mini-batch that fits is measured on the longest rows before training.
- **Optimisation:**
  - AdamW, 10% warmup then linear decay, weight decay 0.01, gradient clipping at 1.0, bf16 autocast with fp32 weights, seed 4705.
  - Learning rates: SPLADE 2e-5, nomic 2e-5 with 2e-4 for the new head, F2LLM 1e-5.
  - 3 epochs, with a checkpoint after each.

## Protocol (no test number exists until every choice is made)

| step | data | decided |
|---|---|---|
| train | train split (2010–2023) | weights |
| validate | dev split (2024) | epoch (1–3) and the inference option for each design (SPLADE: windows or first 512 tokens; nomic: `w` ∈ {0, .25, .5, .75, 1}; F2LLM: instruction), plus the fusion subset |
| test | test split (2025 to Oct 2026) | nothing: scored once, after selection |

**Selection rule, fixed in code before any run:**
- The highest dev primary Hit@10 wins.
- Ties go to dev Recall@10, then to fewer epochs, then to the default option.

**Leakage guards, asserted:** every training document predates its subject, the split windows do not overlap, and no dev or test subject is trained on.

## Gates (before GPU time is spent on training)

1. **TF-IDF parity.** TF-IDF must reproduce the published v2 dev numbers to 1e-4, or the run exits. This proves the corpus, candidates and metrics are the same.
2. **Zero-shot checks.**
   - nomic must not be more than 3 points below the published Ollama `nomic-embed-text` dev numbers, which used the same prefixes. The check is one-sided: a different runtime can differ slightly, but a loading or pooling bug shows as a clear drop.
   - SPLADE and F2LLM must reach a dev Recall@10 of at least 0.40; a broken pipeline scores near 0.
3. **Smoke test.** Real AdamW steps on the longest rows find the largest mini-batch that fits. Then seconds per step are measured and a save → reload round trip is checked.

A design that fails a gate, runs out of time or crashes is recorded and skipped, and the other designs still finish. Before each training run, the projected time is checked against the budget: if needed it trains fewer epochs (at least 2) rather than overrun.

## Verified locally (CPU, real base models)

- `tests/test_designs.py`: each encoder matches an independent reference implementation.
  - SPLADE vs sentence-transformers `SparseEncoder`: diff 0.
  - F2LLM vs sentence-transformers last-token pooling: diff 1.5e-8.
  - nomic, through a transformers-5 compatibility shim, vs nomic's official ONNX export: diff 2e-7.
  - MaxSim vs brute force: matches.
  - Window pooling vs manually built windows: matches.
  - Save → load: exact for all three.
- `tests/test_train.py`:
  - GradCache equals full-batch backprop for all three designs (relative gradient difference about 2e-6).
  - Dropout is replayed deterministically.
  - Batching is reproducible and collision-free.
  - The false-negative mask is exact.
  - The loss falls under optimisation.
- **Real v2 data, data and TF-IDF stages:**
  - TF-IDF reproduces the published dev numbers exactly (difference 0.0 on every gate metric, with and without the candidate filter);
  - hard negatives are mined for all 25,847 train subjects;
  - 47,836 training rows pass the leakage assertions and form 748 collision-free batches per epoch.
- **Gates:** each fails and passes when it should. On the small bundle, with references crafted for the test:
  - TF-IDF against the full-data reference exits with code 3;
  - nomic 0.10 below its reference is rejected, and 0.02 below passes;
  - the tiny random F2LLM fails the 0.40 floor;
  - a failed design's later stages are skipped while the other designs continue.
- **End to end:** `runner.py` on a small real bundle (`tests/make_fixtures.py`) runs every stage for all three designs. The F2LLM in that run is a tiny random Qwen3 with the real tokenizer, because a full fine-tune doesn't fit a 15 GB CPU box.
- `tests/sim_startup.sh`: the real `vm/startup.sh` against a fake bucket. It checks:
  - a GPU failure exits cleanly and deletes the VM;
  - a CPU run publishes every design without overwriting planted objects.
- **Infrastructure probe:** a real L4 VM with no external IP:
  - driver 580, and torch 2.14.1+cu130 sees CUDA;
  - the offline venv and wheel install work from the bucket;
  - the VM deletes itself.

## Running

The project forbids external IPs, so the VM has no internet:
- It runs in us-central1, whose subnet has Private Google Access.
- It installs everything from `gs://BUCKET/runs/emb-designs/staging/`, built once by `vm/stage.sh`, and checks it against sha256 manifests.

```bash
PROJECT=coms-4705-final-project-515500 BUCKET=coms4705-510k-data-515500 vm/launch.sh
```

- **Hardware:** one g2-standard-8 (1× L4, about $0.85/h).
- **Runtime:** designs run in sequence: splade → nomic_li → f2llm → ensemble.
- **Budget:** 20 h, with the VM deleted after 24 h regardless. The expected runtime is well under that.
- **Logs:** `runs/emb-designs/RUN/vm.log`, synced every 5 min.

### F2LLM rerun (second run)

The first run (`runs/emb-designs/20261205-174958/`, 11.3 h) trained and published SPLADE and nomic_li. It then skipped F2LLM by its budget rule: at 30.9 s/step, 2 epochs were projected at 18.6 h against 8.7 h left.

F2LLM is rerun on its own VM with the same recipe (all 47.8k rows a run, 1,024 tokens, same loss and learning rate). Three things change:
- **Epochs:** 2 instead of 3. In the first run nomic peaked at epoch 2, and SPLADE gained only 0.08 points from its third epoch.
- **Mini-batch:** the headroom rule is `--mem-frac 0.90` instead of 0.85, so the mini-batch is 4 (19.3 of 22 GiB on the longest rows) rather than 2.
- **Ensemble:** the published SPLADE and nomic models are imported (`--import-designs`, metadata `import-models`) and re-scored on dev and test. Each must reproduce its recorded dev selection numbers within 0.005, or it is left out. The four-way RRF ensemble is then chosen on dev and scored once on test.

```bash
PROJECT=coms-4705-final-project-515500 BUCKET=coms4705-510k-data-515500 \
  RUNNER_ARGS="--designs f2llm --epochs 2 --budget-hours 21.5 --reserve-hours 0 --import-designs splade,nomic_li" \
  IMPORT_MODELS="gs://coms4705-510k-data-515500/models/splade-v2-distill-ft gs://coms4705-510k-data-515500/models/nomic-li-ft" \
  vm/launch.sh
```

## Outputs (bucket, never overwriting)

- **Models:** `models/splade-v2-distill-ft/`, `models/nomic-li-ft/` and `models/f2llm-v2-0.6b-ft/`. A `-RUN` suffix is added if a name is taken.
  - Each folder contains `train_config.json`.
  - The SPLADE and F2LLM folders load with sentence-transformers (`SparseEncoder` / `SentenceTransformer`).
  - nomic_li's dense part loads the same way; its `li_head.pt` holds the late-interaction head.
- **Dev results:** `results/ft_<design>.json` and `results/zeroshot_<design>.json`, in the layout of `results/ft_bge.json`.
- **Test results:** the same files with a `_test` suffix.
- **`results/emb_designs/`:**
  - per-design results;
  - `REPORT.md` with the test and dev tables, the panel and same-code breakdowns, and the dev selection tables;
  - `metrics.csv` with the `run_baselines.py` columns and bootstrap CIs;
  - per-query ranks, the selection records, training logs and stage states.

## Embeddings for inference (`embed.py`, `vm/launch_embed.sh`)

`embed.py` encodes the v2 corpus and the dev and test queries with every model in `gs://BUCKET/models/`. It saves the results to `gs://BUCKET/embeddings/<name>/`, adding a `-RUN` suffix if that folder already holds anything, so nothing is overwritten.

How each model is encoded:
- **runner.py designs:** exactly as they were selected on dev, using `train_config.json`. This fixes SPLADE windows on or off, nomic's MaxSim weight w, and F2LLM's query instruction.
- **Other sentence-transformers models:** with their own pooling, normalisation and prompts, in fp32.

Each folder contains:
- `corpus_ids.json` and `queries_<split>_ids.json`;
- the vectors:
  - dense models: float32 `.npy`;
  - SPLADE: CSR `.npz`;
  - nomic_li: dense `.npy`, plus fp16 per-token vectors with int64 offsets;
- `manifest.json` (settings, shapes, the sha256 of every file);
- `README.md`, which explains how to load the files and score queries;
- `DONE`, uploaded last after every file's size is verified.

The saved files are loaded back and scored on dev with `evallib.py`. Primary Hit@10 and Recall@10 must match the recorded selection numbers: within 0.005 of `train_config.json`, or within 0.01 of `--expect NAME=PH10` for models without one. bge is checked against the milestone's 0.7457. A mismatch is still published but is flagged in the manifest and gives exit code 4.

```bash
PROJECT=coms-4705-final-project-515500 BUCKET=coms4705-510k-data-515500 vm/launch_embed.sh   # DRY_RUN=1 to preview
```

- **Hardware:** one g2-standard-8 (L4), deleted when done (4 h cap). The startup script is `vm/embed_startup.sh`, with the same offline setup and wheels as the training runs.
- **Skipping:** models already in `embeddings/<name>/` with `DONE` are skipped, so a later launch embeds only new models (e.g. F2LLM once it is published).
- **Logs:** `runs/embed/RUN/vm.log` and `status.json`.

Tests, all on CPU:
- `MODELS=DIR python tests/test_embed.py` compares each model against an independent reference:
  - bge vs `SentenceTransformer.encode` (2e-7);
  - SPLADE vs `SparseEncoder` (5e-6);
  - nomic vs `designs.NomicLI`, with w read from `train_config.json`.
  It also checks save → load exactness.
- `MODELS=DIR tests/sim_embed.sh S FX VENV cpu|nogpu|nomodel` runs the unmodified startup script against a fake bucket. It checks:
  - skip, no-clobber suffix, size verification and DONE last;
  - that the published files match their manifests and reproduce their dev numbers when reloaded;
  - reboot, VM deletion, and the failure exits.
- `tests/sim_launch_embed.sh S` covers model selection, the uploaded code, instance flags, zone retries and refusals.

## Ensemble inference (`ensemble.py`)

There is no ensemble model. Each member ranks the candidates on its own, and reciprocal rank fusion merges their top-100 lists: `score(doc) = Σ 1 / (60 + rank)`.

| Piece | Where it comes from |
|---|---|
| Members | The training run's dev selection, `results/emb_designs_20261207-170325/selection_ensemble.json`: TF-IDF + F2LLM + SPLADE |
| Corpus vectors | `embeddings/<model>/` |
| Query encoders | `models/<model>/`, needed only for new queries |
| TF-IDF | Fitted on the corpus text in about 20 s (`--tfidf-cache` keeps it) |

```bash
# reproduce the dev/test numbers from the saved query vectors (no model loaded)
python ensemble.py eval --data V2_DIR --emb EMB_DIR --selection selection_ensemble.json --reference metrics.csv

# rank predicates for new 510(k) summaries; candidates are the devices cleared before --before
python ensemble.py search --data V2_DIR --emb EMB_DIR --models MODELS_DIR --text "..." --before 2025-03-01 [--json]
python ensemble.py search ... --queries new.jsonl   # {"id", "text", "before", "exclude"} per line
```

From Python: `Ensemble(data, emb, members, models).search(texts, before=[...])`.

Each result lists the device (K-number, date, product code, name), its RRF score and its rank in every member.

**Speed and device.** On CPU a query takes about 5 s, nearly all of it F2LLM encoding a query of up to 1,024 tokens. nomic_li can be a member, but its MaxSim over the whole corpus wants a GPU: about 1.5 min per query on 4 CPU threads.

**Fusion (`--fusion plain|tuned`, `--rrf-k`, `--weights`).** The fused score is `Σ weight(member) / (k + rank)`.

- **plain** (the default) is the run's fusion: k = 60, all weights 1.
- **tuned** is k = 10 with weights TF-IDF 1.1, F2LLM 1, SPLADE 0.6.

`tune_fusion.py` chose the tuned values on dev only:
- grid: k ∈ {5, 10, 20, 30, 45, 60, 90, 150} × TF-IDF and SPLADE weights 0.3–2.0 in steps of 0.1, with F2LLM fixed at 1 (2,592 settings);
- pick: the best mean over each setting and its neighbouring weights.

It then scored the pick once on test.

| Fusion | Dev primary Hit@10 | Test primary Hit@10 | Test Recall@10 | Test MRR |
|---|---|---|---|---|
| plain | 80.82 | 80.51 | 73.98 | 64.12 |
| tuned | 82.73 | 81.35 | 75.02 | 64.97 |

Paired bootstrap on test, tuned minus plain: +0.85 points primary Hit@10, 95% CI +0.35 to +1.32; 96 queries gained, 55 lost.

- **Where the gain comes from:** mostly from the smaller k. With equal weights, k = 5 already gives 82.69 on dev.
- **Why:** a small k makes fusion top-heavy, so a confident find by one member is no longer outvoted by devices the others rank in the middle. Test primary Hit@10 when only TF-IDF has the predicate in its top 10 goes from 43 to 60, and for predicates more than 10 years older from 67.5 to 70.4.
- **Rejected on dev:** an extra F2LLM weight on old candidates. It was never run on test.

```bash
python tune_fusion.py --data V2_DIR --emb EMB_DIR --tfidf-cache tfidf.pkl --out DIR   # writes DIR/fusion_tuning.json
```

**Tests** (`INF=… FIX=… FIX_EMB=… python tests/test_ensemble.py`, CPU, real data):
- `eval` reproduces the run's `metrics.csv`:
  - exactly for TF-IDF and F2LLM on dev and test;
  - SPLADE and the ensemble within 0.003, because the SPLADE embeddings were made on CPU in fp32 while the run used GPU bf16. The ensemble scores 80.82 / 80.51 primary Hit@10 on dev / test, against the run's 80.94 / 80.49.
- `search` with the saved query vectors returns exactly `eval`'s top 10 on 200 dev queries. Every result was cleared before its subject, and the subject itself is excluded.
- Encoding the texts on CPU reproduces the saved query vectors (F2LLM cosine ≥ 0.9998; SPLADE within 1e-5), and the rankings match: the same top 1 in 12 of 12 queries, with top-10 overlap of at least 9.
- nomic's chunked scoring equals the one-shot matrix.
- A model whose settings differ from its embeddings is refused.
- `--fusion tuned`:
  - `eval` gives the tuning script's dev and test numbers;
  - `search` ranks exactly as `eval` on 100 dev queries;
  - plain fusion equals `evallib.rrf_scores_fn` bit for bit;
  - weights for a non-member are refused.
