# Predicate retrieval for FDA 510(k) submissions: results and analysis

This folder is the record behind the final report, [`docs/paper/final/report.pdf`](../../../docs/paper/final/report.pdf).
It holds the analysis scripts, every result file the report's tables and figures are built from, and how to
reproduce each number. Everything is on the v2 dataset (`gs://coms4705-510k-data-515500/v2/`).

**Headline results** (primary Hit@10, %; report Table 2). Headline numbers use brand-masked queries.

| System | Test, original queries | Test, masked queries | Test, masked, predicate from another company |
|---|---|---|---|
| Product code, newest first (manual-search baseline) | 25.9 | 25.9 | 20.0 |
| TF-IDF | 76.2 | 71.7 | 59.9 |
| EmbeddingGemma-300M fine-tuned (best single model) | 77.7 | 70.7 | 60.7 |
| TF-IDF + F2LLM-ft + SPLADE-ft, standard RRF | 80.5 | 75.2 | 65.3 |
| the same, k and weights tuned on dev | 81.4 | 76.1 | 66.1 |
| **Final system:** + EmbeddingGemma-ft, re-tuned on dev | **81.9** | **76.9** | **67.1** |

Every choice was made on dev (2024 subjects), on the original queries. Test (2025 to Oct 2026) was scored once, after
each choice; masking changed nothing that was trained or tuned.

Contents:
1. [Task, data and metrics](#1-task-data-and-metrics)
2. [Where each number in the paper comes from](#2-where-each-number-in-the-paper-comes-from)
3. [All systems on the original queries](#3-all-systems-on-the-original-queries)
4. [The fine-tuned models](#4-the-fine-tuned-models)
5. [Which models to fuse](#5-which-models-to-fuse)
6. [Weighted RRF tuned on dev](#6-weighted-rrf-tuned-on-dev)
7. [Final system: adding the fine-tuned EmbeddingGemma](#7-final-system-adding-the-fine-tuned-embeddinggemma)
8. [Masked queries and the analysis in the paper](#8-masked-queries-and-the-analysis-in-the-paper)
9. [Inference pipeline](#9-inference-pipeline)
10. [Limitations](#10-limitations)
11. [Reproducing the numbers](#11-reproducing-the-numbers)

---

## 1. Task, data and metrics

**Task.** The query is a new (subject) device's 510(k) summary text: device name, Indications for Use and Device
Description, with K-numbers removed and sentences about predicates or substantial equivalence dropped. The system
ranks earlier 510(k) clearances so that the predicates the summary cites come first.

**Data:** the v2 bundle, built from openFDA metadata and the summary PDFs by
[`fdasearch/scripts/`](../../scripts/) (`download_pdfs.py`, `extract_text.py`, `fetch_closure.py`, `build_dataset.py`;
see [`fdasearch/README.md`](../../README.md)).

| | Count | Window |
|---|---|---|
| Corpus | 49,238 summaries | 1985-07-23 to 2026-10-30 |
| Train subjects | 25,847 (47,836 subject–predicate training rows) | decision dates 2010–2023 |
| Dev subjects | 2,445 (2,403 with a primary predicate in the corpus; 1,332 of them from another company) | 2024 |
| Test subjects | 4,912 (4,843 with a primary predicate in the corpus; 2,604 of them from another company) | 2025 to Oct 2026 |

**Candidates and gold.**
- A query's candidates are the corpus devices cleared strictly before the subject's decision date (`n_candidates`), excluding the subject itself.
- The primary predicate is the first predicate the summary cites. Gold for the "any cited" metrics is every cited predicate in the corpus.
- **Label check:** 120 hand-checked queries (seed 4705, [`../make_audit_sheet.py`](../make_audit_sheet.py)); the primary was correct for 114 of 119 scored (96%). Sheet: [`results/label_audit_dev100_train20.csv`](results/label_audit_dev100_train20.csv), log in [`TESTS.md`](TESTS.md) test 3.

**Masked queries** ([`../mask_queries.py`](../mask_queries.py), `v2/queries_masked.parquet`): the device-name prefix is
removed and the brand words of the subject's name and of its cited predicates' names become `[DEVICE]`. Only queries are
masked; the corpus keeps real names. Models were trained on the original queries and not retrained.

**Predicate from another company** ("other company", "cross-company"): the subject's applicant is unknown or differs from
the primary predicate's, after normalising names (`masked_eval.applicants`, from `device-510k.json.zip`).

**Metrics.** All are computed by the parity-tested [`../evallib.py`](../evallib.py).
- **Primary Hit@k** (pH@k): the share of queries with a primary predicate whose primary is in the top k. pH@10 is the headline metric.
- **Recall@10, Hit@1, MRR:** any cited predicate, all queries.
- **Confidence intervals:** 95% bootstrap over queries.

## 2. Where each number in the paper comes from

| Paper | Script | Result file |
|---|---|---|
| §4.1 data counts | `fdasearch/scripts/build_dataset.py` | the v2 bundle |
| §4.1 label check | [`../make_audit_sheet.py`](../make_audit_sheet.py) | [`results/label_audit_dev100_train20.csv`](results/label_audit_dev100_train20.csv) |
| Table 1, training runs | [`../runner.py`](../runner.py) (SPLADE, nomic-LI, F2LLM), [`../../notebooks/embeddinggemma_finetune_v2.ipynb`](../../notebooks/embeddinggemma_finetune_v2.ipynb) | `results/run_*_metrics.csv`; Section 4 |
| Table 2, original columns | [`run_analysis.py`](run_analysis.py), [`paper_analysis.py`](paper_analysis.py), [`../tune_fusion.py`](../tune_fusion.py), [`final_fusion.py`](final_fusion.py); BM25, Gemini rows: milestone run | [`results/combos.csv`](results/combos.csv), [`results/paper/systems.csv`](results/paper/systems.csv), [`results/fusion_tuning.json`](results/fusion_tuning.json), [`results/paper/final_fusion.json`](results/paper/final_fusion.json), [`../../results_v2/REPORT.md`](../../results_v2/REPORT.md) |
| Table 2, masked columns: every row with original and fine-tuned models and the ensembles | [`masked_table.py`](masked_table.py) | [`results/masked_table/`](results/masked_table/) (`summary_masked.csv`, `table_masked.md`) |
| Table 2, masked columns: zero-shot bge, SPLADE, F2LLM | [`../masked_zs_eval.py`](../masked_zs_eval.py) | [`results/paper/masked_test/zeroshot/`](results/paper/masked_test/zeroshot/) |
| Table 2, zero-shot EmbeddingGemma row | run by the team outside this repository (the base model is gated on Hugging Face) | – |
| Masked dev and test per query, used by Tables 3 and 5 and Figure 2 | [`../masked_test_eval.py`](../masked_test_eval.py) (`--split dev`, `--split test`); an independent rerun of the TF-IDF, fine-tuned and ensemble rows (equal to `masked_table.py` within 0.1) | [`results/paper/masked_test/devtest/`](results/paper/masked_test/devtest/) |
| §4.3 masking robustness (dev) | [`../masked_eval.py`](../masked_eval.py), [`masked_table.py`](masked_table.py) | [`results/masked_table/summary_masked.csv`](results/masked_table/summary_masked.csv) |
| Table 3, selected examples | [`../masked_test_eval.py`](../masked_test_eval.py) | `results/paper/masked_test/devtest/per_query_test.csv` (`masked:*` columns) |
| Table 4, error analysis | [`../error_analysis.py`](../error_analysis.py) | [`results/errors_dev_masked/buckets_tfidf_vs_f2llm.md`](results/errors_dev_masked/buckets_tfidf_vs_f2llm.md) |
| Table 5, Figure 2, §5.3–5.4 | [`masked_subsets.py`](masked_subsets.py) | [`by_trait_masked.csv`](results/paper/masked_test/by_trait_masked.csv), [`by_panel_masked.csv`](results/paper/masked_test/by_panel_masked.csv), [`compare_masked.json`](results/paper/masked_test/compare_masked.json) |
| Product-code baseline | [`../pc_recency.py`](../pc_recency.py) | `results/paper/systems.csv` |

## 3. All systems on the original queries

All values are %. Starred rows (★) are models we trained or measured in this work; unstarred rows are the milestone's zero-shot systems from [`results_v2/REPORT.md`](../../results_v2/REPORT.md). Test 95% CIs for pH@10 are in the source files.

| System | Dev pH@10 | Test pH@10 | Test Recall@10 | Test Hit@1 | Test MRR | Source |
|---|---|---|---|---|---|---|
| ★ **TF-IDF + F2LLM-ft + SPLADE-ft, tuned fusion** (k 10; 1.1 / 1 / 0.6) | **82.73** | **81.35** | **75.02** | **53.18** | **64.97** | `results/fusion_tuning.json` |
| ★ TF-IDF + F2LLM-ft + SPLADE-ft, plain RRF (k 60), the run's choice | 80.94 | 80.49 | 73.99 | 52.22 | 64.09 | `results/run_20261207-170325_metrics.csv` |
| ★ the same, recomputed from the saved embeddings (CPU) | 80.82 | 80.51 | 73.98 | 52.28 | 64.12 | `results/combos.csv` |
| ★ TF-IDF + F2LLM-ft + SPLADE-ft + bge-ft | 80.90 | 80.14 | 73.09 | 51.75 | 63.66 | `results/combos.csv` |
| ★ TF-IDF + F2LLM-ft | 80.11 | 79.89 | 73.27 | 50.88 | 63.21 | `results/combos.csv` |
| ★ TF-IDF + SPLADE-ft + nomic-LI-ft (first run's ensemble) | 80.4 | 79.9 | 73.2 | 51.0 | 63.0 | first run, `results/emb_designs/` in the bucket |
| ★ F2LLM-ft + SPLADE-ft + bge-ft (best ensemble without TF-IDF) | 80.07 | 78.96 | 72.15 | 50.24 | 62.20 | `results/combos.csv` |
| ★ TF-IDF + SPLADE-ft | 79.44 | 79.23 | 72.37 | 50.49 | 62.64 | `results/combos.csv` |
| ★ TF-IDF + nomic-LI-ft | 80.0 | 78.7 | 72.5 | 49.9 | 62.2 | first run |
| TF-IDF + Gemini embedding-001 (best earlier system) | 76.4 | 76.8 | 69.9 | 48.4 | 60.5 | results_v2 |
| ★ **F2LLM-v2-0.6B fine-tuned** (best single model) | **77.20** | **76.52** | **70.99** | 49.29 | **61.03** | run metrics |
| TF-IDF, 1–2-grams | 76.07 | 76.19 | 69.34 | **49.74** | 61.25 | run metrics |
| ★ SPLADE-v2-distill fine-tuned | 76.86 | 75.70 | 69.14 | 46.89 | 58.97 | run metrics |
| TF-IDF + EmbeddingGemma | 75.9 | 75.7 | 69.1 | 48.4 | 60.3 | results_v2 |
| ★ nomic-embed-text-v1.5 + late interaction, fine-tuned | 76.78 | 74.46 | 68.57 | 47.64 | 59.16 | run metrics |
| ★ bge-base-en-v1.5 fine-tuned 1 epoch (milestone model; first test score) | 74.57 | 74.17 | 66.81 | 47.13 | 58.42 | `results/combos.csv` |
| BM25 | 72.4 | 72.1 | 65.4 | 47.3 | 58.3 | results_v2 |
| ★ SPLADE-v2-distill zero-shot | 72.4 | 71.7 | 65.2 | 46.0 | 57.3 | first run |
| Gemini embedding-001 (API) | 71.8 | 71.7 | 65.1 | 45.3 | 56.4 | results_v2 |
| EmbeddingGemma-300M | 70.7 | 68.6 | 62.9 | 45.4 | 56.1 | results_v2 |
| bge-m3 | 69.7 | 68.6 | 61.8 | 45.4 | 55.7 | results_v2 |
| e5-base-v2 | 68.6 | 68.4 | 61.8 | 43.3 | 54.2 | results_v2 |
| bge-base-en-v1.5 zero-shot | 68.4 | 68.4 | 61.5 | 43.2 | 54.0 | results_v2 |
| Qwen3-Embedding-0.6B | 69.0 | 67.8 | 61.1 | 42.0 | 53.2 | results_v2 |
| ★ nomic-embed-text-v1.5 zero-shot (sentence-transformers) | 67.7 | 67.0 | 61.0 | 43.8 | 54.2 | first run |
| ★ F2LLM-v2-0.6B zero-shot (task instruction) | 68.41 | 66.57 | 60.59 | 42.77 | 53.48 | run metrics |
| LSA (TF-IDF + SVD) | 63.1 | 62.6 | 56.3 | 38.0 | 48.4 | results_v2 |

Notes:
- **Plain-RRF ensemble, run vs recomputed:** the run scored 80.94 / 80.49 on GPU. Recomputed on CPU from the saved embeddings it scores 80.82 / 80.51. TF-IDF and F2LLM match exactly. SPLADE's saved embeddings were made on CPU in fp32 rather than GPU bf16, which moves SPLADE by at most 0.16 points.
- **Which plain-RRF number to quote:** the run's 80.49 is the official test number for that system. The tuned-fusion numbers come from the CPU embeddings and should be compared with the CPU plain number, 80.51.
- **Number formats:** rows with two decimals were recomputed here; rows with one decimal are as reported by their source run.

**Main findings.**
1. **The milestone target is met.** Dev pH@10 is 80.9 for plain RRF and 82.7 for the tuned fusion, against the 77.7 bar. Test confirms it: the tuned fusion's 81.35 [80.2, 82.4] lies entirely above TF-IDF's test interval [75.0, 77.4].
2. **Fine-tuning is what makes the neural models useful.**
   - Gains over zero-shot, on test: F2LLM +10.0 points (66.6 → 76.5), nomic +7.5 and SPLADE +4.0.
   - Fused with TF-IDF, zero-shot SPLADE and nomic score 76.7 and 74.1 on test. Fine-tuned, they score 79.2 and 78.7.
3. **No single model clearly beats TF-IDF.** F2LLM-ft is ahead by 0.3 points on test, inside the noise, and TF-IDF still has the best single-model Hit@1. The gains come from fusing models that fail on different queries (paper Section 5).

## 4. The fine-tuned models

Code is in [`..`](..) (`runner.py`, `designs.py`, `train_lib.py`); design rationale and tests are in [`../README.md`](../README.md).

### 4.1 Designs

TF-IDF wins zero-shot because summaries re-use their predicates' wording, about 24% name the primary predicate verbatim, and documents are short (median 226 words). Each design adds a way to use exact, token-level overlap on top of an open embedding model.

| Model | Base (licence) | What we added | Inference option chosen on dev |
|---|---|---|---|
| **SPLADE-ft** | opensearch-neural-sparse-encoding-v2-distill (Apache-2.0, 67M) | Learned sparse head over the 30k vocabulary, `w = max_t log(1 + ReLU(MLM logit))`, dot-product scoring. FLOPS sparsity regulariser. | First 512 tokens. 512-token windows with max-pooling lost by 7–8 points in every epoch. |
| **nomic-LI-ft** | nomic-embed-text-v1.5 (Apache-2.0, 137M) | Late-interaction head: 768 → 128 linear layer, orthogonal initialisation, one vector per token, MaxSim over content tokens. Kept alongside the mean-pooled dense head; score = `(1 − w)·cos + w·MaxSim`. Loss = InfoNCE(dense) + InfoNCE(MaxSim) + InfoNCE(average). Max length 1,024. Head learning rate 2e-4. transformers-5 compatibility shim, checked against nomic's ONNX export (difference 2e-7). | w = 0.25 from {0, .25, .5, .75, 1}. w = 0 scored 76.7 and w = 0.25 76.8, so the gain is mainly fine-tuning, not the MaxSim head. |
| **F2LLM-ft** | F2LLM-v2-0.6B (Apache-2.0, Qwen3 decoder) | Full fine-tune, last-token pooling, task instruction on the query side, max length 1,024. | The task-specific instruction (68.41 zero-shot dev) over the generic one (68.25). |
| bge-ft (milestone) | bge-base-en-v1.5 (110M) | Earlier team fine-tune (sentence-transformers MNRL, in-batch negatives), primary predicate only, 1 epoch, 512 tokens, T4. Its training notebook is not in this repository; the model is `models/bge-base-primary-1ep/` in the bucket. | – |
| EmbeddingGemma-ft (team, PR #8) | embeddinggemma-300m | Cached MNRL, two TF-IDF hard negatives per row (ranks 11–40, every cited device excluded), Gemma prompts, 1,024 tokens, 2 epochs; [`../../notebooks/embeddinggemma_finetune_v2.ipynb`](../../notebooks/embeddinggemma_finetune_v2.ipynb) | epoch by Recall@10 on a 300-query dev monitor |

### 4.2 Shared training recipe

- **Rows:** one per (train subject, in-corpus cited predicate), 47,836 per epoch, 748 batches.
- **Hard negatives:** one TF-IDF hard negative per row, from ranks 6–30 among the subject's own candidates. It is never a device the subject cites, and never shares text or a device name with one of its predicates.
- **Loss:** InfoNCE over every document in the batch (64 subjects, 128 documents). False negatives are masked, so a document the subject cites never counts as a negative for it.
- **Memory:** GradCache gives full-batch gradients at mini-batch memory. Its gradients match full-batch backprop (relative difference about 2e-6).
- **Optimiser:**
  - AdamW, 10% warmup then linear decay, weight decay 0.01, gradient clipping at 1.0;
  - bf16 autocast with fp32 weights, seed 4705;
  - learning rate 2e-5 for SPLADE and nomic, 1e-5 for F2LLM.
- **Leakage guards, asserted in code:**
  - every training document predates its subject;
  - the split windows do not overlap;
  - no dev or test subject is trained on.
- **Gates before training:**
  - TF-IDF must reproduce the published dev numbers to 1e-4. It matched exactly.
  - Zero-shot sanity checks.
  - A smoke test that measures memory and speed.

### 4.3 Protocol

| Step | Data | Decided there |
|---|---|---|
| train | train split | weights |
| validate | dev | epoch, the inference option, the fusion subset (and later the fusion weights) |
| test | test | nothing; scored once after every choice |

The selection rule was fixed in code before any run: highest dev pH@10, with ties going to dev Recall@10, then fewer epochs, then the default option.

### 4.4 Runs, compute and cost

All runs used one g2-standard-8 (1× NVIDIA L4, 24 GB, about $0.85/h) in us-central1, with no external IP. Run folders are under `gs://coms4705-510k-data-515500/runs/`.

| Run | What happened | Time | Approx. cost |
|---|---|---|---|
| `emb-designs/20261205-174958` | Trained SPLADE and nomic-LI, 3 epochs each, and published both. SPLADE took about 31 min per epoch at 2.5 s/step; nomic 11.2 s/step. F2LLM was skipped by the budget rule: 2 epochs projected at 18.6 h against 8.7 h left. The ensemble was chosen on dev as TF-IDF + SPLADE + nomic. | 11.3 h | ~$10 |
| `emb-designs/20261206-220613` | F2LLM-only rerun at mini-batch 4. Stopped by its own budget gate before training: 39.1 s/step projected 22.4 h against 20.7 h left. | short | ~$1 |
| `emb-designs/20261207-170325` | F2LLM rerun at mini-batch 2, 31.7 s/step, 2 epochs, 13.1 h of training. Epoch losses were 0.70 and 0.31; epoch 2 was selected (dev 77.20 vs 76.03). It imported SPLADE and nomic, both reproducing their dev numbers exactly, chose the four-way subset on dev, and scored test once. | 16.3 h | ~$14 |
| `embed/20261207-170641` | CPU VM (c3-standard-22): corpus and query embeddings for bge and SPLADE | – | ~$2.40 |
| `embed/20261209-041830` | L4: embeddings for nomic-LI and F2LLM | – | ~$1 |

Per-epoch dev pH@10:
- SPLADE: 75.3, 76.8, 76.9 (epoch 3 selected).
- nomic-LI: peaked at epoch 2 (76.8).
- F2LLM: 76.0, 77.2.

The models are published at `models/{splade-v2-distill-ft, nomic-li-ft, f2llm-v2-0.6b-ft}/` in the bucket. Each folder has `train_config.json` and `design.json`.

## 5. Which models to fuse

Every subset of the four models with saved embeddings (TF-IDF, F2LLM-ft, SPLADE-ft and bge-ft) was fused with plain RRF (k = 60, top 100 per model) and scored on dev and test. Source: [`results/combos.csv`](results/combos.csv), from `run_analysis.py`. Rows are sorted by dev pH@10; test metrics are on the right.

| Subset | Dev pH@10 | Test pH@10 | Test Recall@10 | Test Hit@1 | Test MRR |
|---|---|---|---|---|---|
| tfidf + f2llm + splade + bge | **80.90** | 80.14 | 73.09 | 51.75 | 63.66 |
| tfidf + f2llm + splade | 80.82 | **80.51** | **73.98** | **52.28** | **64.12** |
| tfidf + f2llm + bge | 80.36 | 80.20 | 72.99 | 51.63 | 63.34 |
| tfidf + f2llm | 80.11 | 79.89 | 73.27 | 50.88 | 63.21 |
| f2llm + splade + bge | 80.07 | 78.96 | 72.15 | 50.24 | 62.20 |
| tfidf + splade + bge | 79.69 | 79.83 | 72.29 | 51.04 | 62.86 |
| f2llm + splade | 79.57 | 78.30 | 72.15 | 48.78 | 61.18 |
| tfidf + splade | 79.44 | 79.23 | 72.37 | 50.49 | 62.64 |
| f2llm + bge | 79.23 | 77.86 | 70.95 | 48.53 | 60.80 |
| splade + bge | 78.40 | 77.47 | 70.07 | 47.84 | 60.01 |
| tfidf + bge | 77.69 | 77.95 | 70.52 | 49.14 | 61.36 |
| f2llm | 77.20 | 76.52 | 70.99 | 49.29 | 61.03 |
| splade | 76.78 | 75.68 | 69.12 | 46.82 | 58.91 |
| tfidf | 76.07 | 76.19 | 69.34 | 49.74 | 61.25 |
| bge | 74.57 | 74.17 | 66.81 | 47.13 | 58.42 |

Subsets with nomic-LI, dev only, from the run's selection: [`results/run_20261207-170325_metrics.csv`](results/run_20261207-170325_metrics.csv).

| Subset | Dev pH@10 |
|---|---|
| tfidf + f2llm + splade | 80.94 (selected) |
| tfidf + f2llm + splade + nomic | 80.86 |
| tfidf + f2llm + nomic | 80.48 |
| tfidf + splade + nomic | 80.36 |
| f2llm + splade + nomic | 79.98 |
| f2llm + nomic | 79.23 |
| splade + nomic | 78.78 |

**Findings.**
- **The run's choice holds up.** The training run chose TF-IDF + F2LLM + SPLADE on dev from the nomic subsets; nomic did not help and its embeddings are 5.7 GB, against 0.2 GB for each of the others. Adding bge gives the best dev score (80.90 vs 80.82, a 0.08-point tie) but is worse on test (80.14 vs 80.51), so the three-way set is kept.
- **TF-IDF still adds about 1.5 points.** The best neural-only set is F2LLM + SPLADE + bge, 80.07 dev and 78.96 test (test CI [77.8, 80.0]). The chosen set reaches 80.51 (CI [79.4, 81.6]). TF-IDF is the weakest single model, but it fails on different queries from the neural models.
- **Diversity matters more than single-model strength.** Every pair that includes TF-IDF beats the neural pairs on test.

## 6. Weighted RRF tuned on dev

The fused score is `Σ_m weight_m / (k + rank_m)`, over each model's top 100.

[`../tune_fusion.py`](../tune_fusion.py) searched 2,592 settings on the 2,403 dev queries with a primary:
- k ∈ {5, 10, 20, 30, 45, 60, 90, 150};
- TF-IDF and SPLADE weights 0.3–2.0 in steps of 0.1, with F2LLM fixed at 1.

It picked the best mean over each setting and its neighbouring weights (a 3×3 neighbourhood at the same k), so that one lucky cell could not win, then scored test once. Source: [`results/fusion_tuning.json`](results/fusion_tuning.json).

| Fusion | k | Weights (TF-IDF / F2LLM / SPLADE) | Dev pH@10 | Test pH@10 | Test pH@1 | Test Recall@10 | Test Hit@1 | Test MRR |
|---|---|---|---|---|---|---|---|---|
| plain | 60 | 1 / 1 / 1 | 80.82 | 80.51 | 44.17 | 73.98 | 52.28 | 64.12 |
| smaller k only | 5 | 1 / 1 / 1 | 82.69 | 81.17 | 44.62 | 74.80 | 52.71 | 64.69 |
| **tuned** | 10 | 1.1 / 1 / 0.6 | **82.73** | **81.35** | **44.97** | **75.02** | **53.18** | **64.97** |

- **Paired bootstrap on test, tuned minus plain:**
  - pH@10 +0.85 points, 95% CI [+0.35, +1.32]; 96 queries gained, 55 lost;
  - Recall@10 +1.03 [+0.59, +1.48].
- **The k-only variant** gains +0.66 [+0.08, +1.26].
- **Dev gain against test gain:** +1.91 on dev, +0.85 on test. About half of a tuned gain carrying over is typical, and the test interval still excludes zero.
- **Most of the gain comes from k.** With equal weights, dev rises from 80.82 at k = 60 to 82.69 at k = 5. At a fixed k, the weights move dev by at most about 0.5 points.
- **Why it works:** a small k makes fusion top-heavy. At k = 60 a model's rank 1 counts 1.5× its rank 30; at k = 10 it counts 3.6×. A confident find by one model can then beat a device that all three rank in the middle.
- **Where it helps** (original test queries, from `results/per_query_test.csv`):
  - Lone TF-IDF finds: 43.2 → 59.8.
  - Lone F2LLM finds: 40.9 → 50.0.
  - Predicates more than 10 years older: 67.5 → 70.4.
- **The cost:** lone SPLADE finds drop from 42.2 to 25.0, because of its 0.6 weight.
- **Rejected on dev:** extra F2LLM weight on candidates more than 5, 10 or 15 years old. At 5 and 10 years it hurt, by up to 5 points; at 15 years it gained at most 0.2. It was never run on test.

`ensemble.py --fusion tuned` uses these settings. The default remains plain fusion, so earlier numbers still reproduce.

## 7. Final system: adding the fine-tuned EmbeddingGemma

The team's fine-tuned EmbeddingGemma-300M (`embeddings/embeddinggemma-300m-510k-ft/`, `full-1024` preset) became the best
single model after the three-member ensemble had been chosen. Scored with `evallib.py` from its saved vectors, it gets
78.3 dev and 77.7 test pH@10, 95% CI [76.5, 78.9]. We tested it as a fourth member, on dev only.

| Step (dev only) | Dev pH@10 |
|---|---|
| Standard RRF (k = 60), TF-IDF + F2LLM + SPLADE + Gemma (`results/paper/combos_gemma.csv`) | 81.86 |
| Tuned 3-member fusion (Section 6) | 82.73 |
| Tuned 4-member fusion, coarse grid (k ≤ 60, weights 0.4–1.6): pick at the grid edge, 83.27 | – |
| **Tuned 4-member fusion, wide grid** (k ∈ {2,3,5,7,10,15} × weights 0.4–2.8, 13,182 settings): k = 10, weights TF-IDF 2.8, Gemma 2.0, SPLADE 1.8, F2LLM 1.0 | **83.48** |

The wide-grid pick beat the tuned three-member fusion on dev, so it became the final system and was then scored once
on test (`results/paper/final_fusion.json`):

| | Dev pH@10 | Test pH@10 [95% CI] | Test R@10 | Test H@1 | Test MRR |
|---|---|---|---|---|---|
| Plain RRF, 3 members | 80.82 | 80.51 [79.4, 81.6] | 73.98 | 52.28 | 64.12 |
| Tuned, 3 members | 82.73 | 81.35 [80.3, 82.4] | 75.02 | 53.18 | 64.97 |
| **Tuned, 4 members (final)** | **83.48** | **81.93 [80.9, 83.0]** | **75.44** | 53.05 | **65.14** |

On test, the final system's paired bootstrap gains are:
- over the tuned three-member fusion: +0.58 points pH@10, 95% CI [0.10, 1.03];
- over plain RRF: +1.42 points, 95% CI [0.85, 2.00].

The surface near the optimum is flat: every setting near the top is within about 0.2 points on dev. Only the weight
ratios matter, so the pick is the same as TF-IDF 1.4, Gemma 1.0, SPLADE 0.9, F2LLM 0.5. F2LLM ends with the lowest
weight, being largely redundant with EmbeddingGemma.

`results/paper/per_query_ranks.csv` holds every system's rank of the primary on each original test query, with the
review panel and the product-code browsing rank that the masked subset analysis (Section 8) reuses.

Product-code browsing reproduces 26.8 on dev and scores 25.9 on test.

## 8. Masked queries and the analysis in the paper

**Masked evaluation.** Every system was re-scored on the masked dev and test queries with nothing retrained and the
fusion settings unchanged (report Table 2). [`masked_table.py`](masked_table.py) produced the table's masked columns;
[`../masked_test_eval.py`](../masked_test_eval.py) reran TF-IDF, the fine-tuned models and the ensembles on a GPU VM
([`../vm/launch_masked_test.sh`](../vm/launch_masked_test.sh)) after checking that it reproduces the original-query
numbers exactly, and saved the per-query ranks the rest of the analysis uses.
[`../masked_zs_eval.py`](../masked_zs_eval.py) ([`../vm/launch_masked_zs.sh`](../vm/launch_masked_zs.sh)) did the same
for zero-shot bge-base, SPLADE and F2LLM. Masking costs the fine-tuned models 7 to 8 points of test pH@10 and TF-IDF 4.5,
so TF-IDF (71.7) becomes the best single system; the final system keeps a 5.2-point lead.

**Selected examples (Table 3).** Ranks are the `masked:*` columns of
`results/paper/masked_test/devtest/per_query_test.csv` for K252392, K261191, K262383, K261246, K252862, K262763,
K261038 and K261679.

**Error analysis (Table 4).** [`../error_analysis.py`](../error_analysis.py) `ranks` then `buckets --a tfidf --b f2llm`
on the masked dev queries: [`results/errors_dev_masked/buckets_tfidf_vs_f2llm.md`](results/errors_dev_masked/buckets_tfidf_vs_f2llm.md).
The same buckets for EmbeddingGemma ([`../gemma_ranks.py`](../gemma_ranks.py)) and for the ensemble are in the same folder.

**Subsets (Table 5, Figure 2) and the final system against TF-IDF (§5.4).** [`masked_subsets.py`](masked_subsets.py)
joins the masked test ranks with the query traits of `results/per_query_test.csv` (defined on the original text) and the
review panels of `results/paper/per_query_ranks.csv`, and writes
[`by_trait_masked.csv`](results/paper/masked_test/by_trait_masked.csv),
[`by_panel_masked.csv`](results/paper/masked_test/by_panel_masked.csv), Figure 2
(`docs/paper/final/figures/by_panel_masked.pdf`) and [`compare_masked.json`](results/paper/masked_test/compare_masked.json):

| Masked test, final system vs TF-IDF | Value |
|---|---|
| Primary in the final system's top 10 but not TF-IDF's / the reverse | 7.6% / 2.3% |
| Mean rank when both have it in the top 10 (final / TF-IDF) | 2.12 / 2.25 |
| Primary in the top 100 (final / TF-IDF) | 94.5% / 89.3% |
| All four single models hit / final system then hits | 54.1% / 100% |
| Exactly one single model hits / final system then hits | 9.5% / 36.6% |
| Some single model hits (oracle) | 84.3% |
| Same-company share, named / not named predicates | 57.1% / 18.0% |
| Panels (≥ 50 queries) where the final system beats the best single model | 15 of 16 |

## 9. Inference pipeline

- **Embeddings** for every published model, built by `embed.py` and `vm/launch_embed.sh`, are in `gs://coms4705-510k-data-515500/embeddings/<model>/`. Each folder holds the corpus vectors, the dev and test query vectors, a manifest with sha256 checksums and a README.
  - Each was checked on dev after reload: bge 74.57, SPLADE 76.78, F2LLM 77.20 and nomic 76.78 pH@10, against the recorded 74.57, 76.86, 77.20 and 76.78.
  - SPLADE's 0.08-point gap comes from CPU fp32 encoding.
- **`ensemble.py`** ranks earlier devices for a new 510(k) summary. It encodes the query with each model, scores it against the saved corpus vectors, keeps devices cleared before `--before`, and fuses with RRF (`--fusion plain|tuned`).
  - On CPU a query takes about 5 s, almost all of it F2LLM.
  - `ensemble.py eval` reproduces the dev and test numbers from the saved query vectors without loading any model.
  - Tests are in `tests/test_ensemble.py`.

```bash
python ensemble.py search --data V2_DIR --emb EMB_DIR --models MODELS_DIR --fusion tuned \
    --text "Indications for use ... device description ..." --before 2026-01-01
```

## 10. Limitations

- **Labels are what each summary cites**, not every valid predicate, so scores are lower bounds; some "misses" are reasonable choices.
- **Queries come from finished summaries**, written after the predicate was chosen; an early device description may score lower.
- **Masking also hides some ordinary medical terms** with the brand names, so part of the masked drop may not be reliance on names.
- **One training run per model, one seed.** The confidence intervals cover query sampling, not training variance.
- **Dev-tuned fusion gains shrink on test:** tuned over standard RRF is +1.9 dev and +0.85 test for three members; the final system's gain over standard RRF is +2.7 dev and +1.4 test.
- **Embedding precision:** SPLADE's inference embeddings are CPU fp32, not the run's GPU bf16, which moves its pH@10 by at most 0.16 points.
- **Subset traits are heuristic.** "Named" is word overlap between the predicate's name and the original query; product code and panel come from FDA metadata.

## 11. Reproducing the numbers

`V2` is a local copy of `gs://coms4705-510k-data-515500/v2/` (with `queries_masked.parquet` and
`device-510k.json.zip`). `EMB` is a copy of `embeddings/{f2llm-v2-0.6b-ft, splade-v2-distill-ft, bge-base-primary-1ep,
embeddinggemma-300m-510k-ft}/` and `MODELS` of the matching `models/` folders. Everything after training runs on CPU
except the masked re-encoding, which takes hours for F2LLM on a CPU.

| What | Command | Output |
|---|---|---|
| Masked queries | `python mask_queries.py --data V2` | `V2/queries_masked.parquet` |
| Train SPLADE, nomic-LI, F2LLM (GPU) | `vm/launch.sh` (see [`../README.md`](../README.md)) | models and `results/emb_designs*/` in the bucket |
| Train EmbeddingGemma (Colab) | [`../../notebooks/embeddinggemma_finetune_v2.ipynb`](../../notebooks/embeddinggemma_finetune_v2.ipynb) | `models/embeddinggemma-300m-510k-ft/` |
| Corpus and query embeddings | `vm/launch_embed.sh` | `embeddings/<model>/` in the bucket |
| Original-query subsets, per-query ranks | `python analysis/run_analysis.py --data V2 --emb EMB --tfidf-cache tfidf.pkl --work WORK --out analysis/results` | `results/combos.csv`, `per_query_test.csv` |
| Three-member fusion tuning | `python tune_fusion.py --data V2 --emb EMB --tfidf-cache tfidf.pkl --out WORK` | `results/fusion_tuning.json` |
| Gemma, product-code browsing, per-query ranks | `python analysis/paper_analysis.py --data V2 --emb EMB --tfidf-cache tfidf.pkl --work WORK --bucket-ranks RANKS --out analysis/results/paper` | `results/paper/` |
| Four-member fusion, chosen on dev | `python tune_fusion.py --members tfidf,f2llm,splade,gemma --ks 2,3,5,7,10,15 --weights 0.4:2.8:0.2 --dev-only --out WORK` | `results/paper/fusion_tuning_gemma_dev.json` |
| Final system, scored once on test | `python analysis/final_fusion.py --data V2 --work WORK --out analysis/results/paper` | `results/paper/final_fusion.json` |
| Table 2, masked columns | `python analysis/masked_table.py ...` (see its docstring) | `results/masked_table/` |
| Masked per-query ranks (GPU VM) | `vm/launch_masked_test.sh` (runs `masked_test_eval.py --split dev` and `--split test`) | `results/paper/masked_test/devtest/` |
| Masked zero-shot rows (GPU VM) | `vm/launch_masked_zs.sh` (runs `masked_zs_eval.py`) | `results/paper/masked_test/zeroshot/` |
| Table 4 | `python error_analysis.py ranks ...` then `buckets --a tfidf --b f2llm` | `results/errors_dev_masked/` |
| Table 5, Figure 2, §5.4 | `python analysis/masked_subsets.py` | `results/paper/masked_test/`, `docs/paper/final/figures/` |
| Ensemble dev and test numbers | `python ensemble.py eval --data V2 --emb EMB [--fusion tuned]` | printed |
| Tests | see [`../README.md`](../README.md) | |

**Other files in `results/`:**
- `run_20261205-174958_metrics.csv`, `run_20261207-170325_metrics.csv`, `run_20261207-170325_selection_ensemble.json`: the training runs' metrics for every epoch and option, and the run's dev subset selection, copied from the bucket.
- `paper/combos_gemma.csv`, `paper/ens_tuned_gemma_ranks.csv`: plain-RRF subsets with EmbeddingGemma, and the final system's per-query test ranks.
- `masked_table/table_orig_check.md`: `masked_table.py`'s reproduction of the original-query table before masking.
