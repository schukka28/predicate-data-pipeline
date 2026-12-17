# Retrieving 510(k) Predicate Devices with Fine-Tuned Text Embeddings

COMS 4705 final project by Julianna Lamm, Saumil Harsha Chukka and Keyvan Azami Gharehtapeh.
Report: [`docs/paper/final/report.pdf`](docs/paper/final/report.pdf).

To clear a medical device through the FDA's 510(k) pathway, a company must show it is substantially equivalent to a
**predicate**, a device already on the market. We treat finding one as retrieval: the query is a new device's 510(k)
summary, the corpus is the 49,238 earlier summaries, and the labels are the predicates each summary cites. We fine-tune
dense (bge-base, F2LLM-v2-0.6B, EmbeddingGemma-300M) and learned sparse (SPLADE) retrievers on those citations and
fuse them with TF-IDF by weighted reciprocal rank fusion.

| Primary Hit@10, test (%) | Original queries | Brand-masked queries | Masked, predicate from another company |
|---|---|---|---|
| Product code, newest first (manual search) | 25.9 | 25.9 | 20.0 |
| TF-IDF | 76.2 | 71.7 | 59.9 |
| EmbeddingGemma-300M fine-tuned (best single model) | 77.7 | 70.7 | 60.7 |
| **Final system:** TF-IDF + SPLADE-ft + F2LLM-ft + EmbeddingGemma-ft, weighted RRF | **81.9** | **76.9** | **67.1** |

## Layout

```
data/v2/                    the dataset and its splits (corpus, queries, masked queries)
models/                     fine-tuned model configs; weights via models/download.sh
docs/paper/final/           the report: report.pdf, main.tex, references.bib, Figure 2
fdasearch/
  scripts/                  build the v2 dataset from openFDA metadata and summary PDFs (report §4.1)
  emb_designs/              fine-tuning, embeddings, query masking, rank fusion, evaluation (report §3, §4)
    vm/                     GCP launchers for training, embedding and the masked evaluations
    tests/                  CPU tests for the trainer, embedder and ensemble
    analysis/               analysis scripts and every result file behind the report's tables and figures (§4.4, §5)
  notebooks/                EmbeddingGemma fine-tuning Colab
  results_v2/               the milestone's zero-shot baselines (BM25, Gemini rows of Table 2)
```

Start with [`fdasearch/emb_designs/analysis/README.md`](fdasearch/emb_designs/analysis/README.md): it maps every
number in the report to the script and result file it comes from, and lists the commands that reproduce them.
[`fdasearch/README.md`](fdasearch/README.md) covers building the dataset, and
[`fdasearch/emb_designs/README.md`](fdasearch/emb_designs/README.md) the training runs.

## Data and models

- [`data/v2/`](data/README.md): the dataset and its train / dev / test splits (corpus, queries, masked queries, hard negatives).
- [`models/`](models/README.md): the fine-tuned models' configurations, tokenizers and training settings. The complete
  models, weights included, are on Hugging Face:
  [SPLADE-ft](https://huggingface.co/schukka271/splade-v2-distill-ft),
  [F2LLM-ft](https://huggingface.co/schukka271/f2llm-v2-0.6b-ft),
  [EmbeddingGemma-ft](https://huggingface.co/schukka271/embeddinggemma-300m-510k-ft),
  [bge-base-ft](https://huggingface.co/schukka271/bge-base-primary-1ep) and
  [nomic-LI-ft](https://huggingface.co/schukka271/nomic-li-ft). The saved embeddings (7.1 GB) download from the team
  bucket with `bash models/download.sh embeddings`.

Python dependencies for the training and evaluation code are pinned in
[`fdasearch/emb_designs/requirements.txt`](fdasearch/emb_designs/requirements.txt).

The team's earlier `predx` extraction pipeline, the milestone notebooks and reports, and the bge-m3 fine-tuning runner
are not part of the final experiments and were removed from the tree; they remain in the git history before this
cleanup (commit `596854b`).
