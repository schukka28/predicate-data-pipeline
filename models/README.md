# Fine-tuned models

One folder per fine-tuned model in the report, copied from `gs://coms4705-510k-data-515500/models/`: every file except
the weights. That includes each model's configuration, tokenizer, `train_config.json` (training settings and dev
selection) and `design.json` (how it encodes text), the nomic-LI late-interaction head (`li_head.pt`) and
EmbeddingGemma's dense projection layers.

| Folder | Model in the report | Weights | On Hugging Face |
|---|---|---|---|
| `splade-v2-distill-ft/` | SPLADE, fine-tuned | 268 MB | [schukka271/splade-v2-distill-ft](https://huggingface.co/schukka271/splade-v2-distill-ft) |
| `f2llm-v2-0.6b-ft/` | F2LLM, fine-tuned | 2.4 GB | [schukka271/f2llm-v2-0.6b-ft](https://huggingface.co/schukka271/f2llm-v2-0.6b-ft) |
| `embeddinggemma-300m-510k-ft/final/` | EmbeddingGemma, fine-tuned | 1.2 GB | [schukka271/embeddinggemma-300m-510k-ft](https://huggingface.co/schukka271/embeddinggemma-300m-510k-ft) |
| `bge-base-primary-1ep/` | bge-base, fine-tuned | 438 MB | [schukka271/bge-base-primary-1ep](https://huggingface.co/schukka271/bge-base-primary-1ep) |
| `nomic-li-ft/` | nomic-LI, fine-tuned (not in the final ensemble) | 547 MB | [schukka271/nomic-li-ft](https://huggingface.co/schukka271/nomic-li-ft) |

The weight files are too large for git (GitHub's limit is 100 MB per file). Each Hugging Face repository holds the
complete model (weights included), so either download a whole model from there:

```bash
pip install huggingface_hub
hf download schukka271/f2llm-v2-0.6b-ft --local-dir models/f2llm-v2-0.6b-ft
hf download schukka271/embeddinggemma-300m-510k-ft --local-dir models/embeddinggemma-300m-510k-ft/final
```

or, with access to the team bucket, fetch the weights into these folders (and the saved embeddings into
`data/embeddings/`):

```bash
bash models/download.sh weights
bash models/download.sh embeddings
```

[`remote_files.csv`](remote_files.csv) lists every file `download.sh` can fetch with its size, MD5 and bucket path.
EmbeddingGemma-ft is a Gemma Model Derivative, provided under the [Gemma Terms of Use](https://ai.google.dev/gemma/terms).
