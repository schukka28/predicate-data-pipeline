# Fine-tuned models

One folder per fine-tuned model in the report, copied from `gs://coms4705-510k-data-515500/models/`: every file except
the weights. That includes each model's configuration, tokenizer, `train_config.json` (training settings and dev
selection) and `design.json` (how it encodes text), the nomic-LI late-interaction head (`li_head.pt`) and
EmbeddingGemma's dense projection layers.

| Folder | Model in the report | Weights (bucket only) |
|---|---|---|
| `splade-v2-distill-ft/` | SPLADE, fine-tuned | 268 MB |
| `f2llm-v2-0.6b-ft/` | F2LLM, fine-tuned | 2.4 GB |
| `embeddinggemma-300m-510k-ft/final/` | EmbeddingGemma, fine-tuned | 1.2 GB |
| `bge-base-primary-1ep/` | bge-base, fine-tuned | 438 MB |
| `nomic-li-ft/` | nomic-LI, fine-tuned | 547 MB |

The weight files are too large for git (GitHub's limit is 100 MB per file). To fetch them into these folders:

```bash
bash models/download.sh weights
```

[`remote_files.csv`](remote_files.csv) lists every file the script can fetch (weights and saved embeddings) with its
size, MD5 and bucket path.
