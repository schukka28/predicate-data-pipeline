Original (unmasked) queries, re-scored by masked_table.py --tiers orig from the saved query vectors (reproduction check against the paper's table, PR #12).
Product code and BM25 rows matched on dev (26.8, 72.4); their test cells were cut from the pasted output.

| System | dev pH@10 | test pH@10 | dev pH@10, other company | test pH@10, other company | test pH@1 | test pH@5 | test R@10 | test H@1 | test MRR |
|---|---|---|---|---|---|---|---|---|---|
| TF-IDF | 76.1 | 76.2 | 65.6 | 63.5 | 42.2 | 68.7 | 69.3 | 49.7 | 61.3 |
| bge-base, fine-tuned | 74.6 | 74.2 | 63.0 | 60.9 | 40.2 | 65.7 | 66.8 | 47.1 | 58.4 |
| SPLADE, fine-tuned | 76.8 | 75.7 | 64.0 | 61.4 | 39.2 | 66.7 | 69.1 | 46.8 | 58.9 |
| F2LLM, fine-tuned | 77.2 | 76.5 | 65.5 | 63.2 | 40.6 | 67.5 | 71.0 | 49.3 | 61.0 |
| EmbeddingGemma, fine-tuned | 78.3 | 77.7 | 66.5 | 64.7 | 40.9 | 68.7 | 71.9 | 49.1 | 61.3 |
| TF-IDF + F2LLM + SPLADE, standard RRF | 80.8 | 80.5 | 71.5 | 69.2 | 44.2 | 72.4 | 74.0 | 52.3 | 64.1 |
| tuned k and weights | 82.7 | 81.4 | 73.9 | 70.3 | 45.0 | 73.3 | 75.0 | 53.2 | 65.0 |
| + EmbeddingGemma, re-tuned (final system) | 83.5 | 81.9 | 74.4 | 70.8 | 44.8 | 73.7 | 75.4 | 53.1 | 65.1 |
