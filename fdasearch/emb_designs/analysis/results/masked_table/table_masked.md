| System | dev pH@10 | test pH@10 | dev pH@10, other company | test pH@10, other company | test pH@1 | test pH@5 | test R@10 | test H@1 | test MRR |
|---|---|---|---|---|---|---|---|---|---|
| **masked queries** | | | | | | | | | |
| Product code, newest first | 26.8 | 25.9 | 21.8 | 20.0 | 4.1 | 15.7 | 23.5 | 5.0 | 12.9 |
| BM25 | 67.6 | 66.9 | 55.6 | 53.8 | 36.5 | 59.4 | 60.7 | 43.1 | 53.7 |
| TF-IDF | 72.5 | 71.7 | 62.5 | 59.9 | 38.8 | 63.8 | 64.9 | 45.4 | 56.9 |
| bge-base, fine-tuned | 67.6 | 66.6 | 57.8 | 55.7 | 31.8 | 57.9 | 59.6 | 37.1 | 49.3 |
| SPLADE, fine-tuned | 70.0 | 68.2 | 59.7 | 56.8 | 33.0 | 58.2 | 61.6 | 39.0 | 51.1 |
| F2LLM, fine-tuned | 70.3 | 68.8 | 61.3 | 58.1 | 32.7 | 59.0 | 63.2 | 39.0 | 51.6 |
| EmbeddingGemma, fine-tuned | 71.7 | 70.7 | 62.8 | 60.7 | 33.7 | 60.2 | 64.7 | 39.8 | 52.6 |
| TF-IDF + F2LLM + SPLADE, standard RRF | 76.1 | 75.2 | 67.0 | 65.3 | 39.5 | 66.5 | 68.5 | 45.8 | 58.2 |
| tuned k and weights | 77.6 | 76.1 | 68.7 | 66.1 | 39.8 | 67.5 | 69.6 | 46.7 | 59.2 |
| + EmbeddingGemma, re-tuned (final system) | 77.7 | 76.9 | 69.1 | 67.1 | 40.2 | 68.1 | 70.3 | 47.0 | 59.5 |
