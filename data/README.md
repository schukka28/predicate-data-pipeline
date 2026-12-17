# Data: the v2 dataset and its splits

`v2/` is the dataset used for every experiment in the report, copied from `gs://coms4705-510k-data-515500/v2/`.
Pass `--data data/v2` to the scripts in `fdasearch/emb_designs/`.

| File | Rows | What it holds |
|---|---|---|
| `v2/corpus.parquet` | 49,238 | every 510(k) summary in the corpus, date-sorted: metadata (K-number, decision date, product code, applicant, panel), extracted sections and `text`, the model input |
| `v2/queries.parquet` | 33,204 | every subject with at least one cited predicate in the corpus; `split` is `train` (2010–2023, 25,847), `dev` (2024, 2,445) or `test` (2025–26, 4,912); `query`, `primary`, `positives` (cited predicates in the corpus), `references` |
| `v2/queries_masked.parquet` | 7,357 | dev and test queries with brand names masked (`query`) next to the original (`query_orig`); made by `fdasearch/emb_designs/mask_queries.py` |
| `v2/hard_negatives/tfidf_negs_s5_n30.parquet`, `tfidf_negs_s10_n30.parquet` | 25,847 each | TF-IDF hard negatives per training subject (skipping the top 5 or top 10), used to fine-tune EmbeddingGemma |

The parquet files were re-compressed with zstd to fit GitHub's 100 MB file limit; their contents are unchanged.
The openFDA export `device-510k.json.zip` (250 MB) is not included: the company split reads applicant names from
`corpus.parquet` instead, and the dataset build downloads the export itself (`fdasearch/scripts/download_pdfs.py`).

Saved embeddings of the corpus and queries for each model (7.1 GB) stay in the bucket; `bash models/download.sh
embeddings [model ...]` puts them in `data/embeddings/`.
