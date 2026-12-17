# fdasearch: data, models and evaluation for 510(k) predicate retrieval

Everything behind the final report ([`docs/paper/final/report.pdf`](../docs/paper/final/report.pdf)).

| Folder | What it holds |
|---|---|
| [`scripts/`](scripts/) | Builds the v2 dataset (corpus and queries) from public FDA data (report §4.1). |
| [`emb_designs/`](emb_designs/) | Fine-tuning (SPLADE, nomic-LI, F2LLM), embeddings, rank fusion, query masking and every evaluation; [`emb_designs/README.md`](emb_designs/README.md). |
| [`emb_designs/analysis/`](emb_designs/analysis/) | Analysis scripts and the result files behind every table and figure, with [where each number comes from](emb_designs/analysis/README.md#2-where-each-number-in-the-paper-comes-from). |
| [`notebooks/embeddinggemma_finetune_v2.ipynb`](notebooks/embeddinggemma_finetune_v2.ipynb) | Colab that fine-tunes EmbeddingGemma-300M on v2 (the fourth member of the final system). |
| [`results_v2/`](results_v2/) | The milestone's zero-shot baselines on v2 (TF-IDF, BM25, Gemini embedding-001, TF-IDF + Gemini and other untuned embedders); the source of the BM25 and Gemini rows of report Table 2 (original queries). The script that produced it is in git history (`scripts/run_baselines.py`); `emb_designs/evallib.py` is its parity-tested successor. |

## Building the v2 dataset (`corpus.parquet`, `queries.parquet`)

The team's dataset is the v2 bundle in the team bucket (`gs://coms4705-510k-data-515500/v2/`). These four scripts build
it. They read and write `fdasearch/data/` (not in git) and need `requests pandas pyarrow pymupdf`, plus
`rapidocr-onnxruntime onnxruntime-gpu torch` for the OCR pass.

```
cd fdasearch
# 1. openFDA export (downloaded on first use) and the summary PDFs of 2010 and later -> data/pdfs/
python scripts/download_pdfs.py --min-year 2010
# 2. text, sections and cited K-numbers with their predicate / reference labels -> data/extracted.jsonl
python scripts/extract_text.py --workers 8
python scripts/extract_text.py --ocr --redo-low-text          # image-only PDFs again, with OCR on the GPU
# 3. first build, then fetch the cited predicates the corpus lacks (mostly cleared before 2010)
python scripts/build_dataset.py
python scripts/fetch_closure.py                               # -> data/pdfs_closure/
python scripts/extract_text.py --ocr --pdf-dir data/pdfs_closure --out data/extracted_closure.jsonl
# 4. final build -> data/corpus.parquet, data/queries.parquet
python scripts/build_dataset.py
```

To rebuild from the bundle without downloading or extracting anything, put `device-510k.json.zip` in `data/raw/`,
gunzip `extracted.jsonl.gz` and `extracted_closure.jsonl.gz` into `data/`, and run step 4 only. That step was re-run on
2026-12-13 against the bundle's inputs: `queries.parquet` came out byte-identical to the bundle's file (33,204 rows),
and `corpus.parquet` matched in all 24 bundle columns and 49,238 rows, with one added column, `panel_code`.

- `download_pdfs.py` sends an identifying research User-Agent to accessdata.fda.gov, which blocks default clients.
- `extract_text.py` reads the text layer with PyMuPDF and OCRs image-only PDFs (fewer than 100 characters per page)
  with RapidOCR; 934 PDFs (1.9%) needed OCR.
- `build_dataset.py` holds the dataset definitions: train from 2010 to 2023, dev 2024, test 2025 on; K-numbers removed
  and sentences about predicates or substantial equivalence dropped from the text; `positives` are the cited predicates
  that are in the corpus and were cleared before the subject.

The brand-masked evaluation queries (`v2/queries_masked.parquet`) are made from `queries.parquet` by
[`emb_designs/mask_queries.py`](emb_designs/mask_queries.py).
