# Final report (COMS 4705): Retrieving 510(k) Predicate Devices with Fine-Tuned Text Embeddings

This is built on the course template: NeurIPS 2019 style (`neurips_2019.sty`, the official file), adapted from CS224N.

```bash
cd docs/paper/final
pdflatex main && bibtex main && pdflatex main && pdflatex main     # -> main.pdf (instructions shown)
python figures/make_figures.py                                    # regenerate Figures 2 and 3 (pandas, matplotlib)
```

The template's general instructions (about the document, submission, grading, writing) are removed to save space.
For submission, uncomment `\showinstructionsfalse` in `main.tex`. That hides the remaining per-section instructions and every blue
`[To write -- …]` placeholder.

Limit: 6–8 pages excluding references, with title, abstract, figures and tables counted; no appendix. Team
contributions go after `\newpage` and don't count.

Two deviations from the template:
- `\bibliographystyle{unsrtnat}` instead of `unsrt`, so that `\citet` works with natbib's numeric style.
- `amsmath`, `tikz` (Figure 1) and `cleveref` are loaded after the template's packages.

## Who writes what

Only Saumil's parts are written. Teammates' parts are blue `\towrite{owner}{…}` placeholders, holding the text each
person drafted in the shared outline.

| File | Section | Written (Saumil) | To write |
|---|---|---|---|
| `main.tex` | title, authors, abstract, team contributions | Saumil's contribution line | TA mentor name, departments, abstract, Julianna's and Keyvan's contribution lines |
| `sections/01_introduction.tex` | 1 Introduction | – | Julianna (her outline draft is in place; contributions paragraph open) |
| `sections/02_related_works.tex` | 2 Related Works | all | – |
| `sections/03_approach.tex` | 3 Approach | 3.2 SPLADE / nomic-LI / F2LLM and the training objective; 3.3 rank fusion | 3.1 overview and baselines (Keyvan, outline draft in place); bge-base and EmbeddingGemma fine-tuning |
| `sections/04_experiments.tex` | 4 Experiments | 4.1 data pipeline (task, dataset, Figure 1, checks, split); 4.3 details for his models; 4.4 Table 1, Figure 2, fine-tuned SPLADE / nomic-LI / F2LLM results, ensemble | worked data example (Julianna); 4.2 evaluation method and label check (Julianna); bge-base and EmbeddingGemma details and results; untuned baselines; masking; manual workflow |
| `sections/05_analysis.tex` | 5 Analysis | 5.3 performance on subsets (Table 2, Figure 3) | 5.1 examples (Keyvan), 5.2 error analysis (Julianna), 5.4 ablations (optional) |
| `sections/06_conclusion.tex` | 6 Conclusion | – | Julianna |

Comments in the section files flag the numbers in teammates' outline drafts that disagree with the result files.
Examples: EmbeddingGemma is 70.7 → 78.3 on dev and 68.6 → 77.7 on test, and the masking numbers predate adding Gemma
to the ensemble.

## Page budget

With instructions and placeholders hidden, the written parts end about a third of the way down page 7. The parts still
to write therefore have roughly 1.5 pages. Figure 1 is the largest float; `figures/split_fig.tex` (the chronological
split) is available but not included.

## Figures and tables

| | What | Source |
|---|---|---|
| Figure 1 | Data pipeline (TikZ) | `figures/pipeline_fig.tex` |
| Figure 2 | Test pH@10 of every system with 95% CIs | `figures/models_bar.pdf` |
| Figure 3 | Test pH@10 by FDA review panel × system | `figures/by_panel.pdf` |
| Table 1 | Main results, dev and test | `sections/04_experiments.tex` |
| Table 2 | Test pH@10 on query subsets | `sections/05_analysis.tex` |

All numbers come from `fdasearch/emb_designs/analysis/results/`; that folder's `README.md` documents the files and the
scripts that produce them.
