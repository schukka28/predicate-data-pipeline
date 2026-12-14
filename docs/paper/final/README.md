# Final report (COMS 4705): Retrieving 510(k) Predicate Devices with Fine-Tuned Text Embeddings

```bash
cd docs/paper/final
pdflatex main && bibtex main && pdflatex main && pdflatex main     # -> main.pdf
python figures/make_figures.py                                    # regenerate Figures 2 and 3 (pandas, matplotlib)
```

Limit: 6–8 pages excluding references, with title, abstract, figures and tables counted. The layout uses the ACL
template's dimensions: two columns on A4, 2.5 cm margins, 11 pt Times. To switch to the official ACL style, see the
header of `main.tex`.

## Who writes what

Each section is its own file in `sections/`, and the owner is named at the top of each file. Text moved from the
shared outline is unedited apart from LaTeX markup. Comments starting `NOTE (Saumil)` flag numbers that disagree with
the result files.

| File | Section | Owner | State |
|---|---|---|---|
| `00_abstract.tex` | Abstract | not assigned | placeholder |
| `01_introduction.tex` | Introduction | Julianna | outline text; contributions paragraph to write |
| `02_related_work.tex` | Related Work | Saumil | written |
| `03_approach.tex` | Approach | Keyvan | outline text; to write |
| `04_data.tex` | Data | Julianna | Dataset / Checks / Data split + Figure 1 from `../dataset_and_split.tex`; worked example to add |
| `05_experiments.tex` | Experiments | all | Exp. 2 (F2LLM, SPLADE, nomic-LI), Exp. 3, training details, Results (Table 1, Figure 2) written by Saumil; Exp. 1/4/5, bge-base, EmbeddingGemma and the label check are outline text |
| `06_analysis.tex` | Analysis | all | subsets (Figure 3, Table 2) written by Saumil; examples, error analysis, ablations to write |
| `07_conclusion.tex` | Conclusion | Julianna | to write |

## Figures and tables

| | What | Source |
|---|---|---|
| Figure 1 | Data pipeline (TikZ) | `figures/pipeline_fig.tex`, from `../dataset_and_split.tex` |
| Figure 2 | Test pH@10 of every system, with 95% CIs | `figures/models_bar.pdf` |
| Figure 3 | Test pH@10 by FDA review panel × system | `figures/by_panel.pdf` |
| Table 1 | Main results, dev and test | `sections/05_experiments.tex` |
| Table 2 | Test pH@10 on query subsets | `sections/06_analysis.tex` |
| (optional) | Chronological split (TikZ) | `figures/split_fig.tex`, not included to save space |

Every number comes from `fdasearch/emb_designs/analysis/results/`; that folder's `README.md` documents the files and
the scripts that produce them.

## Page budget (status when the draft was written)

With the placeholders, the body runs to about 6.6 pages and the references start on page 7. The sections still to
write (abstract, contributions paragraph, Approach, the Data example, the prose for Exp. 1, 4 and 5, examples, error
analysis, conclusion) therefore have about 1.4 pages before the 8-page limit. Ways to make room:
- shrink Figure 1 to one column;
- drop the untuned rows of Table 1, since Figure 2 shows them;
- shorten the Data section's Checks paragraph;
- trim the Related Work paragraph on retrievers.
