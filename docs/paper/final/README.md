# Final report: Retrieving 510(k) Predicate Devices with Fine-Tuned Text Embeddings

COMS 4705 final project (Julianna Lamm, Saumil Harsha Chukka, Keyvan Azami Gharehtapeh).

- [`report.pdf`](report.pdf): the report as compiled on Overleaf.
- [`main.tex`](main.tex): its LaTeX source (single file), with [`references.bib`](references.bib) and the course
  template [`neurips_2019.sty`](neurips_2019.sty).
- [`figures/by_panel_masked.pdf`](figures/by_panel_masked.pdf): Figure 2, made by
  [`fdasearch/emb_designs/analysis/masked_subsets.py`](../../../fdasearch/emb_designs/analysis/masked_subsets.py).

```bash
cd docs/paper/final
pdflatex main && bibtex main && pdflatex main && pdflatex main     # -> main.pdf
```

Deviations from the template: `\bibliographystyle{unsrtnat}` (so `\citet` works), `amsmath`, `tikz`, `cleveref`,
`float` and `placeins` added, tighter float and heading spacing, and a slightly wider text block (6 x 9.25 in) so the
body fits in 8 pages. Uncomment `\showinstructionsfalse` to hide the blue `[To write]` placeholder.

Where each number in the report comes from is listed in
[`fdasearch/emb_designs/analysis/README.md`](../../../fdasearch/emb_designs/analysis/README.md#2-where-each-number-in-the-paper-comes-from).
