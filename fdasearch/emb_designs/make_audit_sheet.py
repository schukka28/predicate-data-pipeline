"""Build the 100-row primary-predicate label audit sheet (fdasearch v2, dev split).

Samples 100 dev queries that have a labeled primary predicate (seed 4705) and writes a CSV
the team fills in by reading each subject's FDA 510(k) summary PDF.

Usage: python make_audit_sheet.py QUERIES_PARQUET CORPUS_PARQUET OUT_CSV
"""
import sys
import pandas as pd

SEED, N = 4705, 100
REVIEWERS = ["Julianna", "Keyvan", "Saumil"]


def pdf_url(k: str) -> str:
    # FDA stores summaries by the 2-digit year in the K-number: K233550 -> pdf23/K233550.pdf
    return f"https://www.accessdata.fda.gov/cdrh_docs/pdf{k[1:3]}/{k}.pdf"


def fda_page(k: str) -> str:
    return f"https://www.accessdata.fda.gov/scripts/cdrh/cfdocs/cfpmn/pmn.cfm?ID={k}"


def main(qpath, cpath, out):
    q = pd.read_parquet(qpath)
    c = pd.read_parquet(cpath, columns=["k", "device_name", "applicant"]).set_index("k")
    dev = q[(q.split == "dev") & q.primary.notna()]
    s = dev.sample(n=N, random_state=SEED).reset_index(drop=True)
    name = lambda k: c.device_name.get(k, "")
    rows = pd.DataFrame({
        "row": range(1, N + 1),
        "reviewer": [REVIEWERS[i % 3] for i in range(N)],
        "k": s.k,
        "device_name": s.k.map(name),
        "applicant": s.k.map(lambda k: c.applicant.get(k, "")),
        "decision_date": s.date,
        "summary_pdf": s.k.map(pdf_url),
        "labeled_primary": s.primary,
        "labeled_primary_name": s.primary.map(name),
        "labeled_primary_fda_page": s.primary.map(fda_page),
        "all_cited_predicates": s.predicates_all.map(lambda a: " ".join(a)),
        "correct": "",      # Y or N
        "correct_k": "",    # if N: the K-number the summary names as primary predicate
        "note": "",
    })
    rows.to_csv(out, index=False)
    print(f"{len(rows)} rows -> {out}; per reviewer:", rows.reviewer.value_counts().to_dict())


if __name__ == "__main__":
    main(*sys.argv[1:4])
