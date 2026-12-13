"""Build the primary-predicate label audit sheet (fdasearch v2).

Samples 100 dev queries and 20 train queries that have a labeled primary predicate (seed 4705)
and writes one CSV the team fills in by reading each subject's FDA 510(k) summary PDF.
Dev rows come first and are unchanged by the train addition; report dev and train separately.
Test is not sampled (kept untouched).

Usage: python make_audit_sheet.py QUERIES_PARQUET CORPUS_PARQUET OUT_CSV
"""
import sys
import pandas as pd

SEED = 4705
N_PER_SPLIT = {"dev": 100, "train": 20}
REVIEWERS = ["Julianna", "Keyvan", "Saumil"]


def pdf_url(k: str) -> str:
    # FDA stores summaries by the 2-digit year in the K-number, without a leading zero:
    # K233550 -> pdf23/K233550.pdf, K093465 -> pdf9/K093465.pdf (K-numbers from 2002 on)
    return f"https://www.accessdata.fda.gov/cdrh_docs/pdf{int(k[1:3])}/{k}.pdf"


def fda_page(k: str) -> str:
    return f"https://www.accessdata.fda.gov/scripts/cdrh/cfdocs/cfpmn/pmn.cfm?ID={k}"


def main(qpath, cpath, out):
    q = pd.read_parquet(qpath)
    c = pd.read_parquet(cpath, columns=["k", "device_name", "applicant"]).set_index("k")
    s = pd.concat([q[(q.split == sp) & q.primary.notna()].sample(n=n, random_state=SEED)
                   for sp, n in N_PER_SPLIT.items()]).reset_index(drop=True)
    N = len(s)
    name = lambda k: c.device_name.get(k, "")
    rows = pd.DataFrame({
        "row": range(1, N + 1),
        "split": s.split,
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
    print(f"{len(rows)} rows -> {out};", rows.split.value_counts().to_dict(), rows.reviewer.value_counts().to_dict())


if __name__ == "__main__":
    main(*sys.argv[1:4])
