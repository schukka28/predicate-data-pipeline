"""Parity of evallib with fdasearch/scripts/run_baselines.py, and checks of the v2 loader.

Run: V2_DATA=/path/to/v2 python -m pytest -q tests/test_parity.py   (or plain `python tests/test_parity.py`)
The repo's run_baselines.py and predx_dataset.py are copied to a temporary directory and imported from there, so the
test never writes into fdasearch/ (run_baselines creates results/ folders next to itself on import).
"""
import importlib, os, shutil, sys, tempfile
from bisect import bisect_left

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
PKG = os.path.dirname(HERE)
REPO_SCRIPTS = os.path.join(os.path.dirname(PKG), "scripts")
sys.path.insert(0, PKG)
import evallib as E

DATA = os.environ.get("V2_DATA", "")


def repo_baselines():
    tmp = tempfile.mkdtemp()
    os.makedirs(os.path.join(tmp, "scripts"))
    for f in ("run_baselines.py", "predx_dataset.py"):
        shutil.copy(os.path.join(REPO_SCRIPTS, f), os.path.join(tmp, "scripts", f))
    sys.path.insert(0, os.path.join(tmp, "scripts"))
    for m in ("run_baselines", "predx_dataset"):
        sys.modules.pop(m, None)
    rb = importlib.import_module("run_baselines")
    sys.path.pop(0)
    return rb, tmp


_CACHE = {}


def data():
    if "d" not in _CACHE:
        assert DATA, "set V2_DATA to the v2 bundle directory"
        _CACHE["d"] = E.load_v2(DATA)
    return _CACHE["d"]


def sample_queries(n=400, seed=1):
    corpus, q = data()
    dv = q[q.split == "dev"].sample(n // 2, random_state=seed)
    te = q[q.split == "test"].sample(n // 2, random_state=seed)
    return pd.concat([dv, te]).reset_index(drop=True)


def score_fns(n_docs, n_q, seed=0):
    rng = np.random.default_rng(seed)
    S = rng.random((n_q, n_docs)).astype(np.float32)
    T = np.round(S, 1)  # heavy ties: the stable sort order must agree as well
    return {"random": lambda qi: S[qi], "ties": lambda qi: T[qi]}


def test_evaluate_summarize_rrf_identical():
    rb, tmp = repo_baselines()
    corpus, _ = data()
    qs = sample_queries()
    out = tempfile.mkdtemp()
    tops = {}
    for name, fn in score_fns(len(corpus), len(qs)).items():
        for pc in (False, True):
            a = rb.evaluate(fn, corpus, qs, f"{name}{pc}", pc_filter=pc)
            b, top = E.evaluate(fn, corpus, qs, f"{name}{pc}", pc_filter=pc, out_dir=out)
            pd.testing.assert_frame_equal(a, b)
            assert (np.load(os.path.join(rb.RES, "top", f"{name}{pc}.npy")) == top).all()
            assert open(os.path.join(rb.RES, "ranks", f"{name}{pc}.json")).read() == \
                open(os.path.join(out, "ranks", f"{name}{pc}.json")).read()
            sa, sb = rb.summarize(a, "m"), E.summarize(b, "m")
            pd.testing.assert_frame_equal(sa, sb[sa.columns])
            tops[f"{name}{pc}"] = top
    names = ["randomFalse", "tiesFalse"]
    fa = rb.rrf_scores_fn(names, len(corpus))
    fb = E.rrf_scores_fn([tops[n] for n in names], len(corpus))
    for qi in range(len(qs)):
        assert np.array_equal(fa(qi), fb(qi))
    for x in (np.random.default_rng(3).random(500), np.arange(10.0)):
        assert rb.bootstrap_ci(x) == E.bootstrap_ci(x)
    shutil.rmtree(tmp); shutil.rmtree(out)


def test_loader_matches_brute_force():
    corpus, q = data()
    dates = corpus.date.to_numpy()
    pcs = corpus.product_code.to_numpy()
    for r in q.sample(300, random_state=0).itertuples():
        assert r.n_candidates == int((dates < r.date).sum())
        assert r.n_same_code_candidates == int(((pcs == r.product_code) & (dates < r.date)).sum())
        assert not isinstance(r.primary, str) or r.primary in r.positives
    E.check_invariants(corpus, q)


def test_counts_match_published_report():
    """Split sizes, panel sizes and same-code bins as printed in the v2 reference REPORT.md."""
    corpus, q = data()
    assert len(corpus) == 49238
    assert q.split.value_counts().to_dict() == {"train": 25847, "test": 4912, "dev": 2445}
    te = q[q.split == "test"]
    assert int(te.primary.notna().sum()) == 4843 and int(q[q.split == "dev"].primary.notna().sum()) == 2403
    panels = te.groupby("panel").size().to_dict()
    for p, n in {"Radiology": 803, "Orthopedic": 644, "Cardiovascular": 630, "Dental": 310, "Unknown": 105, "Medical Genetics": 1}.items():
        assert panels[p] == n, (p, panels.get(p), n)
    bins = pd.cut(te.n_same_code_candidates, bins=[0, 10, 50, 200, 10 ** 9], labels=["<10", "10-49", "50-199", "200+"], right=False)
    assert bins.value_counts().to_dict() == {"<10": 490, "10-49": 1102, "50-199": 1705, "200+": 1615}


def test_results_json_layout():
    """Same keys as the existing gs://.../results/ft_bge.json, and consistent with summarize()."""
    corpus, _ = data()
    qs = sample_queries()
    qs = qs[qs.split == "dev"].reset_index(drop=True)
    fn = score_fns(len(corpus), len(qs))["random"]
    df, _ = E.evaluate(fn, corpus, qs, "x", out_dir=None)
    j = E.results_json(df, "dev")
    assert list(j) == ["primary (all dev queries)", "primary (queries with a primary)", "all predicates"]
    assert list(j["all predicates"]) == ["n_queries", "recall@10", "hit@1", "hit@10", "hit@100", "mrr"]
    s = E.summarize(df, "x").iloc[0]
    assert abs(j["all predicates"]["recall@10"]["mean"] - s.recall10) < 1e-4
    assert abs(j["primary (queries with a primary)"]["hit@10"]["mean"] - s.prim_hit10) < 1e-4
    allq = j["primary (all dev queries)"]
    assert allq["n_queries"] == len(qs)
    assert abs(allq["hit@10"]["mean"] - df.prim_hit10.fillna(0).mean()) < 1e-12


if __name__ == "__main__":
    for name, f in list(globals().items()):
        if name.startswith("test_"):
            f(); print("ok", name, flush=True)
