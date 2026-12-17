"""Tune the ensemble's RRF fusion (k and per-member weights) on dev, then score the choice once on test.

  python tune_fusion.py --data V2_DIR --emb EMB_DIR [--tfidf-cache tfidf.pkl] --out DIR

Steps
  1. each member's top-100 lists on dev and test (Ensemble.evaluate, from the saved query vectors; kept in --out as
     top_<member>_<split>.npy and reused when present)
  2. grid on dev: k x weight of every member but the first neural one (fixed at 1); score = primary Hit@10
  3. pick: the best mean over each setting and its +-0.1 weight neighbours at the same k (no single lucky cell)
  4. the pick and plain fusion (k 60, equal weights) on dev and test with evallib.evaluate; paired bootstrap of
     the test difference. Test plays no part in steps 2-3.
The fast grid scorer ranks only the union of the members' top 100, which holds every fused top-10 document; ties go
by corpus row as in evallib.evaluate. Step 4 re-checks the pick with the exact evaluator.
"""
import argparse, json, os, sys, time

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import ensemble as EN
import evallib as E


def union_ranks(tops, members):
    """rows (Q, U) of the union of the members' top lists (-1 padded), R (Q, U, M) rank in each member (inf if absent)."""
    Q = len(tops[members[0]]); U = sum(tops[m].shape[1] for m in members)
    rows = np.full((Q, U), -1, np.int64); R = np.full((Q, U, len(members)), np.inf)
    for qi in range(Q):
        lists = [tops[m][qi][tops[m][qi] >= 0] for m in members]
        u = np.unique(np.concatenate(lists)); rows[qi, :len(u)] = u
        at = {r: j for j, r in enumerate(u)}
        for mi, idx in enumerate(lists):
            R[qi, [at[r] for r in idx], mi] = np.arange(1, len(idx) + 1)
    return rows, R


def prim_hit10(rows, R, prim, w, k):
    S = (np.asarray(w, float) / (k + R)).sum(-1); S[rows < 0] = -1.0
    hit = rows == prim[:, None]; has = hit.any(1)
    st = S[np.arange(len(prim)), hit.argmax(1)][:, None]
    rank = ((S > st) | ((S == st) & (rows < prim[:, None]) & (rows >= 0))).sum(1) + 1
    return float(np.mean(has & (rank <= 10)))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True); ap.add_argument("--emb", required=True)
    ap.add_argument("--members", default=",".join(EN.DEFAULT_MEMBERS)); ap.add_argument("--tfidf-cache")
    ap.add_argument("--out", required=True)
    ap.add_argument("--ks", default="5,10,20,30,45,60,90,150")
    ap.add_argument("--weights", default="0.3:2.0:0.1", help="lo:hi:step for every free weight")
    ap.add_argument("--dev-only", action="store_true", help="stop after the dev choice (score test later, once)")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    members = a.members.split(","); fixed = next(m for m in members if m != "tfidf"); free = [m for m in members if m != fixed]
    ks = [float(x) for x in a.ks.split(",")]
    lo, hi, st = (float(x) for x in a.weights.split(":")); ws = np.round(np.arange(lo, hi + st / 2, st), 4)
    corpus = EN.load_corpus(a.data); _, queries = E.load_v2(a.data); kidx = {k: i for i, k in enumerate(corpus.k)}

    tops, ens = {}, None
    for split in (("dev",) if a.dev_only else ("dev", "test")):
        paths = {m: os.path.join(a.out, f"top_{m}_{split}.npy") for m in members}
        if all(os.path.exists(p) for p in paths.values()):
            tops[split] = {m: np.load(p) for m, p in paths.items()}
        else:
            ens = ens or EN.Ensemble(a.data, a.emb, members, device="cpu", tfidf_cache=a.tfidf_cache)
            _, tops[split] = ens.evaluate(split, queries)
            for m in members:
                np.save(paths[m], tops[split][m])
    qs = {s: queries[queries.split == s].reset_index(drop=True) for s in ("dev", "test") if s in tops}
    for s in qs:
        assert all(len(tops[s][m]) == len(qs[s]) for m in members), f"{s}: top lists do not match queries.parquet"

    # 2-3. grid and pick on dev
    q = qs["dev"]; keep = q.primary.apply(lambda p: isinstance(p, str)).values
    rows, R = union_ranks({m: tops["dev"][m][keep] for m in members}, members)
    prim = np.array([kidx[p] for p in q.primary[keep]])
    shape = (len(ks),) + (len(ws),) * len(free); grid = np.zeros(shape); t = time.time()
    for idx in np.ndindex(*shape):
        wd = dict(zip(free, ws[list(idx[1:])])); wd[fixed] = 1.0
        grid[idx] = prim_hit10(rows, R, prim, [wd[m] for m in members], ks[idx[0]])
    EN.log(f"grid: {grid.size} settings on {keep.sum()} dev queries in {time.time() - t:.0f}s")
    sm = np.zeros_like(grid)
    for a_ in range(len(ks)):
        p = np.pad(grid[a_], 1, mode="edge"); n = len(ws); acc = 0
        for off in np.ndindex(*(3,) * len(free)):
            acc = acc + p[tuple(slice(o, o + n) for o in off)]
        sm[a_] = acc / 3 ** len(free)
    best = np.unravel_index(sm.argmax(), sm.shape)
    pick = {"rrf_k": ks[best[0]], "weights": {**{m: float(ws[i]) for m, i in zip(free, best[1:])}, fixed: 1.0}}
    eq = [list(ws).index(1.0)] if 1.0 in ws else None
    report = {"grid": {"ks": ks, "weights": ws.tolist(), "free": free, "fixed": fixed, "n_dev": int(keep.sum())},
              "pick": pick, "pick_dev_grid": float(grid[best]), "pick_dev_smoothed": float(sm[best]),
              "best_raw_dev": float(grid.max()),
              "equal_weights_by_k": ({k: float(grid[(i,) + tuple(eq * len(free))]) for i, k in enumerate(ks)} if eq else None)}
    EN.log("pick:", pick, f"dev primary Hit@10 {grid[best]:.4f} (smoothed {sm[best]:.4f}; best single cell {grid.max():.4f})")

    # 4. exact evaluation, plain vs pick, dev then test
    def run(split, rrf_k, weights):
        e = EN.Ensemble.__new__(EN.Ensemble); e.members, e.n = members, len(corpus)
        e.rrf_k, e.weights = float(rrf_k), {m: float((weights or {}).get(m, 1.0)) for m in members}
        df, _ = E.evaluate(e.rrf_fn(tops[split]), corpus, qs[split], e.name)
        return df
    rng = np.random.default_rng(0); report["eval"] = {}
    for split in (("dev",) if a.dev_only else ("dev", "test")):
        A, B = run(split, EN.RRF_K, None), run(split, pick["rrf_k"], pick["weights"])
        wp = A.prim_hit10.notna()
        d = (B.prim_hit10 - A.prim_hit10)[wp].values
        bs = d[rng.integers(0, len(d), (2000, len(d)))].mean(1)
        r = {name: {c: float(df[c].mean()) for c in ("prim_hit10", "prim_hit1", "recall10", "hit1", "mrr")}
             for name, df in (("plain", A), ("tuned", B))}
        r["diff_prim_hit10"] = {"mean": float(d.mean()), "ci95": [float(x) for x in np.percentile(bs, [2.5, 97.5])],
                                "gained": int((d > 0).sum()), "lost": int((d < 0).sum())}
        report["eval"][split] = r
        EN.log(f"{split}: primary Hit@10 plain {r['plain']['prim_hit10']:.4f} -> tuned {r['tuned']['prim_hit10']:.4f} "
               f"({100 * d.mean():+.2f} points, 95% CI {100 * r['diff_prim_hit10']['ci95'][0]:+.2f} to "
               f"{100 * r['diff_prim_hit10']['ci95'][1]:+.2f})")
    json.dump(report, open(os.path.join(a.out, "fusion_tuning.json"), "w"), indent=1)
    print(json.dumps(report["pick"]))


if __name__ == "__main__":
    main()
