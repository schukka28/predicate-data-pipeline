"""Predicate search with the RRF ensemble, on top of the saved embeddings (embed.py) of each member model.

Each member ranks the candidate devices for a query on its own (top 100); reciprocal rank fusion merges the lists:
    score(doc) = sum over members of weight(member) / (k + rank of doc in that member's top 100)
--fusion plain (default) is the run's fusion: k = 60, every weight 1. --fusion tuned is k = 10 with weights tfidf 1.1,
f2llm 1, splade 0.6, chosen on dev only (grid in the README): primary Hit@10 dev 82.73, test 81.35 (plain: 80.82, 80.51).
--rrf-k and --weights set them by hand.
There is no ensemble model: the members' corpus vectors come from the embeddings folders, the members themselves come
from the dev selection of the training run (results/emb_designs_RUN/selection_ensemble.json; default tfidf, f2llm,
splade), and TF-IDF is fitted on the corpus text here (about a minute; --tfidf-cache keeps it).

  # reproduce the dev/test numbers from the saved query vectors (no model is loaded)
  python ensemble.py eval --data V2_DIR --emb EMB_DIR [--members tfidf,f2llm,splade] [--fusion tuned] [--reference metrics.csv]

  # rank predicates for new 510(k) summaries: each member model encodes the query (the corpus is not re-encoded)
  python ensemble.py search --data V2_DIR --emb EMB_DIR --models MODELS_DIR --text "510(k) summary ..." \\
      [--fusion tuned] [--before 2025-03-01] [--exclude K250123] [--k 10] [--json]
  python ensemble.py search ... --queries new.jsonl     # one {"id", "text", "before" (optional)} per line

  V2_DIR      corpus.parquet (+ queries.parquet for eval), as gs://BUCKET/v2/
  EMB_DIR     one folder per member, as gs://BUCKET/embeddings/ (only the members used are read)
  MODELS_DIR  one folder per member, as gs://BUCKET/models/ (search only)

Candidates follow the evaluation contract: devices cleared strictly before --before (the subject's decision date;
default: the whole corpus), minus --exclude. Python use: Ensemble(...).search(texts, before=[...]) or .evaluate("dev").
"""
import argparse, bisect, hashlib, json, os, pickle, sys, time

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import embed
import evallib as E

# member name -> folder name under EMB_DIR and MODELS_DIR (any other folder name is accepted as is)
FOLDERS = {"f2llm": "f2llm-v2-0.6b-ft", "splade": "splade-v2-distill-ft", "nomic_li": "nomic-li-ft",
           "bge": "bge-base-primary-1ep"}
DEFAULT_MEMBERS = ["tfidf", "f2llm", "splade"]   # chosen on dev by run 20261207-170325 (selection_ensemble.json)
RRF_K, DEPTH = 60, 100                           # as evallib.rrf_scores_fn and evallib.evaluate
# weighted RRF tuned on dev for the default members (k 5..150 x tfidf, splade weights 0.3..2.0 relative to f2llm;
# best 3x3-neighbourhood mean of dev primary Hit@10). Test was scored once, after the choice.
FUSION = {"plain": {"rrf_k": RRF_K, "weights": None},
          "tuned": {"rrf_k": 10, "weights": {"tfidf": 1.1, "f2llm": 1.0, "splade": 0.6}}}
TFIDF_ARGS = dict(sublinear_tf=True, min_df=2, max_df=0.5, stop_words="english", ngram_range=(1, 2))   # runner.py


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, file=sys.stderr, flush=True)


def load_corpus(data_dir):
    c = pd.read_parquet(os.path.join(data_dir, "corpus.parquet"),
                        columns=["k", "date", "product_code", "panel", "device_name", "text"])
    assert c.k.is_unique and c.date.is_monotonic_increasing, "corpus must be unique K-numbers sorted by date"
    return c


class Ensemble:
    def __init__(self, data, emb, members=None, models=None, device=None, tfidf_cache=None, rrf_k=RRF_K, weights=None):
        import torch
        self.data, self.emb, self.models = data, emb, models
        self.members = list(members or DEFAULT_MEMBERS)
        unknown = set(weights or {}) - set(self.members)
        if unknown:
            raise ValueError(f"weights for {sorted(unknown)}, which are not members {self.members}")
        if not rrf_k > 0 or any(not w >= 0 for w in (weights or {}).values()):
            raise ValueError(f"need rrf_k > 0 and weights >= 0 (got {rrf_k}, {weights})")
        self.rrf_k = float(rrf_k)
        self.weights = {m: float((weights or {}).get(m, 1.0)) for m in self.members}
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.corpus = load_corpus(data)
        self.n = len(self.corpus)
        self.kidx = {k: i for i, k in enumerate(self.corpus.k)}
        self.dates = self.corpus.date.tolist()
        self.reps, self._encoders, self._tfidf = {}, {}, None
        for m in self.members:
            if m != "tfidf":
                self._load_member(m)
        if "tfidf" in self.members:
            self._fit_tfidf(tfidf_cache)

    # ------------------------------------------------------------------------------------------- members
    def folder(self, m):
        return FOLDERS.get(m, m)

    def _load_member(self, m):
        d = os.path.join(self.emb, self.folder(m))
        if not os.path.exists(os.path.join(d, "DONE")):
            raise FileNotFoundError(f"{d}: no DONE, not a complete embeddings folder")
        man = json.load(open(os.path.join(d, "manifest.json")))
        if json.load(open(os.path.join(d, "corpus_ids.json"))) != self.corpus.k.tolist():
            raise ValueError(f"{d}: corpus rows do not match {self.data}/corpus.parquet")
        if man["dev_check"].get("ok") is False:
            log(f"WARNING {m}: its embeddings failed their dev check ({man['dev_check'].get('diff')})")
        self.reps[m] = dict(dir=d, kind=man["kind"], settings=man["settings"],
                            D=embed.load_rep(d, "corpus", man["kind"]))
        log(f"{m}: {man['kind']} corpus vectors from {d}")

    def _fit_tfidf(self, cache):
        from sklearn.feature_extraction.text import TfidfVectorizer
        key = hashlib.sha256(("\n".join(self.corpus.k) + json.dumps(TFIDF_ARGS, sort_keys=True)).encode()).hexdigest()
        if cache and os.path.exists(cache):
            c = pickle.load(open(cache, "rb"))
            if c.get("key") == key:
                self._tfidf = (c["tv"], c["DT"]); log(f"tfidf: loaded {cache}"); return
            log(f"tfidf: {cache} is for another corpus; refitting")
        t = time.time(); tv = TfidfVectorizer(**TFIDF_ARGS)
        D = tv.fit_transform(self.corpus.text.tolist()); self._tfidf = (tv, D.T.tocsr())
        log(f"tfidf: fitted {D.shape} in {time.time() - t:.0f}s")
        if cache:
            tmp = cache + ".tmp"; pickle.dump({"key": key, "tv": tv, "DT": self._tfidf[1]}, open(tmp, "wb")); os.replace(tmp, cache)

    def encoder(self, m):
        """The member's model, for new queries; its settings must be the ones its corpus vectors were made with."""
        if m not in self._encoders:
            if not self.models:
                raise ValueError("encoding new queries needs --models (the model folders)")
            path = os.path.join(self.models, self.folder(m))
            if not os.path.isdir(path):
                raise FileNotFoundError(f"{m}: no model folder {path} (copy gs://BUCKET/models/{self.folder(m)}/ there)")
            enc = embed.load_model(path, self.device)
            saved = self.reps[m]["settings"]
            diff = {k: (v, saved[k]) for k, v in enc.settings.items() if k in saved and saved[k] != v}
            if diff:
                raise ValueError(f"{m}: model settings differ from its embeddings' (model, saved): {diff}")
            self._encoders[m] = enc; log(f"{m}: query encoder on {self.device}")
        return self._encoders[m]

    def encode(self, m, texts):
        """Query representations of one member (TF-IDF: a sparse matrix)."""
        if m == "tfidf":
            return self._tfidf[0].transform(texts)
        return self.encoder(m).encode(texts, "query", batch=16)

    # ------------------------------------------------------------------------------------------- scoring
    def score_fn(self, m, qrep, n_need, chunk=256):
        """scores_fn(qi) -> scores of query qi over every corpus row (0 beyond n_need), computed per chunk of queries."""
        if m == "tfidf":
            DT = self._tfidf[1]
            return lambda qi: (qrep[qi] @ DT).toarray().ravel()      # exactly as runner.py scores TF-IDF
        r = self.reps[m]; cache = {}

        def fn(qi):
            lo = qi - qi % chunk
            if lo not in cache:
                cache.clear()
                part = _rows(qrep, lo, lo + chunk)
                cache[lo] = embed.scores(r["kind"], part, r["D"], n_need, r["settings"].get("w"), self.device)
            return cache[lo][qi - lo]
        return fn

    @staticmethod
    def top(s, n_cand, excl=()):
        """Top DEPTH rows among the candidates, with evallib.evaluate's rule (stable sort, ties by row order)."""
        s = np.asarray(s, dtype=np.float64).copy()
        s[n_cand:] = -np.inf
        for i in excl:
            s[i] = -np.inf
        order = np.argsort(-s, kind="stable")[:DEPTH]
        return order[np.isfinite(s[order])]

    # ------------------------------------------------------------------------------------------- search
    def search(self, texts, before=None, exclude=None, k=10, qreps=None):
        """Rank candidates for each text. before: one ISO date per text (None = whole corpus); exclude: K-numbers per
        text. qreps: precomputed query representations per member (tests; skips encoding). Returns one list per text."""
        nq = len(texts)
        before = before if isinstance(before, (list, tuple)) else [before] * nq
        exclude = exclude if exclude and isinstance(exclude[0], (list, tuple, set)) else [exclude or []] * nq
        n_cand = [self.n if b is None else bisect.bisect_left(self.dates, str(b)) for b in before]
        excl = [[self.kidx[x] for x in ex if x in self.kidx] for ex in exclude]
        n_need = max(n_cand)
        tops = {}
        for m in self.members:
            t = time.time(); q = qreps[m] if qreps else self.encode(m, texts); fn = self.score_fn(m, q, n_need)
            tops[m] = [self.top(fn(i), n_cand[i], excl[i]) for i in range(nq)]
            log(f"{m}: {nq} queries ranked in {time.time() - t:.1f}s")
        out = []
        for i in range(nq):
            fused, ranks = {}, {}
            for m in self.members:
                for r, j in enumerate(tops[m][i], 1):
                    fused[j] = fused.get(j, 0.0) + self.weights[m] / (self.rrf_k + r); ranks.setdefault(j, {})[m] = r
            best = sorted(fused, key=lambda j: (-fused[j], j))[:k]   # ties by corpus row, as the stable sort in evaluate
            out.append([dict(rank=r, k=self.corpus.k.iat[j], device_name=self.corpus.device_name.iat[j],
                             date=self.corpus.date.iat[j], product_code=self.corpus.product_code.iat[j],
                             panel=self.corpus.panel.iat[j], rrf=round(fused[j], 6),
                             member_ranks={m: ranks[j].get(m) for m in self.members})
                        for r, j in enumerate(best, 1)])
        return out

    # ------------------------------------------------------------------------------------------- eval
    def evaluate(self, split, queries=None):
        """Members and ensemble on a split from the saved query vectors, with evallib.evaluate (the runner's metric).
        Returns (summary rows, {member: top-100 array})."""
        if queries is None:
            _, queries = E.load_v2(self.data)
        q = queries[queries.split == split].reset_index(drop=True)
        n_need = int(q.n_candidates.max()); rows, tops = [], {}
        for m in self.members:
            if m == "tfidf":
                rep = self._tfidf[0].transform(q["query"].tolist())
            else:
                d = self.reps[m]["dir"]
                if json.load(open(os.path.join(d, f"queries_{split}_ids.json"))) != q.k.tolist():
                    raise ValueError(f"{d}: queries_{split} rows do not match queries.parquet")
                rep = embed.load_rep(d, f"queries_{split}", self.reps[m]["kind"])
            t = time.time(); df, tops[m] = E.evaluate(self.score_fn(m, rep, n_need), self.corpus, q, m)
            rows.append(E.summarize(df, m).iloc[0]); log(f"{m} [{split}] in {time.time() - t:.0f}s")
        df, _ = E.evaluate(self.rrf_fn(tops), self.corpus, q, self.name)
        rows.append(E.summarize(df, self.name).iloc[0])
        return pd.DataFrame(rows), tops

    @property
    def name(self):
        """The runner's method name for plain fusion (so --reference matches); the settings appended otherwise."""
        name = "ensemble:rrf:" + "|".join(self.members)
        if self.rrf_k != RRF_K or any(w != 1.0 for w in self.weights.values()):
            name += f"@k{self.rrf_k:g}:" + ",".join(f"{m}={self.weights[m]:g}" for m in self.members)
        return name

    def rrf_fn(self, tops):
        """evallib.rrf_scores_fn with this ensemble's k and weights (identical to it for plain fusion)."""
        def fn(qi):
            s = np.zeros(self.n)
            for m in self.members:
                idx = tops[m][qi]; idx = idx[idx >= 0]
                s[idx] += self.weights[m] / (self.rrf_k + np.arange(1, len(idx) + 1))
            return s
        return fn


def _rows(rep, lo, hi):
    if isinstance(rep, dict):   # nomic_li: dense + per-token vectors with offsets
        off = rep["off"][lo:hi + 1]
        return {"dense": rep["dense"][lo:hi], "tok": rep["tok"][off[0]:off[-1]], "off": off - off[0]}
    return rep[lo:hi]


# ----------------------------------------------------------------------------------------------- CLI
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mode", choices=["eval", "search"])
    ap.add_argument("--data", required=True); ap.add_argument("--emb", required=True); ap.add_argument("--models")
    ap.add_argument("--members", help="comma-separated (tfidf, f2llm, splade, nomic_li, bge or a folder name); "
                                      f"default: --selection, else {','.join(DEFAULT_MEMBERS)}")
    ap.add_argument("--selection", help="a run's selection_ensemble.json; its members are used")
    ap.add_argument("--fusion", choices=sorted(FUSION), default="plain",
                    help="plain: k 60, equal weights (the run's); tuned: k 10, tfidf 1.1 / f2llm 1 / splade 0.6 (dev-tuned)")
    ap.add_argument("--rrf-k", type=float, help="RRF k (overrides --fusion)")
    ap.add_argument("--weights", help="member=weight,... (overrides --fusion; members not named get 1)")
    ap.add_argument("--device", help="cuda or cpu (default: cuda if available)")
    ap.add_argument("--tfidf-cache", help="pickle of the fitted TF-IDF, reused when it matches the corpus")
    ap.add_argument("--splits", default="dev,test", help="eval: splits to score")
    ap.add_argument("--reference", help="eval: a run's metrics.csv, to print the differences from the ensemble row")
    ap.add_argument("--text", action="append", help="search: a query text (repeatable)")
    ap.add_argument("--queries", help="search: JSONL with id, text and optional before / exclude per line")
    ap.add_argument("--before", help="search: only devices cleared before this date (YYYY-MM-DD)")
    ap.add_argument("--exclude", default="", help="search: comma-separated K-numbers to leave out")
    ap.add_argument("--k", type=int, default=10); ap.add_argument("--json", action="store_true")
    a = ap.parse_args()
    members = (a.members.split(",") if a.members else
               json.load(open(a.selection))["members"] if a.selection else None)
    fz = FUSION[a.fusion]
    weights = (dict((m, float(w)) for m, w in (x.split("=") for x in a.weights.split(","))) if a.weights
               else fz["weights"])
    ens = Ensemble(a.data, a.emb, members, a.models, a.device, a.tfidf_cache,
                   a.rrf_k if a.rrf_k is not None else fz["rrf_k"], weights)
    log("members:", ens.members, "device:", ens.device, f"fusion: k {ens.rrf_k:g}, weights {ens.weights}")

    if a.mode == "eval":
        _, queries = E.load_v2(a.data)
        ref = pd.read_csv(a.reference) if a.reference else None
        cols = ["method", "split", "n", "prim_hit10", "recall10", "hit1", "hit10", "mrr", "prim_hit1", "prim_mrr"]
        for split in a.splits.split(","):
            s, _ = ens.evaluate(split, queries)
            print(s[cols].to_string(index=False))
            if ref is not None:
                r = ref[(ref.method == s.method.iloc[-1]) & (ref.split == split)]
                if len(r):
                    print("  vs reference:", {c: round(float(s[c].iloc[-1] - r[c].iloc[0]), 4) for c in cols[3:]})
                else:
                    print(f"  (no {s.method.iloc[-1]} row for {split} in the reference)")
        return

    if a.queries:
        qs = [json.loads(l) for l in open(a.queries) if l.strip()]
    elif a.text:
        qs = [{"id": str(i), "text": t} for i, t in enumerate(a.text)]
    else:
        ap.error("search needs --text or --queries")
    ex = [x for x in a.exclude.split(",") if x]
    res = ens.search([q["text"] for q in qs], before=[q.get("before", a.before) for q in qs],
                     exclude=[q.get("exclude", ex) for q in qs], k=a.k)
    if a.json:
        print(json.dumps([{"id": q.get("id"), "results": r} for q, r in zip(qs, res)], indent=1, default=str))
        return
    for q, r in zip(qs, res):
        print(f"\n== query {q.get('id')}: {q['text'][:90]!r}" + (f" (cleared before {q.get('before', a.before)})" if q.get("before", a.before) else ""))
        for x in r:
            mr = " ".join(f"{m}:{x['member_ranks'][m] or '-'}" for m in ens.members)
            print(f"{x['rank']:>3}  {x['k']:<9} {x['date']}  {x['product_code']:<4} {x['device_name'][:48]:<48}  rrf {x['rrf']:.4f}  [{mr}]")


if __name__ == "__main__":
    main()
