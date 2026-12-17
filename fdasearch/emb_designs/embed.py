"""Embed the v2 corpus (and the dev/test queries) with every model in a models folder, for retrieval at inference time.

  python embed.py --data V2_DIR --models-dir DIR --out OUT [--models a,b] [--cpu]

Models (the folder layout of gs://BUCKET/models/<name>/):
  design.json present    a design from runner.py (splade / nomic_li / f2llm), encoded exactly as it was selected on dev
                         (train_config.json: SPLADE windows on or off, nomic's MaxSim weight w, F2LLM's query instruction)
  otherwise              a sentence-transformers model (e.g. bge-base-primary-1ep), with its own pooling, normalisation
                         and query/document prompts, fp32

Output, one folder per model, OUT/<name>/ (DONE is written last; a model with DONE is skipped on a rerun):
  corpus_ids.json, queries_<split>_ids.json      K-numbers, in row order (the corpus is date-sorted, as in the v2 bundle)
  dense models    corpus.npy, queries_<split>.npy                  float32 [n, d]
  splade          corpus.npz, queries_<split>.npz                  scipy CSR float32 [n, vocab]; score = q . d
  nomic_li        corpus_dense.npy, queries_<split>_dense.npy      float32 [n, 768], unit length
                  corpus_tok.npy / corpus_off.npy (and per split)  float16 [tokens, 128] per-token vectors and int64
                                                                   offsets [n + 1]: text i owns rows off[i]:off[i+1]
  manifest.json   model, settings, shapes, sha256 of every file, and the dev check
  README.md       how to load and score

Check: the saved files are loaded back from disk and scored on dev with the evaluation used everywhere else
(evallib.py, identical to run_baselines.py). Primary Hit@10 and Recall@10 must match the numbers recorded when the model
was selected (train_config.json, within --tol) or given with --expect NAME=PRIMARY_HIT10 (within --expect-tol). A
mismatch is recorded in the manifest and the exit code (4) but does not stop the other models.
"""
import argparse, hashlib, json, os, shutil, sys, time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import evallib as E

EXIT_CHECK = 4


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 24), b""):
            h.update(b)
    return h.hexdigest()


# ------------------------------------------------------------------------------------------------------ models
def model_kind(path):
    if os.path.exists(os.path.join(path, "design.json")):
        return json.load(open(os.path.join(path, "design.json")))["design"]
    if os.path.exists(os.path.join(path, "modules.json")):
        return "st"
    raise ValueError(f"{path}: neither design.json nor a sentence-transformers modules.json")


def selection(path):
    p = os.path.join(path, "train_config.json")
    return json.load(open(p)).get("selected") if os.path.exists(p) else None


class STDense:
    """A sentence-transformers model: its own pooling, normalisation and prompts; fp32."""
    kind = "st"

    def __init__(self, path, device, max_len=0):
        import torch
        from sentence_transformers import SentenceTransformer
        self.m = SentenceTransformer(path, device=device, model_kwargs={"dtype": torch.float32})
        if max_len:
            self.m.max_seq_length = max_len
        p = self.m.prompts or {}
        self.prompt = {"query": p.get("query", ""), "doc": p.get("document", p.get("passage", ""))}
        self.settings = {"max_len": self.m.max_seq_length, "prompts": self.prompt,
                         "modules": [type(x).__name__ for x in self.m]}

    def encode(self, texts, side, batch=64):
        v = self.m.encode(texts, prompt=self.prompt[side] or None, batch_size=batch, convert_to_numpy=True,
                          show_progress_bar=False)
        return np.asarray(v, dtype=np.float32)


class Design:
    """A runner.py design, with the inference option selected on dev."""

    def __init__(self, path, kind, device, max_len=0):
        import designs as Dz
        self.kind = kind; dj = json.load(open(os.path.join(path, "design.json")))
        sel = selection(path) or {}; knob = sel.get("knob", {})
        kw = {}
        if kind == "splade":   # the dev-selected option, else design.json's (zero-shot models), else windows
            kw["chunk"] = knob.get("chunk", dj.get("chunk", True))
        if kind == "f2llm" and "prompt" in knob:
            kw["prompt"] = knob["prompt"]
        self.w = knob.get("w") if kind == "nomic_li" else None
        self.max_len = max_len or dj["max_len"]
        self.m = Dz.build(kind, path, self.max_len, device, **kw)
        self.settings = {"max_len": self.max_len, **kw, **({"w": self.w} if self.w is not None else {}),
                         **({"prefix": dj["prefix"]} if "prefix" in dj else {})}
        if kind == "f2llm":
            self.settings["prompt_text"] = self.m.prompt

    def encode(self, texts, side, batch=64):
        return self.m.encode(texts, side, batch=batch)


def load_model(path, device, max_len=0):
    kind = model_kind(path)
    return STDense(path, device, max_len) if kind == "st" else Design(path, kind, device, max_len)


# ------------------------------------------------------------------------------------------------------ storage
def save_rep(d, stem, r):
    """Write one representation atomically; returns the file names written."""
    import scipy.sparse as sp
    out = []

    def put(name, write):
        tmp = os.path.join(d, ".tmp_" + name); write(tmp)
        os.replace(tmp, os.path.join(d, name)); out.append(name)

    if sp.issparse(r):
        put(stem + ".npz", lambda p: sp.save_npz(p, r.tocsr(), compressed=False))
    elif isinstance(r, dict):
        put(stem + "_dense.npy", lambda p: np.save(p, r["dense"].astype(np.float32)))
        put(stem + "_tok.npy", lambda p: np.save(p, r["tok"].astype(np.float16)))
        put(stem + "_off.npy", lambda p: np.save(p, r["off"].astype(np.int64)))
    else:
        put(stem + ".npy", lambda p: np.save(p, np.asarray(r, dtype=np.float32)))
    return out


def load_rep(d, stem, kind):
    import scipy.sparse as sp
    if kind == "splade":
        return sp.load_npz(os.path.join(d, stem + ".npz")).tocsr()
    if kind == "nomic_li":
        return {"dense": np.load(os.path.join(d, stem + "_dense.npy")),
                "tok": np.load(os.path.join(d, stem + "_tok.npy"), mmap_mode="r"),
                "off": np.load(os.path.join(d, stem + "_off.npy"))}
    return np.load(os.path.join(d, stem + ".npy"))


def have_rep(d, stem, kind):
    names = {"splade": [".npz"], "nomic_li": ["_dense.npy", "_tok.npy", "_off.npy"]}.get(kind, [".npy"])
    return all(os.path.exists(os.path.join(d, stem + n)) for n in names)


def n_rows(r):
    return r.shape[0] if hasattr(r, "shape") else len(r["dense"])


def scores(kind, q, D, n_need, w, device):
    """[n_queries, n_docs] scores, docs beyond n_need left at 0 (they are never candidates)."""
    import designs as Dz
    if kind == "splade":
        return Dz.Splade.score_matrices(q, D, n_need)["sparse"]
    if kind == "nomic_li":
        S = np.zeros((len(q["dense"]), len(D["dense"])), dtype=np.float32)
        S[:, :n_need] = q["dense"] @ D["dense"][:n_need].T
        if w:
            S = (1 - w) * S + w * Dz.NomicLI.maxsim_matrix(q, D, n_need, device)
        return S
    S = np.zeros((len(q), len(D)), dtype=np.float32)
    S[:, :n_need] = q @ D[:n_need].T
    return S


README = """# Embeddings of the fdasearch v2 corpus: {name}

Model: `{source}` ({kind}); settings: `{settings}`.
Rows follow `corpus_ids.json` (K-numbers, date-sorted as in the v2 bundle); query rows follow `queries_<split>_ids.json`.
Candidates for a subject are the corpus rows cleared before it (v2 contract); the subject itself is excluded.

{how}

Dev check (saved files reloaded and scored with evallib.py): {check}
"""

HOW = {
    "st": "```python\nimport numpy as np\nD = np.load('corpus.npy')            # float32 [n, d]\n"
          "from sentence_transformers import SentenceTransformer\nm = SentenceTransformer('MODEL_DIR')\n"
          "q = m.encode([text], prompt={qp!r} or None)   # same model, same prompt\nscores = q @ D.T\n```",
    "splade": "```python\nimport scipy.sparse as sp\nD = sp.load_npz('corpus.npz')        # CSR float32 [n, vocab]\n"
              "from sentence_transformers import SparseEncoder\nm = SparseEncoder('MODEL_DIR')\n"
              "q = m.encode([text], convert_to_sparse_tensor=False)   # first 512 tokens{chunk_note}\n"
              "scores = (D @ q.T).toarray().ravel()\n```",
    "nomic_li": "```python\nimport numpy as np\nD = np.load('corpus_dense.npy')                  # float32 [n, 768], unit length\n"
                "T = np.load('corpus_tok.npy', mmap_mode='r')     # float16 [tokens, 128]\n"
                "off = np.load('corpus_off.npy')                  # text i owns T[off[i]:off[i+1]]\n"
                "# query: designs.NomicLI(MODEL_DIR).encode([text], 'query') -> dense, tok, off (prefix 'search_query: ')\n"
                "# score = (1 - w) * (q_dense @ D.T) + w * MaxSim, MaxSim(q, d) = mean over query tokens of the max dot\n"
                "# product with d's tokens (designs.NomicLI.maxsim_matrix); w = {w}\n```",
    "f2llm": "```python\nimport numpy as np\nD = np.load('corpus.npy')            # float32 [n, d], unit length\n"
             "# query: designs.F2LLM(MODEL_DIR).encode([text], 'query'); scores = q @ D.T\n"
             "# (the query instruction comes from the model's design.json: {prompt!r}; documents get none)\n```",
}


# ------------------------------------------------------------------------------------------------------ main
def embed_one(a, name, corpus, queries, device):
    src = os.path.join(a.models_dir, name); d = os.path.join(a.out, name); os.makedirs(d, exist_ok=True)
    kind = model_kind(src); t0 = time.time()
    splits = [s for s in a.splits.split(",") if s]
    texts = {"corpus": corpus.text.tolist()}
    for s in splits:
        texts[f"queries_{s}"] = queries[queries.split == s]["query"].tolist()
    model = None; timing = {}
    for stem, tx in texts.items():
        if have_rep(d, stem, kind):
            log(f"  {stem}: already saved"); continue
        if model is None:
            model = load_model(src, device, a.max_len); log(f"  {name}: {kind}, settings {model.settings}")
        t = time.time(); r = model.encode(tx, "doc" if stem == "corpus" else "query", batch=a.encode_batch)
        assert n_rows(r) == len(tx), (stem, n_rows(r), len(tx))
        save_rep(d, stem, r); timing[stem] = round(time.time() - t, 1)
        log(f"  {stem}: {len(tx)} texts in {timing[stem]:.0f}s"); del r
    if model is None:   # every representation was saved by an earlier, interrupted attempt: settings only
        model = load_model(src, "cpu", a.max_len)
    settings = model.settings
    del model
    _free()
    json.dump(corpus.k.tolist(), open(os.path.join(d, "corpus_ids.json"), "w"))
    for s in splits:
        json.dump(queries[queries.split == s].k.tolist(), open(os.path.join(d, f"queries_{s}_ids.json"), "w"))

    # check: reload from disk, score dev, compare with the recorded selection numbers
    check = {"skipped": "no dev split"}
    if "dev" in splits:
        dev = queries[queries.split == "dev"].reset_index(drop=True)
        D = load_rep(d, "corpus", kind); q = load_rep(d, "queries_dev", kind)
        t = time.time(); S = scores(kind, q, D, int(dev.n_candidates.max()), settings.get("w"), device)
        df, _ = E.evaluate(lambda i: S[i], corpus, dev, name)
        s = E.summarize(df, name).iloc[0]
        got = {"prim_hit10": float(s.prim_hit10), "recall10": float(s.recall10), "hit1": float(s.hit1),
               "hit10": float(s.hit10), "mrr": float(s.mrr), "n": int(s.n)}
        sel = selection(src); exp = a.expect.get(name)
        if sel and not a.no_compare:
            ref = {"prim_hit10": float(sel["prim_hit10"]), "recall10": float(sel["recall10"])}; tol = a.tol
        elif exp is not None and not a.no_compare:
            ref = {"prim_hit10": exp}; tol = a.expect_tol
        else:
            ref = {}; tol = None
        diffs = {k: round(got[k] - v, 4) for k, v in ref.items()}
        ok = all(abs(v) <= tol for v in diffs.values()) if ref else None
        check = {"dev": got, "reference": ref, "diff": diffs, "tol": tol, "ok": ok, "seconds": round(time.time() - t, 1)}
        log(f"  dev check {name}: primary Hit@10 {got['prim_hit10']:.4f} Recall@10 {got['recall10']:.4f}; vs recorded "
            f"{ref or '(none)'} -> {'OK' if ok else ('no reference' if ok is None else 'MISMATCH')}")
        del D, q, S; _free()

    files = {}
    for f in sorted(os.listdir(d)):
        if f.startswith(".") or f in ("manifest.json", "README.md", "DONE"):
            continue
        p = os.path.join(d, f); info = {"bytes": os.path.getsize(p), "sha256": sha256(p)}
        if f.endswith(".npy"):
            m = np.load(p, mmap_mode="r"); info.update(shape=list(m.shape), dtype=str(m.dtype))
        elif f.endswith(".npz"):
            import scipy.sparse as sp
            m = sp.load_npz(p); info.update(shape=list(m.shape), dtype=str(m.dtype), nnz=int(m.nnz))
        files[f] = info
    man = {"model": name, "source": a.source_prefix.rstrip("/") + "/" + name if a.source_prefix else src, "kind": kind,
           "settings": settings, "splits": splits, "n_corpus": len(corpus), "files": files, "dev_check": check,
           "encode_seconds": timing, "device": device, "data": os.path.abspath(a.data),
           "created": time.strftime("%Y-%m-%d %H:%M:%S"), "code": _code_version()}
    json.dump(man, open(os.path.join(d, "manifest.json"), "w"), indent=1, default=str)
    how = HOW[kind].format(qp=settings.get("prompts", {}).get("query", ""), w=settings.get("w"),
                           prompt=settings.get("prompt_text", settings.get("prompt")),
                           chunk_note=("; the corpus used 512-token windows, max-pooled" if settings.get("chunk") else ""))
    open(os.path.join(d, "README.md"), "w").write(README.format(name=name, source=man["source"], kind=kind,
                                                                 settings=json.dumps(settings), how=how,
                                                                 check=json.dumps({k: check.get(k) for k in ("dev", "diff", "ok")})))
    open(os.path.join(d, "DONE"), "w").write(time.strftime("%F %T"))
    log(f"== {name} done in {time.time() - t0:.0f}s ({sum(v['bytes'] for v in files.values()) / 2**30:.2f} GiB)")
    return check.get("ok")


def _free():
    import gc, torch
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _code_version():
    p = os.path.join(HERE, "git_commit.txt")
    return open(p).read().split("\n")[0] if os.path.exists(p) else None


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True, help="v2 bundle directory (corpus.parquet, queries.parquet)")
    ap.add_argument("--models-dir", required=True, help="folder of model folders (as gs://BUCKET/models/)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--models", default="", help="comma-separated folder names (default: every folder in --models-dir)")
    ap.add_argument("--splits", default="dev,test", help="query splits to embed besides the corpus")
    ap.add_argument("--encode-batch", type=int, default=64)
    ap.add_argument("--tol", type=float, default=0.005, help="dev check tolerance against train_config.json")
    ap.add_argument("--expect", default="", help="NAME=PRIMARY_HIT10,... for models without train_config.json")
    ap.add_argument("--expect-tol", type=float, default=0.01)
    ap.add_argument("--source-prefix", default="", help="recorded in the manifest, e.g. gs://BUCKET/models")
    ap.add_argument("--cpu", action="store_true")
    ap.add_argument("--require-gpu", action="store_true")
    ap.add_argument("--max-len", type=int, default=0, help="tests only: override every model's token length")
    ap.add_argument("--limit-docs", type=int, default=0, help="tests only: embed the first N corpus rows")
    ap.add_argument("--no-compare", action="store_true", help="tests only: record the dev check without a reference")
    a = ap.parse_args()
    a.expect = {k: float(v) for k, v in (x.split("=") for x in a.expect.split(",") if x)}
    import torch
    if a.require_gpu and not torch.cuda.is_available():
        log("CUDA is not available"); sys.exit(3)
    device = "cuda" if torch.cuda.is_available() and not a.cpu else "cpu"
    if device == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = False   # fp32 means fp32 for the sentence-transformers models
        log("GPU:", torch.cuda.get_device_name(0), "torch", torch.__version__)
    corpus, queries = E.load_v2(a.data)
    if a.limit_docs:   # tests only: a corpus prefix, and only queries whose candidates and positives lie inside it
        corpus = corpus.iloc[: a.limit_docs].reset_index(drop=True); keep = set(corpus.k)
        queries = queries[(queries.n_candidates <= a.limit_docs) & queries.positives.map(lambda p: set(p) <= keep)
                          & queries.primary.map(lambda p: p is None or p in keep)]
        queries = queries.reset_index(drop=True)
    log(f"corpus {len(corpus)}, queries {queries.split.value_counts().to_dict()}")
    names = [x for x in a.models.split(",") if x] or sorted(
        x for x in os.listdir(a.models_dir) if os.path.isdir(os.path.join(a.models_dir, x)))
    os.makedirs(a.out, exist_ok=True)
    results, failed = {}, []
    for name in names:
        if os.path.exists(os.path.join(a.out, name, "DONE")):
            log(f"== {name}: done earlier, skipping"); results[name] = "done earlier"; continue
        log(f"== {name}")
        try:
            results[name] = embed_one(a, name, corpus, queries, device)
        except Exception as e:   # one model's failure must not cost the others
            import traceback
            traceback.print_exc(); log(f"!! {name} failed: {type(e).__name__}: {e}"); failed.append(name)
            _free()
    log("ALL DONE", results, "failed:", failed or "none")
    sys.exit(5 if failed else EXIT_CHECK if any(v is False for v in results.values()) else 0)


if __name__ == "__main__":
    main()
