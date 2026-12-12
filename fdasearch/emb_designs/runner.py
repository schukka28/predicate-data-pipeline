"""Train three task-shaped retrieval models on the fdasearch v2 bundle: train on train, choose on dev, test once.

Designs (designs.py): splade (learned sparse head), nomic_li (nomic-embed-text-v1.5 + late-interaction head),
f2llm (F2LLM-v2-0.6B decoder embedder). They run one after another on one GPU; a design that fails or does not fit the
time budget is recorded and skipped, and the others still finish.

Stages (each writes out/state/<stage>.json when done, so a restarted machine resumes):
  data            corpus/queries, evaluation contract, split windows
  tfidf           TF-IDF exactly as run_baselines.py; GATE: dev = published v2 numbers to 1e-4 (else exit 3);
                  TF-IDF hard-negative pools for every train subject
  per design d:
    zs:d          zero-shot base model on dev, each inference option (SPLADE: whole text in windows or first 512
                  tokens; F2LLM: generic or task instruction); option chosen on dev. GATE: nomic within --gate-tol of
                  the published Ollama nomic-embed-text dev numbers; others above a sanity floor
    smoke:d       largest GradCache mini-batch that fits (longest rows, real AdamW steps), seconds per step, save/reload
    train:d       --epochs epochs over all (subject, cited predicate) rows, a checkpoint per epoch; projected time
                  checked against --budget-hours first (fewer epochs, minimum 2, or skip)
    deveval:d     every checkpoint x inference option on the full dev split
    select:d      pre-registered: max dev primary Hit@10, then dev Recall@10, then fewer epochs, then the default
                  option; final dev rows (+pc, RRF with TF-IDF)
    test:d        selected model, its zero-shot base and TF-IDF on the test split, once; RRF with TF-IDF
    package:d     model + results files under out/package/<d>/ (DONE marker), verified by reloading
  ensemble        RRF over subsets of {TF-IDF and the selected models}, subset chosen on dev, then tested once
  report          REPORT.md + metrics.csv under out/package/report/
"""
import argparse, gc, glob, itertools, json, math, os, random, shutil, sys, time, traceback

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import evallib as E

EXIT_GATE = 3
GATE_KEYS = ["recall10", "hit1", "hit10", "mrr", "prim_hit10"]

SPEC = {
    "splade": dict(base="opensearch-neural-sparse-encoding-v2-distill", hub="opensearch-project/opensearch-neural-sparse-encoding-v2-distill",
                   kind="splade", ft="splade-v2-distill-ft", max_len=512, lr=2e-5, head_lr=2e-5, minis=[32, 16, 8, 4],
                   zs_knobs=[{"chunk": True}, {"chunk": False}], ft_knobs=[{"chunk": True}, {"chunk": False}], floor=0.40),
    "nomic_li": dict(base="nomic-embed-text-v1.5", hub="nomic-ai/nomic-embed-text-v1.5", kind="li", zs_kind="emb", ft="nomic-li-ft", max_len=1024,
                     lr=2e-5, head_lr=2e-4, minis=[32, 16, 8, 4], zs_knobs=[{"w": 0.0}],
                     ft_knobs=[{"w": 0.5}, {"w": 0.0}, {"w": 0.25}, {"w": 0.75}, {"w": 1.0}], ref="ollama:nomic-embed-text"),
    "f2llm": dict(base="F2LLM-v2-0.6B", hub="codefuse-ai/F2LLM-v2-0.6B", kind="emb", ft="f2llm-v2-0.6b-ft", max_len=1024,
                  lr=1e-5, head_lr=1e-5, minis=[16, 8, 4, 2], zs_knobs=[{"prompt": "task"}, {"prompt": "default"}], ft_knobs=[{}],
                  floor=0.40),
}


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def zs_name(d):
    """Method name of a design's zero-shot base model (nomic's zero-shot is its plain dense embedding)."""
    return f"{SPEC[d].get('zs_kind', SPEC[d]['kind'])}:{SPEC[d]['hub']}"


def knob_tag(k):
    """'' for no option; '@chunk' / '@trunc'; '@w=0.25'; '@prompt=task'."""
    if not k:
        return ""
    if "chunk" in k:
        return "@chunk" if k["chunk"] else "@trunc"
    return "".join(f"@{a}={b}" for a, b in sorted(k.items()))


def build_kw(design, knob):
    """Options that change the model's encoding (and so its cached representations): SPLADE windows, F2LLM prompt."""
    if design == "splade":
        return {"chunk": knob.get("chunk", True)}
    if design == "f2llm" and "prompt" in knob:
        return {"prompt": knob["prompt"]}
    return {}


class Run:
    def __init__(self, a):
        self.a = a; self.out = a.out
        for d in ("state", "emb", "logs", "ckpt", "ranks", "top", "package"):
            os.makedirs(os.path.join(self.out, d), exist_ok=True)
        st = self.state_path("start")
        if not os.path.exists(st):
            json.dump({"t0": time.time(), "args": vars(a)}, open(st, "w"), indent=1)
        self.t0 = json.load(open(st))["t0"]
        self.corpus = self.queries = None

    # ------------------------------------------------------------------ bookkeeping
    def state_path(self, stage):
        return os.path.join(self.out, "state", stage.replace(":", "_") + ".json")

    def done(self, stage):
        return os.path.exists(self.state_path(stage))

    def mark(self, stage, info=None):
        info = dict(info or {}); info["finished"] = time.strftime("%Y-%m-%d %H:%M:%S"); info["elapsed_h"] = self.hours()
        json.dump(info, open(self.state_path(stage), "w"), indent=1, default=str)

    def info(self, stage):
        return json.load(open(self.state_path(stage)))

    def hours(self):
        return round((time.time() - self.t0) / 3600, 3)

    def add_metrics(self, s):
        p = os.path.join(self.out, "metrics.csv")
        s.to_csv(p, mode="a", header=not os.path.exists(p), index=False)

    def metrics(self):
        p = os.path.join(self.out, "metrics.csv")
        m = pd.read_csv(p) if os.path.exists(p) else pd.DataFrame(columns=["method", "split"])
        return m.drop_duplicates(subset=["method", "split"], keep="last")

    def model_path(self, design):
        return os.path.join(self.a.models_dir, SPEC[design]["base"])

    # ------------------------------------------------------------------ data
    def load(self):
        if self.corpus is None:
            self.corpus, self.queries = E.load_v2(self.a.data)
            log(f"corpus {len(self.corpus)}, queries {self.queries.split.value_counts().to_dict()}")
        return self.corpus, self.queries

    def split(self, name):
        _, q = self.load()
        g = q[q.split == name].reset_index(drop=True)
        if self.a.limit_eval and len(g) > self.a.limit_eval:  # tests only
            g = g.sample(self.a.limit_eval, random_state=0).sort_index().reset_index(drop=True)
        return g

    def lim(self):
        return f"_lim{self.a.limit_eval}" if self.a.limit_eval else ""

    def ref(self):
        r = pd.read_csv(self.a.ref_metrics)
        return r.drop_duplicates(subset=["method", "split"], keep="last").set_index(["method", "split"])

    def eval_and_record(self, fn, queries, method, pc=False, note=""):
        name = method + ("+pc" if pc else "")
        split = queries.split.iloc[0]; assert (queries.split == split).all()
        df, top = E.evaluate(fn, self.corpus, queries, f"{E.safe_name(name)}.{split}", pc_filter=pc, out_dir=self.out)
        s = E.summarize(df, name, note=note); s["hours"] = self.hours()
        self.add_metrics(s)
        r = s.iloc[0]
        log(f"  {name} [{r.split}] n={r.n} R@10 {r.recall10:.4f} H@1 {r.hit1:.4f} H@10 {r.hit10:.4f} "
            f"MRR {r.mrr:.4f} pH@10 {r.prim_hit10:.4f}")
        return df, top, s

    def compare_ref(self, s, ref_method, split, tol):
        ref = self.ref()
        if (ref_method, split) not in ref.index:
            raise SystemExit(f"reference has no row for {ref_method} / {split}")
        rr = ref.loc[(ref_method, split)]
        diffs = {k: round(float(s.iloc[0][k]) - float(rr[k]), 4) for k in GATE_KEYS}
        ok = int(s.iloc[0]["n"]) == int(rr["n"]) and all(abs(v) <= tol for v in diffs.values())
        log(f"  vs reference {ref_method} [{split}] n {int(s.iloc[0]['n'])}/{int(rr['n'])}: {diffs} -> {'OK' if ok else 'MISMATCH'}")
        return ok, diffs

    # ------------------------------------------------------------------ tfidf
    def tfidf(self):
        from sklearn.feature_extraction.text import TfidfVectorizer
        corpus, _ = self.load()
        tv = TfidfVectorizer(sublinear_tf=True, min_df=2, max_df=0.5, stop_words="english", ngram_range=(1, 2))
        D = tv.fit_transform(corpus.text.tolist())
        return tv, D, D.T.tocsr()

    def stage_data(self):
        corpus, queries = self.load()
        E.check_invariants(corpus, queries)
        counts = queries.split.value_counts().to_dict()
        log("invariants OK", counts)
        return {"counts": counts, "n_corpus": len(corpus),
                "n_prim": queries[queries.primary.notna()].split.value_counts().to_dict()}

    def stage_tfidf(self):
        corpus, queries = self.load()
        t = time.time(); tv, D, DT = self.tfidf(); log(f"tfidf fit {D.shape} in {time.time()-t:.0f}s")
        dev = self.split("dev")
        Q = tv.transform(dev["query"].tolist())
        fn = lambda qi: (Q[qi] @ DT).toarray().ravel()
        info = {}
        for pc in (False, True):
            df, top, s = self.eval_and_record(fn, dev, "tfidf", pc=pc)
            if not pc:
                np.save(os.path.join(self.out, "top", "tfidf.dev.npy"), top)
            if not self.a.limit_eval and not self.a.skip_gates:
                ok, d = self.compare_ref(s, "tfidf" + ("+pc" if pc else ""), "dev", tol=1e-4)
                info["gate" + ("_pc" if pc else "")] = d
                if not ok:
                    log("GATE FAILED: TF-IDF does not reproduce the published v2 numbers; the data pipeline differs")
                    sys.exit(EXIT_GATE)
        # hard negatives for every train subject: TF-IDF ranks neg_skip+1 .. neg_pool among its candidates, never a
        # device it cites (positives, all extracted predicates, references), never itself, never a device with the
        # same text or device name as one of its predicates (likely unlabelled duplicates)
        tr = queries[queries.split == "train"].reset_index(drop=True)
        Qt = tv.transform(tr["query"].tolist())
        kidx = {k: i for i, k in enumerate(corpus.k)}
        text = corpus.text.tolist(); dname = corpus.device_name.fillna("").str.strip().str.lower().tolist()
        pool = {}; short = 0; dropped = 0; t = time.time()
        for lo in range(0, len(tr), 512):
            S = (Qt[lo:lo + 512] @ DT).toarray()
            for j in range(S.shape[0]):
                r = tr.iloc[lo + j]; s = S[j]
                s[r.n_candidates:] = -np.inf
                for kk in list(r.cited) + [r.k]:
                    if kk in kidx: s[kidx[kk]] = -np.inf
                n_ok = int(np.isfinite(s).sum())
                top = np.argsort(-s, kind="stable")[: min(self.a.neg_pool, n_ok)]
                ptext = {text[kidx[p]] for p in r.positives}; pname = {dname[kidx[p]] for p in r.positives} - {""}
                keep = [int(i) for i in top if text[i] not in ptext and dname[i] not in pname]
                dropped += len(top) - len(keep)
                cand = keep[self.a.neg_skip:]
                if len(cand) < self.a.hard_negs:
                    short += 1; cand = keep
                pool[r.k] = cand
            if lo % 5120 == 0:
                log(f"  mined {lo + S.shape[0]}/{len(tr)} ({time.time()-t:.0f}s)")
        json.dump(pool, open(os.path.join(self.out, "hardneg_pool.json"), "w"))
        info.update(n_pool=len(pool), short_pools=short, dropped_same_name_or_text=dropped,
                    mean_pool=float(np.mean([len(v) for v in pool.values()])))
        log("hard-negative pools", {k: v for k, v in info.items() if not k.startswith("gate")})
        return info

    def tfidf_top(self, split):
        """TF-IDF top-100 on a split (dev from the tfidf stage; test computed and scored once, then cached)."""
        p = os.path.join(self.out, "top", f"tfidf.{split}{self.lim()}.npy")
        if split == "dev":
            return np.load(os.path.join(self.out, "top", "tfidf.dev.npy"))
        if not os.path.exists(p):
            q = self.split(split); tv, D, DT = self.tfidf()
            Q = tv.transform(q["query"].tolist())
            fn = lambda qi: (Q[qi] @ DT).toarray().ravel()
            tops = {}
            for pc in (False, True):
                df, top, s = self.eval_and_record(fn, q, "tfidf", pc=pc)
                tops[pc] = top
                if not self.a.limit_eval and not self.a.skip_gates:
                    ok, d = self.compare_ref(s, "tfidf" + ("+pc" if pc else ""), split, tol=1e-4)
                    json.dump({"ok": ok, "diff": d}, open(os.path.join(self.out, "state", f"parity_tfidf{'_pc' if pc else ''}_{split}.json"), "w"))
            np.save(p, tops[False])
        return np.load(p)

    # ------------------------------------------------------------------ models and representations
    def device(self):
        import torch
        return "cuda" if torch.cuda.is_available() and not self.a.cpu else "cpu"

    def free(self):
        import torch
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def max_len(self, design):
        return self.a.max_len or SPEC[design]["max_len"]

    def build(self, design, path, knob):
        import designs as Dz
        return Dz.build(design, path, self.max_len(design), self.device(), **build_kw(design, knob))

    def _rep_file(self, tag):
        return os.path.join(self.out, "emb", tag)

    @staticmethod
    def _save_rep(p, r):
        import scipy.sparse as sp
        tmp = p + ".tmp"
        if sp.issparse(r):
            sp.save_npz(tmp + ".npz", r, compressed=False); os.replace(tmp + ".npz", p + ".npz")
        elif isinstance(r, dict):
            np.savez(tmp + ".npz", **r); os.replace(tmp + ".npz", p + ".npz")
        else:
            np.save(tmp + ".npy", r); os.replace(tmp + ".npy", p + ".npy")

    @staticmethod
    def _load_rep(p):
        import scipy.sparse as sp
        if os.path.exists(p + ".npy"):
            return np.load(p + ".npy")
        if os.path.exists(p + ".npz"):
            z = np.load(p + ".npz", allow_pickle=False)
            if "format" in z.files and "indptr" in z.files:
                return sp.load_npz(p + ".npz")
            return {k: z[k] for k in z.files}
        return None

    def reps(self, design, path, tag, knob, splits):
        """Corpus and query representations of one model + encoding option, cached under out/emb/."""
        bk = knob_tag({k: v for k, v in knob.items() if k in ("chunk", "prompt")})
        corpus, _ = self.load()
        want = {"corpus": (f"{design}.{tag}{bk if design == 'splade' else ''}.corpus", corpus.text.tolist(), "doc")}
        for s in splits:
            want[s] = (f"{design}.{tag}{bk}.{s}{self.lim()}", self.split(s)["query"].tolist(), "query")
        out, model = {}, None
        for key, (ftag, texts, side) in want.items():
            r = self._load_rep(self._rep_file(ftag))
            if r is None or (r.shape[0] if hasattr(r, "shape") else len(r["dense"])) != len(texts):
                if model is None:
                    model = self.build(design, path, knob)
                t = time.time()
                r = model.encode(texts, side, batch=self.a.encode_batch)
                log(f"    encoded {ftag}: {len(texts)} texts in {time.time()-t:.0f}s")
                self._save_rep(self._rep_file(ftag), r)
            out[key] = r
        if model is not None:
            del model
        self.free()
        return out

    def eval_model(self, design, path, tag, knobs, split, method_of, pc_too=False, top_name=None):
        """Score one model under each inference option on a split; returns {knob_tag: summary row}."""
        import designs as Dz
        q = self.split(split); n_need = int(q.n_candidates.max())
        groups = {}
        for k in knobs:
            groups.setdefault(knob_tag({a: b for a, b in k.items() if a in ("chunk", "prompt")}), []).append(k)
        res = {}
        for _, ks in groups.items():
            R = self.reps(design, path, tag, ks[0], [split])
            t = time.time()
            if design == "nomic_li" and all(k["w"] == 0 for k in ks):   # dense only: skip MaxSim (weight 0)
                Sd = np.zeros((len(q), len(self.corpus)), dtype=np.float32)
                Sd[:, :n_need] = R[split]["dense"] @ R["corpus"]["dense"][:n_need].T
                mats = {"dense": Sd, "maxsim": 0.0}
            else:
                mats = Dz.score_matrices(design, R[split], R["corpus"], n_need, self.device())
            log(f"    scored {len(q)} x {n_need} ({', '.join(mats)}) in {time.time()-t:.0f}s")
            for k in ks:
                S = (1 - k["w"]) * mats["dense"] + k["w"] * mats["maxsim"] if "w" in k else next(iter(mats.values()))
                for pc in ([False, True] if pc_too else [False]):
                    df, top, s = self.eval_and_record(lambda qi: S[qi], q, method_of(k), pc=pc)
                    if not pc:
                        res[knob_tag(k)] = dict(knob=k, prim_hit10=float(s.iloc[0].prim_hit10), recall10=float(s.iloc[0].recall10))
                        if top_name:
                            np.save(os.path.join(self.out, "top", f"{top_name}.{split}{self.lim()}.npy"), top)
            del mats, S; self.free()
        return res

    @staticmethod
    def pick(cands):
        """Pre-registered rule: max primary Hit@10, then Recall@10, then fewer epochs, then the earlier-listed option."""
        return sorted(cands, key=lambda c: (-round(c["prim_hit10"], 6), -round(c["recall10"], 6), c.get("epoch", 0), c["order"]))[0]

    # ------------------------------------------------------------------ zero-shot
    def stage_zs(self, d):
        sp_ = SPEC[d]; path = self.model_path(d)
        t = time.time()
        res = self.eval_model(d, path, "zs", sp_["zs_knobs"], "dev", lambda k: f"{zs_name(d)}{knob_tag(k)}")
        cands = [dict(v, order=i) for i, v in enumerate(res[knob_tag(k)] for k in sp_["zs_knobs"])]
        best = self.pick(cands)
        log(f"  zero-shot option chosen on dev: {best['knob']}")
        # the chosen option under the base model's plain name, with +pc, and its top-100 for fusion
        self.eval_model(d, path, "zs", [best["knob"]], "dev", lambda k: zs_name(d), pc_too=True, top_name=f"zs_{d}")
        r = self.metrics().set_index(["method", "split"]).loc[(zs_name(d), "dev")]
        info = {"knob": best["knob"], "options": cands, "eval_seconds": round(time.time() - t)}
        if not self.a.limit_eval and not self.a.skip_gates:
            if "ref" in sp_:
                # one-sided: a different runtime (Ollama, GGUF) may score a little differently; a loading or pooling bug
                # shows as a clear drop, so fail only when more than gate_tol below the reference on any gate metric
                _, diffs = self.compare_ref(pd.DataFrame([r]).reset_index(drop=True), sp_["ref"], "dev", self.a.gate_tol)
                ok = all(v >= -self.a.gate_tol for v in diffs.values())
                info["gate"] = diffs
                log(f"  one-sided gate (no metric more than {self.a.gate_tol} below the reference): {'OK' if ok else 'FAILED'}")
            else:
                ok = float(r.recall10) >= sp_["floor"]
                info["gate"] = {"recall10": float(r.recall10), "floor": sp_["floor"]}
                log(f"  sanity floor: dev Recall@10 {float(r.recall10):.4f} >= {sp_['floor']} -> {'OK' if ok else 'FAILED'}")
            if not ok:
                raise GateError(f"zero-shot {d} failed its gate: {info['gate']}")
        return info

    # ------------------------------------------------------------------ training
    def rows(self, d):
        import train_lib as T
        corpus, queries = self.load()
        pool = json.load(open(os.path.join(self.out, "hardneg_pool.json")))
        return T.build_rows(corpus, queries, pool, self.a.hard_negs, self.a.seed, self.a.limit_train)

    def zs_knob(self, d):
        return self.info(f"zs:{d}")["knob"]

    def fresh_model(self, d):
        """Base model with the training-time encoding: F2LLM keeps the instruction chosen zero-shot on dev; SPLADE trains
        on the first window (chunking is an inference option)."""
        k = self.zs_knob(d) if d == "f2llm" else {}
        return self.build(d, self.model_path(d), k)

    def stage_smoke(self, d):
        import torch, train_lib as T
        sp_ = SPEC[d]; dev = self.device(); gpu = dev == "cuda"
        rows = self.rows(d); corpus, _ = self.load(); text = corpus.text.tolist()
        longest = sorted(range(len(rows)), key=lambda i: -(len(rows[i]["query"]) + len(text[rows[i]["pos"]]) +
                                                             sum(len(text[n]) for n in rows[i]["negs"])))
        bl, _ = T.make_batches([rows[i] for i in longest[: 4 * self.a.batch]], self.a.batch, 0, 1)
        worst = [longest[i] for i in bl[0]]
        total = torch.cuda.get_device_properties(0).total_memory if gpu else 0
        chosen = None
        for mb in ([self.a.mini_batch] if self.a.mini_batch else sp_["minis"]):
            model = self.fresh_model(d); model.train()
            opt = torch.optim.AdamW(T.param_groups(model, sp_["lr"], sp_["head_lr"], self.a.wd), lr=sp_["lr"])
            if gpu:
                torch.cuda.reset_peak_memory_stats()
            try:
                for _ in range(2):
                    q, dt, tg, mk = T.batch_tensors(rows, worst, text)
                    T.gradcache_step(model, q, dt, tg, mk, mb, dev, 0.5); opt.step(); opt.zero_grad(set_to_none=True)
                peak = torch.cuda.max_memory_allocated() if gpu else 0
                log(f"  mini-batch {mb}: longest rows fit, peak {peak/2**30:.1f} GiB of {total/2**30:.1f}")
                if not gpu or peak < self.a.mem_frac * total:
                    chosen = mb
            except torch.cuda.OutOfMemoryError:
                log(f"  mini-batch {mb}: out of memory")
            if chosen is not None:
                # typical speed: 3 steps on random batches
                bs, _ = T.make_batches(rows, self.a.batch, self.a.seed, 99)
                t = time.time()
                for b in bs[:3]:
                    q, dt, tg, mk = T.batch_tensors(rows, b, text)
                    T.gradcache_step(model, q, dt, tg, mk, mb, dev, 0.5); opt.step(); opt.zero_grad(set_to_none=True)
                if gpu:
                    torch.cuda.synchronize()
                sps = (time.time() - t) / 3
                log(f"  {sps:.2f} s/step on typical batches")
                # save -> reload -> identical encodings
                sample = [r["query"] for r in rows[:8]]
                model.eval(); a = model.encode(sample, "query")
                p = os.path.join(self.out, "smoke", d); shutil.rmtree(p, ignore_errors=True); model.save(p)
                m2 = self.build(d, p, self.zs_knob(d) if d == "f2llm" else {}); b = m2.encode(sample, "query")
                flat = lambda r: (r.toarray() if hasattr(r, "toarray") else (r["dense"] if isinstance(r, dict) else r))
                diff = float(np.abs(flat(a) - flat(b)).max())
                log(f"  save/reload max abs diff {diff:.2e}")
                assert diff < 1e-3, diff
                del m2; shutil.rmtree(p, ignore_errors=True)
            del model, opt; self.free()
            if chosen is not None:
                break
        if chosen is None:
            raise GateError(f"{d}: no GradCache mini-batch fits")
        return {"mini_batch": chosen, "sec_per_step": sps, "rows": len(rows)}

    def stage_train(self, d):
        import train_lib as T
        sp_ = SPEC[d]
        rows = self.rows(d)
        steps_per_epoch = math.ceil(len(rows) / self.a.batch)
        sps = self.info(f"smoke:{d}")["sec_per_step"]
        # per checkpoint, all options, relative to the zero-shot evaluation (nomic adds the MaxSim pass, SPLADE two encodings)
        eval_h = self.info(f"zs:{d}")["eval_seconds"] / 3600 * {"splade": 2.5, "nomic_li": 3.0, "f2llm": 1.5}[d]
        def need(ep):
            return ep * steps_per_epoch * sps * 1.1 / 3600 + (ep + 2) * eval_h + 0.3
        left = self.a.budget_hours - self.hours() - self.a.reserve_hours * len(self.remaining_after(d))
        epochs = self.a.epochs
        while epochs > 2 and need(epochs) > left:
            epochs -= 1
        log(f"train:{d} {len(rows)} rows, {steps_per_epoch} steps/epoch at {sps:.2f} s; {epochs} epochs projected "
            f"{need(epochs):.1f} h; {left:.1f} h available")
        if need(epochs) > left:
            raise GateError(f"{d}: {need(epochs):.1f} h projected for 2 epochs, {left:.1f} h left in the budget")
        out = os.path.join(self.out, "ckpt", d); shutil.rmtree(out, ignore_errors=True)
        for f in glob.glob(os.path.join(self.out, "emb", f"{d}.e*")):
            os.remove(f)
        corpus, _ = self.load()
        model = self.fresh_model(d)
        res = T.train(model, rows, corpus.text.tolist(), epochs=epochs, batch=self.a.batch, mini=self.info(f"smoke:{d}")["mini_batch"],
                      lr=sp_["lr"], head_lr=sp_["head_lr"], wd=self.a.wd, warmup=self.a.warmup, seed=self.a.seed,
                      device=self.device(), out_dir=out, log_file=os.path.join(self.out, "logs", f"train_{d}.jsonl"),
                      max_steps=self.a.max_steps)
        del model; self.free()
        res.update(rows=len(rows), epochs_planned=self.a.epochs, epochs_trained=len(res["epochs"]))
        return res

    def remaining_after(self, d):
        ds = self.a.designs.split(",")
        return ds[ds.index(d) + 1:]

    def ck_method(self, d, e, k):
        return f"{SPEC[d]['kind']}:models/{SPEC[d]['ft']}/epoch-{e}{knob_tag(k)}"

    def stage_deveval(self, d):
        sp_ = SPEC[d]; out = {}
        for ep in self.info(f"train:{d}")["epochs"]:
            e = ep["epoch"]
            res = self.eval_model(d, ep["path"], f"e{e}", sp_["ft_knobs"], "dev", lambda k: self.ck_method(d, e, k))
            out[str(e)] = {t: dict(v, path=ep["path"]) for t, v in res.items()}
        return out

    def stage_select(self, d):
        sp_ = SPEC[d]
        cands = []
        for e, opts in self.info(f"deveval:{d}").items():
            if not e.isdigit():
                continue
            for i, k in enumerate(sp_["ft_knobs"]):
                v = opts[knob_tag(k)]
                cands.append(dict(epoch=int(e), knob=k, order=i, prim_hit10=v["prim_hit10"], recall10=v["recall10"], path=v["path"]))
        best = self.pick(cands)
        log(f"  {d} selected on dev: epoch {best['epoch']} option {best['knob']} (primary Hit@10 {best['prim_hit10']:.4f}, "
            f"Recall@10 {best['recall10']:.4f})")
        final = f"{sp_['kind']}:models/{sp_['ft']}"
        self.eval_model(d, best["path"], f"e{best['epoch']}", [best["knob"]], "dev", lambda k: final, pc_too=True, top_name=f"ft_{d}")
        dev = self.split("dev"); n = len(self.corpus)
        tf = self.tfidf_top("dev")
        for name, top in ((f"ft_{d}", final), (f"zs_{d}", zs_name(d))):
            t = np.load(os.path.join(self.out, "top", f"{name}.dev{self.lim()}.npy"))
            self.eval_and_record(E.rrf_scores_fn([tf, t], n), dev, f"rrf:tfidf|{E.safe_name(top)}")
        sel = dict(best, final_method=final, candidates=cands,
                   rule="max dev primary Hit@10, then dev Recall@10, then fewer epochs, then the default option")
        json.dump(sel, open(os.path.join(self.out, f"selection_{d}.json"), "w"), indent=1)
        # embeddings of checkpoints that were not selected are no longer needed
        for f in glob.glob(os.path.join(self.out, "emb", f"{d}.e*")):
            if not os.path.basename(f).startswith(f"{d}.e{best['epoch']}"):
                os.remove(f)
        return {k: sel[k] for k in ("epoch", "knob", "prim_hit10", "recall10", "path")}

    # ------------------------------------------------------------------ test (once per design)
    def stage_test(self, d):
        sp_ = SPEC[d]
        sel = json.load(open(os.path.join(self.out, f"selection_{d}.json")))
        log(f"TEST split, {d}: epoch {sel['epoch']} option {sel['knob']}")
        test = self.split("test"); n = len(self.load()[0])
        tf = self.tfidf_top("test")
        final = sel["final_method"]; zs = zs_name(d)
        self.eval_model(d, sel["path"], f"e{sel['epoch']}", [sel["knob"]], "test", lambda k: final, pc_too=True, top_name=f"ft_{d}")
        self.eval_model(d, self.model_path(d), "zs", [self.zs_knob(d)], "test", lambda k: zs, pc_too=True, top_name=f"zs_{d}")
        for name, meth in ((f"ft_{d}", final), (f"zs_{d}", zs)):
            t = np.load(os.path.join(self.out, "top", f"{name}.test{self.lim()}.npy"))
            self.eval_and_record(E.rrf_scores_fn([tf, t], n), test, f"rrf:tfidf|{E.safe_name(meth)}")
        info = {}
        if "ref" in sp_ and not self.a.limit_eval:
            r = self.metrics().set_index(["method", "split"]).loc[(zs, "test")]
            ok, diffs = self.compare_ref(pd.DataFrame([r]).reset_index(drop=True), sp_["ref"], "test", self.a.gate_tol)
            info["parity_zs_test"] = {"ok": ok, "diff": diffs}
        return info

    # ------------------------------------------------------------------ package (per design)
    def per_query(self, method, split):
        q = self.split(split)
        rd = json.load(open(os.path.join(self.out, "ranks", f"{E.safe_name(method)}.{split}.json")))
        rows = []
        for r in q.itertuples():
            x = rd[r.k]; pr = x["pos"]; prim = x["primary"]
            rows.append(dict(k=r.k, split=split, n_pos=len(pr), recall10=sum(v <= 10 for v in pr) / len(pr),
                             recall50=sum(v <= 50 for v in pr) / len(pr), hit1=float(pr[0] <= 1), hit10=float(pr[0] <= 10),
                             hit100=float(pr[0] <= 100), mrr=1.0 / pr[0],
                             prim_hit1=None if prim is None else float(prim <= 1),
                             prim_hit10=None if prim is None else float(prim <= 10),
                             prim_mrr=None if prim is None else 1.0 / prim))
        return pd.DataFrame(rows)

    def stage_package(self, d):
        sp_ = SPEC[d]
        sel = json.load(open(os.path.join(self.out, f"selection_{d}.json")))
        pkg = os.path.join(self.out, "package", d); shutil.rmtree(pkg, ignore_errors=True)
        mdir, rdir = os.path.join(pkg, "model"), os.path.join(pkg, "results")
        shutil.copytree(sel["path"], mdir); os.makedirs(rdir)
        # integrity: the packaged model reproduces the cached dev query representations of the selected checkpoint
        dev = self.split("dev")
        m = self.build(d, mdir, sel["knob"]); v = m.encode(dev["query"].tolist()[:16], "query"); del m; self.free()
        bk = knob_tag({k: x for k, x in sel["knob"].items() if k in ("chunk", "prompt")})
        cached = self._load_rep(self._rep_file(f"{d}.e{sel['epoch']}{bk}.dev{self.lim()}"))
        flat = lambda r: (r[:16].toarray() if hasattr(r, "toarray") else (r["dense"][:16] if isinstance(r, dict) else r[:16]))
        diff = float(np.abs(flat(v) - flat(cached)).max())
        log(f"  packaged {d} model vs cached dev representations: max abs diff {diff:.2e}")
        assert diff < 2e-2, diff   # bf16 autocast, different batch composition
        cfg = {"design": d, "base_model": sp_["hub"], "selected": {k: sel[k] for k in ("epoch", "knob", "prim_hit10", "recall10")},
               "selection_rule": sel["rule"], "train": self.info(f"train:{d}"), "smoke": self.info(f"smoke:{d}"),
               "zero_shot": self.info(f"zs:{d}"), "args": vars(self.a),
               "hyper": {"max_len": self.max_len(d), "lr": sp_["lr"], "head_lr": sp_["head_lr"]},
               "dataset": "fdasearch v2 (gs://.../v2/, built 2026-11-21)"}
        for f in (os.path.join(mdir, "train_config.json"), os.path.join(rdir, "train_config.json")):
            json.dump(cfg, open(f, "w"), indent=1, default=str)
        for split in ("dev", "test"):
            for name, meth in ((f"ft_{d}", sel["final_method"]), (f"zeroshot_{d}", zs_name(d))):
                json.dump(E.results_json(self.per_query(meth, split), split),
                          open(os.path.join(rdir, f"{name}.json" if split == "dev" else f"{name}_test.json"), "w"), indent=2)
        shutil.copy(os.path.join(self.out, f"selection_{d}.json"), rdir)
        lf = os.path.join(self.out, "logs", f"train_{d}.jsonl")
        if os.path.exists(lf):
            shutil.copy(lf, rdir)
        open(os.path.join(pkg, "NAME"), "w").write(sp_["ft"])          # bucket name of the model (models/<NAME>/)
        open(os.path.join(pkg, "DONE"), "w").write(time.strftime("%F %T"))
        return {"files": sorted(os.path.relpath(p, pkg) for p in glob.glob(os.path.join(pkg, "**"), recursive=True) if os.path.isfile(p))}

    # ------------------------------------------------------------------ ensemble and report
    def selected(self):
        return [d for d in self.a.designs.split(",") if self.done(f"test:{d}")]

    def imports(self):
        return [d for d in self.a.import_designs.split(",") if d] if self.a.import_designs else []

    def imported(self):
        return [d for d in self.imports() if self.done(f"import:{d}")]

    def stage_import(self, d):
        """A model this run did not train (published by an earlier run, settings chosen on dev there): re-score it on dev
        and check it reproduces the dev numbers recorded at selection, then score test (no choice is made here) and keep
        its top-100 lists, so the ensemble can include it."""
        sp_ = SPEC[d]; path = os.path.join(self.a.import_dir, sp_["ft"])
        sel = json.load(open(os.path.join(path, "train_config.json")))["selected"]
        knob = sel["knob"]; final = f"{sp_['kind']}:models/{sp_['ft']}"
        res = self.eval_model(d, path, "imp", [knob], "dev", lambda k: final, top_name=f"ft_{d}")[knob_tag(knob)]
        diffs = {k: round(res[k] - float(sel[k]), 4) for k in ("prim_hit10", "recall10")}
        ok = all(abs(v) <= self.a.import_tol for v in diffs.values())
        log(f"  imported {d} (epoch {sel['epoch']}, option {knob}) vs its recorded dev numbers: {diffs} -> {'OK' if ok else 'MISMATCH'}")
        if not ok and not self.a.skip_gates:
            raise GateError(f"imported {d} does not reproduce its recorded dev numbers: {diffs}")
        self.eval_model(d, path, "imp", [knob], "test", lambda k: final, top_name=f"ft_{d}")
        tf = self.tfidf_top("dev"); n = len(self.load()[0])
        self.eval_and_record(E.rrf_scores_fn([tf, np.load(os.path.join(self.out, "top", f"ft_{d}.dev{self.lim()}.npy"))], n),
                             self.split("dev"), f"rrf:tfidf|{E.safe_name(final)}")
        return {"path": path, "selected": sel, "dev_diffs": diffs}

    def stage_ensemble(self):
        ds = self.selected() + self.imported()
        if not ds:
            return {"skipped": "no design finished"}
        n = len(self.load()[0]); dev, test = self.split("dev"), self.split("test")
        members = ["tfidf"] + ds
        top = lambda m, s: self.tfidf_top(s) if m == "tfidf" else np.load(os.path.join(self.out, "top", f"ft_{m}.{s}{self.lim()}.npy"))
        name = lambda sub: "rrf:" + "|".join(sub)
        cands = []
        for r in range(2, len(members) + 1):
            for sub in itertools.combinations(members, r):
                if len(sub) == 2 and sub[0] == "tfidf":
                    meth = f"rrf:tfidf|{E.safe_name(SPEC[sub[1]]['kind'] + ':models/' + SPEC[sub[1]]['ft'])}"
                    s = self.metrics().set_index(["method", "split"]).loc[(meth, "dev")]
                else:
                    _, _, s = self.eval_and_record(E.rrf_scores_fn([top(m, "dev") for m in sub], n), dev, name(sub))
                    s = s.iloc[0]
                cands.append(dict(members=list(sub), prim_hit10=float(s.prim_hit10), recall10=float(s.recall10), order=len(cands), epoch=len(sub)))
        best = self.pick(cands)   # ties: fewer members ('epoch' slot), then listing order
        log(f"  ensemble chosen on dev: {best['members']} (primary Hit@10 {best['prim_hit10']:.4f})")
        _, _, s = self.eval_and_record(E.rrf_scores_fn([top(m, "test") for m in best["members"]], n), test, "ensemble:" + name(best["members"]))
        sel = dict(best, candidates=cands, rule="max dev primary Hit@10, then dev Recall@10, then fewer members")
        json.dump(sel, open(os.path.join(self.out, "selection_ensemble.json"), "w"), indent=1)
        self.eval_and_record(E.rrf_scores_fn([top(m, "dev") for m in best["members"]], n), dev, "ensemble:" + name(best["members"]))
        return {k: sel[k] for k in ("members", "prim_hit10", "recall10")}

    def stage_report(self):
        corpus, queries = self.load()
        m = self.metrics(); ref = pd.read_csv(self.a.ref_metrics)
        rdir = os.path.join(self.out, "package", "report"); shutil.rmtree(rdir, ignore_errors=True); os.makedirs(rdir)
        L = ["# Three task-shaped retrieval models on the fdasearch v2 bundle", "",
             "Train split for training, dev for every choice (epoch, inference option, fusion), test scored once after "
             "selection. Numbers are percentages with bootstrap 95% CIs. Success criterion from the milestone: dev primary "
             "Hit@10 above TF-IDF's upper bound (77.7), alone or fused.", ""]
        for d in self.a.designs.split(","):
            st = {s: self.done(f"{s}:{d}") for s in ("zs", "smoke", "train", "deveval", "select", "test", "package")}
            fail = self.state_path(f"failed:{d}")
            L.append(f"- **{d}**: " + ("FAILED: " + json.load(open(fail)).get("error", "")[:300] if os.path.exists(fail) else
                                       ", ".join(f"{k} {'done' if v else '-'}" for k, v in st.items())))
            if os.path.exists(os.path.join(self.out, f"selection_{d}.json")):
                sel = json.load(open(os.path.join(self.out, f"selection_{d}.json")))
                L += ["", f"  dev selection for {d} (primary Hit@10 / Recall@10):", ""]
                L += [f"  - epoch {c['epoch']} {knob_tag(c['knob']) or '(default)'}: {100*c['prim_hit10']:.1f} / {100*c['recall10']:.1f}"
                      + ("  <- selected" if c['epoch'] == sel['epoch'] and c['knob'] == sel['knob'] else "") for c in sel["candidates"]]
        for d in self.imports():
            st = self.state_path(f"import:{d}"); fail = self.state_path(f"failed:{d}")
            L.append(f"- **{d}** (published by an earlier run, re-scored here): " +
                     (f"dev reproduced within {json.load(open(st))['dev_diffs']}" if os.path.exists(st) else
                      "FAILED: " + json.load(open(fail)).get("error", "")[:300] if os.path.exists(fail) else "not run"))
        if os.path.exists(os.path.join(self.out, "selection_ensemble.json")):
            L += ["", f"- **ensemble** chosen on dev: {json.load(open(os.path.join(self.out, 'selection_ensemble.json')))['members']}"]
        L.append("")
        main = m[~m.method.str.contains("/epoch-") & ~m.method.str.contains("@")]
        L += E.report_tables(main, "test") + E.report_tables(main, "dev")
        L += ["## Published v2 reference, for comparison", ""]
        L += E.report_tables(ref[ref.method.isin(["tfidf", "rrf:tfidf|gemini_gemini-embedding-001", "gemini:gemini-embedding-001",
                                                  "emb:BAAI/bge-m3", "rrf:tfidf|emb_BAAI__bge-m3", "ollama:embeddinggemma",
                                                  "ollama:nomic-embed-text"])], "test")
        pq = {"tfidf": self.per_query("tfidf", "test")} if os.path.exists(os.path.join(self.out, "ranks", "tfidf.test.json")) else {}
        for d in self.selected() + self.imported():
            pq[d] = self.per_query(f"{SPEC[d]['kind']}:models/{SPEC[d]['ft']}", "test")
        if pq:
            L += E.breakdown_tables(pq, queries, "test")
        open(os.path.join(rdir, "REPORT.md"), "w").write("\n".join(L))
        m.to_csv(os.path.join(rdir, "metrics.csv"), index=False)
        for f in glob.glob(os.path.join(self.out, "selection_*.json")) + [os.path.join(self.out, "hardneg_pool.json")]:
            shutil.copy(f, rdir)
        shutil.copytree(os.path.join(self.out, "state"), os.path.join(rdir, "state"))
        shutil.copytree(os.path.join(self.out, "logs"), os.path.join(rdir, "logs"))
        os.makedirs(os.path.join(rdir, "ranks"))
        for f in glob.glob(os.path.join(self.out, "ranks", "*.json")):
            if "epoch-" not in f:
                shutil.copy(f, os.path.join(rdir, "ranks"))
        open(os.path.join(rdir, "DONE"), "w").write(time.strftime("%F %T"))
        return {"lines": len(L)}


class GateError(Exception):
    """A design-level gate failed: the design is skipped, the others continue."""


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True, help="directory with corpus.parquet and queries.parquet (v2 bundle)")
    ap.add_argument("--ref-metrics", required=True, help="v2 reference_results/metrics.csv (integrity gates)")
    ap.add_argument("--models-dir", required=True, help="directory with the staged base models (see vm/stage_models.sh)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--designs", default="splade,nomic_li,f2llm")
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--mini-batch", type=int, default=0, help="GradCache mini-batch; 0 = largest that fits (smoke stage)")
    ap.add_argument("--wd", type=float, default=0.01)
    ap.add_argument("--warmup", type=float, default=0.1)
    ap.add_argument("--hard-negs", type=int, default=1)
    ap.add_argument("--neg-skip", type=int, default=5)
    ap.add_argument("--neg-pool", type=int, default=30)
    ap.add_argument("--seed", type=int, default=4705)
    ap.add_argument("--encode-batch", type=int, default=64)
    ap.add_argument("--gate-tol", type=float, default=0.03, help="nomic zero-shot dev gate: max drop below the Ollama reference")
    ap.add_argument("--budget-hours", type=float, default=20.0)
    ap.add_argument("--reserve-hours", type=float, default=2.0, help="kept free per later design when sizing a training run")
    ap.add_argument("--stages", default="all")
    ap.add_argument("--mem-frac", type=float, default=0.90, help="largest GradCache mini-batch whose peak on the longest rows is below this share of GPU memory")
    ap.add_argument("--import-designs", default="", help="designs published by an earlier run, re-scored for the ensemble (e.g. splade,nomic_li)")
    ap.add_argument("--import-dir", default="", help="directory holding those published model folders (models/<ft name>/ in the bucket)")
    ap.add_argument("--import-tol", type=float, default=0.005, help="max dev difference from the recorded selection numbers")
    ap.add_argument("--cpu", action="store_true")
    ap.add_argument("--require-gpu", action="store_true")
    ap.add_argument("--limit-train", type=int, default=0, help="tests only")
    ap.add_argument("--limit-eval", type=int, default=0, help="tests only: subsample dev/test queries (disables gates)")
    ap.add_argument("--max-steps", type=int, default=0, help="tests only")
    ap.add_argument("--skip-gates", action="store_true", help="tests only")
    ap.add_argument("--max-len", type=int, default=0, help="tests only: override every design's token length")
    a = ap.parse_args()
    import torch
    if a.require_gpu and not torch.cuda.is_available():
        log("CUDA is not available"); sys.exit(EXIT_GATE)
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = True; torch.backends.cudnn.allow_tf32 = True
        log("GPU:", torch.cuda.get_device_name(0), f"{torch.cuda.get_device_properties(0).total_memory/2**30:.1f} GiB,",
            "torch", torch.__version__, "cuda", torch.version.cuda)
    run = Run(a)
    designs = a.designs.split(",")
    per = ["zs", "smoke", "train", "deveval", "select", "test", "package"]
    order = ["data", "tfidf"] + [f"{s}:{d}" for d in designs for s in per] + [f"import:{d}" for d in run.imports()] + ["ensemble", "report"]
    want = order if a.stages == "all" else a.stages.split(",")
    failed = set()
    for st in order:
        if st not in want:
            continue
        d = st.split(":")[1] if ":" in st else None
        if d in failed or (d and run.done(f"failed:{d}")):
            continue
        if run.done(st):
            log(f"== {st}: done earlier, skipping"); continue
        log(f"== {st} (elapsed {run.hours():.2f} h)")
        fn = st.split(":")
        try:
            info = getattr(run, "stage_" + fn[0])(*fn[1:])
        except (GateError, Exception) as e:
            if d is None:
                raise
            log(f"!! {st} failed: {type(e).__name__}: {e}"); traceback.print_exc()
            run.mark(f"failed:{d}", {"stage": st, "error": f"{type(e).__name__}: {e}", "traceback": traceback.format_exc()})
            failed.add(d); run.free()
            continue
        run.mark(st, info)
    n_ok = len(run.selected())
    log("ALL STAGES DONE", f"{run.hours():.2f} h;", f"{n_ok}/{len(designs)} designs tested; failed: {sorted(failed) or 'none'}")
    sys.exit(0 if n_ok == len(designs) else 5)


if __name__ == "__main__":
    main()
