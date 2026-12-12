"""Fine-tune BAAI/bge-m3 for 510(k) predicate retrieval on the fdasearch v2 bundle: train on train, choose on dev, test once.

Isolated runner: reads the v2 parquet bundle, writes only under --out, never touches fdasearch/scripts or the bucket
(vm/startup.sh uploads --out/package when every stage has passed). Stages run in order and each writes
out/state/<stage>.json when it completes, so a restarted machine resumes where it stopped.

  data          load corpus/queries, check the evaluation contract and the split windows (no GPU)
  tfidf         TF-IDF exactly as run_baselines.py; GATE: dev numbers must equal the published v2 reference to 1e-4;
                mines TF-IDF hard negatives for every train query
  zeroshot_dev  bge-m3 as published (512 tokens, no prompt); GATE: dev numbers within --gate-tol of the v2 reference
  smoke         a few optimizer steps on the longest training rows: picks the largest GradCache mini-batch that fits,
                then save -> reload -> encode; measures seconds per step for the time budget
  train:<cfg>   one run per training-data config, a checkpoint per epoch (dev and test never enter training)
  deveval:<cfg> every checkpoint scored on the full dev split
  select        pre-registered rule: highest dev primary Hit@10 (ties: dev Recall@10) over all checkpoints, then the
                search length (512 or 1024 tokens) by the same rule on dev
  test          the selected model on the test split, once, with zero-shot bge-m3 and TF-IDF scored the same way
  package       model in sentence-transformers layout + results files, ready for upload

Training-data configs (anchor = query text, positive = earlier predicate's text, 1 TF-IDF hard negative per row):
  primary  one row per train subject with a primary predicate (as the existing bge-base-primary-1ep model)
  allgold  one row per (train subject, in-corpus cited predicate)
"""
import argparse, gc, glob, json, math, os, random, shutil, sys, time, traceback

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import evallib as E

EXIT_GATE = 3        # an integrity gate failed: nothing was trained
EXIT_BUDGET = 4      # the projected time does not fit the budget

REF_ZS = "emb:BAAI/bge-m3"
GATE_KEYS = ["recall10", "hit1", "hit10", "mrr", "prim_hit10"]


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


class Run:
    def __init__(self, a):
        self.a = a
        self.out = a.out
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
        corpus, queries = self.load()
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
        t = time.time()
        tv, D, DT = self.tfidf()
        log(f"tfidf fit {D.shape} in {time.time()-t:.0f}s")
        dev = self.split("dev")
        Q = tv.transform(dev["query"].tolist())
        fn = lambda qi: (Q[qi] @ DT).toarray().ravel()
        info = {}
        for pc in (False, True):
            df, top, s = self.eval_and_record(fn, dev, "tfidf", pc=pc)
            if not pc:
                np.save(os.path.join(self.out, "top", "tfidf.dev.npy"), top)
            if not self.a.limit_eval:
                ok, d = self.compare_ref(s, "tfidf" + ("+pc" if pc else ""), "dev", tol=1e-4)
                info["gate" + ("_pc" if pc else "")] = d
                if not ok and not self.a.skip_gates:
                    log("GATE FAILED: TF-IDF does not reproduce the published v2 numbers; the data pipeline differs")
                    sys.exit(EXIT_GATE)
        # hard negatives for every train subject: TF-IDF ranks neg_skip+1 .. neg_pool among its candidates,
        # never a device the subject cites (positives, all extracted predicates, references), never itself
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
                # likely false negatives: same text or same device name as one of the subject's predicates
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

    # ------------------------------------------------------------------ embedding
    def device(self):
        import torch
        return "cuda" if torch.cuda.is_available() and not self.a.cpu else "cpu"

    def load_model(self, path, max_len):
        from sentence_transformers import SentenceTransformer
        m = SentenceTransformer(path, device=self.device())
        m.max_seq_length = max_len
        return m

    def free(self):
        """Callers `del` their own references first; this collects them and returns cached GPU memory."""
        import torch
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def encode(self, model, texts, tag, what):
        """Embeddings cached on disk under out/emb/<tag>.<what>.npy (rows in the order given)."""
        p = os.path.join(self.out, "emb", f"{tag}.{what}.npy")
        if os.path.exists(p):
            v = np.load(p)
            if len(v) == len(texts):
                return v
        t = time.time(); parts = []
        step = 8192
        for i in range(0, len(texts), step):
            parts.append(model.encode(texts[i:i + step], batch_size=self.a.encode_batch, normalize_embeddings=True,
                                      convert_to_numpy=True, show_progress_bar=False).astype(np.float32))
            log(f"    {tag}.{what}: {min(i+step, len(texts))}/{len(texts)} ({time.time()-t:.0f}s)")
        v = np.concatenate(parts)
        assert np.isfinite(v).all(), f"non-finite embeddings for {tag}.{what}"
        np.save(p + ".tmp.npy", v); os.replace(p + ".tmp.npy", p)
        return v

    def dense_eval(self, model_path, tag, method, split, max_len, pc_too=True):
        corpus, _ = self.load()
        q = self.split(split)
        m = self.load_model(model_path, max_len)
        Dm = self.encode(m, corpus.text.tolist(), tag, "corpus")
        Qm = self.encode(m, q["query"].tolist(), tag, split + (f"_lim{self.a.limit_eval}" if self.a.limit_eval else ""))
        del m; self.free()
        fn = lambda qi: Qm[qi] @ Dm.T
        out = {}
        for pc in ([False, True] if pc_too else [False]):
            df, top, s = self.eval_and_record(fn, q, method, pc=pc)
            out["pc" if pc else "plain"] = (df, top, s)
        return out

    def stage_zeroshot_dev(self):
        res = self.dense_eval(self.a.base_model, f"zs_L{self.a.max_len}", REF_ZS, "dev", self.a.max_len)
        np.save(os.path.join(self.out, "top", "zs.dev.npy"), res["plain"][1])
        info = {}
        if not self.a.limit_eval:
            for key, ref_m in (("plain", REF_ZS), ("pc", REF_ZS + "+pc")):
                ok, d = self.compare_ref(res[key][2], ref_m, "dev", tol=self.a.gate_tol)
                info["gate_" + key] = d
                if not ok and not self.a.skip_gates:
                    log(f"GATE FAILED: zero-shot {self.a.base_model} does not reproduce the published dev numbers "
                        f"within {self.a.gate_tol}; model loading, pooling, length or the eval pipeline differ")
                    sys.exit(EXIT_GATE)
        return info

    # ------------------------------------------------------------------ training data
    def train_rows(self, cfg):
        corpus, queries = self.load()
        pool = json.load(open(os.path.join(self.out, "hardneg_pool.json")))
        text = corpus.text.tolist(); ks = corpus.k.tolist(); kidx = {k: i for i, k in enumerate(ks)}
        date = corpus.date.tolist()
        tr = queries[queries.split == "train"]
        rng = random.Random(self.a.seed)
        rows = []
        for r in tr.itertuples():
            if cfg == "primary":
                targets = [r.primary] if isinstance(r.primary, str) else []
            elif cfg == "allgold":
                targets = list(r.positives)
            else:
                raise SystemExit(f"unknown config {cfg}")
            if not targets:
                continue
            negs = list(pool[r.k]); rng.shuffle(negs)
            assert negs, f"empty hard-negative pool for {r.k}"
            for j, p in enumerate(targets):
                row = {"anchor": r.query, "positive": text[kidx[p]]}
                for h in range(self.a.hard_negs):
                    n = negs[(j * self.a.hard_negs + h) % len(negs)]
                    # leakage guards: every training document predates the subject, negatives are not cited by it
                    assert date[n] < r.date and ks[n] not in r.cited and ks[n] != r.k
                    row[f"negative_{h+1}" if self.a.hard_negs > 1 else "negative"] = text[n]
                assert date[kidx[p]] < r.date
                rows.append(row)
        assert tr.date.max() < queries[queries.split == "dev"].date.min()
        rng.shuffle(rows)
        if self.a.limit_train:
            rows = rows[: self.a.limit_train]
        return rows

    def make_trainer(self, model, rows, out_dir, epochs, mini_batch, max_steps=-1, log_file=None):
        import torch
        from datasets import Dataset
        from sentence_transformers import SentenceTransformerTrainer, SentenceTransformerTrainingArguments, losses
        from sentence_transformers.training_args import BatchSamplers
        from transformers import TrainerCallback
        ds = Dataset.from_dict({c: [r[c] for r in rows] for c in rows[0]})
        steps = math.ceil(len(rows) / self.a.batch) * epochs if max_steps < 0 else max_steps
        gpu = self.device() == "cuda"
        args = SentenceTransformerTrainingArguments(
            output_dir=out_dir, num_train_epochs=epochs, max_steps=max_steps, per_device_train_batch_size=self.a.batch,
            learning_rate=self.a.lr, warmup_steps=int(math.ceil(self.a.warmup * steps)), weight_decay=self.a.wd,
            lr_scheduler_type="linear", bf16=gpu and torch.cuda.is_bf16_supported(), batch_sampler=BatchSamplers.NO_DUPLICATES,
            save_strategy="epoch" if max_steps < 0 else "no", save_only_model=True, eval_strategy="no",
            logging_steps=10, logging_first_step=True, report_to="none", seed=self.a.seed, data_seed=self.a.seed,
            dataloader_num_workers=0, disable_tqdm=True, use_cpu=not gpu)
        loss = losses.CachedMultipleNegativesRankingLoss(model, scale=self.a.scale, mini_batch_size=mini_batch)

        class Logger(TrainerCallback):
            def on_log(cb, args, state, control, logs=None, **kw):
                rec = {"step": state.global_step, "max_steps": state.max_steps, "epoch": round(state.epoch or 0, 3),
                       "hours": self.hours(), **(logs or {})}
                if gpu:
                    rec["gpu_peak_gb"] = round(torch.cuda.max_memory_allocated() / 2**30, 2)
                log("   ", json.dumps(rec))
                if log_file:
                    open(log_file, "a").write(json.dumps(rec) + "\n")

        return SentenceTransformerTrainer(model=model, args=args, train_dataset=ds, loss=loss, callbacks=[Logger()])

    def stage_smoke(self):
        """Largest GradCache mini-batch that fits on the longest rows, then save -> reload -> encode."""
        import torch
        rows = self.train_rows("primary")
        rows = sorted(rows, key=lambda r: -sum(len(v) for v in r.values()))[: 2 * self.a.batch]
        gpu = self.device() == "cuda"
        total = torch.cuda.get_device_properties(0).total_memory if gpu else 0
        chosen, timing = None, None
        for mb in ([self.a.mini_batch] if self.a.mini_batch else [32, 16, 8, 4]):
            d = os.path.join(self.out, "smoke"); shutil.rmtree(d, ignore_errors=True)
            model = self.load_model(self.a.base_model, self.a.max_len)
            if gpu:
                torch.cuda.reset_peak_memory_stats()
            try:
                tr = self.make_trainer(model, rows, d, 1, mb, max_steps=3)
                t = time.time(); tr.train(); dt = (time.time() - t) / 3
                peak = torch.cuda.max_memory_allocated() if gpu else 0
                log(f"  mini-batch {mb}: {dt:.2f}s/step (worst-case lengths), peak {peak/2**30:.1f} GiB of {total/2**30:.1f}")
                if not gpu or peak < 0.85 * total:
                    chosen, timing = mb, dt
                    break
            except torch.cuda.OutOfMemoryError:
                log(f"  mini-batch {mb}: out of memory")
            finally:
                model = tr = None; self.free()
        if chosen is None:
            log("no mini-batch size fits"); sys.exit(EXIT_GATE)
        # save -> reload -> encode round trip
        model = self.load_model(self.a.base_model, self.a.max_len)
        tr = self.make_trainer(model, rows[: self.a.batch], os.path.join(self.out, "smoke"), 1, chosen, max_steps=1)
        tr.train()
        p = os.path.join(self.out, "smoke", "saved"); model.save(p)
        v1 = model.encode(rows[0]["anchor"], normalize_embeddings=True)
        del tr, model; self.free()
        m2 = self.load_model(p, self.a.max_len)
        v2 = m2.encode(rows[0]["anchor"], normalize_embeddings=True)
        cos = float(np.dot(v1, v2))
        log(f"  save/reload cosine {cos:.6f}, dim {len(v2)}")
        assert cos > 0.999 and np.isfinite(v2).all()
        del m2; self.free(); shutil.rmtree(os.path.join(self.out, "smoke"), ignore_errors=True)
        return {"mini_batch": chosen, "sec_per_step_worst": timing, "dim": int(len(v2)), "reload_cos": cos}

    def stage_train(self, cfg):
        import torch
        from transformers import set_seed
        rows = self.train_rows(cfg)
        steps = math.ceil(len(rows) / self.a.batch) * self.a.epochs
        spw = self.info("smoke")["sec_per_step_worst"]
        prior = [self.info(f"train:{c}") for c in self.a.configs.split(",") if self.done(f"train:{c}") and "sec_per_step" in self.info(f"train:{c}")]
        sps = prior[0]["sec_per_step"] if prior else spw
        eval_h = self.a.est_eval_min * (self.a.epochs + 3) / 60
        need = steps * sps / 3600 + eval_h
        log(f"train:{cfg} {len(rows)} rows, {steps} steps; projected {need:.1f} h incl. evals ({sps:.2f} s/step); "
            f"elapsed {self.hours():.1f} h of {self.a.budget_hours} h")
        if self.hours() + need > self.a.budget_hours:
            log(f"  skipping {cfg}: would exceed the time budget")
            return {"skipped": True, "projected_h": need}
        d = os.path.join(self.out, "ckpt", cfg); shutil.rmtree(d, ignore_errors=True)  # restart cleanly if interrupted
        for f in glob.glob(os.path.join(self.out, "emb", f"{cfg}_e*")):  # embeddings of any earlier weights are stale
            os.remove(f)
        set_seed(self.a.seed)
        model = self.load_model(self.a.base_model, self.a.max_len)
        tr = self.make_trainer(model, rows, d, self.a.epochs, self.info("smoke")["mini_batch"],
                               log_file=os.path.join(self.out, "logs", f"train_{cfg}.jsonl"))
        t = time.time(); res = tr.train(); dt = time.time() - t
        ckpts = sorted(glob.glob(os.path.join(d, "checkpoint-*")), key=lambda p: int(p.rsplit("-", 1)[1]))
        epochs = [round(json.load(open(os.path.join(c, "trainer_state.json")))["epoch"]) for c in ckpts]
        del tr, model; self.free()
        assert len(ckpts) == self.a.epochs, f"expected {self.a.epochs} checkpoints, found {ckpts}"
        return {"rows": len(rows), "steps": steps, "train_seconds": round(dt), "sec_per_step": dt / max(1, steps),
                "train_loss": res.training_loss, "checkpoints": dict(zip(map(str, epochs), ckpts))}

    def ckpt_method(self, cfg, ep):
        return f"emb:models/bge-m3-ft-{cfg}/epoch-{ep}"

    def stage_deveval(self, cfg):
        ti = self.info(f"train:{cfg}")
        if ti.get("skipped"):
            return {"skipped": True}
        out = {}
        for ep, path in sorted(ti["checkpoints"].items(), key=lambda x: int(x[0])):
            res = self.dense_eval(path, f"{cfg}_e{ep}_L{self.a.max_len}", self.ckpt_method(cfg, ep), "dev",
                                  self.a.max_len, pc_too=False)
            s = res["plain"][2].iloc[0]
            out[ep] = {"prim_hit10": float(s.prim_hit10), "recall10": float(s.recall10), "path": path}
        return out

    def stage_select(self):
        cands = []
        for cfg in self.a.configs.split(","):
            if self.done(f"deveval:{cfg}") and not self.info(f"deveval:{cfg}").get("skipped"):
                for ep, v in self.info(f"deveval:{cfg}").items():
                    if ep.isdigit():
                        cands.append(dict(cfg=cfg, epoch=int(ep), **v))
        if not cands:
            log("no trained checkpoint to select from"); sys.exit(EXIT_BUDGET)
        cands.sort(key=lambda c: (-c["prim_hit10"], -c["recall10"], c["epoch"]))
        best = cands[0]
        log("dev selection (primary Hit@10, Recall@10):", [(c["cfg"], c["epoch"], round(c["prim_hit10"], 4), round(c["recall10"], 4)) for c in cands])
        # search length, chosen on dev by the same rule (ties keep the training length)
        lens = {self.a.max_len: (best["prim_hit10"], best["recall10"])}
        for L in [int(x) for x in self.a.eval_lens.split(",") if x and int(x) != self.a.max_len]:
            res = self.dense_eval(best["path"], f"{best['cfg']}_e{best['epoch']}_L{L}",
                                  self.ckpt_method(best["cfg"], best["epoch"]) + f"@{L}", "dev", L, pc_too=False)
            s = res["plain"][2].iloc[0]; lens[L] = (float(s.prim_hit10), float(s.recall10))
        L = sorted(lens, key=lambda x: (-lens[x][0], -lens[x][1], x != self.a.max_len, x))[0]
        sel = dict(best, max_len=L, dev_by_length={str(k): v for k, v in lens.items()},
                   rule="max dev primary Hit@10, then dev Recall@10, then fewer epochs; length by the same rule",
                   candidates=cands)
        log("selected", {k: sel[k] for k in ("cfg", "epoch", "max_len", "prim_hit10", "recall10")})
        # dev rows of the selected model under its final name, plus fusion with TF-IDF (all on dev)
        tag = f"{best['cfg']}_e{best['epoch']}_L{L}"
        res = self.dense_eval(best["path"], tag, "emb:models/bge-m3-ft", "dev", L)
        np.save(os.path.join(self.out, "top", "ft.dev.npy"), res["plain"][1])
        dev = self.split("dev")
        tops = {n: np.load(os.path.join(self.out, "top", f"{n}.dev.npy")) for n in ("tfidf", "zs", "ft")}
        self.eval_and_record(E.rrf_scores_fn([tops["tfidf"], tops["ft"]], len(self.corpus)), dev, "rrf:tfidf|emb_models__bge-m3-ft")
        self.eval_and_record(E.rrf_scores_fn([tops["tfidf"], tops["zs"]], len(self.corpus)), dev, "rrf:tfidf|emb_BAAI__bge-m3")
        json.dump(sel, open(os.path.join(self.out, "selection.json"), "w"), indent=1)
        return sel

    # ------------------------------------------------------------------ test (once)
    def stage_test(self):
        sel = json.load(open(os.path.join(self.out, "selection.json")))
        corpus, _ = self.load()
        test = self.split("test")
        info = {}
        log("TEST split, selected model:", sel["cfg"], "epoch", sel["epoch"], "length", sel["max_len"])
        res = self.dense_eval(sel["path"], f"{sel['cfg']}_e{sel['epoch']}_L{sel['max_len']}", "emb:models/bge-m3-ft", "test", sel["max_len"])
        top_ft = res["plain"][1]
        zs = self.dense_eval(self.a.base_model, f"zs_L{self.a.max_len}", REF_ZS, "test", self.a.max_len)
        top_zs = zs["plain"][1]
        tv, D, DT = self.tfidf()
        Q = tv.transform(test["query"].tolist())
        tf = {}
        for pc in (False, True):
            tf[pc] = self.eval_and_record(lambda qi: (Q[qi] @ DT).toarray().ravel(), test, "tfidf", pc=pc)
        top_tf = tf[False][1]
        self.eval_and_record(E.rrf_scores_fn([top_tf, top_ft], len(corpus)), test, "rrf:tfidf|emb_models__bge-m3-ft")
        self.eval_and_record(E.rrf_scores_fn([top_tf, top_zs], len(corpus)), test, "rrf:tfidf|emb_BAAI__bge-m3")
        if not self.a.limit_eval:  # parity of the untuned methods with the published test numbers (recorded, not a gate)
            for s, m in ((tf[False][2], "tfidf"), (tf[True][2], "tfidf+pc"), (zs["plain"][2], REF_ZS), (zs["pc"][2], REF_ZS + "+pc")):
                ok, d = self.compare_ref(s, m, "test", tol=1e-4 if m.startswith("tfidf") else self.a.gate_tol)
                info[f"parity:{m}"] = {"ok": ok, "diff": d}
        return info

    # ------------------------------------------------------------------ package
    def stage_package(self):
        from sentence_transformers import SentenceTransformer
        sel = json.load(open(os.path.join(self.out, "selection.json")))
        pkg = os.path.join(self.out, "package"); shutil.rmtree(pkg, ignore_errors=True)
        mdir = os.path.join(pkg, "model"); rdir = os.path.join(pkg, "results"); sub = os.path.join(rdir, "bge_m3_ft")
        os.makedirs(sub, exist_ok=True)
        m = self.load_model(sel["path"], sel["max_len"]); m.save(mdir); del m; self.free()
        # integrity: the packaged model reproduces the cached dev query embeddings
        dev = self.split("dev")
        m2 = SentenceTransformer(mdir, device=self.device())
        assert m2.max_seq_length == sel["max_len"]
        v = m2.encode(dev["query"].tolist()[:32], normalize_embeddings=True, batch_size=self.a.encode_batch)
        cached = np.load(os.path.join(self.out, "emb", f"{sel['cfg']}_e{sel['epoch']}_L{sel['max_len']}.dev" +
                                      (f"_lim{self.a.limit_eval}" if self.a.limit_eval else "") + ".npy"))[:32]
        cos = float((v * cached).sum(1).min()); del m2; self.free()
        log(f"packaged model vs cached dev embeddings: min cosine {cos:.6f}")
        assert cos > 0.999
        train_cfg = {"model": self.a.base_model, "selected": {k: sel[k] for k in ("cfg", "epoch", "max_len", "prim_hit10", "recall10")},
                     "selection_rule": sel["rule"], "args": vars(self.a), "train": {c: self.info(f"train:{c}") for c in self.a.configs.split(",") if self.done(f"train:{c}")},
                     "smoke": self.info("smoke"), "dataset": "fdasearch v2 (gs://.../v2/, built 2026-11-21)"}
        for f in (os.path.join(mdir, "train_config.json"), os.path.join(sub, "train_config.json")):
            json.dump(train_cfg, open(f, "w"), indent=1, default=str)
        # results in the existing ft_bge.json layout, dev and test
        for split in ("dev", "test"):
            for name, method in (("ft_bge_m3", "emb:models/bge-m3-ft"), ("zeroshot_bge_m3", REF_ZS)):
                df = self.per_query(method, split)
                fn = f"{name}.json" if split == "dev" else f"{name}_test.json"
                json.dump(E.results_json(df, split), open(os.path.join(rdir, fn), "w"), indent=2)
        m = self.metrics(); m.to_csv(os.path.join(sub, "metrics.csv"), index=False)
        for f in ["selection.json", "hardneg_pool.json"]:
            shutil.copy(os.path.join(self.out, f), sub)
        shutil.copytree(os.path.join(self.out, "logs"), os.path.join(sub, "logs"))
        shutil.copytree(os.path.join(self.out, "state"), os.path.join(sub, "state"))
        os.makedirs(os.path.join(sub, "ranks"))
        for f in glob.glob(os.path.join(self.out, "ranks", "*.json")):
            shutil.copy(f, os.path.join(sub, "ranks"))
        open(os.path.join(sub, "REPORT.md"), "w").write(self.report(sel))
        return {"files": sorted(os.path.relpath(p, pkg) for p in glob.glob(os.path.join(pkg, "**"), recursive=True) if os.path.isfile(p))}

    def per_query(self, method, split):
        """Per-query metrics of one method on one split, recomputed from its rank dump (same formulas as evaluate)."""
        q = self.split(split)
        rd = json.load(open(os.path.join(self.out, "ranks", f"{E.safe_name(method)}.{split}.json")))
        rows = []
        for r in q.itertuples():
            d = rd[r.k]; pr = d["pos"]; prim = d["primary"]
            rows.append(dict(k=r.k, split=split, n_pos=len(pr), recall10=sum(x <= 10 for x in pr) / len(pr),
                             recall50=sum(x <= 50 for x in pr) / len(pr), hit1=float(pr[0] <= 1), hit10=float(pr[0] <= 10),
                             hit100=float(pr[0] <= 100), mrr=1.0 / pr[0],
                             prim_hit1=None if prim is None else float(prim <= 1),
                             prim_hit10=None if prim is None else float(prim <= 10),
                             prim_mrr=None if prim is None else 1.0 / prim))
        return pd.DataFrame(rows)

    def report(self, sel):
        self.load()
        m = self.metrics(); ref = pd.read_csv(self.a.ref_metrics)
        lines = ["# Fine-tuned BAAI/bge-m3 on the fdasearch v2 bundle", "",
                 f"Selected on dev: config `{sel['cfg']}`, epoch {sel['epoch']} of {self.a.epochs}, search length {sel['max_len']} tokens "
                 f"(rule: {sel['rule']}). The test split was scored once, after selection. Numbers are percentages with bootstrap 95% CIs.", "",
                 "Training: train split only (decision dates 2010-2023); anchor = query text, positive = the earlier predicate's text, "
                 f"{self.a.hard_negs} TF-IDF hard negative per row (ranks {self.a.neg_skip+1}-{self.a.neg_pool} among the subject's "
                 "candidates, never a device it cites); CachedMultipleNegativesRankingLoss (scale "
                 f"{self.a.scale}), batch {self.a.batch}, lr {self.a.lr}, warmup {self.a.warmup}, weight decay {self.a.wd}, "
                 f"{self.a.max_len} tokens, bf16, no-duplicates batches, seed {self.a.seed}.", ""]
        lines += ["## Dev selection", "", "| config | epoch | dev primary Hit@10 | dev Recall@10 |", "|---|---|---|---|"]
        for c in sel["candidates"]:
            lines.append(f"| {c['cfg']} | {c['epoch']} | {100*c['prim_hit10']:.1f} | {100*c['recall10']:.1f} |")
        lines += ["", "Search length on dev (primary Hit@10, Recall@10): " +
                  ", ".join(f"{k}: {100*v[0]:.1f} / {100*v[1]:.1f}" for k, v in sel["dev_by_length"].items()), ""]
        lines += E.report_tables(m, "test") + E.report_tables(m, "dev")
        lines += ["## Published v2 reference (test split), for comparison", ""]
        lines += E.report_tables(ref[ref.method.isin(["tfidf", "rrf:tfidf|gemini_gemini-embedding-001", "gemini:gemini-embedding-001",
                                                      "emb:BAAI/bge-m3", "rrf:tfidf|emb_BAAI__bge-m3", "ollama:embeddinggemma"])], "test")
        pq = {n: self.per_query(meth, "test") for n, meth in
              (("tfidf", "tfidf"), ("bge-m3 zero-shot", REF_ZS), ("bge-m3 fine-tuned", "emb:models/bge-m3-ft"),
               ("rrf tfidf + fine-tuned", "rrf:tfidf|emb_models__bge-m3-ft"))}
        lines += E.breakdown_tables(pq, self.queries, "test")
        return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True, help="directory with corpus.parquet and queries.parquet (v2 bundle)")
    ap.add_argument("--ref-metrics", required=True, help="v2 reference_results/metrics.csv (integrity gates)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--base-model", default="BAAI/bge-m3")
    ap.add_argument("--configs", default="primary,allgold")
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--mini-batch", type=int, default=0, help="GradCache mini-batch; 0 = largest that fits (smoke stage)")
    ap.add_argument("--lr", type=float, default=1e-5)
    ap.add_argument("--warmup", type=float, default=0.1)
    ap.add_argument("--wd", type=float, default=0.01)
    ap.add_argument("--scale", type=float, default=20.0)
    ap.add_argument("--max-len", type=int, default=512)
    ap.add_argument("--eval-lens", default="512,1024")
    ap.add_argument("--hard-negs", type=int, default=1)
    ap.add_argument("--neg-skip", type=int, default=5)
    ap.add_argument("--neg-pool", type=int, default=30)
    ap.add_argument("--seed", type=int, default=4705)
    ap.add_argument("--encode-batch", type=int, default=64)
    ap.add_argument("--gate-tol", type=float, default=0.01, help="zero-shot dev gate: max |difference| to the reference")
    ap.add_argument("--budget-hours", type=float, default=12.0, help="skip a training config that would not finish by then")
    ap.add_argument("--est-eval-min", type=float, default=12.0, help="estimated minutes per full dev evaluation")
    ap.add_argument("--stages", default="all")
    ap.add_argument("--cpu", action="store_true")
    ap.add_argument("--require-gpu", action="store_true", help="exit at once unless CUDA is available (VM runs)")
    ap.add_argument("--limit-train", type=int, default=0, help="tests only")
    ap.add_argument("--limit-eval", type=int, default=0, help="tests only: subsample dev/test queries (disables gates)")
    ap.add_argument("--skip-gates", action="store_true", help="tests only")
    a = ap.parse_args()
    if a.require_gpu:
        import torch
        if not torch.cuda.is_available():
            log("CUDA is not available"); sys.exit(EXIT_GATE)
        log("GPU:", torch.cuda.get_device_name(0), f"{torch.cuda.get_device_properties(0).total_memory/2**30:.1f} GiB,",
            "torch", torch.__version__, "cuda", torch.version.cuda, "bf16", torch.cuda.is_bf16_supported())
    run = Run(a)
    cfgs = a.configs.split(",")
    # train and evaluate config by config, so a later config can be dropped for time without losing the earlier one
    order = ["data", "tfidf", "zeroshot_dev", "smoke"] + sum([[f"train:{c}", f"deveval:{c}"] for c in cfgs], []) + ["select", "test", "package"]
    want = order if a.stages == "all" else a.stages.split(",")
    for st in order:
        if st not in want:
            continue
        if run.done(st):
            log(f"== {st}: done earlier, skipping"); continue
        log(f"== {st} (elapsed {run.hours():.2f} h)")
        fn = st.split(":")
        info = getattr(run, "stage_" + fn[0])(*fn[1:])
        run.mark(st, info)
    log("ALL REQUESTED STAGES DONE", f"{run.hours():.2f} h")


if __name__ == "__main__":
    main()
