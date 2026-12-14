"""Contrastive training shared by the three designs: rows, batching, false-negative masking, GradCache, schedule.

One row = (train subject, one of its in-corpus predicates, k TF-IDF hard negatives). A batch of B rows gives B queries and
B*(1+k) documents; each query is scored against every document in the batch (in-batch + hard negatives), and the loss is
the design's own (InfoNCE on its score(s), plus FLOPS regularisation for SPLADE).

False negatives are masked, not just avoided: for query i, a document column is removed from its negatives when it is a
device the subject cites (any positive, extracted predicate or reference), or the same text as its positive. This matters
here because many subjects share predicates; without the mask a batch often teaches the model that a true predicate is
wrong.

GradCache (Gao et al. 2021): representations of the whole batch are computed without a graph, the loss and its gradient
with respect to the representations are computed on the full batch, then each mini-batch is re-encoded with a graph and
back-propagated with those cached gradients. The result equals full-batch training (tests/test_train.py checks this),
with the memory of one mini-batch. Random state is replayed per mini-batch so dropout is identical in both passes.
"""
import json, math, os, random, time

import numpy as np
import torch
import torch.nn.functional as F

from designs import autocast


# ---------------------------------------------------------------------------------------------------------- rows
def build_rows(corpus, queries, pool, hard_negs, seed, limit=0):
    """All (train subject, in-corpus positive) pairs with hard negatives from the TF-IDF pool. Leakage guards asserted."""
    kidx = {k: i for i, k in enumerate(corpus.k)}
    date = corpus.date.tolist(); ks = corpus.k.tolist()
    rng = random.Random(seed)
    tr = queries[queries.split == "train"]
    rows = []
    for r in tr.itertuples():
        negs = list(pool[r.k]); rng.shuffle(negs)
        assert negs, f"empty hard-negative pool for {r.k}"
        cited = frozenset(kidx[c] for c in r.cited if c in kidx)
        for j, p in enumerate(r.positives):
            pi = kidx[p]
            assert date[pi] < r.date, "a positive does not predate its subject"
            nn_ = [negs[(j * hard_negs + h) % len(negs)] for h in range(hard_negs)]
            for n in nn_:
                assert date[n] < r.date and ks[n] not in r.cited and ks[n] != r.k, "hard negative leaks"
            rows.append({"qk": r.k, "query": r.query, "pos": pi, "negs": nn_, "cited": cited,
                         "primary": r.primary == p})
    dev_min = queries[queries.split == "dev"].date.min()
    assert tr.date.max() < dev_min, "train window overlaps dev"
    rng.shuffle(rows)
    return rows[:limit] if limit else rows


def make_batches(rows, batch, seed, epoch):
    """Shuffled batches in which no subject and no positive document appears twice (a row that would collide is held
    back to the front of the next batch, as sentence-transformers' NO_DUPLICATES sampler does). A document that is
    also another row's negative is harmless: batch_tensors masks every document the subject cites.
    Returns (batches, n_rows_dropped); only rows left in a final batch of size 1 are dropped."""
    from collections import deque
    order = list(range(len(rows))); random.Random(seed * 1000 + epoch).shuffle(order)
    pending, batches = deque(order), []
    while pending:
        cur, qs, ps, held = [], set(), set(), []
        while pending and len(cur) < batch:
            i = pending.popleft(); r = rows[i]
            if r["qk"] in qs or r["pos"] in ps:
                held.append(i); continue
            cur.append(i); qs.add(r["qk"]); ps.add(r["pos"])
        pending.extendleft(reversed(held))
        batches.append(cur)
    keep = [b for b in batches if len(b) >= 2]
    used = [i for b in keep for i in b]
    assert len(used) == len(set(used))
    return keep, len(rows) - len(used)


def batch_tensors(rows, idx, corpus_text):
    """Query texts, document texts (positives first, then negatives), target and false-negative mask for one batch."""
    rs = [rows[i] for i in idx]
    B = len(rs); h = len(rs[0]["negs"])
    doc_ids = [r["pos"] for r in rs] + [n for r in rs for n in r["negs"]]
    q_texts = [r["query"] for r in rs]; d_texts = [corpus_text[j] for j in doc_ids]
    target = torch.arange(B)
    mask = torch.zeros(B, len(doc_ids), dtype=torch.bool)
    for i, r in enumerate(rs):
        ptext = corpus_text[r["pos"]]
        for j, dj in enumerate(doc_ids):
            if j != i and (dj in r["cited"] or dj == r["pos"] or d_texts[j] == ptext):
                mask[i, j] = True
    assert not mask[torch.arange(B), target].any()
    return q_texts, d_texts, target, mask


# ---------------------------------------------------------------------------------------------------------- GradCache
class RandState:
    """CPU and CUDA random state at one point, to replay dropout exactly in the second GradCache pass."""
    def __init__(self, device):
        self.cpu = torch.get_rng_state()
        self.cuda = torch.cuda.get_rng_state(device) if str(device).startswith("cuda") else None
        self.device = device

    def restore(self):
        torch.set_rng_state(self.cpu)
        if self.cuda is not None:
            torch.cuda.set_rng_state(self.cuda, self.device)


def _cat(parts):
    """Concatenate per-mini-batch representation dicts; 3-d tensors (token vectors) and 2-d bool masks are padded on
    dim 1 to the longest mini-batch."""
    out = {}
    for k in parts[0]:
        ts = [p[k] for p in parts]
        if ts[0].dim() >= 2 and (ts[0].dim() == 3 or ts[0].dtype == torch.bool):
            L = max(t.shape[1] for t in ts)
            ts = [F.pad(t, (0, 0, 0, L - t.shape[1]) if t.dim() == 3 else (0, L - t.shape[1])) for t in ts]
        out[k] = torch.cat(ts)
    return out


def gradcache_step(model, q_texts, d_texts, target, mask, mini, device, progress):
    """One optimisation step's gradients (accumulated into .grad); returns the loss and the design's logs."""
    sides = (("query", q_texts), ("doc", d_texts))
    feats, states, reps = {}, {}, {}
    # pass 1: representations without a graph
    for side, texts in sides:
        feats[side], states[side], parts = [], [], []
        for lo in range(0, len(texts), mini):
            f = {k: v.to(device) for k, v in model.tokenize(texts[lo:lo + mini], side).items()}
            states[side].append(RandState(device)); feats[side].append(f)
            with torch.no_grad(), autocast(device):
                parts.append({k: v.detach() for k, v in model.forward(f, side).items()})
        reps[side] = _cat(parts)
    leaves = {s: {k: (v.float().requires_grad_() if v.is_floating_point() else v) for k, v in reps[s].items()} for s in reps}
    loss, logs = model.train_loss(leaves["query"], leaves["doc"], target.to(device), mask.to(device), progress)
    loss.backward()
    # pass 2: re-encode each mini-batch with a graph and push the cached representation gradients through it
    for side, _ in sides:
        lo = 0
        for f, st in zip(feats[side], states[side]):
            st.restore()
            with autocast(device):
                r = model.forward(f, side)
            n = f["input_ids"].shape[0]
            ts, gs = [], []
            for k, v in r.items():
                g = leaves[side][k].grad
                if g is None or not v.is_floating_point():
                    continue
                g = g[lo:lo + n]
                if v.dim() == 3:
                    g = g[:, : v.shape[1]]
                ts.append(v.float()); gs.append(g)
            torch.autograd.backward(ts, gs)
            lo += n
    return float(loss), logs


def direct_step(model, q_texts, d_texts, target, mask, device, progress):
    """Full-batch reference (no GradCache); used by the tests."""
    with autocast(device):
        q = model.forward({k: v.to(device) for k, v in model.tokenize(q_texts, "query").items()}, "query")
        d = model.forward({k: v.to(device) for k, v in model.tokenize(d_texts, "doc").items()}, "doc")
    q = {k: v.float() if v.is_floating_point() else v for k, v in q.items()}
    d = {k: v.float() if v.is_floating_point() else v for k, v in d.items()}
    loss, logs = model.train_loss(q, d, target.to(device), mask.to(device), progress)
    loss.backward()
    return float(loss), logs


# ---------------------------------------------------------------------------------------------------------- training
def param_groups(model, lr, head_lr, wd):
    """No weight decay on biases and norms; newly initialised heads (nomic_li's li head) get head_lr."""
    groups = {}
    for n, p in model.named_parameters():
        if not p.requires_grad:
            continue
        head = n.startswith("li.")
        decay = p.dim() >= 2            # matrices decay; biases and norm weights (1-d) do not
        key = (head, decay)
        groups.setdefault(key, []).append(p)
    return [{"params": ps, "lr": head_lr if h else lr, "weight_decay": wd if d else 0.0, "base_lr": head_lr if h else lr}
            for (h, d), ps in groups.items()]


def train(model, rows, corpus_text, *, epochs, batch, mini, lr, head_lr, wd, warmup, seed, device, out_dir,
          log_file=None, max_steps=0, on_epoch=None, clip=1.0):
    """Train for `epochs`, saving out_dir/epoch-<e> after each epoch. Returns per-epoch stats."""
    torch.manual_seed(seed); random.seed(seed); np.random.seed(seed)
    model.train()
    opt = torch.optim.AdamW(param_groups(model, lr, head_lr, wd), lr=lr, betas=(0.9, 0.999), eps=1e-8)
    per_epoch = []
    for e in range(1, epochs + 1):
        bs, dropped = make_batches(rows, batch, seed, e)
        assert dropped <= max(5, 0.01 * len(rows)), f"batching dropped {dropped} rows"
        per_epoch.append(bs)
    total = sum(len(b) for b in per_epoch) if not max_steps else max_steps
    warm = max(1, int(math.ceil(warmup * total)))
    step, t0, stats = 0, time.time(), []
    for e, batches in enumerate(per_epoch, 1):
        ep_loss, n = 0.0, 0
        for idx in batches:
            if max_steps and step >= max_steps:
                break
            f = (step + 1) / warm if step < warm else max(0.0, (total - step) / max(1, total - warm))
            for g in opt.param_groups:
                g["lr"] = g["base_lr"] * f
            q_texts, d_texts, target, mask = batch_tensors(rows, idx, corpus_text)
            while True:
                try:
                    loss, logs = gradcache_step(model, q_texts, d_texts, target, mask, mini, device, step / total)
                    break
                except torch.cuda.OutOfMemoryError:
                    # an unusually long batch: retry it with half the mini-batch (GradCache gradients do not depend on it)
                    opt.zero_grad(set_to_none=True); torch.cuda.empty_cache()
                    if mini == 1:
                        raise
                    mini = max(1, mini // 2)
                    print(f"    out of memory at step {step}: retrying with mini-batch {mini}", flush=True)
            gn = torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], clip)
            if not math.isfinite(loss) or not torch.isfinite(gn):
                raise FloatingPointError(f"non-finite loss {loss} or grad norm {gn} at step {step}")
            opt.step(); opt.zero_grad(set_to_none=True)
            step += 1; ep_loss += loss; n += 1
            if step % 10 == 0 or step == 1:
                rec = {"step": step, "of": total, "epoch": e, "loss": round(loss, 5), "lr": opt.param_groups[0]["lr"],
                       "grad_norm": round(float(gn), 4), "sec": round(time.time() - t0, 1), **{k: round(v, 4) for k, v in logs.items()}}
                if str(device).startswith("cuda"):
                    rec["gpu_peak_gb"] = round(torch.cuda.max_memory_allocated() / 2**30, 2)
                print("   ", json.dumps(rec), flush=True)
                if log_file:
                    open(log_file, "a").write(json.dumps(rec) + "\n")
        p = os.path.join(out_dir, f"epoch-{e}")
        model.eval(); model.save(p); model.train()
        stats.append({"epoch": e, "steps": n, "mean_loss": ep_loss / max(1, n), "path": p, "sec": round(time.time() - t0)})
        print("    epoch", e, "done", json.dumps(stats[-1]), flush=True)
        if on_epoch:
            on_epoch(e, p)
        if max_steps and step >= max_steps:
            break
    model.eval()
    return {"steps": step, "epochs": stats, "seconds": round(time.time() - t0), "final_mini_batch": mini}
