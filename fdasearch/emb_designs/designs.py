"""Three retrieval models for 510(k) predicate search, one interface (used by train_lib.py and runner.py).

Why these three (see README.md for the data analysis behind them): TF-IDF beats every off-the-shelf dense model on this
task because a 510(k) summary re-uses wording of its predicates (indications for use, device descriptions) and often
names them. A single pooled vector blurs those exact overlaps. Each design keeps a strong open embedding model and adds
a way to see token-level overlap:

  nomic_li  nomic-embed-text-v1.5 (Apache-2.0; open weights, code and data) + a late-interaction head: every token
            also gets a 128-d vector, and MaxSim (each query token matched to its best document token) is fused with
            the dense cosine. Trained jointly; the fusion weight is chosen on dev.
  splade    a learned sparse head: SPLADE (max over tokens of log(1 + ReLU(MLM logits))) on
            opensearch-neural-sparse-encoding-v2-distill (Apache-2.0). Interpretable term weights like TF-IDF, but
            learned for this task, with vocabulary expansion. Long texts are split into 512-token windows and max-pooled,
            which is exactly SPLADE's own pooling over the whole text.
  f2llm     F2LLM-v2-0.6B (Apache-2.0; weights, training data and code released), a Qwen3 decoder embedder with
            last-token pooling and a task instruction on the query side. The largest open model that fits a full
            fine-tune on one 24 GB L4.

Interface (per design class):
  tokenize(texts, side) -> dict of CPU tensors            side in {"query", "doc"}
  forward(feats, side)  -> dict of representation tensors (differentiable; first dim = batch)
  train_loss(q, d, target, mask, progress) -> (loss, logs)  q/d: concatenated reps of the whole batch
  encode(texts, side, batch) -> CPU representation for indexing (no grad)
  score_matrices(qrep, drep, n_docs) -> {mode: float32 [nq, n_docs]}   all modes the design can rank by
  save(path) / load(path)
"""
import json, math, os, shutil

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

DESIGNS = ("splade", "nomic_li", "f2llm")


def autocast(device):
    """bf16 autocast on CUDA (weights stay fp32), plain fp32 on CPU."""
    if device.startswith("cuda"):
        return torch.autocast("cuda", dtype=torch.bfloat16)
    return torch.autocast("cpu", enabled=False)


def _length_order(texts):
    return np.argsort([-len(t) for t in texts], kind="stable")


class Base(nn.Module):
    name = ""
    base_files = ()        # files copied from the base model directory into every saved checkpoint

    def __init__(self, path, max_len, device):
        super().__init__()
        self.path, self.max_len, self.device_str = path, max_len, device

    # ---- generic batched encoding (sorted by length to minimise padding, results returned in input order)
    @torch.no_grad()
    def _encode_batches(self, texts, side, batch, collect):
        was = self.training; self.eval()
        order = _length_order(texts); out = [None] * len(texts)
        for i in range(0, len(texts), batch):
            idx = order[i:i + batch]
            feats = self.tokenize([texts[j] for j in idx], side)
            feats = {k: v.to(self.device_str) for k, v in feats.items()}
            with autocast(self.device_str):
                reps = self.forward(feats, side)
            for row, j in enumerate(idx):
                out[j] = collect(reps, feats, row)
        self.train(was)
        return out

    def copy_base_files(self, path):
        for f in self.base_files:
            src = os.path.join(self.path, f)
            if os.path.exists(src):
                dst = os.path.join(path, f); os.makedirs(os.path.dirname(dst), exist_ok=True)
                if os.path.isdir(src):
                    shutil.copytree(src, dst, dirs_exist_ok=True)
                else:
                    shutil.copy(src, dst)


def info_nce(scores, target, mask, scale):
    """Cross-entropy of each query's own positive against every other document in the batch.
    mask[i, j] = True removes column j from query i's negatives (a document query i cites, or a copy of its positive)."""
    logits = scores * scale
    logits = logits.masked_fill(mask, float("-inf"))
    return F.cross_entropy(logits, target)


# =================================================================================================== design 1: SPLADE
class Splade(Base):
    """SPLADE sparse head: w_v(text) = max_t log(1 + ReLU(MLM logit_{t,v})), score = <w(q), w(d)>.
    Same pooling as sentence-transformers' SpladePooling (tests/test_designs.py checks equality with SparseEncoder).
    log(1 + ReLU(x)) is increasing in x, so the max over tokens is taken on the logits first (same values and gradients,
    without materialising a [batch, tokens, vocab] activation)."""
    name = "splade"
    base_files = ("modules.json", "1_SpladePooling/config.json", "sentence_bert_config.json", "config_sentence_transformers.json")

    def __init__(self, path, max_len=512, device="cpu", flops_q=1e-3, flops_d=1e-3, chunk=True):
        super().__init__(path, max_len, device)
        from transformers import AutoModelForMaskedLM, AutoTokenizer
        self.tok = AutoTokenizer.from_pretrained(path)
        self.mlm = AutoModelForMaskedLM.from_pretrained(path, dtype=torch.float32)
        self.flops_q, self.flops_d, self.chunk = flops_q, flops_d, chunk
        self.vocab = self.mlm.config.vocab_size
        assert max_len <= self.mlm.config.max_position_embeddings
        self.to(device)

    def tokenize(self, texts, side):
        return dict(self.tok(texts, padding=True, truncation=True, max_length=self.max_len, return_tensors="pt"))

    def forward(self, feats, side):
        logits = self.mlm(input_ids=feats["input_ids"], attention_mask=feats["attention_mask"]).logits
        logits = logits.masked_fill(~feats["attention_mask"].bool().unsqueeze(-1), float("-inf"))   # padding never wins
        return {"w": torch.log1p(torch.relu(logits.max(dim=1).values.float()))}

    def train_loss(self, q, d, target, mask, progress):
        scores = q["w"] @ d["w"].T                                         # raw dot product, SPLADE's scoring
        ce = info_nce(scores, target, mask, 1.0)
        ramp = min(1.0, progress / 0.33) ** 2                              # FLOPS weight ramps up over the first third
        flops = self.flops_q * (q["w"].mean(0) ** 2).sum() + self.flops_d * (d["w"].mean(0) ** 2).sum()
        logs = {"ce": float(ce), "flops": float(flops), "nnz_q": float((q["w"] > 0).float().sum(1).mean()),
                "nnz_d": float((d["w"] > 0).float().sum(1).mean())}
        return ce + ramp * flops, logs

    def windows(self, texts):
        """Token-id windows: one per text (truncated) or, with chunk=True, consecutive windows covering the whole text."""
        ids = self.tok(texts, add_special_tokens=False, truncation=False, verbose=False)["input_ids"]
        win = self.max_len - 2; pieces, owner = [], []
        for i, x in enumerate(ids):
            starts = range(0, max(1, len(x)), win) if self.chunk else [0]
            for s in starts:
                pieces.append([self.tok.cls_token_id] + x[s:s + win] + [self.tok.sep_token_id]); owner.append(i)
        return pieces, np.array(owner)

    @torch.no_grad()
    def encode(self, texts, side, batch=64):
        """scipy CSR [n, vocab]; a text's weights are the max over its windows (SPLADE max pooling over the full text)."""
        import scipy.sparse as sp
        was = self.training; self.eval()
        pieces, owner = self.windows(texts)
        order = np.argsort([-len(p) for p in pieces], kind="stable")
        rows, cols, vals = [], [], []
        for i in range(0, len(pieces), batch):
            idx = order[i:i + batch]; L = max(len(pieces[j]) for j in idx)
            ids = torch.zeros(len(idx), L, dtype=torch.long); am = torch.zeros(len(idx), L, dtype=torch.long)
            for r, j in enumerate(idx):
                ids[r, :len(pieces[j])] = torch.tensor(pieces[j]); am[r, :len(pieces[j])] = 1
            with autocast(self.device_str):
                w = self.forward({"input_ids": ids.to(self.device_str), "attention_mask": am.to(self.device_str)}, side)["w"]
            nz = torch.nonzero(w > 0, as_tuple=True)
            rows.append(owner[idx][nz[0].cpu().numpy()]); cols.append(nz[1].cpu().numpy()); vals.append(w[nz].float().cpu().numpy())
        self.train(was)
        r = np.concatenate(rows); c = np.concatenate(cols); v = np.concatenate(vals)
        # max over the windows of each text: sort by (text, term) then value descending, keep the first of each pair
        key = r.astype(np.int64) * self.vocab + c
        o = np.lexsort((-v, key)); key, r, c, v = key[o], r[o], c[o], v[o]
        first = np.r_[True, key[1:] != key[:-1]]
        M = sp.csr_matrix((v[first], (r[first], c[first])), shape=(len(texts), self.vocab), dtype=np.float32)
        return M

    @staticmethod
    def score_matrices(qrep, drep, n_docs, device="cpu", qchunk=256):
        S = np.zeros((qrep.shape[0], drep.shape[0]), dtype=np.float32)
        D = drep[:n_docs]
        for lo in range(0, qrep.shape[0], qchunk):
            S[lo:lo + qchunk, :n_docs] = np.asarray(D @ qrep[lo:lo + qchunk].toarray().T).T
        return {"sparse": S}

    def save(self, path):
        os.makedirs(path, exist_ok=True)
        self.copy_base_files(path)
        self.mlm.save_pretrained(path, safe_serialization=True); self.tok.save_pretrained(path)
        json.dump({"design": self.name, "max_len": self.max_len, "flops_q": self.flops_q, "flops_d": self.flops_d},
                  open(os.path.join(path, "design.json"), "w"), indent=1)


# =================================================================================================== design 2: nomic + LI
def _nomic_ext_mask(self, attention_mask, input_shape=None, device=None, dtype=None):
    """transformers 5 removed PreTrainedModel.get_extended_attention_mask, which nomic's remote code calls. Same
    additive mask as transformers 4 (0 keep, dtype-min drop), in the autocast dtype so SDPA gets matching dtypes."""
    dev = attention_mask.device.type
    if dtype is None:
        dtype = torch.get_autocast_dtype(dev) if torch.is_autocast_enabled(dev) else next(self.parameters()).dtype
    ext = attention_mask[:, None, None, :].to(dtype)
    return (1.0 - ext) * torch.finfo(dtype).min


class NomicLI(Base):
    """nomic-embed-text-v1.5 with two heads on one encoder pass:
       dense: mean pooling over all tokens, L2-normalised (exactly the published model; zero-shot = base model)
       li:    Linear(768 -> 128) per token, L2-normalised; MaxSim(q, d) = mean over query content tokens of the best
              cosine with any document content token (special and prefix tokens excluded)
    score = (1 - w) * dense + w * MaxSim; trained on dense, MaxSim and their average; w chosen on dev."""
    name = "nomic_li"
    base_files = ("configuration_hf_nomic_bert.py", "modeling_hf_nomic_bert.py", "modules.json", "1_Pooling/config.json",
                  "config_sentence_transformers.json", "sentence_bert_config.json")
    PREFIX = {"query": "search_query: ", "doc": "search_document: "}

    def __init__(self, path, max_len=1024, device="cpu", li_dim=128, scale=20.0):
        super().__init__(path, max_len, device)
        from transformers import AutoModel, AutoTokenizer
        self.tok = AutoTokenizer.from_pretrained(path)
        self.enc = AutoModel.from_pretrained(path, trust_remote_code=True, dtype=torch.float32)
        if not hasattr(type(self.enc), "get_extended_attention_mask"):
            type(self.enc).get_extended_attention_mask = _nomic_ext_mask
        assert max_len <= self.enc.config.n_positions, "beyond the trained context nomic needs rotary scaling"
        self.scale = scale
        hid = self.enc.config.n_embd
        self.li = nn.Linear(hid, li_dim, bias=False)
        head = os.path.join(path, "li_head.pt")
        if os.path.exists(head):
            self.li.load_state_dict(torch.load(head, map_location="cpu"))
        else:  # orthonormal rows: a random projection that preserves token similarities at the start of training
            torch.manual_seed(4705); nn.init.orthogonal_(self.li.weight)
        self.n_prefix = {s: len(self.tok(p.strip(), add_special_tokens=False)["input_ids"]) for s, p in self.PREFIX.items()}
        self.to(device)

    def tokenize(self, texts, side):
        return dict(self.tok([self.PREFIX[side] + t for t in texts], padding=True, truncation=True,
                             max_length=self.max_len, return_tensors="pt"))

    def forward(self, feats, side):
        am = feats["attention_mask"]
        h = self.enc(input_ids=feats["input_ids"], attention_mask=am).last_hidden_state.float()
        m = am.unsqueeze(-1).to(h.dtype)
        dense = F.normalize((h * m).sum(1) / m.sum(1).clamp(min=1e-9), dim=-1)
        # content-token mask: drop [CLS], the prefix tokens and [SEP] (the last real token)
        tm = am.bool().clone(); tm[:, : 1 + self.n_prefix[side]] = False
        tm[torch.arange(len(am)), am.sum(1) - 1] = False
        tok = F.normalize(self.li(h), dim=-1) * tm.unsqueeze(-1)
        return {"dense": dense, "tok": tok, "tmask": tm}

    @staticmethod
    def maxsim(qt, qm, dt, dm):
        """qt [nq, Lq, k], dt [nd, Ld, k] -> [nq, nd]: mean over valid query tokens of max over valid doc tokens."""
        out = []
        for i in range(qt.shape[0]):
            s = torch.einsum("ik,njk->nij", qt[i][qm[i]], dt)               # [nd, n valid q tokens, Ld]
            s = s.masked_fill(~dm[:, None, :], float("-inf")).max(-1).values
            out.append(s.mean(-1))
        return torch.stack(out)

    def train_loss(self, q, d, target, mask, progress):
        sd = q["dense"] @ d["dense"].T
        sm = self.maxsim(q["tok"], q["tmask"], d["tok"], d["tmask"])
        l_d = info_nce(sd, target, mask, self.scale); l_m = info_nce(sm, target, mask, self.scale)
        l_f = info_nce((sd + sm) / 2, target, mask, self.scale)
        return l_d + l_m + l_f, {"ce_dense": float(l_d), "ce_maxsim": float(l_m), "ce_fused": float(l_f)}

    @torch.no_grad()
    def encode(self, texts, side, batch=64):
        def col(r, f, i):
            m = r["tmask"][i]
            return r["dense"][i].float().cpu().numpy(), r["tok"][i][m].to(torch.float16).cpu().numpy()
        rows = self._encode_batches(texts, side, batch, col)
        dense = np.stack([r[0] for r in rows]).astype(np.float32)
        lens = np.array([len(r[1]) for r in rows]); assert (lens > 0).all(), "a text with no content tokens"
        return {"dense": dense, "tok": np.concatenate([r[1] for r in rows]), "off": np.concatenate([[0], np.cumsum(lens)])}

    @staticmethod
    @torch.no_grad()
    def maxsim_matrix(qrep, drep, n_docs, device="cpu", block=256, group=64, budget_bytes=1.5e9):
        """MaxSim of every query against docs [0, n_docs) (fp16 on GPU, fp32 on CPU).
        Queries are grouped by length and moved to the device once; each document block is built once. Padding is
        handled by one extra dimension instead of a masking pass: query tokens carry 1 there, real document tokens 0
        and padded document tokens -1e4, so a padded position can never be a token's best match."""
        dt_ = torch.float16 if device.startswith("cuda") else torch.float32
        k = qrep["tok"].shape[1]

        def padded(rep, idx, pad_value):
            L = max(int(rep["off"][j + 1] - rep["off"][j]) for j in idx)
            T = torch.zeros(len(idx), L, k + 1, dtype=torch.float32); M = torch.zeros(len(idx), L, dtype=torch.bool)
            for r, j in enumerate(idx):
                a, b = rep["off"][j], rep["off"][j + 1]
                T[r, : b - a, :k] = torch.from_numpy(rep["tok"][a:b].astype(np.float32)); M[r, : b - a] = True
            T[..., k] = torch.where(M, torch.tensor(1.0 if pad_value is None else 0.0),
                                    torch.tensor(0.0 if pad_value is None else pad_value))
            return T.to(device=device, dtype=dt_), M.to(device)

        nq = len(qrep["off"]) - 1
        S = np.zeros((nq, len(drep["off"]) - 1), dtype=np.float32)
        qlen = np.diff(qrep["off"]); qorder = np.argsort(qlen, kind="stable")
        qgroups = [(qorder[i:i + group],) + padded(qrep, qorder[i:i + group], None) for i in range(0, nq, group)]
        dlen = np.diff(drep["off"])[:n_docs]; dorder = np.argsort(dlen, kind="stable")
        for lo in range(0, n_docs, block):
            didx = dorder[lo:lo + block]
            Dt, _ = padded(drep, didx, -1e4)                                  # [nb, Ld, k+1]
            per_q = len(didx) * Dt.shape[1] * 2 * (2 if dt_ == torch.float16 else 4)
            for qidx, Qt, Qm in qgroups:
                n = max(1, int(budget_bytes // (per_q * Qt.shape[1])))
                for s0 in range(0, len(qidx), n):
                    s = torch.einsum("qik,njk->qnij", Qt[s0:s0 + n], Dt).max(-1).values      # [q, nb, Lq]
                    m = Qm[s0:s0 + n, None, :]
                    s = (s.float() * m).sum(-1) / m.sum(-1).float()
                    S[np.ix_(qidx[s0:s0 + n], didx)] = s.cpu().numpy()
        return S

    @staticmethod
    def score_matrices(qrep, drep, n_docs, device="cpu"):
        Sd = np.zeros((len(qrep["dense"]), len(drep["dense"])), dtype=np.float32)
        Sd[:, :n_docs] = qrep["dense"] @ drep["dense"][:n_docs].T
        return {"dense": Sd, "maxsim": NomicLI.maxsim_matrix(qrep, drep, n_docs, device)}

    def save(self, path):
        os.makedirs(path, exist_ok=True)
        self.enc.save_pretrained(path, safe_serialization=True); self.tok.save_pretrained(path)
        self.copy_base_files(path)            # vendored remote code + sentence-transformers files (dense part)
        torch.save(self.li.state_dict(), os.path.join(path, "li_head.pt"))
        json.dump({"design": self.name, "max_len": self.max_len, "li_dim": self.li.out_features, "prefix": self.PREFIX,
                   "score": "(1 - w) * cos(mean-pooled) + w * MaxSim(li_head tokens)"},
                  open(os.path.join(path, "design.json"), "w"), indent=1)


# =================================================================================================== design 3: F2LLM-v2
class F2LLM(Base):
    """F2LLM-v2-0.6B: Qwen3 decoder, last-token (<|im_end|>, appended by the tokenizer) pooling, L2-normalised; queries
    carry an instruction, documents none (the model's own convention)."""
    name = "f2llm"
    base_files = ("modules.json", "1_Pooling/config.json", "2_Normalize")
    PROMPTS = {
        "default": "Instruct: Given a question, retrieve passages that can help answer the question.\nQuery: ",
        "task": "Instruct: Given the 510(k) summary of a new medical device, retrieve the 510(k) summaries of earlier "
                "devices it could cite as predicates for substantial equivalence\nQuery: ",
    }

    def __init__(self, path, max_len=1024, device="cpu", prompt="task", scale=20.0):
        super().__init__(path, max_len, device)
        from transformers import AutoModel, AutoTokenizer
        self.tok = AutoTokenizer.from_pretrained(path)
        self.tok.padding_side = "right"
        self.enc = AutoModel.from_pretrained(path, dtype=torch.float32)
        self.eos = self.tok.convert_tokens_to_ids("<|im_end|>")
        meta = os.path.join(path, "design.json")
        self.prompt = json.load(open(meta))["prompt"] if os.path.exists(meta) else self.PROMPTS[prompt]
        self.scale = scale
        self.to(device)

    def tokenize(self, texts, side):
        p = self.prompt if side == "query" else ""
        f = dict(self.tok([p + t for t in texts], padding=True, truncation=True, max_length=self.max_len, return_tensors="pt"))
        last = f["attention_mask"].sum(1) - 1
        assert (f["input_ids"][torch.arange(len(texts)), last] == self.eos).all(), "last token is not <|im_end|>"
        return f

    def forward(self, feats, side):
        am = feats["attention_mask"]
        h = self.enc(input_ids=feats["input_ids"], attention_mask=am).last_hidden_state
        last = am.sum(1) - 1
        return {"dense": F.normalize(h[torch.arange(len(am), device=h.device), last].float(), dim=-1)}

    def train_loss(self, q, d, target, mask, progress):
        loss = info_nce(q["dense"] @ d["dense"].T, target, mask, self.scale)
        return loss, {"ce": float(loss)}

    @torch.no_grad()
    def encode(self, texts, side, batch=32):
        rows = self._encode_batches(texts, side, batch, lambda r, f, i: r["dense"][i].float().cpu().numpy())
        return np.stack(rows).astype(np.float32)

    @staticmethod
    def score_matrices(qrep, drep, n_docs, device="cpu"):
        S = np.zeros((len(qrep), len(drep)), dtype=np.float32); S[:, :n_docs] = qrep @ drep[:n_docs].T
        return {"dense": S}

    def save(self, path):
        os.makedirs(path, exist_ok=True)
        self.enc.save_pretrained(path, safe_serialization=True); self.tok.save_pretrained(path)
        self.copy_base_files(path)
        # sentence-transformers config with this model's query instruction
        json.dump({"prompts": {"query": self.prompt, "document": ""}, "default_prompt_name": None, "similarity_fn_name": "cosine"},
                  open(os.path.join(path, "config_sentence_transformers.json"), "w"), indent=1)
        json.dump({"max_seq_length": self.max_len, "do_lower_case": False}, open(os.path.join(path, "sentence_bert_config.json"), "w"))
        json.dump({"design": self.name, "max_len": self.max_len, "prompt": self.prompt, "pooling": "last token (<|im_end|>)"},
                  open(os.path.join(path, "design.json"), "w"), indent=1)


def score_matrices(design, qrep, drep, n_docs, device="cpu"):
    return {"splade": Splade, "nomic_li": NomicLI, "f2llm": F2LLM}[design].score_matrices(qrep, drep, n_docs, device)


def build(design, path, max_len, device, **kw):
    cls = {"splade": Splade, "nomic_li": NomicLI, "f2llm": F2LLM}[design]
    return cls(path, max_len=max_len, device=device, **kw).eval()    # eval mode until a trainer calls .train()
