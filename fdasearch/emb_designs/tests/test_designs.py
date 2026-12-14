"""Each design's encoder against an independent reference implementation, with the real base models (CPU).

  splade   == sentence-transformers SparseEncoder (MLMTransformer + SpladePooling) on the same model
  f2llm    == sentence-transformers SentenceTransformer (Qwen3 + last-token Pooling + Normalize) with the same prompt
  nomic    == nomic's official ONNX export (does not use the remote PyTorch code, so it checks the transformers-5 shim)
  maxsim   == brute-force numpy MaxSim; chunked SPLADE == max over manually built windows
  save -> load round trip of every design gives identical representations

Usage: MODELS=/dir/with/staged/models NOMIC_ONNX=/path/model.onnx python tests/test_designs.py
"""
import os, sys, tempfile

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import designs as Dz

M = os.environ["MODELS"]
TEXTS = ["Identical to Zimmer Soleo Sono: relief of pain, muscle spasms and joint contractures.",
         "The JAS Pulse is a physical medicine ultrasonic diathermy device with a handheld transducer.",
         "Surgical mask intended to be worn by operating room personnel to protect from transfer of micro-organisms.",
         "x"]


def close(a, b, tol, what):
    err = float(np.max(np.abs(np.asarray(a) - np.asarray(b))))
    print(f"  {what}: max abs diff {err:.2e}")
    assert err < tol, (what, err)


def test_splade():
    from sentence_transformers import SparseEncoder
    p = os.path.join(M, "opensearch-neural-sparse-encoding-v2-distill")
    m = Dz.build("splade", p, 512, "cpu", chunk=False)
    mine = m.encode(TEXTS, "doc").toarray()
    ref = SparseEncoder(p, device="cpu").encode(TEXTS, convert_to_tensor=True).to_dense().numpy()
    close(mine, ref, 1e-4, "splade vs SparseEncoder")
    print("  nnz per text", (mine > 0).sum(1).tolist())
    # chunked encoding == max over windows built by hand
    m.max_len = 16; m.chunk = True
    long = [" ".join(TEXTS[:3]), TEXTS[3]]
    ch = m.encode(long, "doc").toarray()
    ids = m.tok(long[0], add_special_tokens=False)["input_ids"]
    wins = [[m.tok.cls_token_id] + ids[s:s + 14] + [m.tok.sep_token_id] for s in range(0, len(ids), 14)]
    m.eval()
    with torch.no_grad():
        ws = [m.forward({"input_ids": torch.tensor([w]), "attention_mask": torch.ones(1, len(w), dtype=torch.long)}, "doc")["w"][0].numpy() for w in wins]
    close(ch[0], np.max(ws, 0), 1e-4, f"chunked ({len(wins)} windows) vs manual max")
    m.max_len = 512; m.chunk = False
    roundtrip(m, "splade", p, lambda r: r.toarray())


def test_f2llm():
    from sentence_transformers import SentenceTransformer
    p = os.path.join(M, "F2LLM-v2-0.6B")
    m = Dz.build("f2llm", p, 256, "cpu", prompt="default")
    ref = SentenceTransformer(p, device="cpu", model_kwargs={"dtype": torch.float32}); ref.max_seq_length = 256
    for side, pn in (("query", "query"), ("doc", None)):
        mine = m.encode(TEXTS, side)
        r = ref.encode(TEXTS, prompt_name=pn, normalize_embeddings=True)
        close(mine, r, 2e-4, f"f2llm {side} vs SentenceTransformer")
    q = m.encode(TEXTS[:3], "query"); d = m.encode(TEXTS[:3], "doc")
    print("  f2llm q.d diag vs off-diag", np.round(np.diag(q @ d.T), 3), np.round((q @ d.T).mean(), 3))
    roundtrip(m, "f2llm", p, lambda r: r)


def test_nomic():
    import onnxruntime as ort
    p = os.path.join(M, "nomic-embed-text-v1.5")
    m = Dz.build("nomic_li", p, 512, "cpu")
    sess = ort.InferenceSession(os.environ["NOMIC_ONNX"], providers=["CPUExecutionProvider"])
    for side in ("query", "doc"):
        f = m.tokenize(TEXTS, side)
        feed = {i.name: f[i.name].numpy() for i in sess.get_inputs() if i.name in f}
        if "token_type_ids" in [i.name for i in sess.get_inputs()] and "token_type_ids" not in feed:
            feed["token_type_ids"] = np.zeros_like(f["input_ids"].numpy())
        h = sess.run(None, feed)[0]
        am = f["attention_mask"].numpy()[..., None]
        ref = (h * am).sum(1) / am.sum(1); ref /= np.linalg.norm(ref, axis=1, keepdims=True)
        mine = m.encode(TEXTS, side)["dense"]
        close(mine, ref, 2e-4, f"nomic dense {side} vs ONNX")
    q = m.encode(TEXTS, "query"); d = m.encode(TEXTS, "doc")
    print("  content tokens per query", np.diff(q["off"]).tolist(), "(prefix and special tokens excluded)")
    # MaxSim on the index equals brute force over the stored token vectors
    S = Dz.NomicLI.maxsim_matrix(q, d, 4)
    for i in range(4):
        for j in range(4):
            qt = q["tok"][q["off"][i]:q["off"][i + 1]].astype(np.float32); dt = d["tok"][d["off"][j]:d["off"][j + 1]].astype(np.float32)
            assert abs(S[i, j] - (qt @ dt.T).max(1).mean()) < 1e-3
    print("  maxsim matrix == brute force; diag", np.round(np.diag(S), 3))
    # the training-time MaxSim (padded batch tensors) agrees with the index-time one
    fq = m.tokenize(TEXTS, "query"); fd = m.tokenize(TEXTS, "doc")
    with torch.no_grad():
        rq = m.forward(fq, "query"); rd = m.forward(fd, "doc")
        St = Dz.NomicLI.maxsim(rq["tok"], rq["tmask"], rd["tok"], rd["tmask"]).numpy()
    close(St, S, 2e-3, "train-time maxsim vs index maxsim (fp16 storage)")
    roundtrip(m, "nomic_li", p, lambda r: np.concatenate([r["dense"].ravel(), r["tok"].astype(np.float32).ravel()]))


def test_maxsim():
    """Index-time MaxSim vs numpy brute force on random token sets of very different lengths, with block, group and
    memory budget small enough that every chunking path runs (and blocks mixing 1-token and 300-token documents)."""
    rng = np.random.default_rng(0)
    def rep(n, lo, hi):
        lens = rng.integers(lo, hi, n); lens[0] = 1
        tok = rng.standard_normal((lens.sum(), 16)).astype(np.float32); tok /= np.linalg.norm(tok, axis=1, keepdims=True)
        return {"tok": tok.astype(np.float16), "off": np.concatenate([[0], np.cumsum(lens)])}
    q, d = rep(37, 1, 120), rep(300, 1, 300)
    n_docs = 250
    S = Dz.NomicLI.maxsim_matrix(q, d, n_docs, "cpu", block=64, group=8, budget_bytes=2e6)
    for i in range(37):
        qt = q["tok"][q["off"][i]:q["off"][i + 1]].astype(np.float32)
        for j in range(300):
            if j >= n_docs:
                assert S[i, j] == 0; continue
            dt = d["tok"][d["off"][j]:d["off"][j + 1]].astype(np.float32)
            assert abs(S[i, j] - (qt @ dt.T).max(1).mean()) < 1e-4, (i, j)
    print("  maxsim index scorer == brute force on 37 x 250 random token sets (lengths 1-300, all chunking paths)")


def roundtrip(m, design, base, flat):
    with tempfile.TemporaryDirectory() as t:
        with torch.no_grad():
            for prm in m.parameters():
                prm.add_(0.001 * torch.randn_like(prm))          # make the saved weights differ from the base model
        a = flat(m.encode(TEXTS, "query")); m.save(t)
        m2 = Dz.build(design, t, m.max_len, "cpu")
        b = flat(m2.encode(TEXTS, "query"))
        close(a, b, 1e-5, f"{design} save -> load")


if __name__ == "__main__":
    torch.manual_seed(0)
    only = sys.argv[1:] or ["maxsim", "splade", "f2llm", "nomic"]
    for n in only:
        print("==", n); globals()["test_" + n]()
    print("ALL DESIGN TESTS PASSED")
