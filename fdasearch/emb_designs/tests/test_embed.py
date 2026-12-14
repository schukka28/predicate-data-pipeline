"""embed.py against independent references, with the real published models (CPU).
Usage: MODELS=/dir/with/bucket/models python tests/test_embed.py   (folders as in gs://BUCKET/models/)
  - bge-base-primary-1ep: equals a plain SentenceTransformer(path).encode (how the model was trained and scored)
  - splade-v2-distill-ft: equals sentence-transformers SparseEncoder, with the option selected on dev (no windows)
  - nomic-li-ft: the selected MaxSim weight is read from train_config.json; equals designs.NomicLI directly
  - f2llm-v2-0.6b-ft (if present): equals designs.F2LLM, with the query instruction from its design.json
  - every representation survives save -> load exactly; the scores equal the runner's scoring formulas
"""
import os, sys, tempfile

import numpy as np
import torch

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)
import designs as Dz
import embed

M = os.environ["MODELS"]
TEXTS = ["Ultrasonic diathermy device intended to generate deep heat within body tissues for pain relief.",
         "Single-use surgical face mask; fluid resistant; bacterial filtration efficiency above 98 percent. " * 3,
         "Pedicle screw spinal system, titanium alloy, for posterior non-cervical fixation as an adjunct to fusion.",
         "Hydrophilic guidewire for percutaneous access to the peripheral vasculature."]
QUERIES = ["510(k) summary: a new therapeutic ultrasound device for musculoskeletal pain.",
           "Disposable face mask for use in surgical settings."]


def roundtrip(kind, r):
    import scipy.sparse as sp
    with tempfile.TemporaryDirectory() as d:
        embed.save_rep(d, "corpus", r); back = embed.load_rep(d, "corpus", kind)
        assert embed.have_rep(d, "corpus", kind)
        if sp.issparse(r):
            assert (r != back).nnz == 0 and r.shape == back.shape
        elif isinstance(r, dict):
            for k in ("dense", "tok", "off"):
                assert np.array_equal(np.asarray(r[k]), np.asarray(back[k])), k
            assert back["tok"].dtype == np.float16 and back["off"].dtype == np.int64
        else:
            assert np.array_equal(r, back) and back.dtype == np.float32
    print(f"  {kind}: save -> load exact")


def test_bge():
    from sentence_transformers import SentenceTransformer
    p = os.path.join(M, "bge-base-primary-1ep")
    assert embed.model_kind(p) == "st"
    m = embed.load_model(p, "cpu")
    ref = SentenceTransformer(p, device="cpu").encode(TEXTS, convert_to_numpy=True)
    mine = m.encode(TEXTS, "doc", batch=2)
    diff = float(np.abs(ref - mine).max()); print(f"  bge-base vs SentenceTransformer.encode: max abs diff {diff:.2e}; settings {m.settings}")
    assert diff < 1e-5 and mine.dtype == np.float32
    assert np.allclose(np.linalg.norm(mine, axis=1), 1, atol=1e-5), "not unit length"
    q = m.encode(QUERIES, "query")
    S = embed.scores("st", q, mine, len(TEXTS), None, "cpu")
    assert np.allclose(S, q @ mine.T, atol=1e-6)
    roundtrip("st", mine)


def test_splade():
    from sentence_transformers import SparseEncoder
    p = os.path.join(M, "splade-v2-distill-ft")
    m = embed.load_model(p, "cpu")
    assert m.kind == "splade" and m.settings["chunk"] is False and m.settings["max_len"] == 512, m.settings
    ref = SparseEncoder(p, device="cpu").encode(TEXTS, convert_to_tensor=True).to_dense().numpy()
    mine = m.encode(TEXTS, "doc", batch=2)
    diff = float(np.abs(ref - mine.toarray()).max()); print(f"  splade vs SparseEncoder: max abs diff {diff:.2e}; settings {m.settings}")
    assert diff < 1e-5
    q = m.encode(QUERIES, "query")
    S = embed.scores("splade", q, mine, len(TEXTS), None, "cpu")
    assert np.allclose(S, (q @ mine.T).toarray(), atol=1e-5)
    roundtrip("splade", mine)


def test_nomic():
    p = os.path.join(M, "nomic-li-ft")
    m = embed.load_model(p, "cpu")
    assert m.kind == "nomic_li" and m.w == 0.25 and m.settings["max_len"] == 1024, m.settings
    ref = Dz.build("nomic_li", p, 1024, "cpu")
    a, b = m.encode(TEXTS, "doc", batch=2), ref.encode(TEXTS, "doc")
    assert np.abs(a["dense"] - b["dense"]).max() < 1e-5 and np.array_equal(a["off"], b["off"])
    assert np.abs(a["tok"].astype(np.float32) - b["tok"].astype(np.float32)).max() < 2e-3
    q = m.encode(QUERIES, "query")
    S = embed.scores("nomic_li", q, a, len(TEXTS), 0.25, "cpu")
    R = Dz.NomicLI.score_matrices(q, a, len(TEXTS), "cpu")
    assert np.allclose(S, 0.75 * R["dense"] + 0.25 * R["maxsim"], atol=1e-5)
    print(f"  nomic_li: matches designs.NomicLI; w = 0.25 from train_config.json; fused scores match; settings {m.settings}")
    roundtrip("nomic_li", a)


def test_f2llm():
    import json
    p = os.path.join(M, "f2llm-v2-0.6b-ft")
    if not os.path.isdir(p):
        print("  (no f2llm-v2-0.6b-ft folder: skipped)"); return
    m = embed.load_model(p, "cpu", 128)
    assert m.kind == "f2llm" and m.settings["prompt_text"] == json.load(open(os.path.join(p, "design.json")))["prompt"]
    ref = Dz.build("f2llm", p, 128, "cpu")
    for side, tx in (("doc", TEXTS), ("query", QUERIES)):
        a, b = m.encode(tx, side, batch=2), ref.encode(tx, side)
        assert np.abs(a - b).max() < 1e-5 and np.allclose(np.linalg.norm(a, axis=1), 1, atol=1e-4), side
    q, D = m.encode(QUERIES, "query"), m.encode(TEXTS, "doc")
    assert np.allclose(embed.scores("f2llm", q, D, len(TEXTS), None, "cpu"), q @ D.T, atol=1e-6)
    print(f"  f2llm: matches designs.F2LLM (< 1e-5, batch padding only); instruction from design.json; settings max_len {m.settings['max_len']}")
    roundtrip("f2llm", D)


if __name__ == "__main__":
    torch.manual_seed(0)
    for t in (test_bge, test_splade, test_nomic, test_f2llm):
        print(t.__name__); t()
    print("ALL EMBED TESTS PASSED")
