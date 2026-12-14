"""Fixtures for the local end-to-end test (CPU):
  bundle/   a small v2-format bundle cut from the real one: random train/dev/test subjects, every corpus document they
            cite, plus random filler documents (dates and splits as in the real data, so the evaluation contract holds)
  models/   the real SPLADE and nomic base models (links) and a tiny random Qwen3 with F2LLM-v2's real tokenizer and
            sentence-transformers files (a full F2LLM fine-tune does not fit a 15 GB CPU box; the real model's forward,
            backward and GradCache path is checked by tests/test_designs.py and tests/test_train.py)

Usage: python tests/make_fixtures.py V2_DIR STAGED_MODELS_DIR OUT_DIR
"""
import json, os, shutil, sys

import numpy as np
import pandas as pd


def bundle(v2, out, n=(400, 150, 150), filler=1500, seed=0):
    os.makedirs(os.path.join(out, "reference_results"), exist_ok=True)
    c = pd.read_parquet(os.path.join(v2, "corpus.parquet")); q = pd.read_parquet(os.path.join(v2, "queries.parquet"))
    rng = np.random.default_rng(seed)
    parts = []
    for sp, k in zip(("train", "dev", "test"), n):
        g = q[q.split == sp]; parts.append(g.iloc[np.sort(rng.choice(len(g), k, replace=False))])
    qs = pd.concat(parts)
    need = set()
    for r in qs.itertuples():
        for col in (r.positives, r.predicates_all, r.references):
            if col is not None:
                need |= set(col)
    keep = c.k.isin(need) | c.k.isin(qs.k)
    keep |= pd.Series(np.isin(np.arange(len(c)), rng.choice(len(c), filler, replace=False)), index=c.index)
    cs = c[keep].reset_index(drop=True)
    cs.to_parquet(os.path.join(out, "corpus.parquet")); qs.reset_index(drop=True).to_parquet(os.path.join(out, "queries.parquet"))
    shutil.copy(os.path.join(v2, "reference_results", "metrics.csv"), os.path.join(out, "reference_results"))
    print(f"bundle: {len(cs)} documents, queries {qs.split.value_counts().to_dict()}")


def tiny_f2llm(real, out):
    import torch
    from transformers import AutoConfig, AutoModel
    os.makedirs(out, exist_ok=True)
    for f in os.listdir(real):
        if f.endswith((".json", ".txt")) and f != "config.json" or f in ("1_Pooling", "2_Normalize"):
            src = os.path.join(real, f)
            (shutil.copytree(src, os.path.join(out, f), dirs_exist_ok=True) if os.path.isdir(src) else shutil.copy(src, out))
    cfg = AutoConfig.from_pretrained(real)
    cfg.hidden_size, cfg.num_hidden_layers, cfg.num_attention_heads, cfg.num_key_value_heads = 64, 2, 2, 1
    cfg.intermediate_size, cfg.head_dim = 128, 32
    if hasattr(cfg, "layer_types") and cfg.layer_types:
        cfg.layer_types = cfg.layer_types[:2]
    torch.manual_seed(0)
    m = AutoModel.from_config(cfg); m.save_pretrained(out, safe_serialization=True)
    p = json.load(open(os.path.join(out, "1_Pooling", "config.json"))); p["word_embedding_dimension"] = 64
    json.dump(p, open(os.path.join(out, "1_Pooling", "config.json"), "w"), indent=1)
    print(f"tiny F2LLM: {sum(x.numel() for x in m.parameters())/1e6:.1f}M parameters (real tokenizer, {cfg.vocab_size} tokens)")


if __name__ == "__main__":
    v2, staged, out = sys.argv[1:4]
    small = os.environ.get("FIXTURE_SIZE") == "small"     # for the startup simulation: fewer documents to encode on CPU
    bundle(v2, os.path.join(out, "bundle"), n=(120, 40, 40) if small else (400, 150, 150), filler=200 if small else 1500)
    md = os.path.join(out, "models"); os.makedirs(md, exist_ok=True)
    for name in ("opensearch-neural-sparse-encoding-v2-distill", "nomic-embed-text-v1.5"):
        if not os.path.exists(os.path.join(md, name)):
            os.symlink(os.path.join(staged, name), os.path.join(md, name))
    tiny_f2llm(os.path.join(staged, "F2LLM-v2-0.6B"), os.path.join(md, "F2LLM-v2-0.6B"))
