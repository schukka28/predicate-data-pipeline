"""Download the zero-shot (not fine-tuned) base models into a models folder that embed.py and masked_table.py can read.

  python analysis/zeroshot_models.py --out MODELS [--models zs_f2llm,zs_splade,zs_bge,zs_gemma]

Each base model is the published checkpoint our fine-tuned model started from, encoded the way its zero-shot dev row
was measured:
  zs_f2llm   codefuse-ai/F2LLM-v2-0.6B, last-token pooling, the task instruction on queries (chosen zero-shot on dev,
             68.41 primary Hit@10; emb_designs/analysis/README.md), 1,024 tokens
  zs_splade  opensearch-project/opensearch-neural-sparse-encoding-v2-distill, first 512 tokens (72.4 reported; with
             512-token windows max-pooled it scores 68.4)
  zs_bge     BAAI/bge-base-en-v1.5, as published (sentence-transformers, 68.4 in results_v2)
  zs_gemma   google/embeddinggemma-300m, as published with its query/document prompts (70.7 in results_v2; gated on
             Hugging Face: accept the licence and log in first)
SPLADE and F2LLM get a design.json, so embed.py builds them with designs.py exactly as runner.py did for zero-shot.
"""
import argparse, json, os, sys, time

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)

# key -> (folder under MODELS and EMB, Hugging Face id, design.json or None, dev primary Hit@10 reported for it)
ZS = {"zs_f2llm": ("zs-f2llm-v2-0.6b", "codefuse-ai/F2LLM-v2-0.6B", "f2llm", 0.6841),
      "zs_splade": ("zs-splade-v2-distill", "opensearch-project/opensearch-neural-sparse-encoding-v2-distill", "splade", 0.724),
      "zs_bge": ("zs-bge-base-en-v1.5", "BAAI/bge-base-en-v1.5", None, 0.684),
      "zs_gemma": ("zs-embeddinggemma-300m", "google/embeddinggemma-300m", None, 0.707)}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True, help="models folder (the zero-shot folders are added next to the others)")
    ap.add_argument("--models", default="zs_f2llm,zs_splade,zs_bge")
    ap.add_argument("--splade-chunk", type=int, default=0, help="1: 512-token windows max-pooled; 0 (default): the first "
                    "512 tokens only. With windows, zero-shot SPLADE scored 68.4 on dev, below the reported 72.4")
    a = ap.parse_args()
    from huggingface_hub import snapshot_download
    expect = []
    for key in a.models.split(","):
        folder, hub, design, ref = ZS[key]
        d = os.path.join(a.out, folder)
        snapshot_download(hub, local_dir=d)
        if design == "f2llm":
            import designs as Dz
            json.dump({"design": "f2llm", "max_len": 1024, "prompt": Dz.F2LLM.PROMPTS["task"],
                       "pooling": "last token (<|im_end|>)", "zero_shot": hub}, open(os.path.join(d, "design.json"), "w"), indent=1)
        elif design == "splade":
            json.dump({"design": "splade", "max_len": 512, "chunk": bool(a.splade_chunk), "zero_shot": hub}, open(os.path.join(d, "design.json"), "w"), indent=1)
        expect.append(f"{folder}={ref}")
        print(time.strftime("%H:%M:%S"), f"{key}: {hub} -> {d}", flush=True)
    print("\nembed.py check values:  --expect " + ",".join(expect))


if __name__ == "__main__":
    main()
