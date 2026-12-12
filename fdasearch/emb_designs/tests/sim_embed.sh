#!/bin/bash
# Run vm/embed_startup.sh, unmodified, against a fake bucket (tests/fake_gcloud.py) and fake metadata.
# Usage: MODELS=DIR tests/sim_embed.sh SCRATCH_DIR FIXTURES_DIR VENV_DIR MODE
#   MODELS: the published models, as in gs://BUCKET/models/ (bge-base-primary-1ep, nomic-li-ft, splade-v2-distill-ft)
#   MODE nogpu : device gpu, no GPU -> exit 10; logs and status uploaded; VM deletion requested; nothing published
#   MODE cpu   : device cpu, the fixture bundle; planted in the bucket beforehand:
#                  embeddings/splade-v2-distill-ft/DONE      -> skipped, never fetched
#                  embeddings/nomic-li-ft/keep.txt (no DONE) -> published to embeddings/nomic-li-ft-sim1/ instead
#                then the same VM boots again (-> "already finished"), then a new VM with everything embedded
#                (-> "nothing to embed")
#   MODE nomodel : a model name with no folder in the bucket -> exit 15, nothing published
set -uo pipefail
S=$1; FX=$2; VENV=$3; MODE=$4; M=${MODELS:?}
HERE=$(cd "$(dirname "$0")/.." && pwd)
SIM=$S/simemb_$MODE; rm -rf "$SIM"; mkdir -p "$SIM/gcs/bkt/v2" "$SIM/bin" "$SIM/work"
B=$SIM/gcs/bkt
cp "$FX/bundle/"{corpus.parquet,queries.parquet} "$B/v2/"
python3 - "$B/v2" <<'PY'
import hashlib, json, os, sys
d = sys.argv[1]; fs = ["corpus.parquet", "queries.parquet"]
json.dump({"files": [{"path": f, "sha256": hashlib.sha256(open(os.path.join(d, f), "rb").read()).hexdigest()} for f in fs]},
          open(os.path.join(d, "manifest.json"), "w"))
PY
mkdir -p "$B/runs/emb-designs/staging/wheels" "$B/models" "$B/runs/embed/sim1/code"
cp "$HERE/requirements.txt" "$B/runs/emb-designs/staging/wheels/"
for m in bge-base-primary-1ep nomic-li-ft splade-v2-distill-ft; do cp -r "$M/$m" "$B/models/"; done
cp "$HERE"/{embed.py,designs.py,evallib.py,requirements.txt} "$B/runs/embed/sim1/code/"
echo "deadbeef sim" > "$B/runs/embed/sim1/code/git_commit.txt"
mkdir -p "$B/embeddings/splade-v2-distill-ft" "$B/embeddings/nomic-li-ft"
echo planted > "$B/embeddings/splade-v2-distill-ft/DONE"; echo planted > "$B/embeddings/nomic-li-ft/keep.txt"
cat > "$SIM/bin/gcloud" <<G
#!/bin/bash
FAKE_GCS=$SIM/gcs exec python3 $HERE/tests/fake_gcloud.py "\$@"
G
MODELS_MD="bge-base-primary-1ep nomic-li-ft splade-v2-distill-ft"; DEVICE=cpu
[ "$MODE" = "nogpu" ] && DEVICE=gpu
[ "$MODE" = "nomodel" ] && MODELS_MD="bge-base-primary-1ep no-such-model"
# fixture-sized: short texts, the first 800 documents; bge's milestone number cannot hold on this subset (-> exit 4)
ARGS="--max-len 128 --limit-docs 800 --encode-batch 16 --tol 1 --expect bge-base-primary-1ep=0.7457"
cat > "$SIM/bin/md" <<MD
#!/bin/bash
case "\$1" in
  name) echo embed-sim;; zone) echo projects/1/zones/us-central1-b;;
  attributes/bucket) echo bkt;; attributes/run-id) echo sim1;; attributes/models) echo "$MODELS_MD";;
  attributes/embed-args) echo "$ARGS";; attributes/device) echo "$DEVICE";; attributes/timeout) echo 30m;;
  *) exit 1;;
esac
MD
chmod +x "$SIM/bin/"*
ln -s "$VENV" "$SIM/work/venv"
export GCLOUD=$SIM/bin/gcloud CURL_MD=$SIM/bin/md WORKDIR=$SIM/work SHUTDOWN="echo would-shutdown" HF_HOME=$SIM/hf NVIDIA_SMI=false
bash "$HERE/vm/embed_startup.sh"; rc=$?
echo "embed_startup.sh exit $rc"
echo "--- tail of vm.log"; grep -v -E "Loading|Batches|it/s\]" "$SIM/work/vm.log" | tail -25
echo "--- status.json"; cat "$B/runs/embed/sim1/status.json"
echo "--- delete requested: $(cat "$SIM/gcs/_deleted" 2>/dev/null || echo NO)"
echo "--- planted: $(cat "$B/embeddings/splade-v2-distill-ft/DONE") $(cat "$B/embeddings/nomic-li-ft/keep.txt"); splade fetched: $([ -d "$SIM/work/models/splade-v2-distill-ft" ] && echo YES || echo no)"
echo "--- bucket embeddings/"; (cd "$B" && find embeddings -type f -printf '%10s  %p\n' | sort -k2)
if [ "$MODE" = "cpu" ]; then
  rm -f "$SIM/gcs/_deleted"
  echo "=== the published folders: every file's sha256 as in its manifest; reloaded from the bucket, dev scores as recorded"
  for d in "$B/embeddings/bge-base-primary-1ep" "$B/embeddings/nomic-li-ft-sim1"; do
    (cd "$HERE" && "$VENV/bin/python" - "$d" "$SIM/work/data" <<'PY') || rc=99
import json, sys, numpy as np, embed, evallib as E
d, data = sys.argv[1:3]; man = json.load(open(d + "/manifest.json"))
for f, info in man["files"].items():
    assert embed.sha256(f"{d}/{f}") == info["sha256"], f
corpus, queries = E.load_v2(data); ids = json.load(open(d + "/corpus_ids.json")); corpus = corpus.iloc[:len(ids)]
assert corpus.k.tolist() == ids
dev = queries.set_index("k").loc[json.load(open(d + "/queries_dev_ids.json"))].reset_index()
D, q = embed.load_rep(d, "corpus", man["kind"]), embed.load_rep(d, "queries_dev", man["kind"])
S = embed.scores(man["kind"], q, D, int(dev.n_candidates.max()), man["settings"].get("w"), "cpu")
s = E.summarize(E.evaluate(lambda i: S[i], corpus, dev, "x")[0], "x").iloc[0]
assert abs(s.prim_hit10 - man["dev_check"]["dev"]["prim_hit10"]) < 1e-9 and abs(s.recall10 - man["dev_check"]["dev"]["recall10"]) < 1e-9
print("  ok", d.split("/")[-1], len(man["files"]), "files, dev", round(s.prim_hit10, 4), round(s.recall10, 4), "check ok:", man["dev_check"]["ok"])
PY
  done
  echo "=== the same VM boots again"; bash "$HERE/vm/embed_startup.sh"; echo "exit $?"; tail -3 "$SIM/work/vm.log"
  echo "status.json kept: $(cat "$B/runs/embed/sim1/status.json")"
  echo "=== a new VM, everything embedded (bge as published; nomic only as nomic-li-ft-sim1: no DONE in nomic-li-ft)"
  cp "$B/embeddings/nomic-li-ft-sim1/DONE" "$B/embeddings/nomic-li-ft/DONE"
  mv "$SIM/work" "$SIM/work1"; mkdir -p "$SIM/work"; ln -s "$VENV" "$SIM/work/venv"
  bash "$HERE/vm/embed_startup.sh"; echo "exit $?"; grep -E "skipping|nothing|finish" "$SIM/work/vm.log"
  rm "$B/embeddings/nomic-li-ft/DONE"
fi
exit $rc
