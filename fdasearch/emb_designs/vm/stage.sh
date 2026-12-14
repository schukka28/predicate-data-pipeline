#!/bin/bash
# Build the offline inputs the VM needs and upload them to gs://BUCKET/runs/emb-designs/staging/ (run once, on a machine
# with internet access; the VM itself has none). Public models only: no Hugging Face token is needed.
#   wheels/  pip download of requirements.txt for CPython 3.12 manylinux x86_64 (+ a pip wheel to bootstrap a venv)
#   models/  plain directories (no cache symlinks) of the three base models, with nomic's remote code copied in and
#            its auto_map pointed at it, plus MANIFEST.sha256 and SOURCES.txt
#   BUCKET=coms4705-510k-data-515500 vm/stage.sh /tmp/stage
set -euo pipefail
HERE=$(cd "$(dirname "$0")/.." && pwd)
: "${BUCKET:?}"; T=${1:?work dir}
mkdir -p "$T/wheels" "$T/models"
PL=""; for v in $(seq 17 39); do PL="$PL --platform manylinux_2_${v}_x86_64"; done
# shellcheck disable=SC2086
pip download -q -r "$HERE/requirements.txt" --python-version 3.12 --implementation cp --abi cp312 $PL \
  --platform manylinux2014_x86_64 --platform linux_x86_64 --only-binary=:all: -d "$T/wheels"
pip download -q pip -d "$T/wheels"; cp "$HERE/requirements.txt" "$T/wheels/"
HF_HUB_DISABLE_XET=1 python - "$T/models" <<'EOF'
import json, os, shutil, sys
from huggingface_hub import snapshot_download
out = sys.argv[1]; ig = ["onnx/*", "*.onnx", "*.onnx_data", "*.gguf", "*.h5", "*.msgpack", "*.ot", "*.tflite", "openvino/*", "img/*", "*.png"]
src = []
for repo in ["nomic-ai/nomic-embed-text-v1.5", "opensearch-project/opensearch-neural-sparse-encoding-v2-distill", "codefuse-ai/F2LLM-v2-0.6B"]:
    d = os.path.join(out, repo.split("/")[1]); p = snapshot_download(repo, ignore_patterns=ig, local_dir=d)
    src.append(f"{repo.split('/')[1]}  {repo}")
code = snapshot_download("nomic-ai/nomic-bert-2048", allow_patterns=["*.py"])
for f in ("configuration_hf_nomic_bert.py", "modeling_hf_nomic_bert.py"):
    shutil.copy(os.path.join(code, f), os.path.join(out, "nomic-embed-text-v1.5"))
cfg = os.path.join(out, "nomic-embed-text-v1.5", "config.json"); c = json.load(open(cfg))
c["auto_map"] = {k: v.split("--", 1)[1] for k, v in c["auto_map"].items()}; json.dump(c, open(cfg, "w"), indent=2)
for d in os.listdir(out):
    shutil.rmtree(os.path.join(out, d, ".cache"), ignore_errors=True)
open(os.path.join(out, "SOURCES.txt"), "w").write("Plain copies of public Hugging Face repos (Apache-2.0); weights unchanged.\n" + "\n".join(src) + "\n")
EOF
(cd "$T/models" && find . -type f ! -name MANIFEST.sha256 | sort | xargs sha256sum > MANIFEST.sha256)
gcloud storage rsync -r "$T/wheels" "gs://$BUCKET/runs/emb-designs/staging/wheels"
gcloud storage rsync -r "$T/models" "gs://$BUCKET/runs/emb-designs/staging/models"
