#!/bin/bash
# Run vm/startup.sh locally against a fake bucket (tests/fake_gcloud.py) and fake metadata.
# Usage: tests/sim_startup.sh SCRATCH_DIR FIXTURES_DIR VENV_DIR MODE [PACKAGES_DIR]   MODE = nogpu | cpu | cpu-import
#   nogpu : the real GPU check fails -> exit 10, logs and status uploaded, VM deletion requested
#   cpu   : GPU checks replaced (the only edits), runner on CPU with the fixture bundle and models; must publish every
#           design without overwriting the objects planted at the default destinations
#   cpu-import : as cpu, but trains f2llm only and imports the splade and nomic_li models packaged by an earlier cpu
#           simulation (PACKAGES_DIR = its work/out/package), which must reproduce their recorded dev numbers
# VENV_DIR: an environment that already satisfies requirements.txt (the cp312 wheelhouse cannot install into the local
# Python); the offline venv bootstrap itself was exercised on the real VM image by the infrastructure probe.
set -uo pipefail
S=$1; FX=$2; VENV=$3; MODE=$4; PKG=${5:-}
HERE=$(cd "$(dirname "$0")/.." && pwd)
SIM=$S/sim_$MODE; rm -rf "$SIM"; mkdir -p "$SIM/gcs/bkt/v2/reference_results" "$SIM/bin" "$SIM/work"
B=$SIM/gcs/bkt; ST=$B/runs/emb-designs/staging
# data bundle with its own manifest (as v2/manifest.json)
cp "$FX/bundle/"{corpus.parquet,queries.parquet} "$B/v2/"; cp "$FX/bundle/reference_results/metrics.csv" "$B/v2/reference_results/"
python3 - "$B/v2" <<'PY'
import hashlib, json, os, sys
d = sys.argv[1]; fs = ["corpus.parquet", "queries.parquet", "reference_results/metrics.csv"]
json.dump({"files": [{"path": f, "sha256": hashlib.sha256(open(os.path.join(d, f), "rb").read()).hexdigest()} for f in fs]},
          open(os.path.join(d, "manifest.json"), "w"))
PY
# staged models (copies, with a manifest) and a wheelhouse holding only requirements.txt
mkdir -p "$ST/models" "$ST/wheels"; cp -rL "$FX/models/"* "$ST/models/"
(cd "$ST/models" && find . -type f ! -name MANIFEST.sha256 | sort | xargs sha256sum > MANIFEST.sha256)
cp "$HERE/requirements.txt" "$ST/wheels/"
# objects already at the default destinations: must survive, and the run must publish elsewhere
mkdir -p "$B/models/splade-v2-distill-ft" "$B/results"; echo existing > "$B/models/splade-v2-distill-ft/keep.txt"
echo '{"existing": true}' > "$B/results/ft_nomic_li.json"
cat > "$SIM/bin/gcloud" <<G
#!/bin/bash
FAKE_GCS=$SIM/gcs exec python3 $HERE/tests/fake_gcloud.py "\$@"
G
ARGS="--designs splade,nomic_li,f2llm --max-len 64 --epochs 2 --batch 16 --limit-train 64 --limit-eval 60 --encode-batch 64 --budget-hours 5 --reserve-hours 0"
[ "$MODE" = "cpu" ] && ARGS="$ARGS --cpu --skip-gates"
IMPORTS=""
if [ "$MODE" = "cpu-import" ]; then
  ARGS="${ARGS/--designs splade,nomic_li,f2llm/--designs f2llm} --cpu --skip-gates --import-designs splade,nomic_li"
  for d in splade nomic_li; do n=$(cat "$PKG/$d/NAME"); mkdir -p "$B/models/prev/$n"; cp -r "$PKG/$d/model/"* "$B/models/prev/$n/"
    IMPORTS="$IMPORTS gs://bkt/models/prev/$n"; done
fi
cat > "$SIM/bin/md" <<M
#!/bin/bash
case "\$1" in
  name) echo emb-designs-sim;; zone) echo projects/1/zones/us-central1-b;;
  attributes/bucket) echo bkt;; attributes/import-models) echo "$IMPORTS";; attributes/run-id) echo sim1;; attributes/runner-args) echo "$ARGS";;
  *) exit 1;;
esac
M
chmod +x "$SIM/bin/"*
mkdir -p "$B/runs/emb-designs/sim1/code"; cp "$HERE"/{runner.py,designs.py,train_lib.py,evallib.py,requirements.txt} "$B/runs/emb-designs/sim1/code/"
ln -s "$VENV" "$SIM/work/venv"
export GCLOUD=$SIM/bin/gcloud CURL_MD=$SIM/bin/md WORKDIR=$SIM/work SHUTDOWN="echo would-shutdown" HF_HOME=$SIM/hf
if [ "$MODE" != "nogpu" ]; then
  export NVIDIA_SMI=true
  sed -e 's/assert torch.cuda.is_available(), .CUDA not available.; //' -e 's/torch.cuda.get_device_name(0)/0/' -e 's/ --require-gpu / /' \
      "$HERE/vm/startup.sh" > "$SIM/startup_test.sh"
else
  export NVIDIA_SMI=false
  cp "$HERE/vm/startup.sh" "$SIM/startup_test.sh"
fi
bash "$SIM/startup_test.sh"; rc=$?
echo "startup.sh exit $rc"
echo "--- tail of vm.log"; grep -v -E "Loading|Writing|^\s+\{\"step" "$SIM/work/vm.log" | tail -30
echo "--- status.json"; cat "$B/runs/emb-designs/sim1/status.json"
echo "--- delete requested: $(cat "$SIM/gcs/_deleted" 2>/dev/null || echo NO)"
echo "--- planted objects intact: $(cat "$B/models/splade-v2-distill-ft/keep.txt") $(cat "$B/results/ft_nomic_li.json")"
echo "--- bucket: models/ and results/"; (cd "$B" && find models results -type f | sort | sed 's/^/  /' | head -80)
echo "--- run prefix packages"; (cd "$B/runs/emb-designs/sim1" && find package -maxdepth 2 2>/dev/null | sort | head -20)
exit $rc
