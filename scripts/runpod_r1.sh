#!/usr/bin/env bash
# R1 on one Runpod H100: clone, install, download, time 20 chains, run the full grid, analyse,
# push results to the GitHub branch and a private HF dataset, then remove this pod.
# Needs env: GH_TOKEN (push to the repo); HF_TOKEN optional (HF upload skipped without it).
set -euo pipefail
W=/workspace
LOG=$W/r1.log
exec > >(tee -a "$LOG") 2>&1
status() { echo "$1" > $W/STATUS; echo "== $(date -u +%H:%M:%S) $1"; }
trap 'status "FAILED at line $LINENO"' ERR

BRANCH=experiments/r1-relay-chain
REPO=perfect7613/privilege-laundering
MODEL=${MODEL:-qwen3.8-27b}
MAX_FULL_HOURS=${MAX_FULL_HOURS:-3}
export HF_HOME=$W/hf HF_HUB_ENABLE_HF_TRANSFER=1 TOKENIZERS_PARALLELISM=false

status "clone"
cd $W
[ -d repo ] || git clone -q --branch $BRANCH "https://x-access-token:${GH_TOKEN}@github.com/${REPO}.git" repo
cd repo
git config user.name "perfect7613"
git config user.email "perfect7613@users.noreply.github.com"

status "install"
pip install -q uv
uv venv -q -p 3.12 $W/venv
. $W/venv/bin/activate
uv pip install -q "torch==2.14.1" "transformers==5.19.0" "accelerate>=1.1.0" "safetensors>=0.8.0" \
  "huggingface-hub[hf_transfer]>=1.31.0" "numpy>=1.26" "pyyaml>=6.0" pytest
python -m pytest -q --ignore=tests/test_model_hooks.py
python -c "import torch; assert torch.cuda.device_count() == 1, torch.cuda.device_count(); print(torch.cuda.get_device_name(0))"

HF_OK=0
if [ -n "${HF_TOKEN:-}" ] && hf auth whoami >/dev/null 2>&1; then HF_OK=1; fi
echo "hf upload enabled: $HF_OK"

status "download"
read -r REPO_ID REV < <(python -c "from pl.registry import get; s=get('$MODEL'); print(s.repo, s.revision)")
hf download "$REPO_ID" --revision "$REV" --include "*.json" "*.safetensors" "*.model" "*.txt" "*.jinja" "tokenizer*" >/dev/null

status "timing"
[ -f results/r1_chain/$MODEL/timing.json ] || python scripts/run_chain.py --step timing --model $MODEL
EST=$(python - <<EOF
import json; d=json.load(open("results/r1_chain/$MODEL/timing.json"))
per = d["generate_seconds"] / d["n_chains"]
print(round(per * 2688 / 3600 * 0.6, 2))  # batching full-size groups is faster than 20-chain batches
EOF
)
echo "estimated full-grid hours (rough upper-ish): $EST"
if python -c "import sys; sys.exit(0 if float('$EST') <= $MAX_FULL_HOURS else 1)"; then :; else
  status "PAUSED: estimate $EST h exceeds $MAX_FULL_HOURS h"; exit 0
fi

status "full"
[ -f results/r1_chain/$MODEL/full.json ] || python scripts/run_chain.py --step full --model $MODEL
python scripts/chain_analysis.py results/r1_chain/$MODEL/full.json | tee results/r1_chain/$MODEL/full_table.txt
python scripts/chain_analysis.py results/r1_chain/$MODEL/timing.json > /dev/null
cp "$LOG" results/r1_chain/$MODEL/run.log

status "push"
git add results/r1_chain
git commit -q -m "R1 relay chain on $MODEL (Runpod H100): raw chains, summary and log

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"
git push -q "https://x-access-token:${GH_TOKEN}@github.com/${REPO}.git" HEAD:$BRANCH
if [ "$HF_OK" = 1 ]; then
  HF_USER=$(hf auth whoami | head -1 | awk '{print $NF}')
  hf repo create "$HF_USER/privilege-laundering-r1-chain" --repo-type dataset --private --exist-ok >/dev/null
  hf upload "$HF_USER/privilege-laundering-r1-chain" results/r1_chain . --repo-type dataset \
    --commit-message "R1 relay chain on $MODEL" >/dev/null
  echo "hf: $HF_USER/privilege-laundering-r1-chain"
fi
status "DONE"
