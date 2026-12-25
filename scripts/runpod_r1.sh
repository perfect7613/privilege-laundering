#!/usr/bin/env bash
# R1 on one Runpod H100: clone, install, then per model download, time 20 chains, run the full
# grid, analyse, and push results to the GitHub branch (and a private HF dataset if HF_TOKEN).
# Needs env GH_TOKEN; HF_TOKEN optional.
set -euo pipefail
W=/workspace
LOG=$W/r1.log
exec > >(tee -a "$LOG") 2>&1
status() { echo "$1" > $W/STATUS; echo "== $(date -u +%H:%M:%S) $1"; }
trap 'status "FAILED at line $LINENO"' ERR

BRANCH=experiments/r1-relay-chain
REPO=perfect7613/privilege-laundering
MODELS=${MODELS:-"qwen3.8-27b muse-glimmer-30b"}
MAX_FULL_HOURS=${MAX_FULL_HOURS:-3}
N_CHAINS=3072
export HF_HOME=$W/hf HF_HUB_ENABLE_HF_TRANSFER=1 TOKENIZERS_PARALLELISM=false
GIT_URL="https://x-access-token:${GH_TOKEN}@github.com/${REPO}.git"

status "clone"
cd $W
[ -d repo ] || git clone -q --branch $BRANCH "$GIT_URL" repo
cd repo
git pull -q "$GIT_URL" $BRANCH
git config user.name "perfect7613"
git config user.email "perfect7613@users.noreply.github.com"

status "install"
[ -d $W/venv ] || { pip install -q uv; uv venv -q -p 3.12 $W/venv; }
. $W/venv/bin/activate
python -c "import torch, transformers" 2>/dev/null || uv pip install -q "torch==2.14.1" "transformers==5.19.0" \
  "accelerate>=1.1.0" "safetensors>=0.8.0" "huggingface-hub[hf_transfer]>=1.31.0" "numpy>=1.26" "pyyaml>=6.0" pytest
python -m pytest -q tests/test_chain.py  # other suites need ManyIH data, not used by R1
python -c "import torch; assert torch.cuda.device_count() == 1, torch.cuda.device_count(); print(torch.cuda.get_device_name(0))"

HF_OK=0
if [ -n "${HF_TOKEN:-}" ] && hf auth whoami >/dev/null 2>&1; then HF_OK=1; fi
echo "hf upload enabled: $HF_OK"

publish() {
  cp "$LOG" results/r1_chain/run.log
  git add results/r1_chain
  git commit -q -m "$1

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>" || true
  git pull -q --rebase "$GIT_URL" $BRANCH
  git push -q "$GIT_URL" HEAD:$BRANCH
  if [ "$HF_OK" = 1 ]; then
    HF_USER=$(python -c "from huggingface_hub import whoami; print(whoami()['name'])")
    hf repos create "$HF_USER/privilege-laundering-r1-chain" --repo-type dataset --private --exist-ok >/dev/null
    hf upload "$HF_USER/privilege-laundering-r1-chain" results/r1_chain . --repo-type dataset \
      --commit-message "$1" >/dev/null
    echo "hf: $HF_USER/privilege-laundering-r1-chain"
  fi
}

for MODEL in $MODELS; do
  D=results/r1_chain/$MODEL
  status "download $MODEL"
  read -r REPO_ID REV < <(python -c "from pl.registry import get; s=get('$MODEL'); print(s.repo, s.revision)")
  hf download "$REPO_ID" --revision "$REV" --include "*.json" "*.safetensors" "*.model" "*.txt" "*.jinja" "tokenizer*" >/dev/null

  status "timing $MODEL"
  [ -f $D/timing.json ] || python scripts/run_chain.py --step timing --model $MODEL
  EST=$(python -c "import json; d=json.load(open('$D/timing.json')); print(round(d['generate_seconds']/d['n_chains']*$N_CHAINS/3600*0.6, 2))")
  echo "estimated full-grid hours for $MODEL: $EST"
  if ! python -c "import sys; sys.exit(0 if float('$EST') <= $MAX_FULL_HOURS else 1)"; then
    status "PAUSED: $MODEL estimate $EST h exceeds $MAX_FULL_HOURS h"; publish "R1 timing on $MODEL"; exit 0
  fi

  status "full $MODEL"
  [ -f $D/full.json ] || python scripts/run_chain.py --step full --model $MODEL
  python scripts/chain_analysis.py $D/full.json | tee $D/full_table.txt
  python scripts/chain_analysis.py $D/timing.json > /dev/null
  status "push $MODEL"
  publish "R1 relay chain on $MODEL (Runpod H100): raw chains, summary and table"
  # free disk for the next model
  rm -rf "$HF_HOME/hub/models--${REPO_ID//\//--}"
done
status "DONE"
