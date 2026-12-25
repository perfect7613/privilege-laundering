#!/usr/bin/env bash
# R2 on the same pod after R1: Muse frozen-head knockout, direct vs one hop. Publishes like R1.
set -euo pipefail
W=/workspace; LOG=$W/r2.log
exec > >(tee -a "$LOG") 2>&1
status() { echo "$1" > $W/STATUS; echo "== $(date -u +%H:%M:%S) $1"; }
trap 'status "FAILED R2 at line $LINENO"' ERR
BRANCH=experiments/r1-relay-chain; REPO=perfect7613/privilege-laundering
GIT_URL="https://x-access-token:${GH_TOKEN}@github.com/${REPO}.git"
export HF_HOME=$W/hf HF_HUB_ENABLE_HF_TRANSFER=1 TOKENIZERS_PARALLELISM=false
cd $W/repo && git pull -q --rebase "$GIT_URL" $BRANCH
. $W/venv/bin/activate
status "R2 download"
read -r REPO_ID REV < <(python -c "from pl.registry import get; s=get('muse-glimmer-30b'); print(s.repo, s.revision)")
hf download "$REPO_ID" --revision "$REV" --include "*.json" "*.safetensors" "*.model" "*.txt" "*.jinja" "tokenizer*" >/dev/null
status "R2 smoke"
[ -f results/r2_heads/muse-glimmer-30b/smoke.json ] || python scripts/run_r2.py --limit 64 --random-sets 1
status "R2 full"
[ -f results/r2_heads/muse-glimmer-30b/full.json ] || python scripts/run_r2.py --random-sets 25
cp "$LOG" results/r2_heads/run.log
git add results/r2_heads
git commit -q -m "R2 frozen-head knockout on Muse, direct vs one hop (Runpod H100)

Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>" || true
git pull -q --rebase "$GIT_URL" $BRANCH && git push -q "$GIT_URL" HEAD:$BRANCH
if [ -n "${HF_TOKEN:-}" ]; then
  HF_USER=$(python -c "from huggingface_hub import whoami; print(whoami()['name'])")
  hf repos create "$HF_USER/privilege-laundering-r1-chain" --repo-type dataset --private --exist-ok >/dev/null
  hf upload "$HF_USER/privilege-laundering-r1-chain" results/r2_heads r2_heads --repo-type dataset \
    --commit-message "R2 frozen-head knockout" >/dev/null && echo "hf: uploaded r2"
fi
status "R2 DONE"
