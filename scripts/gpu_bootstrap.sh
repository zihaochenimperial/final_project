#!/bin/bash
# One-shot setup on a rented GPU server (see docs/GPU_RUNBOOK.md). Idempotent.
#   export WARDEN_DATA_ROOT=/data/rival10/RIVAL10      # where the dataset should live
#   bash scripts/gpu_bootstrap.sh
set -euo pipefail
cd "$(dirname "$0")/.."
: "${WARDEN_DATA_ROOT:?set WARDEN_DATA_ROOT, e.g. /data/rival10/RIVAL10}"
ZIP_SHA=91d5ac026e9246be9dc33ba4b841cc81e56c232fb6f5c74ae139439b81179ad8
ZIP_URL='https://app.box.com/index.php?rm=box_download_shared_file&shared_name=iflviwl5rbdgtur1rru3t8f7v2vp0gww&file_id=f_944375052992'

command -v jq >/dev/null || { echo "install jq first (needed by the Claude Code hooks)"; exit 1; }
command -v uv >/dev/null || curl -LsSf https://astral.sh/uv/install.sh | sh
export PATH="$HOME/.local/bin:$PATH"

# 1. environment (CUDA torch wheels from PyPI)
[ -d .venv ] || uv venv
uv pip install -e ".[dev,train]"

# 2. data: download once, verify the zip hash, unzip read-only
if [ ! -d "$WARDEN_DATA_ROOT/meta" ]; then
  parent=$(dirname "$WARDEN_DATA_ROOT"); mkdir -p "$parent"
  [ -f "$parent/rival10.zip" ] || curl -L "$ZIP_URL" -o "$parent/rival10.zip"
  echo "$ZIP_SHA  $parent/rival10.zip" | sha256sum -c -
  unzip -q "$parent/rival10.zip" -d "$parent"
  chmod -R a-w "$WARDEN_DATA_ROOT"
fi
mkdir -p data/raw && ln -sfn "$WARDEN_DATA_ROOT" data/raw/rival10

# 3. integrity: data manifest (generated and committed by the HUMAN, once) + split hash
if [ ! -f data/MANIFEST_rival10_v1.sha256 ]; then
  echo "Data MANIFEST missing. The zip hash already matched, so as the human run once:"
  echo "  .venv/bin/python scripts/manifest.py data --root data/raw/rival10"
  echo "  git add data/MANIFEST_rival10_v1.sha256 && git commit -m 'Freeze RIVAL10 data manifest v1' && git push origin main"
  echo "then re-run this script."; exit 1
fi
.venv/bin/python scripts/verify_data.py --expect-split-hash db8e02781343b5b4a1403f0f4dc012654d6f1af1f9bd799b0b814728d4a201a8

# 4. caches (deterministic; re-created on the server rather than copied)
.venv/bin/python scripts/build_cache.py pidinet --batch 64

# 5. tests incl. real-data smoke
.venv/bin/python -m pytest -q -p no:warnings
.venv/bin/python -c "import torch; print('CUDA', torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else '')"
echo "bootstrap OK -> next: docs/GPU_RUNBOOK.md §3"
