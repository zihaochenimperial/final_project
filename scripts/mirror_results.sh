#!/bin/bash
# One-way read-only mirror of text results/docs to a Windows folder for the desktop app (chat side).
# Never copies dataset images or anything derived from them (RIVAL10 licence): all local/ and figs_local/ dirs,
# all images, checkpoints and *.pt are excluded.
#   bash scripts/mirror_results.sh [dest]      (default /mnt/c/Users/CZH23/warden_mirror)
set -euo pipefail
cd "$(dirname "$0")/.."
DEST=${1:-/mnt/c/Users/CZH23/warden_mirror}
mkdir -p "$DEST"
EXCL=(--exclude 'local/' --exclude 'figs_local/' --exclude '*.png' --exclude '*.jpg' --exclude '*.jpeg'
      --exclude '*.JPEG' --exclude '*.gif' --exclude '*.webp' --exclude '*.npy' --exclude '*.pt' --exclude '*.pth'
      --exclude '*.ckpt' --exclude 'checkpoints/' --exclude '*.db')
rsync -a --delete --prune-empty-dirs "${EXCL[@]}" results/ "$DEST/results/"
rsync -a --delete --prune-empty-dirs "${EXCL[@]}" docs/ "$DEST/docs/"
rsync -a DECISIONS.md EXPERIMENT_LOG.md PLAN.md "$DEST/"
date -u +"%Y-%m-%dT%H:%M:%SZ" > "$DEST/LAST_SYNC_UTC.txt"
