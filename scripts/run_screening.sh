#!/bin/bash
# Start (or resume) the Screening queue detached from the terminal; safe to run again at any time.
cd "$(dirname "$0")/.."
export WARDEN_DATA_ROOT=${WARDEN_DATA_ROOT:-$HOME/data/rival10/RIVAL10}
mkdir -p results/screening
echo "[screening launch $(date +%T)]" >> results/screening/queue.log
setsid nohup bash -c '.venv/bin/python scripts/screening_queue.py >> results/screening/queue.log 2>&1; echo "QUEUE_EXIT=$?" >> results/screening/queue.log' > /dev/null 2>&1 < /dev/null &
