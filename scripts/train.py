#!/usr/bin/env python
"""Hydra training entry point (TASK-006..009). Needs `uv pip install -e .[train]`.

Contract (enforced by fairness-check in run mode), every run must write results/runs/<run_id>.json with:
  arm, split_hash, n_params, train_steps, n_search_trials, epochs, batch_size, backbone,
  eval_version, seed_list, aux_grad_ratio, boundary_pos_pixels (B/C only), git_sha, config_hash, wandb_id
and call scripts/verify_data.py before the first step. Never load the test split here.
"""
raise SystemExit("train.py not implemented yet: see handoff/TASK-006.md")
