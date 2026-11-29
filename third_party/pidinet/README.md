# PiDiNet (vendored, unmodified)

Source: https://github.com/hellozhuo/pidinet (models/ only, commit on master as of 2026-11-29), Su et al., ICCV 2021.
License: see LICENSE (research use; commercial use requires contacting the authors).
Used only to build the generic-edge target of arm C, offline, via `python scripts/build_cache.py pidinet`.
Weights are not vendored: build_cache.py downloads `trained_models/table5_pidinet.pth` and checks its sha256.
