#!/usr/bin/env bash
# One-time setup on the supercomputer LOGIN node (needs internet): venv + data caches.
# Usage: bash scripts/setup.sh

set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."

uv venv --python 3.12
uv pip install -r requirements.txt -r api/requirements.txt   # pipeline + training, and the Candle Compass API
.venv/bin/python fetch_data.py
.venv/bin/python -m kline_model.data   # K-line model universe (data/universe/)
mkdir -p slurm_logs

echo "Setup done. Submit with: sbatch scripts/sbatch_train.sh, or for the K-line model sbatch scripts/sbatch_kline_sweep.sh then sbatch scripts/sbatch_kline.sh"
