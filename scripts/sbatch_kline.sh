#!/usr/bin/env bash
#SBATCH --job-name=kline_model
#SBATCH --output=slurm_logs/%x_%j.out
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=06:00:00
#SBATCH --qos=dw87

# Train the pooled K-line up/down model, calibrate it, run the honesty gate and export ONNX.
# Before submitting, on the login node (compute nodes may have no internet):
#     python -m kline_model.data            # cache every universe ticker + SPY + VIX in data/universe/
# Usage:
#     sbatch scripts/sbatch_kline.sh                      # defaults
#     sbatch scripts/sbatch_kline.sh --d-model 96 --layers 3
#     sbatch scripts/sbatch_kline.sh --optimizer muon       # the sweep's winning flags (sbatch_kline_sweep.sh)
# Afterwards commit saved_models/kline/ (model.onnx, meta.json, report.md; model.pt is optional).

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(dirname "${BASH_SOURCE[0]}")/..}"
mkdir -p slurm_logs

export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"
if [ ! -x .venv/bin/python ]; then
  echo "Missing .venv: run 'bash scripts/setup.sh' on the login node first." >&2
  exit 1
fi
for f in data/universe; do
  if [ ! -e "$f" ]; then
    echo "Missing cached input $f: compute nodes have no internet. Run 'python -m kline_model.data' on the login node first." >&2
    exit 1
  fi
done
source .venv/bin/activate

python -c "import torch; print('Torch', torch.__version__, '| CUDA available:', torch.cuda.is_available())"

python -u -m kline_model.train --batch-size 1024 --gpu-data --bf16 "$@"
