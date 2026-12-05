#!/usr/bin/env bash
#SBATCH --job-name=kline_sweep
#SBATCH --output=slurm_logs/%x_%A_%a.out
#SBATCH --array=0-5
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --qos=dw87

# Settings sweep before the full run (docs/kline_data_plan.md section 14): 40 universe tickers drawn with a set seed, one
# setting per array task, scored on validation only (--validate-only computes no test number).
# Usage:
#     sbatch scripts/sbatch_kline_sweep.sh
#     python -m kline_model.sweep results/kline_sweep      # table, best validation log loss first
# Then run the full job with the winning flags, e.g. sbatch scripts/sbatch_kline.sh --optimizer muon

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(dirname "${BASH_SOURCE[0]}")/..}"
mkdir -p slurm_logs

NAMES=(base muon lr_1e-3 wide deep muon_wide)
FLAGS=(
  ""
  "--optimizer muon"
  "--lr 1e-3"
  "--d-model 96"
  "--layers 3"
  "--optimizer muon --d-model 96"
)
i="${SLURM_ARRAY_TASK_ID:?run this with sbatch: it is an array job}"
name="${NAMES[$i]}"

export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"
if [ ! -x .venv/bin/python ]; then
  echo "Missing .venv: run 'bash scripts/setup.sh' on the login node first." >&2
  exit 1
fi
if [ ! -e data/universe ]; then
  echo "Missing cached input data/universe: compute nodes have no internet. Run 'python -m kline_model.data' on the login node first." >&2
  exit 1
fi
source .venv/bin/activate

echo "Sweep setting $i: $name (${FLAGS[$i]:-defaults})"
read -r -a extra <<< "${FLAGS[$i]}"
python -u -m kline_model.train --sample 40 --epochs 12 --validate-only --gpu-data --bf16 \
  --batch-size 1024 --out "results/kline_sweep/$name" ${extra[@]+"${extra[@]}"}
