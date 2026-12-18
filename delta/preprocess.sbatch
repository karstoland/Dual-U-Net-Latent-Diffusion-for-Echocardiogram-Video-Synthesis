#!/bin/bash
#SBATCH --job-name=echo-preprocess
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=32G
#SBATCH --time=03:00:00
#SBATCH --output=preprocess-%j.out
#
# Decodes every EchoNet AVI into a .npy cache (~22 GB) and estimates heart rates. Safe to
# resubmit after a time-out: finished videos are kept and only the rest are processed. Submit from
# the repository root with your account and a partition, e.g. a CPU allocation:
#     sbatch --account=<project>-delta-cpu --partition=cpu delta/preprocess.sbatch <data_root> <cache_dir>
# or, if you only have GPU hours, a GPU partition (one GPU is requested but not used):
#     sbatch --account=<project>-delta-gpu --partition=gpuA40x4 --gpus-per-node=1 \
#            delta/preprocess.sbatch <data_root> <cache_dir>
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
set +u; source delta/env.sh; set -u
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1   # parallelism comes from the worker processes
DATA=${1:?usage: preprocess.sbatch <data_root> <cache_dir>}
CACHE=${2:?usage: preprocess.sbatch <data_root> <cache_dir>}
python scripts/preprocess.py --root "$DATA" --cache-dir "$CACHE" --workers "${SLURM_CPUS_PER_TASK:-16}"
