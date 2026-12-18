#!/bin/bash
#SBATCH --job-name=echo-preprocess
#SBATCH --partition=ghx4
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=64
#SBATCH --mem=96G
#SBATCH --gpus-per-node=1
#SBATCH --time=03:00:00
#SBATCH --output=preprocess-%j.out
#
# Decodes every EchoNet AVI into a .npy cache (~22 GB) and estimates heart rates. Safe to
# resubmit after a time-out: finished videos are kept and only the rest are processed. DeltaAI has no
# CPU-only partition, so this runs on one GH200's share of a node (64 of its 72 cores; the GPU is
# idle, about 1 SU per hour). Submit from the repository root:
#     sbatch --account=<code>-dtai-gh deltaai/preprocess.sbatch <data_root> <cache_dir>
# A smaller, shorter request often starts sooner (backfill), e.g. add
#     --cpus-per-task=32 --mem=64G --time=01:00:00
# The worker count follows the CPUs granted, and a timed-out run resumes when resubmitted.
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
set +u; source deltaai/env.sh; set -u
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1   # parallelism comes from the worker processes
DATA=${1:?usage: preprocess.sbatch <data_root> <cache_dir>}
CACHE=${2:?usage: preprocess.sbatch <data_root> <cache_dir>}
python scripts/preprocess.py --root "$DATA" --cache-dir "$CACHE" --workers "${SLURM_CPUS_PER_TASK:-16}"
