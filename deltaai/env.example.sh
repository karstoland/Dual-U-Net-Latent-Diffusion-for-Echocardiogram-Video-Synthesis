# Environment for echo_diffusion jobs on NCSA DeltaAI. Copy to deltaai/env.sh (git-ignored) and
# set PROJECT_CODE below. Sourced by deltaai/setup.sh, deltaai/preprocess.sbatch and every
# ablation job.
#
# PROJECT_CODE is your project's local code: the part before "-dtai-gh" in the account name that
# `accounts` prints, which is also the folder name under /work/hdd and /work/nvme
# (check with `ls /work/nvme`). Your username is filled in from $USER.
PROJECT_CODE=CHANGE_ME
PYTORCH_MODULE=python/miniforge3_pytorch/2.10.0   # `module avail python/miniforge3_pytorch`; pinned on purpose

if [ "$PROJECT_CODE" = "CHANGE_ME" ]; then
  echo "deltaai/env.sh: set PROJECT_CODE (see the comment at the top of the file)" >&2
  return 1 2>/dev/null || exit 1
fi

# PyTorch comes from DeltaAI's module (aarch64 + CUDA builds). `conda activate base` sets the
# library paths it needs. A venv on top (--system-site-packages) adds the remaining packages.
module load "$PYTORCH_MODULE"
eval "$(conda shell.bash hook)"
conda activate base

export ECHO_NVME="/work/nvme/$PROJECT_CODE/$USER"
export ECHO_VENV="$ECHO_NVME/venvs/echo_diffusion"   # created by deltaai/setup.sh
export TORCH_HOME="$ECHO_NVME/torch_cache"           # pretrained weights (prefetched by setup.sh)
export OMP_NUM_THREADS=8

if [ -f "$ECHO_VENV/bin/activate" ]; then
  source "$ECHO_VENV/bin/activate"
fi
