# Environment for echo_diffusion jobs on NCSA Delta. Copy to delta/env.sh (git-ignored) and set
# PROJECT_CODE below. Sourced by delta/setup.sh, delta/preprocess.sbatch and every ablation job.
#
# PROJECT_CODE is your project's local code: the part before "-delta-gpu" in the account name
# that `accounts` prints (check the folder with `ls /work/hdd`). Your username comes from $USER.
# PyTorch comes from Delta's conda module; a venv on top (--system-site-packages) adds the few
# remaining packages. Check the module name with `module spider pytorch-conda`.
PROJECT_CODE=CHANGE_ME
PYTORCH_MODULE=pytorch-conda/2.8

if [ "$PROJECT_CODE" = "CHANGE_ME" ]; then
  echo "delta/env.sh: set PROJECT_CODE (see the comment at the top of the file)" >&2
  return 1 2>/dev/null || exit 1
fi

module load "$PYTORCH_MODULE"

export ECHO_WORK="/work/hdd/$PROJECT_CODE/$USER"
export ECHO_VENV="$ECHO_WORK/venvs/echo_diffusion"   # created by delta/setup.sh
export TORCH_HOME="$ECHO_WORK/torch_cache"           # pretrained weights (prefetched by setup.sh)
export OMP_NUM_THREADS=8

if [ -f "$ECHO_VENV/bin/activate" ]; then
  source "$ECHO_VENV/bin/activate"
fi
