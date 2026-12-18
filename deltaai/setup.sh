#!/bin/bash
# One-time setup on a DeltaAI login node, from the repository root:
#     bash deltaai/setup.sh
# Creates the venv on top of the PyTorch module, installs the missing packages (aarch64 wheels),
# downloads the pretrained weights jobs need (VGG16 for the perceptual loss, R(2+1)D-18 Kinetics
# for the EF regressor) into $TORCH_HOME, and runs the unit tests on CPU.
set -euo pipefail
cd "$(dirname "$0")/.."

if [ ! -f deltaai/env.sh ]; then
  echo "Copy deltaai/env.example.sh to deltaai/env.sh and set PROJECT_CODE in it first." >&2
  exit 1
fi
set +u; source deltaai/env.sh; set -u

if [ ! -d "/work/nvme/$PROJECT_CODE" ]; then
  echo "/work/nvme/$PROJECT_CODE does not exist: check PROJECT_CODE in deltaai/env.sh (ls /work/nvme)" >&2
  exit 1
fi

if [ ! -f "$ECHO_VENV/bin/activate" ]; then
  echo "Creating venv at $ECHO_VENV"
  mkdir -p "$(dirname "$ECHO_VENV")"
  python -m venv --system-site-packages "$ECHO_VENV"
fi
source "$ECHO_VENV/bin/activate"
mkdir -p "$TORCH_HOME"

# Install only what the module does not already provide (keeps the module's torch and numpy).
python -m pip install --quiet --upgrade pip
for mod_pkg in pandas:pandas yaml:pyyaml tqdm:tqdm pytest:pytest; do
  mod=${mod_pkg%%:*}; pkg=${mod_pkg##*:}
  python -c "import $mod" 2>/dev/null || python -m pip install --quiet "$pkg"
done
# Headless OpenCV (no display libraries on compute nodes); PyPI has aarch64 wheels.
python -c "import cv2" 2>/dev/null || python -m pip install --quiet opencv-python-headless

python - <<'EOF'
import platform, sys
import cv2, numpy, pandas, torch, torchvision, yaml
print(f"{platform.machine()}  python {sys.version.split()[0]}  torch {torch.__version__}  "
      f"torchvision {torchvision.__version__}  numpy {numpy.__version__}  pandas {pandas.__version__}  "
      f"opencv {cv2.__version__}")
major, minor = (int(x) for x in torch.__version__.split(".")[:2])
assert (major, minor) >= (2, 1), "echo_diffusion needs torch >= 2.1"
EOF

echo "Downloading pretrained weights into $TORCH_HOME"
python -c "
import torchvision.models as m
m.vgg16(weights='IMAGENET1K_V1')
m.video.r2plus1d_18(weights='KINETICS400_V1')
print('weights ready')"

echo "Running unit tests (CPU)"
python -m pytest -q tests
echo "Setup complete. Check the GPU on a compute node with:"
echo "  srun --account=<code>-dtai-gh --partition=ghx4 --gpus-per-node=1 --cpus-per-task=8 --mem=16g --time=00:10:00 \\"
echo "       bash -c 'source deltaai/env.sh && python -c \"import torch; print(torch.cuda.get_device_name(0), torch.cuda.is_bf16_supported())\"'"
