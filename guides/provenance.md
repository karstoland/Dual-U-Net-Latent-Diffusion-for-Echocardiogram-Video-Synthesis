# Source and environment notes

## What this snapshot represents

This is a fresh export of the paper's source tree. It has no inherited Git history. The parent checkout was at `a2f406ee28d766b1b820e520309bbc2639ff106e` with updates to `scripts/echoxflow_pilot.py`, `scripts/vae_recon_check.py`, `tests/test_echoxflow_pilot.py` and `tests/test_reliability.py`. The snapshot includes all four updates. They include the per-analysis EchoXFlow export and corrected reconstruction subset labels. The research scripts and model implementations preserve that working tree’s executable logic. The public smoke test now isolates all generated files in a temporary directory and ignores machine-specific overrides. Explanatory text, local path templates, aggregate analyses, guides and publication controls were prepared separately for this export.

Screening used revisions from `3d665ed` through `38ac1bc`. The full-scale plan reported `38ac1bc+dirty`. The local changes at execution time were not archived. Metrics from the full-scale mixed, synthetic-only and reconstruction runs include a targeting option present in `a2f406e`. This is consistent with that change but does not identify the exact revision. The option was unset, which leaves regressor training unchanged. The real-data references ran earlier code. A stage hash excludes code, data contents and some runtime settings, including preview frequency. Matching stage identifiers cannot establish exact historical source equivalence. A resumed generator also lacks its original random-number state. Use a fresh output root for every independent reproduction.

The full-scale run is complete. Its 24 planned stages ran from 5 to 17 December 2026. The separate reconstruction evaluation also finished. In `results/full_scale`, `runs.csv` and `summary.csv` are unmodified output of `scripts/ablate.py collect`, run after the last stage. Job timestamps give 115.1 GPU-hours for the stages and 5.3 for the reconstruction evaluation. The paper's projected and elapsed hours differ from a billing statement.

## Environments

- The aggregate comparison scripts use the Python standard library. They can run without a GPU, model weights, clinical data, or the EchoXFlow toolkit.
- `requirements.txt` gives the research software dependencies. The optional `requirements-validation.txt` records direct package versions from local CPU validation on Python 3.12.8. It uses headless OpenCV in place of the GUI package. Use one requirements file per environment. The validation list omits transitive dependencies. The separate `requirements-cpu.txt` records the direct versions of the Windows environment used for this release check.
- Training jobs used a GH200 on DeltaAI with the `python/miniforge3_pytorch/2.10.0` module and CUDA 12.9. The table below records a post-training check of the project environment.
- The authors recorded Python 3.13.14, toolkit 1.1.0 at short commit `e0af26a`, huggingface_hub 2.5.0, NumPy 2.5.5, pandas 3.1.1 and opencv-python 5.1.0.95 for the EchoXFlow pilot. The installed toolkit metadata resolves the short revision to `e0af26af6e7b6fed17611a04966cdf18f877a23a`. The separate `requirements-echoxflow.txt` pins that revision and direct packages including Zarr 3.4.2. This differs from the dataset revision in the fetch command. No copy of the toolkit is bundled.

### DeltaAI software versions

After training, the authors sourced `deltaai/env.sh` on a DeltaAI login node and inspected the active Python interpreter and imported packages. The setup activates the module’s base Conda environment and layers a Python virtual environment with access to system packages on top. A Conda export alone can omit packages installed in the virtual environment.

| Component | Observed version |
| --- | --- |
| Python | 3.12.9 |
| PyTorch | 2.10.0+cu129 |
| torchvision | 0.25.0+cu129 |
| PyTorch CUDA build | 12.9 |
| cuDNN | 9.10.2 (reported as 91002) |
| NumPy | 2.4.2 |
| pandas | 3.0.1 |
| OpenCV (`cv2`) | 5.0.0 |
| PyYAML (`yaml`) | 6.0.3 |
| tqdm | 4.67.1 |

This check documents the environment available after the experiments. It cannot establish the exact versions for every original job or the GPU driver on the compute nodes. The versions describe imported modules and are separate from the CPU validation and EchoXFlow environments. The two inventories below document the package versions visible after training. Use the [cluster setup instructions](cluster.md#deltaai-setup) for installation.

- [Conda base inventory](../environments/deltaai/environment-deltaai.yml) preserves 297 Conda package records with build identifiers and 69 pip entries from the base environment. We replaced the environment name and removed the local installation prefix. The export targets Linux on ARM64.
- [Python package inventory](../environments/deltaai/requirements-deltaai.txt) covers all 224 distributions reported by `python -m pip freeze` in the active environment. It retains 77 explicit pins. For the other 147 entries, pip reported local build paths. We removed those paths and listed matching Conda packages in comments. These matches describe the base environment and cannot independently establish the versions loaded by Python.

The cross-references match package names after normalizing capitalization, hyphens, underscores and periods. Three Python distributions use different Conda names. We matched `fastjsonschema` to `python-fastjsonschema`, `nbconvert` to `nbconvert-core` and `tzdata` to `python-tzdata`. The last match distinguishes Python timezone data from the system package. Where two Conda names normalize to the same name, both are listed.

The headless OpenCV distribution appears in the active Python inventory as `opencv-python-headless==5.0.0.93`. The imported module reported `cv2.__version__` of 5.0.0. Similarly, `nvidia-cudnn-cu12==9.10.2.21` is the package build for the cuDNN runtime that PyTorch reported as 9.10.2.

The inventories include software supplied by the cluster for other workloads. They are intended for comparison. Neither file is a portable installation recipe. In particular, the pip inventory omits local builds from its active requirements and the Conda inventory excludes the project’s virtual environment.

To repeat the check after [setting up DeltaAI](cluster.md), run the following from the repository root.

```bash
source deltaai/env.sh
python - <<'PY'
import platform
import torch, torchvision, numpy, pandas, cv2, yaml, tqdm

print("Python", platform.python_version())
for module in (torch, torchvision, numpy, pandas, cv2, yaml, tqdm):
    print(module.__name__, module.__version__)
print("CUDA build", torch.version.cuda)
print("cuDNN", torch.backends.cudnn.version())
PY
```

## Verification and future releases

`SHA256SUMS` covers every shipped file except itself. Run `python -B analysis/verify.py` before installing packages, creating local settings or running experiments in the tree. The checker detects unexpected files outside Git internals. It verifies consistency with this snapshot, but cannot establish authenticity of an untrusted manifest or permission to share changed content.

The comparison script regenerates the reported contrasts from run-level aggregates. Different seeds are paired by their numeric identifiers. The original paper-production scripts, manuscript templates, private logs, patient-level analyses and per-preview measurements are excluded. To reproduce further results, use the original execution and evaluation scripts on independently authorized data. The packaging workflow does not assign a license, reserve a DOI or publish a repository.
