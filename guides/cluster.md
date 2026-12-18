# Reproduction guide

Use Bash from the repository root. [The aggregate workflow](../README.md) does not require clinical data. For a private rerun, read [the access notes](access.md) first. The instructions below document the experiments. Follow your own permissions and computing allocation. Submitting jobs uses resources.

## Offline tests with simulated data

Create the environment outside the release. The examples assume Python 3.12 and a Linux shell. Choose an appropriate PyTorch build for your system.

```bash
python -m venv ../echo-env
source ../echo-env/bin/activate
python -m pip install -r requirements.txt
python -m pytest -q tests
python tests/smoke_test.py
```

Bash must be executable by Python for the Slurm logging test. The smoke test creates procedural moving shapes, trains tiny networks and runs evaluation. It uses a temporary directory with its own copy of the tiny configuration so it cannot pick up private local settings or reuse earlier checkpoints. The smoke test checks wiring, not scientific accuracy. It does not fetch patient data.

### CPU validation on Windows

Use a separate Python 3.12 environment. The following PowerShell commands assume that Python 3.12 and Git for Windows are installed. The two versioned PyTorch packages use the CPU wheel index. The other direct packages match the release check. For the earlier validation environment see [provenance](provenance.md).

```powershell
py -3.12 -m venv ../echo-cpu
$python = "../echo-cpu/Scripts/python.exe"
$env:Path = "$env:ProgramFiles/Git/bin;" + $env:Path
$env:OMP_NUM_THREADS = "2"
$env:MKL_NUM_THREADS = "2"
$env:PYTHONDONTWRITEBYTECODE = "1"
& $python -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.14.0 torchvision==0.29.0
& $python -m pip install -r requirements-cpu.txt
& $python -m pytest -q -p no:cacheprovider tests
& $python tests/smoke_test.py
```

## Data and local settings

Keep the original `FileList.csv`, `VolumeTracings.csv` and `Videos/` together in your approved private EchoNet-Dynamic directory. For local runs copy `configs/local.example.yaml` to `configs/local.yaml` and set absolute paths outside this checkout. Use fresh private paths for both outputs and cache. The local file overrides the shared YAML settings. Command-line overrides take precedence.

```bash
python scripts/preprocess.py --root "$DATA" --cache-dir "$CACHE"
python scripts/train_vae.py
python scripts/train_image_unet.py
python scripts/train_video_unet.py
python scripts/sample.py --out v1 --n 5000 --batch-size 16 --ef-dist uniform --ef-min 10 --ef-max 80 --seconds 4
python scripts/train_ef_regressor.py --run-name real_only --seed 0
python scripts/train_ef_regressor.py --run-name real_plus_syn --synthetic v1 --seed 0
python scripts/train_ef_regressor.py --run-name syn_only --synthetic v1 --no-real --seed 0
python scripts/evaluate_synthetic.py --synthetic v1
```

Set `DATA` and `CACHE` to the private paths in your configuration before the first command. These standalone examples demonstrate the stages. The paper's experiments use the scale and seed selections below. Do not add a minimum-cycle filter when reproducing the screen.

## DeltaAI setup

See the [post-training package inventories](provenance.md#deltaai-software-versions) to compare your setup with the authors’ environment. Use the module and setup steps below. Installing the archived package lists directly can replace cluster-provided libraries.

The study used `deltaai/`. The `delta/` templates target a different cluster. Copy `deltaai/env.example.sh` to `deltaai/env.sh` and `deltaai/site.example.yaml` to `deltaai/site.yaml`. Replace all placeholders, including the project code, account, repository path, environment script and output root. Review the setup script before execution. It installs packages, retrieves third-party pretrained weights and runs tests. Do not distribute those weights with the source.

```bash
bash deltaai/setup.sh
source deltaai/env.sh
SITE=deltaai/site.yaml
# Set DATA, CACHE and OUT to data_root, cache_dir and output_root in your site file.
sbatch --wait --account="$PROJECT_CODE-dtai-gh" deltaai/preprocess.sbatch "$DATA" "$CACHE"
```

Verify preprocessing completed without errors before training. Source the environment script again in each new shell. Each command below assumes the site variable is set. Repeat each status check until all selected stages show DONE. The example caps are GPU-hours per submission. Check your balance first. Append `--dry-run` to a submission for an unrounded cap check that writes scripts but submits no jobs. Plan displays rounded hours including unfinished queued stages. Submission checks exclude active and completed stages.

## Pilot, screening and follow-ups

```bash
pilot=(--site "$SITE" --scale pilot --variants loss_dice_bce,blk_rope,diff_mask_context)
python scripts/ablate.py submit "${pilot[@]}" --max-gpu-hours 20
python scripts/ablate.py status "${pilot[@]}"
# After all 17 pilot stages complete
python scripts/ablate.py collect --site "$SITE" --scale pilot
screen=(--site "$SITE" --scale small --study loss,diffusion,blocks,image_blocks --synthetic-only)
repeat=(--site "$SITE" --scale small --variants diff_no_min_snr,loss_kl_1e-5,loss_fan --generator-seeds 0,1,2 --synthetic-only)
guidance=(--site "$SITE" --scale small --variants samp_guid_1.5,nosnr_guid_1.5 --generator-seeds 0,1,2 --synthetic-only)
python scripts/ablate.py estimate "${screen[@]}" --calibrate-from pilot
python scripts/ablate.py plan "${screen[@]}"
BUDGET=260
python scripts/ablate.py submit "${screen[@]}" --max-gpu-hours "$BUDGET"
python scripts/ablate.py submit "${repeat[@]}" --max-gpu-hours "$BUDGET"
python scripts/ablate.py submit "${guidance[@]}" --max-gpu-hours "$BUDGET"
python scripts/ablate.py status "${screen[@]}"
python scripts/ablate.py status "${repeat[@]}"
python scripts/ablate.py status "${guidance[@]}"
# After all three selections complete
python scripts/ablate.py collect --site "$SITE" --scale small
python scripts/ablate.py usage --site "$SITE" --scales pilot,small
```

The study chose follow-ups after seeing screening results. These commands replay the selected designs. They do not supply independent confirmation. Compare the collected runs in `$OUT/small/results` with the shipped `small_results_guidance` collection.

## Reconstruction and low-EF analyses

```bash
recon=(--site "$SITE" --scale small --variants baseline,loss_fan,loss_kl_1e-5)
python scripts/vae_recon_check.py submit "${recon[@]}"
python scripts/vae_recon_check.py status "${recon[@]}"
# After the three reconstruction checks complete
python scripts/vae_recon_check.py report --site "$SITE" --scale small --variants baseline,loss_fan,loss_kl_1e-5,diff_no_min_snr
```

The no-min-SNR variant shares the baseline VAE. For the five-generator review, use a private plan and explicit groups to avoid selecting a sixth completed group. The command below uses the seed-0 VAE and real-only regressor automatically. Select all three baseline seeds and only seeds 0 and 1 for the no-min-SNR variant.

```bash
group_path() {
  python -c 'import json,sys; print(json.load(open(sys.argv[1]))["variants"]["diff_no_min_snr"]["runs"][sys.argv[2]]["sample"])' "$OUT/small/plan.json" "$1"
}
python scripts/review_low_ef.py --site "$SITE" --scale small --variants baseline --generator-seeds 0,1,2 \
  --synthetic "diff_no_min_snr_g0=$(group_path 0)" --synthetic "diff_no_min_snr_g1=$(group_path 1)" \
  --pool 300 --seed 0 --out "$OUT/private-review"
```

Check that all five synthetic groups and the real group are present. This step writes restricted material. Keep all review outputs private.

## Full scale

```bash
large=(--site "$SITE" --scale large --variants diff_no_min_snr --generator-seeds 0,1 --synthetic-only)
python scripts/ablate.py submit "${large[@]}" --max-gpu-hours 305
python scripts/ablate.py status "${large[@]}"
# Once the baseline seed-0 VAE is available
check=(--site "$SITE" --scale large --variants baseline)
python scripts/vae_recon_check.py submit "${check[@]}" --hours 10
python scripts/vae_recon_check.py status "${check[@]}"
# After all 24 stages and the check complete
python scripts/vae_recon_check.py report "${check[@]}"
python scripts/ablate.py collect --site "$SITE" --scale large
python scripts/ablate.py compare --small "$OUT/small/results/summary.csv" --large "$OUT/large/results/summary.csv"
```

The baseline is included automatically. The 24 stages request 272 GPU-hours of time limits. In the paper's run they used 115 GPU-hours and the reconstruction check used 5. The reconstruction report pairs its results with the reference and synthetic-only regressors, so it needs both. Compare the collected runs in `$OUT/large/results` with the shipped `results/full_scale/runs.csv`. The scales share two configurations, which is too few for a rank correlation. The comparison also accepts the shipped `small_results_guidance/summary.csv` and `results/full_scale/summary.csv`.

## EchoXFlow pilot

Use an independent Python 3.13 environment and obtain the [toolkit](https://github.com/Ahus-AIM/EchoXFlow) under its own terms. See [recorded versions](provenance.md). Set `FLOW` to a new private data directory and `CONVERTED` to a new private output directory. Reusing an existing directory can mix versions or preserve incomplete extractions.

```bash
# From the repository root with Git and Python 3.13 available
python3.13 -m venv ../echo-flow
source ../echo-flow/bin/activate
python -m pip install -r requirements-echoxflow.txt
python scripts/echoxflow_pilot.py fetch --data "$FLOW" --exams 5 --seed 0 --revision 6e2d58e5d465578306fd2d52882395705bbdadad
python scripts/echoxflow_pilot.py convert --data "$FLOW" --out "$CONVERTED"
python scripts/echoxflow_pilot.py efs --data "$FLOW" --out "$CONVERTED/ef_details.csv"
```

The manuscript reports 81 candidate recordings, 24 retained clips and 12 clips from three examinations with an estimated EF. These are feasibility checks. The contour estimates are unvalidated. Do not publish the generated sheet, EF details, recordings or other exam-level artifacts.
