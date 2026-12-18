# Aggregate evidence and reproduction map

All errors and biases are in EF percentage points. Each row in a runs file summarizes an evaluation across a set of videos. The files contain no per-recording observations. Missing cells indicate unavailable or inapplicable results. Never replace them with zero.

| Source | Scope and corresponding paper material |
| --- | --- |
| `pilot_results/runs.csv`, `summary.csv` | Pilot and real reference, Section 3.1 |
| `small_results_guidance/runs.csv`, `summary.csv` | Final screening collection with 126 rows, including real references, additional seeds and guidance comparisons. Earlier collections overlap this one. |
| `results/reconstruction.csv` | 28 aggregate regressor evaluations after VAE reconstruction, Tables 3, S8 and S11 |
| `results/low_ef_groups.csv` | Group means and dispersion measures for six groups of 20 videos, Table S9. Values are rounded to four decimals. |
| `results/full_scale/runs.csv`, `summary.csv` | Completed full-scale collection with 30 rows, Tables 6, S11 and S12 and Figure S13. Ten rows are reference regressors. Each of the four generators has five rows. The columns match the screening collection. |
| `results/full_scale/vae_validation.csv` | Two VAEs shared across configurations. Validation metrics at logged checkpoints. |
| `results/full_scale/loss_windows.csv` | Mean logged U-Net loss in nonoverlapping 2000-step windows, with ratios to 40,000 image or 20,000 video steps. Figure S14 uses moving windows. |
| `results/full_scale/compute.csv` | Table S16, including time limits, projections and measured GPU-hours of every stage |

## Reproduce comparisons

`analysis/reproduce.py` is an independent implementation of the paper's main statistical comparisons. It reads the aggregate CSVs with no machine learning dependencies. Use `--out` with a new destination to export the following eight tables.

| File | Interpretation |
| --- | --- |
| `screen.csv` | Figures 3, 4 and S9, Tables S6–S7. Generator seed 0 only. Compare mixed training with all real videos and synthetic-only training with the real subset. |
| `paired_generators.csv` | Figure S11 and Table 4. Average the three regressors per generator before calculating the paired difference against baseline. |
| `guidance.csv` | Figure S12 and Table 5. Each difference is guidance 1.5 minus guidance 2.0. |
| `reconstruction.csv` | Tables 3, S8 and S11. Reconstructed minus real for the same training pool and regressor seed. |
| `downstream.csv` | Figure S10 for the screening scale and Section 3.8 for the full scale. Real subset to reconstruction to generation, with generator seed 0. The generated training set contains different videos. These contrasts cannot isolate causal contributions. |
| `full_scale.csv` | Table 6 and the full-scale points of Figure S13. Average the five regressors per generator before calculating differences. `real` is the matching result for real training videos. For `fid_bias_eflt40` it is the bias of the same regressor on real test videos. |
| `full_scale_bins.csv` | Section S4.1. Synthetic-only MAE by EF range. Multiply each unweighted-minus-baseline difference by the bin’s share of the 1237 test videos. The four contributions sum to the unrounded overall difference. |
| `full_scale_generators.csv` | Table S11 and Section 3.8. Each row is one generator and training protocol, paired by regressor seed. These intervals leave out the variation between generators. |

The console also reports the three screening Spearman correlations. It averages the three regressor seeds first, joins the mixed and synthetic-only rows by variant name, then ranks the 26 unrounded means with ties assigned their average rank. Synthetic-only MAE has correlations of +0.02 with mixed MAE, +0.33 with EF fidelity MAE and −0.62 with the fraction showing at least three estimated cycles. These are descriptive comparisons of designs sharing some training stages.

A confidence interval column contains the **half-width** of a paired 95% Student t interval. Critical values are 12.706 for two pairs, 4.303 for three and 2.776 for five. In `full_scale.csv`, each difference from real videos uses one reference mean, and its interval covers two generators conditional on that reference. The console labels comparisons with the corresponding real training set separately from paired contrasts against the baseline. Round only after computing differences. Intervals over two generators are very wide. Intervals describe seed variation on fixed test patients. They omit patient sampling uncertainty and multiplicity adjustment. A difference against the same baseline row is zero by construction.

## Column conventions

- `gseed` and `rseed` identify generator and regressor seeds. Real references have no generator seed. Repeated generator metrics across regressor rows describe one synthetic set.
- `test_*` denotes mixed training or the real-only reference. `syn_*` denotes synthetic-only training or its matched real-subset reference. `fid_*` measures EF fidelity using the real-trained regressor. It is unrelated to Fréchet inception distance.
- `eflt40`, `ef40_55`, `ef55_70` and `efge70` index the four EF ranges. Bias is predicted minus reference EF. `frac_ge_cycles` is the proportion with at least three estimated cycles. `vae_*` denotes reconstruction metrics. `auc` is the area under the curve of a classifier trained to separate generated from real videos. It was run in the pilot and at full scale.
- The archived summary files pool the seeds available for each variant. For the single-generator screen use the runs file and the seed-0 selection above. The original summary implementation is `echodiff.ablation.summarize`.
- For the low-EF review, `ef` and `pred` are group means, `ed` is mask area as a percentage of frame area, `fac` is fractional area change, and `_sd` is the corresponding spread. `spread_*` and `nn_*` describe pairwise and nearest-neighbor distances in regressor feature or average appearance space.

## Included figures

Figures 1–4 and S2–S14 contain method diagrams or aggregate performance plots. Figures 1 and 2 show the dual U-Net pipeline and the evaluation design. Figures 3 and 4 report screening results. Figure 5 contains generated examples. Figure S1 describes the training label distribution. Figure S15 uses previews conditioned on one real frame. Those three figures and their private inputs are omitted. The article, supplement and document-build sources are outside this release. The included code regenerates numerical comparisons, not the publication layout.

## Additional motion checks

Two independent implementations cover analyses described in Sections S1.6 and S4.3 of the supplement. They use the [research environment](cluster.md#offline-tests-with-simulated-data). Only the procedural fixture can run without data. The aggregate CSV workflow above does not need these scripts.

```bash
python -B analysis/check_periodicity.py --fixture
```

For authorized reruns only, set `DATA` to the private EchoNet-Dynamic directory, `PREVIEWS` to the directory containing one full-scale video U-Net's PNG preview strips, and `SAMPLES` to the matching screening generator's synthetic sample directory. Read [the access notes](access.md) before using either command. Keep the resulting analyses private pending review.

```bash
python -B analysis/check_periodicity.py --root "$DATA" --position center --seed 0
python -B analysis/preview_motion.py --previews "$PREVIEWS" --screening "$SAMPLES"
```

- The periodicity check uses decoded video lengths, the project’s heart rate estimator and a centered four-second segment resampled to 80 frames. It also shuffles that same segment. The original script is private. The crop and shuffle defaults are explicit reconstruction choices. Use `--position first` to check sensitivity.
- For Table S13 use the baseline and unweighted generators at seeds 0 and 1, matching the same design and seed across training scales. The preview script expects the complete 50 checkpoints per EF and reports both window means plus centered five-checkpoint trends. Pass `--screening` alone to include additional screening generators. The script uses OpenCV smoothing, population standard deviation and a sector mask recomputed for each frame selection. These implementation choices can affect the last digits. The intensity measure is an exploratory proxy for motion.
- Neither script ships real or generated recordings. Agreement with the clinical-data results has not been independently rechecked in the public package.
