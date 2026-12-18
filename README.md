# Dual U-Net diffusion for echocardiogram video synthesis

Companion code and aggregate results for *Dual U-Net Latent Diffusion for Echocardiogram Video Synthesis: 25 Ablations and Multiscale Evaluation*.

Karsten Tisdale, Hyoil Han, Elahe Javadi, Ram Paramatmuni, Keattiyoat Wattanakit, Sudhir Mungee and Leonela Bastidas.

## Where to start

| Goal | What you need | First step |
| --- | --- | --- |
| Verify the paper’s comparisons | Python 3.12 only | Run the commands below |
| Test the model pipeline on simulated data | PyTorch, CPU and Bash | [Installation and smoke test](guides/cluster.md#offline-tests-with-simulated-data) |
| Rerun the study | Independent data permissions, GPU allocation and private storage | [Data access](guides/access.md) and [training guide](guides/cluster.md#data-and-local-settings) |
| Reproduce the separate EchoXFlow pilot | Python 3.13 and the pinned toolkit | [Pilot instructions](guides/cluster.md#echoxflow-pilot) |

## Check the paper's results without patient data

Run from the repository root with Python 3.12. These commands use the standard library, require no downloads and do not train a model. Start from a clean copy. The last command writes to a new folder outside the source tree.

```bash
python -B analysis/verify.py
python -B analysis/reproduce.py
python -B analysis/reproduce.py --out ../echo-comparisons
```

The verifier checks the file inventory and numerical results. The analysis prints key statistics and can export eight CSV tables. Across the 26 screened configurations, generator rankings by test mean absolute error (MAE) under synthetic-only and mixed training had Spearman ρ = +0.02. A good synthetic-only ranking gave little guidance for selecting a generator for augmentation.

The seed-0 screen compares the baseline with 25 variants. Mixed-training MAE ranges from 4.21 to 4.31 EF points. For the four replicated designs, the baseline and the variant without min-SNR weighting have mean synthetic-only MAEs of 7.33 and 6.60 across three generator seeds. The paired interval includes zero. These exploratory comparisons reuse test patients during selection.

The completed full-scale run covers the baseline and the variant without min-SNR weighting, with two generator seeds each. Their mean synthetic-only MAEs are 6.18 and 5.19, against 4.36 for 5000 real videos. The unweighted-minus-baseline difference was −1.00 EF point (95% interval −2.03 to 0.03). The 815 test videos with EF from 55% to below 70% contributed −0.98 points. Below 40% EF, the order reversed, with 10.06 and 11.12 against 8.56 (difference +1.06, 95% interval −1.48 to 3.59). Mixed-training MAEs are 4.30 and 4.28, against 4.18 for real videos alone. In these experiments, synthetic videos did not improve EF estimation with ample real data.

- [Results and figure map](guides/results.md) explains the comparisons, denominators and archive limits.
- [Access and publication boundaries](guides/access.md) covers both datasets, private outputs and third-party rights.
- [Reproduction guide](guides/cluster.md) covers tests, Slurm selections and the separate EchoXFlow pilot.
- [Source and environment notes](guides/provenance.md) distinguish the release snapshot from the historical runs.
- [DeltaAI package inventories](guides/provenance.md#deltaai-software-versions) document the post-training checks and explain the two environment layers.
- [Citation metadata](CITATION.cff) identifies the manuscript authors and title.

## Pipeline

A variational autoencoder learns a compact representation of grayscale frames and an auxiliary left-ventricle mask. The image U-Net supplies the video U-Net’s initial spatial weights during training and a conditioning latent for the requested ejection fraction (EF) during sampling. A video U-Net predicts the whole first chunk, including its first frame. Two extensions with eight-frame overlaps give 104 frames. The experiment keeps the first 80, corresponding to four seconds at 20 frames per second. Periodicity is an evaluation measure. The screen retains clips with fewer than three estimated cycles.

| Task | Entry points |
| --- | --- |
| Data loading and preprocessing | `echodiff/data.py`, `scripts/preprocess.py` |
| Generator training | `scripts/train_vae.py`, `scripts/train_image_unet.py`, `scripts/train_video_unet.py` |
| Sampling and EF regression | `scripts/sample.py`, `scripts/train_ef_regressor.py` |
| Evaluation and low-EF review | `scripts/evaluate_synthetic.py`, `scripts/real_vs_synthetic.py`, `scripts/review_low_ef.py` |
| [Additional motion checks](guides/results.md#additional-motion-checks) | `analysis/check_periodicity.py`, `analysis/preview_motion.py` |
| Ablations and reconstruction | `ablation/studies.yaml`, `scripts/ablate.py`, `scripts/vae_recon_check.py` |
| Feasibility and prospective tests | `scripts/echoxflow_pilot.py`, `scripts/augment_check.py` |

![Image and video U-Nets during training, sampling and clip assembly](figures/figure1-v2.png)

![Screening, follow-up experiments and six types of evaluation](figures/figure2-v2.png)

## Data and rights

This package contains no patient recordings, individual labels or predictions, trained checkpoints, generated echocardiogram frames or private download links. Use the supplied aggregates or the procedural test fixture for offline work. Obtain the required rights independently before working with either clinical dataset. Research only. Do not use these models or outputs for patient care.

No software license is granted by this snapshot. Dataset permissions do not transfer with the code.

## Support

The Connected Communities Initiative supported this project through Illinois State University and OSF HealthCare. The work used DeltaAI at NCSA through ACCESS allocation CIS262000. ACCESS is supported by NSF awards 2138259, 2138286, 2138307, 2137603 and 2138296. DeltaAI is a joint resource of the University of Illinois Urbana-Champaign and NCSA, supported by NSF award OAC 2320345 and the State of Illinois. See [Boerner et al.](https://doi.org/10.1145/3569951.3597559).
