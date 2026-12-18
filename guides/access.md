# Data access and publication boundaries

## EchoNet-Dynamic

Read the [Stanford research use agreement](https://echonet.github.io/dynamic/) before requesting access. Each user registers individually. The terms limit use to personal noncommercial research, prohibit sharing the download link and require specific prior written permission for redistribution of any portion. They also restrict modification and derivative works. Do not attempt re-identification or use the dataset or resulting outputs for clinical decisions.

Registration alone does not establish permission for every transformation, generative experiment or publication. Check the agreement you accepted and obtain clarification or permission from Stanford for the intended use, particularly generation, examples and models. The commands in this repository document methods and grant no additional rights.

Dataset citation: Ouyang et al., [Video-based AI for beat-to-beat assessment of cardiac function](https://doi.org/10.1038/s41586-020-2145-8), Nature, 2020.

## EchoXFlow

See the [Ahus-AIM dataset card](https://huggingface.co/datasets/Ahus-AIM/EchoXFlow), [dataset paper](https://arxiv.org/abs/2605.05447) and [separate software toolkit](https://github.com/Ahus-AIM/EchoXFlow). The dataset is offered under [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/). Observe the noncommercial restriction, attribution, license and change notices, and share-alike requirements for adaptations. Obtain and install the toolkit separately under its own terms. No EchoXFlow recordings, contours, metadata, exam-level estimates or converted samples are distributed here.

## Keep private work outside this repository

Use a separate, approved private workspace for data, caches, account settings, authentication credentials and all run outputs. The low-EF review can create real and synthetic video grids, comparison images and row-level CSVs. The EchoXFlow converter writes an image sheet even without the optional EchoNet comparison. Training jobs can save real validation frames and conditioned previews. Plans, paths, command histories and Slurm logs may identify users or storage locations. Never add those files to a public release.

The ignore rules list individual release paths. They do not inspect replacements at those paths or prevent forced additions. Before distributing a future revision, audit the actual files, history and any release assets. Start from a fresh directory containing only the reviewed material. Never push the history of the working research repository as a substitute for this snapshot.
