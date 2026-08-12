# A foundation model for acute abdomen diagnosis stratification and triage on noncontrast computed tomography

[![Project Page](https://img.shields.io/badge/Project%20Page-live-0f766e.svg)](https://frankzhangrp.github.io/Acute_abdomen/)
[![DOI](https://img.shields.io/badge/DOI-10.1038%2Fs41467--026--76634--w-blue.svg)](https://doi.org/10.1038/s41467-026-76634-w)
[![License: Apache-2.0](https://img.shields.io/badge/License-Apache--2.0-green.svg)](./LICENSE)
[![Python 3.10](https://img.shields.io/badge/Python-3.10-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.x-ee4c2c.svg)](https://pytorch.org/)

This is the official repository for the paper “A foundation model for acute abdomen diagnosis stratification and triage on noncontrast computed tomography,” published in *Nature Communications* (12 August 2026).

## News

- Published in *Nature Communications* on 12 August 2026. DOI: [10.1038/s41467-026-76634-w](https://doi.org/10.1038/s41467-026-76634-w).
- The self-supervised AbdomenNet backbone checkpoint is released on Hugging Face: https://huggingface.co/frankzhang/AbdomenNet.
- A GitHub Pages project page is available under `docs/` for the paper summary, method overview, and release links: https://frankzhangrp.github.io/Acute_abdomen/.

The repo contains:

- Pre-training: DINOv2-based ViT backbone pretraining code in `pretrain/`.
- Fine-tuning & evaluation: Multi-task classification on non-contrast abdominal CT in `finetune/`, using a 2.5D Transformer decoder to model full volumes and supporting multi-label/multi-task setups.
- Statistical analysis utilities: bootstrap CIs, paired DeLong, MRMC GLMM, and Wilcoxon signed-rank tests in `statistics/`.

## Repository Structure

The repository is organized into two main parts:

- Pre-training (DINOv2)
  - Directory: `pretrain/`
  - Contents: DINOv2 training/eval utilities, configs, and scripts (PyTorch ≥ 2.1).

- Fine-tuning & Evaluation
  - Directory: `finetune/`
  - Contents: Datasets (`data/`), models & layers (`models/`, `layers/`), trainers (`trainer/`), configs (`configs/`), runner (`run/run_trainer.py`), and utilities (`utils/`).

## Install Environment

1) Create a Conda environment

```sh
conda create -n abdomen python=3.10 -y
conda activate abdomen
```

1) Download repo

```sh
git clone https://github.com/FrankZhangRp/Acute_abdomen.git
cd Acute_abdomen
```

Alternative download commands:

```sh
wget https://github.com/FrankZhangRp/Acute_abdomen/archive/refs/heads/main.zip -O Acute_abdomen.zip
python -m zipfile -e Acute_abdomen.zip Acute_abdomen
cd Acute_abdomen/Acute_abdomen-main
```

1) Install PyTorch (choose one)

- Conda (CUDA 12.4 example):

```sh
conda install pytorch torchvision torchaudio pytorch-cuda=12.4 -c pytorch -c nvidia
```

- Pip (CUDA 12.4 example):

```sh
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu124
```

- CPU only (e.g., macOS/no GPU):

```sh
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cpu
```

1) Install additional dependencies for fine-tuning

```sh
pip install omegaconf tqdm pillow scikit-learn nibabel numpy torchvision tensorboard
```

1) [Optional] Install dependencies for the statistical-analysis scripts

```sh
pip install pandas scipy statsmodels scikit-learn
```

1) [Optional] Install DINOv2 pre-training environment

Only required if you plan to run DINOv2 pre-training:

```sh
conda env create -f pretrain/conda.yaml
conda activate dinov2_new
cd pretrain
pip install -e .
```

After the above steps, you can run fine-tuning/evaluation directly; use the DINOv2 environment only if you run pre-training.

## Assets, Checkpoints and Data Preparation

1) Data files and lists

- Fine-tuning/evaluation uses `finetune/data/volume_dataset.py` and supports volumes as `.npy` or `.nii.gz`.
- Dataset lists can be `.txt` or `.csv`:
  - The first column is the path to the volume; subsequent columns are labels.
  - For multi-task/multi-label, provide multiple 0/1 labels separated by spaces or commas.

Example (multi-task/multi-label):

```text
data/examples/study_0001.npy 1 0 0 1 0 1 0 0 1 0 1
data/examples/study_0002.npy 0 1 1 0 0 0 1 0 0 1 0
```

Example (single-task binary):

```text
data/examples/study_0003.npy 1
data/examples/study_0004.npy 0
```

Notes:

- NIfTI `.nii.gz` volumes are loaded and converted to grayscale slices along the z-axis, then stacked to 3-channel images for augmentation/normalization.
- Training samples up to 300 slices per volume with a stride; evaluation can set different `max_slices` via evaluation trainers.

1) CT intensity preprocessing

- For both **pre-training** and **fine-tuning**, the raw CT volumes were normalized using a **soft-tissue window**:
  - **window width = 350 HU**
  - **window level = 40 HU**
- In practical terms, this corresponds to clipping intensities to approximately **[-135, 215] HU** and then rescaling to the image range used by the downstream pipeline.
- This preprocessing choice was applied consistently across the AbdomenNet pretraining and downstream classification experiments unless a specific external baseline required its own author-recommended preprocessing pipeline.

1) Pretrained backbone checkpoint

- The self-supervised AbdomenNet pretrained backbone checkpoint used for model initialization is available on Hugging Face: https://huggingface.co/frankzhang/AbdomenNet
- The released `teacher_checkpoint.pth` is a pretrained backbone checkpoint, not a task-specific classification checkpoint and does not contain the fine-tuned heads for the 11 diagnostic tasks.
- Model weights and patient cases are not tracked in this code repository. Download the backbone checkpoint from the model release page and keep local artifact paths out of git.
- Pretrained backbone (optional): set `model.pretrained_weights` to a ViT DINOv2-style checkpoint. The loader supports either:
  - A direct `pos_embed` state dict; or
  - A dict with `teacher.backbone.*` keys (automatically mapped to the model backbone).
- Fine-tuning checkpoints: saved under `--output-dir/checkpoints/epoch_*.pth`. For evaluation, set `model.ckpt_path` to the desired checkpoint.
- A backbone-only checkpoint can initialize the model but is not a complete classification release by itself. Classification evaluation also requires a matching fine-tuned checkpoint with the task head.

## Training & Evaluation

Entry point: `finetune/run/run_trainer.py`, configured entirely by a YAML config.

1) Prepare a config

- Template: `finetune/configs/abdomennet.yaml`. Key fields include:
  - `data.train_dataset / val_dataset / test_dataset`: local paths to the list files (.txt/.csv)
  - `model.num_classes`: number of tasks/labels (must match your data)
  - `model.pretrained_weights`: optional ViT pretrained path (empty = random init of backbone)
  - `optim.loss_type`: BCE (multi-label) / CE (multi-class) / CE_Focal / BCE_Focal
  - `trainer`: trainer/evaluator, default `FinetuneTrans25D_Trainer`

You can also copy and customize:

```yaml
# my_abdomen.yaml (example)
data:
  train_dataset: "data/train_list.txt"
  val_dataset:   "data/val_list.txt"
  test_dataset:  "data/test_list.txt"
  batch_size: 16
  num_workers: 8
crops:
  global_crops_size: 518
model:
  arch: vit_giant2
  patch_size: 14
  num_classes: 11
  use_n_blocks: 4
  use_avgpool: true
  num_decoder_layers: 3
  trans_nhead: 16
  trans_dim_feedforward_ratio: 4
  pretrained_weights: "checkpoints/backbone.pth"   # optional
optim:
  loss_type: BCE
  epochs: 30
  lr: 5e-4
  weight_decay: 5e-4
  lr_scheduler: cosine
trainer: FinetuneTrans25D_Trainer
```

1) Start training

```sh
python finetune/run/run_trainer.py \
  --config-file finetune/configs/abdomennet.yaml \
  --output-dir outputs/abdomennet
```

Logs, TensorBoard, and prediction `.npz` files are written under `--output-dir` (subdirs: `tensorboard/`, `pred_npz/`).

Resume training:

```sh
python finetune/run/run_trainer.py \
  --config-file finetune/configs/abdomennet.yaml \
  --output-dir outputs/abdomennet \
  --resume
```

1) Evaluate a checkpoint

Use `finetune/configs/abdomennet_eval.yaml` and set `model.ckpt_path` to a
matching fine-tuned classification checkpoint:

```yaml
trainer: EvalTrans25D_Trainer
model:
  ckpt_path: "outputs/abdomennet/checkpoints/epoch_XX.pth"
```

Run:

```sh
python finetune/run/run_trainer.py \
  --config-file finetune/configs/abdomennet_eval.yaml \
  --output-dir outputs/eval_run
```

The log will print per-task metrics (e.g., AUC, mAP, F1, ACC) and their averages across tasks.

## Config Overview

- `data.*`: dataset list paths, batch size, workers, optional `random_z_flip` augmentation
- `crops.global_crops_size`: input resolution for slices (random resized crop for training; resize for eval)
- `model.*`: ViT backbone + 2.5D decoder (last `use_n_blocks` CLS tokens + optional mean patch token → linear reduction → Transformer decoder → classifier)
- `optim.*`: optimizer, LR/scheduler, loss types (Focal and weighted BCE supported)
- `trainer`: `FinetuneTrans25D_Trainer` (train/val/test) or `EvalTrans25D_Trainer` (test only)

## Acknowledgements

The pre-training code in `pretrain/` builds on the open-source
[DINOv2](https://github.com/facebookresearch/dinov2) project from Meta AI
Research/FAIR. DINOv2 code and model weights are released under the Apache
License 2.0, and the redistributed DINOv2-derived source files retain the
original Meta copyright and Apache-2.0 license notices.

## Citation

```
@article{abdomennet2026,
  title = {A foundation model for acute abdomen diagnosis stratification and triage on noncontrast computed tomography},
  author = {Zhu, Chao and Zhang, Ruipeng and Song, Xinyu and Shang, Kai and Lu, Yu and Wu, Wenjuan and Ma, Jian and Tang, Yixiao and Cao, Zhongzheng and Shen, Li and Wei, Jianyong and Dai, Lisong and Wang, Ping and Wang, Dan and Wei, Xiaoer and Lu, Qing and Zhang, Lei and Wang, Tianle and Li, Yuehua},
  journal = {Nature Communications},
  year = {2026},
  doi = {10.1038/s41467-026-76634-w}
}
```

## License

AbdomenNet is released under the Apache License 2.0; see `LICENSE`. The
DINOv2-derived components retain their original copyright and Apache-2.0
notices; see `pretrain/LICENSE`, `NOTICE`, and the source-file headers. Please
also cite or acknowledge the original DINOv2 work when using the pre-training
component.

## Statistical Analysis

Reusable statistical-analysis utilities that match the paper protocol are provided under `statistics/`.

- `statistics/bootstrap_ci.py`
  - Bootstrap 95% CIs (default `10,000` iterations) for AUROC, sensitivity, and specificity.
- `statistics/delong.py`
  - Paired DeLong test for comparing AUROCs from unaided vs AI-assisted sessions.
- `statistics/mrmc_glmm.py`
  - Reader-study generalized linear mixed-effects analysis with reader and case random effects.
- `statistics/nonparametric_tests.py`
  - Wilcoxon signed-rank test for paired reading-time comparisons.
  - Wilcoxon signed-rank test for paired FCFS and priority-workflow turnaround times.
- `statistics/README.md`
  - Expected CSV schemas and example commands.

The statistical-analysis scripts intentionally do **not** include any experimental results. They provide templates and CLI utilities for reproducing the analysis workflow described in the paper.
