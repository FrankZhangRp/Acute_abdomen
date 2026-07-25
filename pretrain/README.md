# AbdomenNet pre-training

This directory contains the DINOv2-based self-supervised pre-training code used
to initialize AbdomenNet.

## Environment

```sh
conda env create -f pretrain/conda.yaml
conda activate dinov2_new
cd pretrain
pip install -e .
```

## Training

From the `pretrain` directory:

```sh
python train.py \
  --config-file dinov2/configs/train/abdomennet_vitg14_pretrain_224.yaml \
  --output-dir outputs/abdomennet_pretrain
```

Before running, set `train.dataset_path` to the image and metadata directories.
The 224-pixel configuration starts from random initialization. The second-stage
518-pixel configuration is available at
`dinov2/configs/train/abdomennet_vitg14_pretrain_518.yaml`; set its
`student.pretrained_weights` to the checkpoint produced by the 224-pixel stage.

## Checkpoint

The released `teacher_checkpoint.pth` is the self-supervised pretrained
backbone checkpoint. It does not include task-specific classification heads.
The checkpoint is hosted at:

https://huggingface.co/frankzhang/AbdomenNet

## Attribution

This implementation is derived from
[DINOv2](https://github.com/facebookresearch/dinov2), developed by Meta
Platforms, Inc. and affiliates. The original copyright and Apache-2.0 license
notices are retained in the source files and `pretrain/LICENSE`.
