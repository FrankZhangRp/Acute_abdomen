# AbdomenNet pretrained backbone

## Model description

AbdomenNet is a ViT-G/14 backbone pretrained with a DINOv2-based
self-supervised objective on non-contrast abdominal computed tomography
images.

## Released artifact

- File: `teacher_checkpoint.pth`
- Type: self-supervised pretrained backbone
- Task-specific classification heads: not included
- Repository: https://huggingface.co/frankzhang/AbdomenNet

## Intended use

The checkpoint is intended to initialize downstream research models for
abdominal computed tomography. It does not produce the 11 diagnostic outputs
reported in the associated study without separately trained classification
heads.

## Limitations

The checkpoint is provided for research use. It is not a standalone clinical
diagnostic system and has not been cleared or approved for clinical use.

## License and attribution

The model code is released under the Apache License 2.0. DINOv2-derived
components retain their original Meta copyright and Apache-2.0 notices.
