# STLM

Code for “A SAM-guided Two-stream Lightweight Model for Anomaly Detection.”

The repository includes STLM's customized MobileSAM mask decoder. The remaining
MobileSAM modules are installed into `mobile_sam/` by the setup script; this
keeps upstream model code out of the repository while ensuring the custom
decoder is used.

## Visualization

<p float="center">
  <img src="images/visual.png?raw=true" width="99.1%" />
</p>

<p float="center">
  <img src="images/visA.png?raw=true" width="99.1%" />
</p>

## Google Colab / Python setup

Use Python 3.10–3.12. In a Colab GPU runtime, confirm that a GPU is enabled
(`Runtime > Change runtime type > T4 GPU` or another available accelerator),
then run these commands from the repository root:

```bash
python -m pip install -r requirements.txt
python scripts/setup_mobile_sam.py
python scripts/download_weights.py
```

The requirements pin PyTorch 2.5.1 and TorchVision 0.20.1 as a compatible pair.
If the hosted runtime uses a different Python version, select Python 3.10–3.12
before installing; do not install a different Torch/TorchVision pair over these
pins.

The model downloader saves:

```text
weights/
├── mobile_sam.pt
└── sam_vit_h_4b8939.pth
```

The ViT-H teacher checkpoint is several GB. Ensure the runtime has sufficient
free disk space before downloading. The scripts use only public upstream model
checkpoints; review their source and terms before use.

## Dataset layout

Prepare the MVTec AD dataset and Describable Textures Dataset (DTD) under the
repository root using the following paths. MVTec AD must be obtained from its
official source; DTD images should be extracted so that each texture category
is a child directory of `images/`.

```text
datasets/
├── mvtec/
│   └── <category>/
│       ├── train/good/*.png
│       ├── test/<defect-or-good>/*.png
│       └── ground_truth/<defect>/*_mask.png
└── dtd/
    └── images/
        └── <texture-category>/*.jpg
```

The default paths match this layout. Override them with `--mvtec_path` and
`--dtd_path` if your data is stored elsewhere. Paths for datasets, weights,
checkpoints, and logs are ignored by Git.

## Train

Train one category (a practical first run in Colab):

```bash
python trainSTLM.py \
  --custom_training_category \
  --no_rotation_category bottle \
  --mvtec_path ./datasets/mvtec \
  --dtd_path ./datasets/dtd/images \
  --weights_dir ./weights \
  --checkpoint_path ./saved_model \
  --bs 1 \
  --num_workers 2 \
  --steps 200 \
  --eval_per_steps 5
```

Training automatically uses the selected CUDA GPU, or CPU if CUDA is
unavailable. The default configuration trains all categories with the
repository's rotation groups. Checkpoints are written after training as
`<run_name_head>_<rotation>_<category>.pt` under `saved_model/`.

Reduce `--bs` (minimum 1) or `--num_workers` if the hosted runtime runs out of
GPU or host memory. `--gpu_id` selects a CUDA device when multiple GPUs are
available.

## Run inference

Use a saved per-category checkpoint on one image or a directory of images:

```bash
python inferSTLM.py \
  --input ./example_images \
  --checkpoint ./saved_model/STLM_no_rotation_bottle.pt \
  --weights-dir ./weights \
  --output-dir ./predictions
```

The script writes 8-bit grayscale anomaly maps named
`<image-name>_anomaly.png` and prints a top-pixel image-level anomaly score.

## Reference

This implementation is based on [DeSTSeg](https://github.com/apple/ml-destseg)
and [MobileSAM](https://github.com/ChaoningZhang/MobileSAM).

```tex
@article{STLM,
author = {Li, Chenghao and Qi, Lei and Geng, Xin},
title = {A SAM-guided Two-stream Lightweight Model for Anomaly Detection},
year = {2024},
journal = {ACM Transactions on Multimedia Computing Communications and Applications},
}
```
