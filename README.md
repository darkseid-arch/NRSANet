# NRSANet: Noise-Resilient With Scattering-Aware Network

PyTorch code accompanying **Noise-Resilient With Scattering-Aware Network for SAR Image Semantic Segmentation**.

> Zhen Wang, Jiayuan Li, Nan Xu and Zhuhong You. IEEE Journal of Selected Topics in Applied Earth Observations and Remote Sensing, vol. 18, pp. 22706-22725, 2025.

[Overview](#overview) | [Demo](#interactive-demo) | [Method](#method) | [Installation](#installation) | [Data Preparation](#data-preparation) | [Training](#training) | [Evaluation](#evaluation) | [Inference](#inference) | [Repository Structure](#repository-structure) | [Validation](#validation) | [Citation](#citation) | [License](#license)

## Overview

NRSANet combines a hierarchical PVT encoder with scattering attention, noise-aware diffusion, adaptive global/local aggregation and bidirectional coordinate state attention for multiclass SAR image segmentation. This package includes training-only scattering-template calibration, iteration-based training with resumption, original-size evaluation, tiled inference and an offline interactive demonstration.

## Interactive demo

```bash
python -m pip install -r requirements.txt
python demo.py
```

Open `artifacts/demo/NRSANet_Demo.html`. Switch the number of looks, adjust overlay opacity and toggle reference-label visibility. The viewer embeds its images and script and works offline.

![NRSANet synthetic segmentation demonstration](docs/demo_preview.png)

A prepared [offline demo](demo.html) is included. Download it and open it locally; GitHub displays HTML source. The default command trains a compact complete model for 80 updates on six synthetic SAR-like examples, then predicts a held-out speckle realization at four noise levels. Scene geometry is fixed. These are software examples, not real-data accuracy or robustness measurements. See [DEMO.md](DEMO.md).

## Method

| Component | Purpose | Source |
| --- | --- | --- |
| PVT encoder | Four hierarchical feature resolutions with spatial-reduction attention | [backbone.py](nrsanet/backbone.py) |
| Scattering prior | Harris-Laplace points, core-density regions, GMM intensity templates and KL matching | [scattering.py](nrsanet/scattering.py) |
| SDAM | Scattering-aware dynamic channel and spatial attention | [modules.py](nrsanet/modules.py) |
| NBDM | Local variance, semantic neighbor differences and learned diffusion | [modules.py](nrsanet/modules.py) |
| AVEO | Multiscale adaptive sampling, global attention and learned local aggregation | [modules.py](nrsanet/modules.py) |
| BCSA | Forward/reverse linear state recurrences with coordinate gates | [modules.py](nrsanet/modules.py) |
| Deep supervision | Inverse-frequency weighted cross-entropy and soft Dice on five outputs | [losses.py](nrsanet/losses.py) |

Global attention uses all spatial keys; query chunking changes memory use without restricting its neighborhood. The state-space implementation evaluates a stable linear recurrence through causal FFT convolution; it is not a selective Mamba layer. Scattering templates are fitted from training labels once. Prediction requires only an image and saved templates.

## GPU training and validation

See [GPU.md](GPU.md) for CUDA wheel installation, device diagnostics, dataset requirements, smaller-batch starting profiles, training/validation commands and memory troubleshooting. The shared entry points are `python gpu.py doctor`, `python gpu.py train ...` and `python gpu.py validate ...`. This GPU update was statically reviewed; no local model training or GPU execution was performed.

## Installation

Use Python 3.10+ and a matching PyTorch/TorchVision pair. Completed local checks used Python 3.12.16, PyTorch 2.5.1+cpu, TorchVision 0.20.1+cpu and NumPy 2.2.6.

```bash
python -m venv .venv
# Linux/macOS: source .venv/bin/activate
# Windows PowerShell: .venv/Scripts/Activate.ps1
python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements-dev.txt
python -m pytest -q
```

CUDA users should first install a matching CUDA PyTorch build. CUDA and mixed-precision execution have not been verified locally. Runtime dependencies are in `requirements.txt`; pytest is added by `requirements-dev.txt`. See [THIRD_PARTY.md](THIRD_PARTY.md).

## Data Preparation

Provide a JSON list with image/mask paths relative to the manifest. Assign correlated crops the same source-scene `group` before splitting:

```json
[
  {"image": "images/001.png", "mask": "masks/001.png", "group": "acquisition_001"}
]
```

Masks contain class IDs `0..K-1`; `255` is ignored. RGB masks require an explicit palette JSON, for example `[{"rgb":[0,0,0],"id":0},{"rgb":[0,0,255],"id":1}]`. Unknown RGB colors become ignored pixels. Configure the actual class count, class order and colors in your configuration before calibration.

PNG/TIFF and real-valued `.npy` inputs are supported. Grayscale inputs are replicated to three channels. By default integer values are divided by the dtype maximum and floating values must already lie in `[0,1]`. Configure fixed `input.scale` and `input.offset` for calibrated radiometry, with `(value-offset)/scale` in `[0,1]`. There is no per-image min/max scaling. Select exactly three bands explicitly for multiband inputs; `.npy` CHW arrays require `input.layout="chw"`. Complex SAR arrays require an external, documented amplitude/polarimetric conversion. Optical imagery from WHU-OPT-SAR is not an input to this model.

```bash
python prepare_data.py manifest --images data/FuSAR/images --masks data/FuSAR/masks --groups data/FuSAR/groups.json --output data/FuSAR/all.json
python prepare_data.py split --manifest data/FuSAR/all.json --val-fraction 0.2 --output data/FuSAR/splits
python prepare_data.py calibrate --manifest data/FuSAR/splits/train.json --config configs/paper.json --output data/FuSAR/statistics.json
```

`--groups` is optional; without it, each image is its own source group. Directory matching uses corresponding relative filenames and `.png` masks by default (`--mask-extension` changes this). For RGB annotations, add `--palette data/FuSAR/palette.json` to calibration. Calibration derives class counts and GMM templates from the training manifest only; it rejects a training split missing an entire class. Training checks the calibration manifest hash and rejects train/validation path or group overlap. Validation and inference construct priors without their labels.

The article reports the following splits; use official identifiers where available. The generic split utility does not recreate those identifiers.

| Dataset | Train / validation / test | Input size stated in the paper | Classes |
| --- | --- | --- | --- |
| FuSAR-Map | 427 / 122 / 61 images | 1024x1024; augmented training patches 256x256 | 5 |
| AIR-PolSAR-Seg | 1400 / 400 / 200 patches | 512x512 | 6 |
| WHU-OPT-SAR | 20580 / 5880 / 2940 patches | 256x256, SAR only | 7 |

`paper.json` supplies a five-class starting configuration, not an authoritative dataset label-ID mapping. Adapt class metadata and input bands for each dataset; set `training.size=512` for a 512-pixel experiment. Keep the final test set separate from validation checkpoint selection. Original datasets, split files and polarimetric preprocessing are not bundled.

## Training

```bash
python run.py train --config configs/paper.json --train data/FuSAR/splits/train.json --val data/FuSAR/splits/val.json --statistics data/FuSAR/statistics.json --encoder-weights weights/pvt_small.pth --output runs/fusar --device cuda
python run.py train --config configs/paper.json --train data/FuSAR/splits/train.json --val data/FuSAR/splits/val.json --statistics data/FuSAR/statistics.json --output runs/fusar --resume runs/fusar/last.pt --device cuda
```

The paper describes a pretrained PVT encoder. Supply a compatible **PVT v1 small** state dictionary; no weights are downloaded automatically. Omitting `--encoder-weights` starts randomly. The loader handles the optional classification token in the last positional embedding and strips common prefixes, then strictly checks encoder tensors. Compatibility with an actual external pretrained checkpoint has not been tested; PVTv2 weights are incompatible.

The default paper configuration uses AdamW, learning rate `6e-5`, weight decay `0.01`, 1500 warm-up iterations, polynomial power `0.9`, batch size 4, gradient clipping at 1 and 160000 iterations. `paper_cyclic.json` provides the separately described cyclic schedule between `1e-6` and `1e-4`. The PDF does not specify how the two schedules combine; the configurations select alternatives. Additional release choices are listed in [IMPLEMENTATION.md](IMPLEMENTATION.md).

`last.pt` stores model, optimizer, scaler, RNG states, sampler position, calibration and run signature. `best.pt` is selected by validation loss. Saves occur at `--val-interval` (default 1000) and the final iteration. Resume uses the same configuration, manifests, statistics, iteration limit and validation interval. Augmentation runs in the main process so the saved sampler/RNG state can restore iteration order. `--threads` defaults to 2.

A complete CPU smoke run without external data:

```bash
python prepare_data.py demo --output data/demo
python prepare_data.py calibrate --manifest data/demo/train.json --config configs/cpu.json --output data/demo/statistics.json
python run.py train --config configs/cpu.json --train data/demo/train.json --val data/demo/val.json --statistics data/demo/statistics.json --output runs/cpu --val-interval 5
```

## Evaluation

```bash
python run.py evaluate --checkpoint runs/fusar/best.pt --manifest data/FuSAR/test.json --size 256 --output outputs/evaluation --device cuda
```

Evaluation resizes logits to the original mask size before computing a dataset-level confusion matrix. Output includes OA, mIoU, macro F1, per-class IoU/F1 and support. ID 255 is excluded. Classes with zero denominator are `null` and excluded from the corresponding macro mean. JSON scores are fractions, not percentages. For comparable results, state the input size and tiling settings.

## Inference

```bash
python run.py predict --checkpoint runs/fusar/best.pt --image data/example.tif --size 256 --output outputs/example --device cuda
python run.py predict --checkpoint runs/fusar/best.pt --image data/large_scene.tif --size 256 --tile 256 --overlap 64 --output outputs/tiled --device cuda
```

Prediction exports the original input, class IDs, colored mask, overlay, confidence image, class metadata and float32 probabilities. Tiled inference averages overlapping logits at original resolution before softmax. Every pixel is covered, including images smaller than a tile. Tiling changes model context and can differ from whole-image resizing. No reference mask is required.

## Repository Structure

```text
nrsanet/            Encoder, four core modules, priors, loss, metrics and inference
configs/            Polynomial, cyclic and compact CPU configurations
tests/              Formula, gradient, calibration, resumption and workflow checks
run.py              Train, evaluate and predict
prepare_data.py     Pair manifests, split source groups and calibrate templates
demo.py             Synthetic training and offline viewer generation
demo.html           Prepared interactive demonstration
docs/               Preview and recorded demo summary
IMPLEMENTATION.md   Paper mappings and explicit implementation choices
DEMO.md             Demo controls, commands and interpretation
VALIDATION.md       Completed checks and experimental scope
CITATION.cff        Paper citation metadata
```

## Validation

CPU checks cover exact state recurrences and gradients, global attention, constant-field diffusion, complete-model gradients, training resumption, scattering calibration, metrics, tiled inference and the generated demo. See [VALIDATION.md](VALIDATION.md) for results. Real SAR training, paper benchmark scores and released real-data weights are not included.

## Citation

```bibtex
@article{wang2025nrsanet,
  title={Noise-Resilient With Scattering-Aware Network for SAR Image Semantic Segmentation},
  author={Wang, Zhen and Li, Jiayuan and Xu, Nan and You, Zhuhong},
  journal={IEEE Journal of Selected Topics in Applied Earth Observations and Remote Sensing},
  volume={18},
  pages={22706--22725},
  year={2025},
  doi={10.1109/JSTARS.2025.3600810}
}
```

## License

A software license has not been assigned in this package. The rights holder can add the intended code license before distribution. Dependency licenses remain applicable to their respective projects.
