# OctVideo Training

The two JSON recipes specify the architecture, optimizer, augmentation, and
OctVideo construction settings used for Kinetics-400. Data preparation is
described in [data.md](data.md), evaluation in [evaluation.md](evaluation.md),
and checkpoint handling in [checkpoints.md](checkpoints.md).

## Directory Layout

| Directory | Purpose |
| --- | --- |
| `configs/classification`, `configs/vae` | Task-specific training recipes |
| `octvideo/representations` | Error-guided video partitioning and token metadata |
| `octvideo/models`, `octvideo/trainers` | Classifier and classification training |
| `VAE` | Conv1D encoder, copy/pool resampler, sparse decoder, and VAE training |
| `playground` | Shared training loop, precision, checkpoint, and data utilities |
| `scripts/classification`, `scripts/vae` | Training and dataset evaluation entry points |

## Installation

Use Python 3.10-3.12; Python 3.11 is a suitable choice. Install a matching
PyTorch/torchvision build for the GPU and CUDA environment first, following
the [PyTorch installation instructions](https://pytorch.org/get-started/locally/).
The VAE optimizer requires PyTorch 2.9 or later with `torch.optim.Muon`.

From the repository root, in the activated Python or conda environment:

```bash
python -m pip install -e '.[video,vae]' -r requirements-train.txt
python -m pip install 'flash-attn>=2.6'  # additionally required for classification
```

The data adapter uses mmaction2 1.2.x and mmcv 2.1.x. Install an mmcv build
matching the chosen PyTorch/CUDA environment; follow the
[mmcv installation guide](https://mmcv.readthedocs.io/en/latest/get_started/installation.html)
if no compatible binary wheel is available. FlashAttention requires a
supported CUDA environment for classification. The Conv1D VAE does not call it.

## Classification

```bash
DATA_DIR=/path/to/kinetics400 NUM_GPUS=8 bash scripts/classification/train_k400.sh
```

The classifier uses AdamW for 200 epochs at `1e-4`, with 30 warm-up epochs
followed by cosine decay. Each GPU uses two source videos, two augmented views
per video, and two-step gradient accumulation. Mixup/CutMix pairs different
source videos within each GPU batch.

The released classifier uses patch attention with hierarchical token ordering.
Global/window attention and experimental attention chunking modes are removed.

For UCF101 transfer, prepare the dataset and specify the K400 checkpoint:

```bash
DATA_DIR=/path/to/UCF101 K400_CHECKPOINT=/path/to/model.pt NUM_GPUS=4 \
  bash scripts/classification/finetune_ucf101.sh
```

This generates a split-1 configuration, replaces the classification head,
and fine-tunes all model parameters.

## VAE Reconstruction

```bash
DATA_DIR=/path/to/kinetics400 NUM_GPUS=8 bash scripts/vae/train_k400.sh
```

The VAE uses 32-frame, 256-by-256 clips with a `(4,8,8)` latent compression.
Each leaf has a fixed `(2,4,4)` descriptor lattice with 12 RGB/gradient
channels per point, flattened to 384 values; the tree determines its video
coverage. The encoder applies Morton-ordered Conv1D blocks and copy/pool
mapping. `VAE/decoder.py` contains the maintained Conv3D/Conv1D sparse decoder.

The classifier uses hierarchical token order; the VAE builds static Morton-ordered inputs.

Training uses MuonAdamW for 50 epochs at `6e-4`, with one clip per GPU and
eight-step gradient accumulation. The per-leaf residual activates at epoch 5
(10% of training), and the latent residual at epoch 10 (20%). The objective
combines RGB L1, AlexNet LPIPS, KL regularization, and split supervision,
without adversarial training. LPIPS samples 16 frames during training and
uses all aligned frames for validation.

`CONFIG` and `OUTPUT_DIR` override the defaults in either training script.
Resolved configurations and checkpoints are written under `OUTPUT_DIR`.
