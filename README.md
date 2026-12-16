# OctVideo: Octree-based Video Representation

English | [简体中文](README_zh.md)

Rungui Zhou · Chuanzhi Zhou · Yuk-Kit Hou · Peng-Shuai Wang

[arXiv](https://arxiv.org/abs/2609.33100) · [PDF](https://arxiv.org/pdf/2609.33100) · [Demo](docs/media/rgb-analytic.mp4) · [Package](https://github.com/joerunrun/OctVideo-Review/releases/tag/v1.0.0-rc.2) · [Weights](https://github.com/joerunrun/OctVideo-Review/releases/tag/weights-k400) · [Citation](#citation)

OctVideo partitions a video by local approximation error. Smooth regions share large cells; motion and detail trigger finer cells. Each leaf stores RGB values and space-time gradients, so the video can be reconstructed analytically, without a checkpoint.

[![RGB input, adaptive partition, analytic reconstruction](docs/media/rgb-analytic.gif)](docs/media/rgb-analytic.mp4)

**RGB representation, no neural model.** Left to right: input, octree cells intersecting the frame, and analytic reconstruction. [Play the project page's DAVIS dance-twirl example](docs/media/rgb-analytic.mp4).

## Install OctVideo

Download the `.whl` from the [OctVideo 1.0.0rc2 software release](https://github.com/joerunrun/OctVideo-Review/releases/tag/v1.0.0-rc.2). With Python 3.10–3.12 and a matching PyTorch installation, run the following from the download directory. Building the tree and reconstructing RGB do not require model weights.

```bash
python -m pip install "./octvideo-1.0.0rc2-py3-none-any.whl[video,vae]"
octvideo-represent input.mp4 --output demo-out
```

Videos are processed at source resolution in 32-frame clips and non-overlapping 256 × 256 tiles. Inspect `partition.png` for the first frame, `reconstruction.mp4` for the analytic result, and `stats.json` for leaf counts (including edge padding). Both video examples accept `--tile-batch-size` (CUDA default: 4; CPU: 1).

Install without extras for the tensor API: `from octvideo import build_rgb, reconstruct_rgb`. For an ImageNet-normalized RGB tile of shape `[B,3,32,256,256]`, use `reconstruct_rgb(build_rgb(tile))`. For training, use the [source installation](docs/training.md#installation).

## Download pretrained weights

For learned inference, download only the model you need from [K400 model weights](https://github.com/joerunrun/OctVideo-Review/releases/tag/weights-k400): `octvideo-vae-k400.pt` for VAE reconstruction or `octvideo-classifier-k400.pt` for action recognition. The classifier requires the source checkout. See [checkpoint paths](docs/checkpoints.md#model-weights).

## Two downstream paths

![Paper method figure: adaptive video partition, sparse recognition network and Conv1D VAE](docs/octvideo-method.png)

## VAE: reconstruction and training

[![DAVIS dance-twirl input and VAE reconstruction](docs/media/vae-davis-dance.jpg)](docs/media/vae-davis-dance.mp4)

**Left: input. Right: VAE reconstruction.** [Watch DAVIS dance-twirl](docs/media/vae-davis-dance.mp4) at its original 1920 × 1080 resolution. The K400 EMA model reconstructs 40 non-overlapping 256 × 256 tiles per 32-frame clip, without resizing. [More DAVIS results](docs/media/vae-davis.png).

See the [model weights](docs/checkpoints.md#model-weights). Place the K400 VAE at
`checkpoints/octvideo-vae-k400.pt` under your working directory, then run:

```bash
octvideo-reconstruct input.mp4
```

This writes a silent `input_reconstructed.mp4` at the source resolution and frame rate. Edge tiles are padded, then trimmed after stitching. Use `--tile-batch-size 1` to reduce memory use (default: 4 on CUDA, 1 on CPU).
The script processes consecutive 32-frame clips, repeating the final frame only for padding.
Use `--checkpoint PATH` or `--output PATH` to override the defaults.

<details>
<summary>Tensor API: build, encode, decode</summary>

For normalized RGB video tensors (B × 3 × 32 × 256 × 256), the same VAE exposes three steps:

```python
from VAE.pretrained import load_vae

vae = load_vae(device=video.device)
tree = vae.build(video)
latent = vae.encode(video, tree)
reconstruction = vae.decode(latent)
```

The encoder also reads the video for the learned residual; the decoder needs only the latent.

</details>

**Train the VAE on K400.** Use the [source installation](docs/training.md#installation) and follow the [dataset layout](docs/data.md), then run:

```bash
DATA_DIR=/data/K400 NUM_GPUS=8 bash scripts/vae/train_k400.sh
```

## K400 action recognition

The classifier combines OctVideo tokens with a learned residual from the RGB clip and predicts 400 action classes. It does not use the VAE. Install the [classification dependencies](docs/training.md#installation), including FlashAttention, and [prepare K400](docs/data.md).

**Evaluate the pretrained classifier.** Place the [weights](docs/checkpoints.md#model-weights) at the path below. The standard protocol reports Top-1 and Top-5 over four temporal clips and three spatial crops per video.

```bash
python scripts/classification/evaluate.py \
  --config configs/classification/k400.json \
  --checkpoint checkpoints/octvideo-classifier-k400.pt \
  --data_dir /data/K400 --protocol test --num_gpus 1
```

**Train the classifier from scratch on K400.**

```bash
DATA_DIR=/data/K400 NUM_GPUS=8 bash scripts/classification/train_k400.sh
```

## Extension: feature grids

[![24-channel feature reconstruction](examples/feature_octree/media/dance-twirl-24ch.jpg)](examples/feature_octree/media/dance-twirl-24ch.mp4)

OctVideo can also build a tree from video features instead of pixels. [This example](examples/feature_octree/README.md) uses MobileNet; you can use your own encoder.

[Data preparation](docs/data.md) · [Training](docs/training.md) · [Evaluation](docs/evaluation.md) · [Checkpoint requirements and availability](docs/checkpoints.md)

## Citation

If you use OctVideo in your research, please cite:

```bibtex
@misc{zhou2026octvideo,
  title         = {Octree-based Video Representation},
  author        = {Zhou, Rungui and Zhou, Chuanzhi and Hou, Yuk-Kit and Wang, Peng-Shuai},
  year          = {2026},
  eprint        = {2609.33100},
  archivePrefix = {arXiv},
  primaryClass  = {cs.CV},
  url           = {https://arxiv.org/abs/2609.33100}
}
```

## License

The original OctVideo code is licensed under the [MIT License](LICENSE). This does not cover model weights, the paper, or demo media. Third-party code retains its own license.
