# OctVideo

OctVideo represents a video with adaptive octree cells instead of a uniform grid.
Build the representation and reconstruct RGB analytically, without model weights,
or use a pretrained Conv1D VAE for learned reconstruction.

## Install

Use Python 3.10–3.12 and a PyTorch build matching your device. Download the
[wheel](https://github.com/joerunrun/OctVideo-Review/releases/tag/v1.0.0-rc.2).
Omit the extras for tensor-only use.

```bash
python -m pip install "./octvideo-1.0.0rc2-py3-none-any.whl[video,vae]"
octvideo-represent input.mp4 --output demo-out
```

The command writes a partition preview, leaf counts and a reconstructed video.
It processes the original frame size in tiles without resizing the video.

```python
import torch
from octvideo import build_rgb, reconstruct_rgb

# One ImageNet-normalized RGB tile in B,C,T,H,W order.
tile = torch.zeros(1, 3, 32, 256, 256)
tree = build_rgb(tile)
reconstructed = reconstruct_rgb(tree)
```

## Pretrained VAE

Download the [K400 VAE weights](https://github.com/joerunrun/OctVideo-Review/releases/tag/weights-k400)
separately and pass a local path. Installing the package does not download weights.
The distribution contains the inference code and configuration, not checkpoints,
training pipelines, classification models, datasets, or demo media.

```bash
octvideo-reconstruct input.mp4 --checkpoint /path/to/octvideo-vae-k400.pt
```

See the [paper](https://arxiv.org/abs/2609.33100) and [repository](https://github.com/joerunrun/OctVideo-Review) for K400 training,
action recognition, and full-resolution DAVIS examples.

## License

MIT for the OctVideo software. Model weights are separate and not covered by this license.
