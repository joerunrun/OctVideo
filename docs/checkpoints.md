# Checkpoints

## Model weights

The [MIT license](../LICENSE) covers the software, not the model weights.

From [K400 model weights](https://github.com/joerunrun/OctVideo-Review/releases/tag/weights-k400),
download only the model you plan to run. The paths below are relative to your working
directory (the repository root when following the training or evaluation examples):

| Model | Matching configuration | Local file |
| --- | --- | --- |
| K400 Conv1D VAE | [k400.json](../configs/vae/k400.json) | `checkpoints/octvideo-vae-k400.pt` |
| K400 action classifier | [k400.json](../configs/classification/k400.json) | `checkpoints/octvideo-classifier-k400.pt` |

The VAE example uses that path by default. To keep a checkpoint elsewhere, pass
`--checkpoint /path/to/model.pt`. RGB octree construction and analytic reconstruction
do not load a checkpoint.

## Training checkpoints

Training writes model weights under `OUTPUT_DIR/ckpts` using names such as:

```text
model_step0001000.pt
model_ema0.999_step0001000.pt
```

Evaluation accepts an explicit checkpoint path. Classification checkpoints
contain the classifier state dictionary. VAE checkpoints contain the
`OctVideoVAE` state dictionary. Use the configuration distributed with a
checkpoint; tensor shapes and delayed branch activation must match.

Classifier checkpoints with `dense_token_encoder.*` keys require the learned
dense token residual to be enabled. Do not discard those keys to load a model
whose configuration disables the branch. UCF101 checkpoints additionally
require `num_classes=101`.

