# Feature-grid OctVideo

[![24 channels: RGB, features and reconstruction](media/dance-twirl-24ch.jpg)](media/dance-twirl-24ch.mp4)

[24-channel reconstruction](media/dance-twirl-24ch.mp4) · [Original clip](media/dance-twirl-native.mp4).
The bundled input contains 16 lossless RGB frames (00000, 00003, ..., 00045) from the [DAVIS](https://davischallenge.org/) 1080p dance-twirl sequence.

From the release
repository root, with torch, torchvision, NumPy, OpenCV and imageio-ffmpeg installed:

```bash
python -m examples.feature_octree.demo --channels 24 --leaf-ratio 0.25 --output preview24.mp4
python -m examples.feature_octree.demo --channels 48 --leaf-ratio 0.25 --output preview48.mp4
```

Pass a video path to replace the bundled example. The demo uses CUDA when available,
otherwise CPU; override with `--device cpu` or `--device cuda`. The tensor API
builds the tree on the input tensor's device.

The first run caches the torchvision MobileNetV3-Small weights. The example takes up
to 16 consecutive input frames at their original size. At 1920 × 1080 the 24-channel
layer gives a 240 × 135 grid; the 48-channel layer gives 120 × 68. Only the rendered
preview is resized. The three panels show RGB, feature PCA, and reconstructed
feature PCA. Both feature panels use the same PCA basis and color range fitted
on the original clip for that layer. Add `--edges` to outline merged leaves.

**Bring your own features** (no torchvision or weights required):

```python
from examples.feature_octree.tree import from_grid

tree = from_grid(features, threshold=0.01)  # floating [B,C,T,H,W]
restored = tree.to_grid()                  # same shape, feature space, not RGB
print(tree.num_leaves)
```

Each leaf fits a channel-wise affine function of time, height and width. The finest
leaf is one feature vector, not an RGB patch. A cube splits if its mean squared
residual exceeds the threshold. The demo defaults to 10% of the clip's mean
per-channel variance; pass `--threshold` in squared feature units to override.
Lower thresholds preserve more detail. The published previews use `--leaf-ratio 0.25`:
the threshold is calibrated separately per layer to keep about one leaf per four original
grid sites. This is a token count, not a byte compression ratio. Build timing excludes
threshold calibration, video I/O, model loading and PCA.
