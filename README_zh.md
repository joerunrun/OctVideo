# OctVideo：基于八叉树的视频表示

[English](README.md) | 简体中文

Rungui Zhou · Chuanzhi Zhou · Yuk-Kit Hou · Peng-Shuai Wang

[arXiv](https://arxiv.org/abs/2609.33100) · [PDF](https://arxiv.org/pdf/2609.33100) · [演示](docs/media/rgb-analytic.mp4) · [安装包](https://github.com/joerunrun/OctVideo-Review/releases/tag/v1.0.0-rc.2) · [模型权重](https://github.com/joerunrun/OctVideo-Review/releases/tag/weights-k400) · [引用](#citation)

OctVideo 按局部近似误差划分视频：平滑区域共用较大的单元，细节和运动区域细分。每个叶子存储局部 RGB 和时空梯度，不需要训练权重即可解析重建。

[![原视频、自适应划分、解析重建](docs/media/rgb-analytic.gif)](docs/media/rgb-analytic.mp4)

**RGB 表示，不使用神经网络。** 从左到右：输入、当前帧的八叉树划分、解析重建。[播放项目页 DAVIS 舞蹈片段](docs/media/rgb-analytic.mp4)。

## 安装 OctVideo

从 [OctVideo 1.0.0rc2 软件发布页](https://github.com/joerunrun/OctVideo-Review/releases/tag/v1.0.0-rc.2) 下载 `.whl` 文件。使用 Python 3.10–3.12 和与设备匹配的 PyTorch，在下载目录运行以下命令。建树和 RGB 解析重建不需要模型权重。

```bash
python -m pip install "./octvideo-1.0.0rc2-py3-none-any.whl[video,vae]"
octvideo-represent input.mp4 --output demo-out
```

按原分辨率逐段处理整段视频：每段 32 帧，按 256 × 256 不重叠分块。输出首帧划分图 `partition.png`、解析重建 `reconstruction.mp4` 和叶子计数 `stats.json`（含边缘填充）。两个视频示例均可通过 `--tile-batch-size` 指定每批块数，CUDA 默认 4，CPU 默认 1。

只处理张量时，安装 wheel 不需要额外选项。`from octvideo import build_rgb, reconstruct_rgb` 后，可用 `reconstruct_rgb(build_rgb(tile))` 建树并还原已按 ImageNet 标准化的 `[B,3,32,256,256]` RGB 张量。训练请按[源码安装说明](docs/training.md#installation)配置环境。

## 下载预训练权重

从 [K400 模型权重页](https://github.com/joerunrun/OctVideo-Review/releases/tag/weights-k400) 按需下载：VAE 重建用 `octvideo-vae-k400.pt`，动作识别用 `octvideo-classifier-k400.pt`。分类评测请使用源码仓库。[查看权重放置路径](docs/checkpoints.md#model-weights)。

## 两个下游方向

![论文方法图：视频自适应划分、稀疏识别网络与 Conv1D VAE](docs/octvideo-method.png)

## VAE：视频重建与训练

[![DAVIS 舞蹈片段的输入与 VAE 重建](docs/media/vae-davis-dance.jpg)](docs/media/vae-davis-dance.mp4)

**左：输入；右：VAE 重建。** [播放 DAVIS 舞蹈片段](docs/media/vae-davis-dance.mp4)：保留原始 1920 × 1080 画幅，将连续 32 帧分为 40 个不重叠的 256 × 256 空间块，用 K400 EMA 权重重建后拼回，不缩放。[更多 DAVIS 结果](docs/media/vae-davis.png)。

见[权重列表](docs/checkpoints.md#model-weights)。将 K400 VAE 权重放在
`checkpoints/octvideo-vae-k400.pt`（相对于当前工作目录），然后运行：

```bash
octvideo-reconstruct input.mp4
```

输出为保留原分辨率和帧率的无声视频 `input_reconstructed.mp4`。仅边缘不足一块时填充，拼回后去掉填充。显存紧张可用 `--tile-batch-size 1`（CUDA 默认 4，CPU 默认 1）。
整段视频按连续 32 帧处理，末段重复最后一帧补齐，输出不保留补帧。
可用 `--checkpoint PATH` 指定其他权重，`--output PATH` 指定输出。

<details>
<summary>分步调用：建树、编码、解码</summary>

已有标准化 RGB 张量（B × 3 × 32 × 256 × 256）时，同一个 VAE 也可以分三步调用：

```python
from VAE.pretrained import load_vae

vae = load_vae(device=video.device)
tree = vae.build(video)
latent = vae.encode(video, tree)
reconstruction = vae.decode(latent)
```

编码器还会读取原视频计算学习到的残差；解码器只需 latent，不需要原视频或树。

</details>

**在 K400 上训练 VAE。** 按[源码安装说明](docs/training.md#installation)配置环境，再按[数据准备说明](docs/data.md)配置数据集，然后运行：

```bash
DATA_DIR=/data/K400 NUM_GPUS=8 bash scripts/vae/train_k400.sh
```

## K400 动作识别

分类器结合 OctVideo token 和从 RGB 视频中学习的残差，预测 K400 的 400 个动作类别，不经过 VAE。先按[分类环境说明](docs/training.md#installation)安装 FlashAttention，再准备 [K400 数据集](docs/data.md)。

**评测发布的分类权重。** 将[权重](docs/checkpoints.md#model-weights)放在下方路径。标准评测对每个视频使用 4 个时间片段和 3 个空间裁剪，报告 Top-1 和 Top-5。

```bash
python scripts/classification/evaluate.py \
  --config configs/classification/k400.json \
  --checkpoint checkpoints/octvideo-classifier-k400.pt \
  --data_dir /data/K400 --protocol test --num_gpus 1
```

**在 K400 上从头训练分类器。**

```bash
DATA_DIR=/data/K400 NUM_GPUS=8 bash scripts/classification/train_k400.sh
```

## 小扩展：在特征上建树

[![24 通道特征重建](examples/feature_octree/media/dance-twirl-24ch.jpg)](examples/feature_octree/media/dance-twirl-24ch.mp4)

除了 RGB 像素，OctVideo 也能对视频特征建树，再把特征还原出来。[这个例子](examples/feature_octree/README.md)用的是 MobileNet，也可以换成你自己的编码器。

[数据准备](docs/data.md) · [训练](docs/training.md) · [评测](docs/evaluation.md) · [权重说明](docs/checkpoints.md)

## Citation

如在研究中使用 OctVideo，请引用：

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

## 许可证

OctVideo 自研代码采用 [MIT 许可证](LICENSE)。模型权重、论文和演示素材不在此许可范围内。第三方代码遵循各自的许可证。
