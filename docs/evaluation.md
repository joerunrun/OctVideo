# Evaluation

## Recognition

`scripts/classification/evaluate.py` performs deterministic multi-view
evaluation. For the K400 test protocol, predictions are averaged as
probabilities across temporal clips and spatial crops. It reports Top-1,
Top-5, and the mean sparse-token counts.

```bash
python scripts/classification/evaluate.py \
  --config configs/classification/k400.json --checkpoint /path/to/model.pt \
  --data_dir /path/to/kinetics400 --protocol test --num_gpus 1
```

The default test recipe uses four temporal clips and three spatial crops.
`--protocol val` uses a single validation view. UCF101 evaluation uses the
generated fine-tuning configuration and the prepared UCF101 data root.
The shared probability-averaging implementation is `octvideo/evaluation/multiview.py`.

## Reconstruction

`scripts/vae/evaluate.py` evaluates the maintained OctVideo VAE only. It uses
the validation preprocessing from the training configuration and reports
clip-level RGB MSE, MAE, PSNR, frame-wise SSIM, and AlexNet LPIPS. LPIPS is
computed for every aligned output frame in bounded frame batches.

```bash
python scripts/vae/evaluate.py \
  --config configs/vae/k400.json --checkpoint /path/to/model.pt \
  --data-root /path/to/kinetics400 --output-dir runs/vae_evaluation
```

Use `--take 1` for a smoke run. Clip-averaged results are written to `metrics.json`.
For native-resolution video reconstruction, run `python examples/reconstruct_video.py input.mp4`.
