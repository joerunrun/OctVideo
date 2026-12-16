# Data Preparation

## Kinetics-400

The K400 adapter uses mmaction2 `VideoDataset`. Point `DATA_DIR` to a directory
containing videos and annotation lists named `kinetics400_train_list_videos.txt`
and `kinetics400_val_list_videos.txt`. Each annotation line follows the
mmaction2 video format:

```text
relative/path/to/video.mp4 class_index
```

The default recipes decode 32 frames and apply the spatial and temporal
sampling defined in the JSON configuration.

## UCF101

Prepare the official videos and split files into one root:

```bash
python -m octvideo.ucf101.prepare \
  --source-dir /path/to/downloaded/archives \
  --output-root /path/to/UCF101
```

The source directory must contain `UCF-101.zip` (or `UCF101.zip`) and
`UCF101TrainTestSplits-RecognitionTask.zip`.

The fine-tuning entry point uses official split 1. Training uses one sampled
view; evaluation averages four temporal clips and three spatial crops.
