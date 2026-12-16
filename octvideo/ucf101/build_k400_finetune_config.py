"""Build a UCF101 classifier fine-tuning config from the current K400 recipe."""

from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path
from typing import Any


def _ucf_dataset_args(split: str) -> dict[str, Any]:
    split = str(split).lower()
    if split not in {"train", "test"}:
        raise ValueError(f"classifier dataset split must be 'train' or 'test', got {split!r}")
    return {
        "split": split,
        "official_split": 1,
        "thw": [32, 256, 256],
        "reduce_mode": "mean",
        "frame_interval": 2,
        "train_num_clips": 1,
        "val_num_clips": 1,
        "test_num_clips": 4,
        "mp4_decode_only": True,
        # The classifier evaluates the UCF val annotation with the test
        # pipeline: four temporal clips and three deterministic spatial crops.
        "return_views": split == "test",
    }


def build_config(
    source: Path,
    checkpoint: Path,
    *,
    max_epochs: int = 50,
    backbone_lr: float = 3e-5,
    head_lr_mult: float = 10.0,
    batch_size_per_gpu: int | None = None,
    gradient_accumulation_steps: int | None = None,
    train_aug_repeats: int | None = None,
) -> dict[str, Any]:
    if max_epochs <= 2:
        raise ValueError("max_epochs must be greater than the two-epoch warmup.")
    if backbone_lr <= 0.0 or head_lr_mult <= 0.0:
        raise ValueError("learning-rate values must be positive.")
    if not checkpoint.is_file():
        raise FileNotFoundError(f"K400 model checkpoint does not exist: {checkpoint}")

    with source.open("r", encoding="utf-8") as handle:
        config = copy.deepcopy(json.load(handle))

    config["dataset"] = {
        "name": "octvideo.ucf101.dataset.UCF101TorchDataset",
        "args": _ucf_dataset_args("train"),
    }
    config["val_dataset"] = {
        "name": "octvideo.ucf101.dataset.UCF101TorchDataset",
        # UCF has no separate validation annotation here.  The dataset's
        # split="test" selects val_split{N}.txt and enables the 12-view test
        # protocol when return_views=True.
        "args": _ucf_dataset_args("test"),
    }

    model_args = config["models"]["model"]["args"]
    model_args["num_classes"] = 101

    trainer_args = config["trainer"]["args"]
    trainer_args["max_epochs"] = int(max_epochs)
    trainer_args["num_classes"] = 101
    trainer_args.setdefault("eval_view_batch_size", 4)
    trainer_args["finetune_ckpt"] = {"model": str(checkpoint.resolve())}
    trainer_args.pop("reset_optimizer_state_on_resume", None)
    if batch_size_per_gpu is not None:
        if int(batch_size_per_gpu) <= 0:
            raise ValueError("batch_size_per_gpu must be positive.")
        trainer_args["batch_size_per_gpu"] = int(batch_size_per_gpu)
    if gradient_accumulation_steps is not None:
        if int(gradient_accumulation_steps) <= 0:
            raise ValueError("gradient_accumulation_steps must be positive.")
        trainer_args["gradient_accumulation_steps"] = int(gradient_accumulation_steps)
    if train_aug_repeats is not None:
        if int(train_aug_repeats) <= 0:
            raise ValueError("train_aug_repeats must be positive.")
        trainer_args["train_aug_repeats"] = int(train_aug_repeats)

    # Mixup/CutMix is rank-local. With one source video on a rank, its repeated
    # views have the same label, so pairing them is valid but no longer a
    # cross-class mix. Disable that ineffective operation rather than implying
    # that the K400 Mixup setting still applies.
    effective_batch_size_per_gpu = trainer_args.get("batch_size_per_gpu")
    if effective_batch_size_per_gpu is None:
        raise ValueError("source K400 config must define trainer.args.batch_size_per_gpu.")
    if int(effective_batch_size_per_gpu) == 1:
        trainer_args["mixup_prob"] = 0.0

    optimizer = {
        "name": "AdamW",
        "args": {
            "lr": float(backbone_lr),
            "weight_decay": 0.05,
            "betas": [0.9, 0.999],
            "eps": 1e-8,
            "foreach": True,
        },
        "paramwise": {
            "constructor": (
                "octvideo.optimizers.paramwise_optimizer."
                "SwinOptimizerParamwiseConstructor"
            ),
            "cfg": {
                "bias": {"decay_mult": 0.0},
                "norm": {"decay_mult": 0.0},
                "bn": {"decay_mult": 0.0},
                "ln": {"decay_mult": 0.0},
                "gamma": {"decay_mult": 0.0},
            },
        },
    }
    trainer_args["optimizer"] = optimizer
    paramwise_cfg = optimizer.setdefault("paramwise", {}).setdefault("cfg", {})
    head_cfg = dict(paramwise_cfg.get("head", {}))
    head_cfg["lr_mult"] = float(head_lr_mult)
    paramwise_cfg["head"] = head_cfg

    scheduler_args = trainer_args["lr_scheduler"]["args"]
    schedulers = scheduler_args["schedulers"]
    if len(schedulers) != 2:
        raise ValueError("expected the K400 SequentialLR warmup plus cosine schedule.")
    schedulers[0]["args"]["total_iters_epochs"] = 2.0
    schedulers[1]["args"]["T_max_epochs"] = float(max_epochs - 2)
    scheduler_args["milestones_epochs"] = [2.0]

    # These become exact UCF epoch intervals in octvideo.ucf101.launch.
    trainer_args["i_eval"] = 1000
    trainer_args["i_save"] = 5000
    trainer_args["i_sample"] = 100000
    return config


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--max-epochs", type=int, default=50)
    parser.add_argument("--backbone-lr", type=float, default=3e-5)
    parser.add_argument("--head-lr-mult", type=float, default=10.0)
    parser.add_argument("--batch-size-per-gpu", type=int, default=None)
    parser.add_argument("--gradient-accumulation-steps", type=int, default=None)
    parser.add_argument("--train-aug-repeats", type=int, default=None)
    args = parser.parse_args()

    config = build_config(
        args.source.resolve(),
        args.checkpoint.resolve(),
        max_epochs=args.max_epochs,
        backbone_lr=args.backbone_lr,
        head_lr_mult=args.head_lr_mult,
        batch_size_per_gpu=args.batch_size_per_gpu,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        train_aug_repeats=args.train_aug_repeats,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as handle:
        json.dump(config, handle, indent=4)
        handle.write("\n")
    print(
        f"wrote {args.output}: K400 backbone -> UCF101, "
        f"epochs={args.max_epochs}, backbone_lr={args.backbone_lr:g}, "
        f"head_lr={args.backbone_lr * args.head_lr_mult:g}, "
        f"per_gpu_batch={config['trainer']['args']['batch_size_per_gpu']}, "
        f"accumulation={config['trainer']['args']['gradient_accumulation_steps']}, "
        f"aug_repeats={config['trainer']['args']['train_aug_repeats']}, "
        f"mixup_prob={config['trainer']['args']['mixup_prob']:g}",
        flush=True,
    )


if __name__ == "__main__":
    main()
