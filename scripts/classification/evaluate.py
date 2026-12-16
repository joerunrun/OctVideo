from __future__ import annotations

import argparse
import copy
import glob
import importlib
import json
import os
import random
import re
import sys
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch.utils.data import DataLoader, SequentialSampler, Subset

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

def _resolve_class(name: str):
    module_path, _, class_name = name.rpartition(".")
    if not module_path:
        raise ValueError(f"Expected a fully-qualified class name, got {name!r}.")
    module = importlib.import_module(module_path)
    return getattr(module, class_name)


def _dtype_from_name(name: str | None) -> torch.dtype | None:
    if name is None:
        return None
    if isinstance(name, torch.dtype):
        return name
    vals = {
        "fp32": torch.float32,
        "float32": torch.float32,
        "fp16": torch.float16,
        "float16": torch.float16,
        "bf16": torch.bfloat16,
        "bfloat16": torch.bfloat16,
    }
    key = str(name).lower()
    if key not in vals:
        raise ValueError(f"Unsupported dtype name: {name!r}.")
    return vals[key]


def _find_ckpt_step(load_dir: str, ckpt: str) -> int:
    if ckpt != "latest":
        return int(ckpt)

    files = glob.glob(os.path.join(load_dir, "ckpts", "misc_step*.pt"))
    if not files:
        raise FileNotFoundError(f"No misc_step*.pt checkpoint found under {load_dir!r}.")
    return max(int(os.path.basename(f).split("step")[-1].split(".")[0]) for f in files)


def _checkpoint_step(checkpoint: str) -> int:
    match = re.search(r"_step(\d+)\.pt$", os.path.basename(str(checkpoint)))
    return int(match.group(1)) if match is not None else 0


def _setup_rng(rank: int) -> None:
    torch.manual_seed(rank)
    torch.cuda.manual_seed_all(rank)
    np.random.seed(rank)
    random.seed(rank)


def _build_eval_dataset(config: dict, data_dir: str, take: int, protocol: str):
    dataset_cfg = copy.deepcopy(
        config.get("dataset")
        if protocol == "train"
        else config.get("test_dataset", config.get("val_dataset", None))
    )
    if dataset_cfg is None:
        raise ValueError(f"Config does not define a dataset for protocol={protocol!r}.")

    args = copy.deepcopy(dataset_cfg.get("args", {}))
    args["split"] = str(protocol)
    args["return_views"] = True
    if protocol == "train":
        args["train_eval_mode"] = True
    if take >= 0:
        args["take"] = int(take)

    dataset_cls = _resolve_class(dataset_cfg["name"])
    return dataset_cls(data_dir, **args)


def _build_model(
    config: dict,
    load_dir: str | None,
    step: int,
    device: torch.device,
    ema_rate: str | None,
    checkpoint: str | None = None,
):
    models_cfg = config["models"]
    if set(models_cfg.keys()) != {"model"}:
        raise ValueError(f"K400 test expects exactly one model named 'model', got {list(models_cfg.keys())}.")

    model_cfg = models_cfg["model"]
    model_cls = _resolve_class(model_cfg["name"])
    model = model_cls(**model_cfg.get("args", {}))

    if checkpoint is not None:
        if ema_rate is not None:
            raise ValueError("--ema-rate cannot be combined with --checkpoint.")
        ckpt_path = str(checkpoint)
    else:
        if load_dir is None:
            raise ValueError("load_dir is required when --checkpoint is not provided.")
        checkpoint_name = (
            f"model_step{step:07d}.pt"
            if ema_rate is None
            else f"model_ema{ema_rate}_step{step:07d}.pt"
        )
        ckpt_path = os.path.join(load_dir, "ckpts", checkpoint_name)
    if not os.path.exists(ckpt_path):
        raise FileNotFoundError(f"Model checkpoint not found: {ckpt_path}")
    state = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    model.load_state_dict(state)
    model.to(device=device)
    if bool(getattr(model, "requires_dense_video", False)):
        activation_epoch = int(model.dense_token_activation_epoch.item())
        model.set_current_epoch(max(0, activation_epoch))
    model.eval()
    return model


def _sparse_eval_config(config: dict) -> SparseEvalConfig:
    from octvideo.evaluation import SparseEvalConfig

    args = config["trainer"]["args"]
    return SparseEvalConfig(
        patch_size=tuple(int(v) for v in args["sparse_patch_size"]),
        depth=int(args["sparse_depth"]),
        full_depth=int(args.get("sparse_full_depth", 1)),
        error_threshold=args.get("sparse_error_threshold", 0.0),
        error_norm=str(args.get("sparse_error_norm", "max")),
        feature_mode=str(args.get("sparse_feature_mode", "rgb_grad12")),
        build_mode=str(args.get("sparse_build_mode", "top_down")),
        token_order=str(args.get("sparse_token_order", "hierarchical")),
        build_dtype=_dtype_from_name(args.get("sparse_build_dtype", None)),
        merge_eval_chunk_size=(
            None
            if args.get("sparse_merge_eval_chunk_size", None) is None
            else int(args["sparse_merge_eval_chunk_size"])
        ),
    )


def _test_worker(
    local_rank: int,
    opt,
    config: dict,
    step: int,
    checkpoint: str | None,
) -> None:
    from octvideo.evaluation import evaluate_multiview
    from playground.utils.dist_utils import setup_dist

    rank = int(opt.node_rank) * int(opt.num_gpus) + int(local_rank)
    world_size = int(opt.num_nodes) * int(opt.num_gpus)
    if world_size > 1:
        setup_dist(rank, local_rank, world_size, opt.master_addr, opt.master_port)
    elif torch.cuda.is_available():
        torch.cuda.set_device(local_rank)

    _setup_rng(rank)
    device = torch.device(f"cuda:{local_rank}" if torch.cuda.is_available() else "cpu")

    dataset = _build_eval_dataset(config, opt.data_dir, opt.take, opt.protocol)
    eval_dataset = (
        Subset(dataset, list(range(rank, len(dataset), world_size)))
        if world_size > 1
        else dataset
    )
    sampler = SequentialSampler(eval_dataset)
    num_workers = opt.num_workers
    if num_workers is None:
        num_workers = int(config.get("trainer", {}).get("args", {}).get("val_dataloader_num_workers", 0))
    dataloader = DataLoader(
        eval_dataset,
        batch_size=int(opt.batch_size_per_gpu),
        sampler=sampler,
        num_workers=int(num_workers),
        pin_memory=True,
        drop_last=False,
        persistent_workers=int(num_workers) > 0,
    )

    model = _build_model(
        config,
        opt.load_dir,
        step,
        device,
        opt.ema_rate,
        checkpoint=checkpoint,
    )
    trainer_args = config["trainer"]["args"]
    results = evaluate_multiview(
        model,
        dataloader,
        dataset=dataset,
        device=device,
        sparse_cfg=_sparse_eval_config(config),
        mix_precision_mode=trainer_args.get("mix_precision_mode", None),
        mix_precision_dtype=_dtype_from_name(trainer_args.get("mix_precision_dtype", "bf16")) or torch.bfloat16,
        view_batch_size=int(opt.view_batch_size),
        log_interval=int(opt.log_interval),
        rank=rank,
        error_output_dir=opt.error_output_dir,
        max_saved_errors=int(opt.save_error_count),
        label_names=None,
        error_video_fps=float(opt.error_video_fps),
    )

    if rank == 0:
        print(
            "[test] "
            f"step={step} loss={results['loss']:.6f} "
            f"top1={results['top1']:.4f} top5={results['top5']:.4f} "
            f"({int(results['correct1'])}/{int(results['total'])}), "
            f"avg_tokens={results['avg_tokens']:.1f}",
            flush=True,
        )
        print(
            "[test tokens] avg per view by stage: "
            + ", ".join(f"{value:.1f}" for value in results["avg_stage_tokens"]),
            flush=True,
        )
        metrics = {
            "step": int(step),
            "weights": "model" if opt.ema_rate is None else f"ema{opt.ema_rate}",
            "fusion": "probability_mean",
            "protocol": opt.protocol,
            **results,
        }
        metrics_path = Path(opt.error_output_dir) / "metrics.json"
        metrics_path.parent.mkdir(parents=True, exist_ok=True)
        metrics_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
        print(f"[test] metrics saved to {metrics_path}", flush=True)

    if dist.is_initialized():
        dist.barrier()
        dist.destroy_process_group()


def main() -> None:
    parser = argparse.ArgumentParser(description="Strict K400 multi-view fusion evaluation.")
    parser.add_argument("--config", type=str, required=True)
    parser.add_argument(
        "--load_dir",
        type=str,
        default=None,
        help="Training run directory containing ckpts/; use --checkpoint for a direct path.",
    )
    parser.add_argument(
        "--checkpoint",
        type=str,
        default=None,
        help="Direct model checkpoint path, for example ckpts/model_step0001000.pt.",
    )
    parser.add_argument("--ckpt", type=str, default="latest")
    parser.add_argument(
        "--ema-rate",
        type=str,
        default=None,
        help="Load model_ema<RATE> checkpoint, for example --ema-rate 0.999.",
    )
    parser.add_argument("--data_dir", type=str, required=True)
    parser.add_argument("--num_gpus", type=int, default=-1)
    parser.add_argument("--num_nodes", type=int, default=1)
    parser.add_argument("--node_rank", type=int, default=0)
    parser.add_argument("--master_addr", type=str, default="localhost")
    parser.add_argument("--master_port", type=str, default="12345")
    parser.add_argument("--batch_size_per_gpu", type=int, default=1)
    parser.add_argument("--num_workers", type=int, default=None)
    parser.add_argument("--view_batch_size", type=int, default=0)
    parser.add_argument("--take", type=int, default=-1)
    parser.add_argument("--log_interval", type=int, default=20)
    parser.add_argument("--save-error-count", type=int, default=0)
    parser.add_argument("--error-output-dir", type=str, default=None)
    parser.add_argument("--error-video-fps", type=float, default=8.0)
    parser.add_argument("--protocol", choices=("train", "val", "test"), default="test")
    opt = parser.parse_args()

    if opt.num_gpus == -1:
        opt.num_gpus = torch.cuda.device_count() if torch.cuda.is_available() else 1
    if (opt.load_dir is None) == (opt.checkpoint is None):
        parser.error("provide exactly one of --load_dir or --checkpoint")
    if opt.load_dir is not None:
        opt.load_dir = str(Path(opt.load_dir).resolve())
    checkpoint = None
    if opt.checkpoint is not None:
        checkpoint = str(Path(opt.checkpoint).expanduser().resolve())
        if not Path(checkpoint).is_file():
            raise FileNotFoundError(f"Model checkpoint not found: {checkpoint}")

    with open(opt.config, "r", encoding="utf-8") as f:
        config = json.load(f)
    step = (
        _checkpoint_step(checkpoint)
        if checkpoint is not None
        else _find_ckpt_step(opt.load_dir, opt.ckpt)
    )
    if opt.error_output_dir is None:
        weight_name = "model" if opt.ema_rate is None else f"ema{opt.ema_rate}"
        output_root = (
            str(Path(checkpoint).parent.parent)
            if checkpoint is not None
            else str(opt.load_dir)
        )
        opt.error_output_dir = os.path.join(
            output_root,
            f"{opt.protocol}_probability_mean_step{step:07d}_{weight_name}",
        )

    print("K400 strict test")
    print(f"  config:   {opt.config}")
    print(f"  load_dir: {opt.load_dir}")
    print(f"  checkpoint: {checkpoint}")
    print(f"  ckpt:     {step}")
    print(f"  weights:  {'model' if opt.ema_rate is None else f'EMA {opt.ema_rate}'}")
    print(f"  data_dir: {opt.data_dir}")
    print(f"  gpus:     {opt.num_gpus}")
    print(f"  protocol: {opt.protocol}")
    print("  fusion:   probability mean")
    print(f"  errors:   {opt.error_output_dir}")

    if opt.num_gpus > 1:
        mp.spawn(
            _test_worker,
            args=(opt, config, step, checkpoint),
            nprocs=opt.num_gpus,
            join=True,
        )
    else:
        _test_worker(0, opt, config, step, checkpoint)


if __name__ == "__main__":
    main()
