"""
Programmatic training API: build a config ``EasyDict`` and call ``run_training``.
"""

import glob
import os
import random

import numpy as np
import torch
import torch.multiprocessing as mp

from playground import datasets, models, trainers
from playground.utils.dist_utils import setup_dist
from playground.utils.registry import find_class


def find_ckpt(cfg):
    cfg["load_ckpt"] = None
    if cfg.load_dir != "":
        if cfg.ckpt == "latest":
            files = glob.glob(os.path.join(cfg.load_dir, "ckpts", "misc_*.pt"))
            if len(files) != 0:
                cfg.load_ckpt = max(
                    int(os.path.basename(f).split("step")[-1].split(".")[0])
                    for f in files
                )
        elif cfg.ckpt == "none":
            cfg.load_ckpt = None
        else:
            cfg.load_ckpt = int(cfg.ckpt)
    return cfg


def setup_rng(rank):
    torch.manual_seed(rank)
    torch.cuda.manual_seed_all(rank)
    np.random.seed(rank)
    random.seed(rank)


def get_model_summary(model):
    model_summary = "Parameters:\n"
    model_summary += "=" * 128 + "\n"
    model_summary += f'{"Name":<{72}}{"Shape":<{32}}{"Type":<{16}}{"Grad"}\n'
    num_params = 0
    num_trainable_params = 0
    for name, param in model.named_parameters():
        model_summary += f"{name:<{72}}{str(param.shape):<{32}}{str(param.dtype):<{16}}{param.requires_grad}\n"
        num_params += param.numel()
        if param.requires_grad:
            num_trainable_params += param.numel()
    model_summary += "\n"
    model_summary += f"Number of parameters: {num_params / 1024 ** 2 :.2f} M\n"
    model_summary += f"Number of trainable parameters: {num_trainable_params / 1024 ** 2 :.2f} M\n"
    return model_summary


def get_model_brief(model):
    num_params = 0
    num_trainable_params = 0
    for param in model.parameters():
        num_params += param.numel()
        if param.requires_grad:
            num_trainable_params += param.numel()
    return (
        f"{model.__class__.__name__}: "
        f"params={num_params / 1024 ** 2 :.2f}M, "
        f"trainable={num_trainable_params / 1024 ** 2 :.2f}M"
    )


def train_worker(local_rank, cfg):
    rank = cfg.node_rank * cfg.num_gpus + local_rank
    world_size = cfg.num_nodes * cfg.num_gpus
    if world_size > 1:
        setup_dist(rank, local_rank, world_size, cfg.master_addr, cfg.master_port)

    setup_rng(rank)

    dataset = find_class(cfg.dataset.name, datasets)(cfg.data_dir, **cfg.dataset.args)

    val_dataset = None
    if "val_dataset" in cfg:
        val_dataset = find_class(cfg.val_dataset.name, datasets)(
            cfg.data_dir, **cfg.val_dataset.args
        )

    model_dict = {
        name: find_class(model.name, models)(**model.args).cuda()
        for name, model in cfg.models.items()
    }

    if rank == 0:
        for name, backbone in model_dict.items():
            model_summary = get_model_summary(backbone)
            if getattr(cfg, "verbose", False):
                print(f"\n\nBackbone: {name}\n" + model_summary)
            elif not getattr(cfg, "quiet", False):
                print(f"\n\nBackbone: {name}\n  - {get_model_brief(backbone)}")
            with open(os.path.join(cfg.output_dir, f"{name}_model_summary.txt"), "w") as fp:
                print(model_summary, file=fp)

    trainer_args = dict(cfg.trainer.args)
    trainer_args.setdefault("verbose", getattr(cfg, "verbose", False))
    trainer_args.setdefault("quiet", getattr(cfg, "quiet", False))

    trainer = find_class(cfg.trainer.name, trainers)(
        model_dict,
        dataset,
        val_dataset=val_dataset,
        **trainer_args,
        output_dir=cfg.output_dir,
        load_dir=cfg.load_dir,
        step=cfg.load_ckpt,
    )

    if not cfg.tryrun:
        if cfg.profile:
            trainer.profile()
        else:
            trainer.run()


def run_training(cfg):
    """
    Run one training attempt (resolve checkpoint, then single-GPU or ``mp.spawn``).

    *cfg* must be a merged EasyDict (or dict-like) with CLI fields and JSON config,
    including ``num_gpus``, ``dataset``, ``models``, ``trainer``, etc.
    """
    cfg = find_ckpt(cfg)
    if cfg.num_gpus > 1:
        mp.spawn(train_worker, args=(cfg,), nprocs=cfg.num_gpus, join=True)
    else:
        train_worker(0, cfg)


def run_training_with_auto_retry(cfg):
    """
    Same as ``run_training``, but if ``cfg.auto_retry > 0``, retry up to that many
    times on exception. ``cfg.auto_retry == 0`` means a single run without try/except.
    """
    if cfg.auto_retry == 0:
        run_training(cfg)
        return

    for rty in range(cfg.auto_retry):
        try:
            run_training(cfg)
            break
        except Exception as e:
            print(f"Error: {e}")
            print(f"Retrying ({rty + 1}/{cfg.auto_retry})...")
