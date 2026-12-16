"""
Source-checkout training entry point: ``python -m playground``.
"""

import argparse
import json
import os
import sys

import torch
from easydict import EasyDict as edict

from playground.api import run_training_with_auto_retry


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, required=True, help="Experiment config file")
    parser.add_argument("--output_dir", type=str, required=True, help="Output directory")
    parser.add_argument(
        "--load_dir", type=str, default="", help="Load directory, default to output_dir"
    )
    parser.add_argument(
        "--ckpt",
        type=str,
        default="latest",
        help="Checkpoint step to resume training, default to latest",
    )
    parser.add_argument("--data_dir", type=str, default="./data/", help="Data directory")
    parser.add_argument("--auto_retry", type=int, default=3, help="Number of retries on error")
    parser.add_argument("--tryrun", action="store_true", help="Try run without training")
    parser.add_argument("--profile", action="store_true", help="Profile training")
    parser.add_argument("--verbose", action="store_true", help="Print full config/model/trainer details")
    parser.add_argument("--quiet", action="store_true", help="Suppress non-essential startup output")
    parser.add_argument("--num_nodes", type=int, default=1, help="Number of nodes")
    parser.add_argument("--node_rank", type=int, default=0, help="Node rank")
    parser.add_argument(
        "--num_gpus",
        type=int,
        default=-1,
        help="Number of GPUs per node, default to all",
    )
    parser.add_argument(
        "--master_addr",
        type=str,
        default="localhost",
        help="Master address for distributed training",
    )
    parser.add_argument(
        "--master_port", type=str, default="12345", help="Port for distributed training"
    )
    opt = parser.parse_args()
    if opt.verbose and opt.quiet:
        parser.error("--verbose and --quiet are mutually exclusive")
    opt.load_dir = opt.load_dir if opt.load_dir != "" else opt.output_dir
    opt.num_gpus = torch.cuda.device_count() if opt.num_gpus == -1 else opt.num_gpus

    with open(opt.config, "r") as f:
        config = json.load(f)

    cfg = edict()
    cfg.update(opt.__dict__)
    cfg.update(config)
    if cfg.verbose:
        print("\n\nConfig:")
        print("=" * 80)
        print(json.dumps(cfg.__dict__, indent=4))
    elif not cfg.quiet:
        print("\n\nConfig:")
        print(f"  config:    {cfg.config}")
        print(f"  output_dir:{cfg.output_dir}")
        print(f"  load_dir:  {cfg.load_dir}")
        print(f"  data_dir:  {cfg.data_dir}")
        print(f"  num_gpus:  {cfg.num_gpus}")
        print(f"  ckpt:      {cfg.ckpt}")

    if cfg.node_rank == 0:
        os.makedirs(cfg.output_dir, exist_ok=True)
        with open(os.path.join(cfg.output_dir, "command.txt"), "w") as fp:
            print(" ".join(sys.argv), file=fp)
        with open(os.path.join(cfg.output_dir, "config.json"), "w") as fp:
            json.dump(config, fp, indent=4)

    run_training_with_auto_retry(cfg)


if __name__ == "__main__":
    main()
