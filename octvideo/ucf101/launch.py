"""Build a run-specific UCF101 config with split and step intervals resolved."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

from .prepare import EXPECTED_SPLIT_COUNTS


def _optional_take(value: str) -> int | None:
    value = str(value).strip()
    if not value:
        return None
    parsed = int(value)
    if parsed <= 0:
        raise argparse.ArgumentTypeError("TAKE values must be positive")
    return parsed


def build_launch_config(
    source: Path,
    destination: Path,
    *,
    num_gpus: int,
    official_split: int,
    take: int | None,
    val_take: int | None,
    eval_every_epochs: int,
    save_every_epochs: int,
) -> dict[str, Any]:
    if num_gpus <= 0:
        raise ValueError("num_gpus must be positive")
    if official_split not in EXPECTED_SPLIT_COUNTS:
        raise ValueError("official_split must be 1, 2, or 3")
    if eval_every_epochs <= 0 or save_every_epochs <= 0:
        raise ValueError("epoch intervals must be positive")

    with source.open("r", encoding="utf-8") as handle:
        config = json.load(handle)
    config["dataset"]["args"]["official_split"] = official_split
    config["val_dataset"]["args"]["official_split"] = official_split
    if take is not None:
        config["dataset"]["args"]["take"] = take
    if val_take is not None:
        config["val_dataset"]["args"]["take"] = val_take

    train_count = EXPECTED_SPLIT_COUNTS[official_split][0]
    if take is not None:
        train_count = min(train_count, take)
    trainer = config["trainer"]["args"]
    global_micro_batch = int(trainer["batch_size_per_gpu"]) * int(num_gpus)
    accumulation = int(trainer.get("gradient_accumulation_steps", 1))
    epoch_steps = max(1, math.ceil(train_count / (global_micro_batch * accumulation)))
    trainer["i_eval"] = epoch_steps * int(eval_every_epochs)
    trainer["i_save"] = epoch_steps * int(save_every_epochs)

    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("w", encoding="utf-8") as handle:
        json.dump(config, handle, indent=4)
        handle.write("\n")
    print(
        f"launch config: split={official_split}, train_samples={train_count}, "
        f"epoch_steps={epoch_steps}, i_eval={trainer['i_eval']}, i_save={trainer['i_save']}",
        flush=True,
    )
    return config


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--num-gpus", type=int, required=True)
    parser.add_argument("--official-split", type=int, default=1)
    parser.add_argument("--take", type=_optional_take, default=None)
    parser.add_argument("--val-take", type=_optional_take, default=None)
    parser.add_argument("--eval-every-epochs", type=int, default=1)
    parser.add_argument("--save-every-epochs", type=int, default=5)
    args = parser.parse_args()
    build_launch_config(
        args.config.resolve(),
        args.output.resolve(),
        num_gpus=args.num_gpus,
        official_split=args.official_split,
        take=args.take,
        val_take=args.val_take,
        eval_every_epochs=args.eval_every_epochs,
        save_every_epochs=args.save_every_epochs,
    )


if __name__ == "__main__":
    main()
