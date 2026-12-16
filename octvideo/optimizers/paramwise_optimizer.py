from functools import reduce
from operator import mul
from typing import Dict, List, Optional

import torch.nn as nn
import torch


class SwinOptimizerParamwiseConstructor:
    """Pure PyTorch implementation aligned with mmaction2 Swin constructor."""

    def __init__(
        self,
        base_lr: float,
        base_weight_decay: Optional[float],
        paramwise_cfg: Dict[str, Dict[str, float]],
        *,
        verbose: bool = False,
    ) -> None:
        self.base_lr = float(base_lr)
        self.base_weight_decay = base_weight_decay
        self.paramwise_cfg = paramwise_cfg
        self.verbose = verbose

    def add_params(
        self,
        params: List[dict],
        module: nn.Module,
        prefix: str = "base",
    ) -> None:
        # Keep recurse=False to match mmaction2 behavior exactly.
        for name, param in module.named_parameters(recurse=False):
            param_group = {"params": [param]}
            if not param.requires_grad:
                params.append(param_group)
                continue

            param_group["lr"] = self.base_lr
            if self.base_weight_decay is not None:
                param_group["weight_decay"] = self.base_weight_decay

            full_name = f"{prefix}.{name}" if prefix else name
            processing_keys = [k for k in self.paramwise_cfg if k in full_name]
            if processing_keys:
                param_group["lr"] *= reduce(
                    mul,
                    [self.paramwise_cfg[k].get("lr_mult", 1.0) for k in processing_keys],
                )
                if self.base_weight_decay is not None:
                    param_group["weight_decay"] *= reduce(
                        mul,
                        [self.paramwise_cfg[k].get("decay_mult", 1.0) for k in processing_keys],
                    )

            params.append(param_group)
            if self.verbose:
                for key, value in param_group.items():
                    if key == "params":
                        continue
                    print(
                        f"paramwise_options -- {full_name}: {key} = {round(float(value), 8)}"
                    )

        for child_name, child_mod in module.named_children():
            child_prefix = f"{prefix}.{child_name}" if prefix else child_name
            self.add_params(params, child_mod, prefix=child_prefix)

    def build(self, module: nn.Module) -> List[dict]:
        params: List[dict] = []
        self.add_params(params, module, prefix="base")
        return params


class AdamWNoDecayParamwiseConstructor:
    """Group AdamW parameters with no decay on biases, norms, and 1D tensors."""

    DEFAULT_NO_DECAY = ("bias", "norm", "bn", "ln", "gamma")

    def __init__(
        self,
        base_lr: float,
        base_weight_decay: Optional[float],
        paramwise_cfg: Optional[Dict] = None,
        *,
        verbose: bool = False,
    ) -> None:
        cfg = dict(paramwise_cfg or {})
        self.base_lr = float(base_lr)
        self.weight_decay = 0.0 if base_weight_decay is None else float(base_weight_decay)
        self.no_decay = tuple(cfg.pop("no_decay", self.DEFAULT_NO_DECAY))
        if cfg:
            raise ValueError(f"Unsupported AdamW paramwise keys: {sorted(cfg)}")
        self.verbose = bool(verbose)

    def add_params(
        self,
        params: List[dict],
        module: nn.Module,
        prefix: str = "base",
    ) -> None:
        groups: Dict[float, dict] = {}
        for name, param in module.named_parameters():
            if not param.requires_grad:
                continue
            full_name = f"{prefix}.{name}" if prefix else name
            decay = 0.0 if param.ndim < 2 or any(key in full_name for key in self.no_decay) else self.weight_decay
            group = groups.setdefault(
                decay,
                {
                    "params": [],
                    "param_names": [],
                    "lr": self.base_lr,
                    "weight_decay": decay,
                },
            )
            group["params"].append(param)
            group["param_names"].append(full_name)
        params.extend(groups.values())

    def build(self, module: nn.Module) -> List[dict]:
        params: List[dict] = []
        self.add_params(params, module, prefix="base")
        return params


def paramwise_adamw(params, *, lr, weight_decay, paramwise_cfg):
    param_groups = SwinOptimizerParamwiseConstructor(
        base_lr=lr,
        base_weight_decay=weight_decay,
        paramwise_cfg=paramwise_cfg,
    ).build(params)
    return torch.optim.AdamW(param_groups, lr=lr, weight_decay=weight_decay)
