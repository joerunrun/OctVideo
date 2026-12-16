from __future__ import annotations

import copy
import inspect
import os
import time
from typing import Iterable, Sequence

import torch
from torch import Tensor
import torch.nn as nn


def _filter_optimizer_kwargs(optimizer_cls, kwargs: dict) -> dict:
    params = inspect.signature(optimizer_cls).parameters
    return {key: value for key, value in kwargs.items() if key in params}


def _is_rank_zero() -> bool:
    if torch.distributed.is_available() and torch.distributed.is_initialized():
        return torch.distributed.get_rank() == 0
    return int(os.environ.get("RANK", "0")) == 0


def _sync_if_cuda(device: torch.device | None) -> None:
    if device is not None and device.type == "cuda":
        torch.cuda.synchronize(device)


DEFAULT_NS_COEFFICIENTS = (3.4445, -4.7750, 2.0315)

class MuonAdamW(torch.optim.Optimizer):
    """Hybrid optimizer using official PyTorch optimizers.

    Param groups can set ``use_muon=True`` or ``False``. Muon groups are
    delegated to ``torch.optim.Muon`` and non-Muon groups are delegated to
    ``torch.optim.AdamW``. This keeps the AdamW side on PyTorch's official
    foreach/fused path and avoids maintaining a second AdamW implementation.
    """

    def __init__(
        self,
        params: Iterable[Tensor] | Iterable[dict],
        *,
        lr: float = 1e-3,
        momentum: float = 0.95,
        weight_decay: float = 0.0,
        ns_steps: int = 5,
        ns_dtype: str | torch.dtype | None = "auto",
        ns_coefficients: Sequence[float] = DEFAULT_NS_COEFFICIENTS,
        adjust_lr_fn: str | None = "match_rms_adamw",
        nesterov: bool = True,
        eps: float = 1e-7,
        adamw_betas: tuple[float, float] = (0.9, 0.999),
        adamw_eps: float = 1e-8,
        adamw_foreach: bool = True,
        adamw_fused: bool | None = None,
        profile_interval: int = 0,
    ) -> None:
        if not hasattr(torch.optim, "Muon"):
            raise RuntimeError(
                "torch.optim.Muon is not available in this PyTorch build. "
                "Upgrade PyTorch to a version that provides torch.optim.Muon "
                "(PyTorch 2.9+ docs list it) or use the standalone Muon class."
            )
        if lr < 0.0:
            raise ValueError(f"lr must be non-negative, got {lr}.")
        if not 0.0 <= momentum < 1.0:
            raise ValueError(f"momentum must be in [0, 1), got {momentum}.")
        if weight_decay < 0.0:
            raise ValueError(f"weight_decay must be non-negative, got {weight_decay}.")
        if ns_steps <= 0:
            raise ValueError(f"ns_steps must be positive, got {ns_steps}.")
        if eps <= 0.0 or adamw_eps <= 0.0:
            raise ValueError("eps and adamw_eps must be positive.")
        if len(ns_coefficients) != 3:
            raise ValueError("ns_coefficients must contain exactly three values.")
        beta1, beta2 = adamw_betas
        if not 0.0 <= beta1 < 1.0 or not 0.0 <= beta2 < 1.0:
            raise ValueError(f"adamw_betas must be in [0, 1), got {adamw_betas}.")
        defaults = dict(
            lr=float(lr),
            momentum=float(momentum),
            weight_decay=float(weight_decay),
            ns_steps=int(ns_steps),
            ns_dtype=ns_dtype,
            ns_coefficients=tuple(float(v) for v in ns_coefficients),
            adjust_lr_fn=adjust_lr_fn,
            nesterov=bool(nesterov),
            eps=float(eps),
            adamw_betas=(float(beta1), float(beta2)),
            adamw_eps=float(adamw_eps),
            adamw_foreach=bool(adamw_foreach),
            adamw_fused=adamw_fused,
            profile_interval=int(profile_interval),
            use_muon=True,
        )
        super().__init__(params, defaults)
        self._muon_optimizer: torch.optim.Optimizer | None = None
        self._adamw_optimizer: torch.optim.Optimizer | None = None
        self._profile_interval = int(profile_interval)
        self._n_step = 0
        self.last_step_status: dict[str, float] = {}
        self._print_group_summary()
        self._build_delegate_optimizers()

    def _print_group_summary(self) -> None:
        if not _is_rank_zero():
            return

        muon_names: list[str] = []
        adamw_names: list[str] = []
        muon_numel = 0
        adamw_numel = 0
        for group in self.param_groups:
            names = group.get("param_names", None)
            if names is None:
                name = group.get("param_name", None)
                names = [] if name is None else [name]
            numel = sum(p.numel() for p in group["params"])
            if bool(group.get("use_muon", True)):
                muon_names.extend(names)
                muon_numel += numel
            else:
                adamw_names.extend(names)
                adamw_numel += numel

        def _preview(names: list[str], limit: int = 24) -> str:
            if not names:
                return " none"
            shown = names[:limit]
            suffix = "" if len(names) <= limit else f"\n    ... ({len(names) - limit} more)"
            return "\n    " + "\n    ".join(shown) + suffix

        print(
            "[MuonAdamW] parameter assignment\n"
            f"  Muon:  {len(muon_names)} tensors, {muon_numel:,} params"
            f"{_preview(muon_names)}\n"
            f"  AdamW: {len(adamw_names)} tensors, {adamw_numel:,} params"
            f"{_preview(adamw_names)}",
            flush=True,
        )

    def _split_param_groups(self) -> tuple[list[dict], list[dict]]:
        muon_groups = [group for group in self.param_groups if bool(group.get("use_muon", True))]
        adamw_groups = [group for group in self.param_groups if not bool(group.get("use_muon", True))]
        return muon_groups, adamw_groups

    def _build_delegate_optimizers(self) -> None:
        muon_groups, adamw_groups = self._split_param_groups()
        self._muon_optimizer = None
        self._adamw_optimizer = None

        if muon_groups:
            self._muon_optimizer = torch.optim.Muon(
                muon_groups,
                **_filter_optimizer_kwargs(
                    torch.optim.Muon,
                    {
                        "lr": self.defaults["lr"],
                        "weight_decay": self.defaults["weight_decay"],
                        "momentum": self.defaults["momentum"],
                        "nesterov": self.defaults["nesterov"],
                        "ns_coefficients": self.defaults["ns_coefficients"],
                        "eps": self.defaults["eps"],
                        "ns_steps": self.defaults["ns_steps"],
                        "adjust_lr_fn": self.defaults["adjust_lr_fn"],
                    },
                ),
            )
        if adamw_groups:
            self._adamw_optimizer = torch.optim.AdamW(
                adamw_groups,
                **_filter_optimizer_kwargs(
                    torch.optim.AdamW,
                    {
                        "lr": self.defaults["lr"],
                        "betas": self.defaults["adamw_betas"],
                        "eps": self.defaults["adamw_eps"],
                        "weight_decay": self.defaults["weight_decay"],
                        "foreach": self.defaults["adamw_foreach"],
                        "fused": self.defaults["adamw_fused"],
                    },
                ),
            )

    @staticmethod
    def _copy_group_options(src: dict, dst: dict) -> None:
        for key, value in src.items():
            if key != "params":
                dst[key] = value

    def _sync_delegate_param_groups_from_wrapper(self) -> None:
        muon_groups, adamw_groups = self._split_param_groups()
        if self._muon_optimizer is not None:
            for wrapper_group, delegate_group in zip(muon_groups, self._muon_optimizer.param_groups):
                self._copy_group_options(wrapper_group, delegate_group)
        if self._adamw_optimizer is not None:
            for wrapper_group, delegate_group in zip(adamw_groups, self._adamw_optimizer.param_groups):
                self._copy_group_options(wrapper_group, delegate_group)

    @staticmethod
    def _named_param_ids(state_dict: dict, label: str) -> tuple[dict[str, int], list[set[str]]]:
        name_to_id: dict[str, int] = {}
        group_names: list[set[str]] = []
        for group_index, group in enumerate(state_dict.get("param_groups", [])):
            param_ids = list(group.get("params", ()))
            names = group.get("param_names", None)
            if not isinstance(names, (list, tuple)) or len(names) != len(param_ids):
                raise RuntimeError(
                    f"{label} optimizer group {group_index} does not contain a complete "
                    "param_names list; name-based state migration is unavailable."
                )
            names = [str(name) for name in names]
            for name, param_id in zip(names, param_ids):
                if name in name_to_id:
                    raise RuntimeError(f"{label} optimizer state contains duplicate parameter name {name!r}.")
                name_to_id[name] = int(param_id)
            group_names.append(set(names))
        return name_to_id, group_names

    @classmethod
    def _migrate_named_optimizer_state(
        cls,
        current_state: dict,
        saved_state: dict,
        *,
        label: str,
    ) -> dict:
        current_name_to_id, current_group_names = cls._named_param_ids(current_state, f"current {label}")
        saved_name_to_id, saved_group_names = cls._named_param_ids(saved_state, f"saved {label}")
        removed = sorted(set(saved_name_to_id) - set(current_name_to_id))
        if removed:
            raise RuntimeError(
                f"saved {label} optimizer state contains parameters absent from the current model: {removed}."
            )

        migrated = copy.deepcopy(current_state)
        migrated["state"] = {}
        saved_param_state = saved_state.get("state", {})
        for name, current_id in current_name_to_id.items():
            saved_id = saved_name_to_id.get(name)
            if saved_id is not None and saved_id in saved_param_state:
                migrated["state"][current_id] = copy.deepcopy(saved_param_state[saved_id])

        saved_groups = saved_state.get("param_groups", [])
        for current_group, current_names in zip(migrated["param_groups"], current_group_names):
            overlaps = [len(current_names & saved_names) for saved_names in saved_group_names]
            if not overlaps or max(overlaps) == 0:
                continue
            saved_group = saved_groups[overlaps.index(max(overlaps))]
            for key, value in saved_group.items():
                if key not in {"params", "param_names"}:
                    current_group[key] = copy.deepcopy(value)
        return migrated

    def _device(self) -> torch.device | None:
        for group in self.param_groups:
            for p in group["params"]:
                return p.device
        return None

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        self._sync_delegate_param_groups_from_wrapper()
        self._n_step += 1
        profile = self._profile_interval > 0 and self._n_step % self._profile_interval == 0
        self.last_step_status = {}

        if not profile:
            if self._muon_optimizer is not None:
                self._muon_optimizer.step()
            if self._adamw_optimizer is not None:
                self._adamw_optimizer.step()
            return loss

        device = self._device()
        muon_time = 0.0
        adamw_time = 0.0
        if self._muon_optimizer is not None:
            _sync_if_cuda(device)
            t0 = time.perf_counter()
            self._muon_optimizer.step()
            _sync_if_cuda(device)
            muon_time = time.perf_counter() - t0
        if self._adamw_optimizer is not None:
            _sync_if_cuda(device)
            t0 = time.perf_counter()
            self._adamw_optimizer.step()
            _sync_if_cuda(device)
            adamw_time = time.perf_counter() - t0
        self.last_step_status = {
            "time_optimizer_muon": muon_time,
            "time_optimizer_adamw": adamw_time,
        }
        return loss

    def zero_grad(self, set_to_none: bool = True) -> None:
        if self._muon_optimizer is not None:
            self._muon_optimizer.zero_grad(set_to_none=set_to_none)
        if self._adamw_optimizer is not None:
            self._adamw_optimizer.zero_grad(set_to_none=set_to_none)

    def state_dict(self) -> dict:
        state = super().state_dict()
        state["muon"] = None if self._muon_optimizer is None else self._muon_optimizer.state_dict()
        state["adamw"] = None if self._adamw_optimizer is None else self._adamw_optimizer.state_dict()
        state["wrapper_step"] = int(self._n_step)
        return state

    def load_state_dict(self, state_dict: dict) -> None:
        if "muon" not in state_dict and "adamw" not in state_dict:
            super().load_state_dict(state_dict)
            self._build_delegate_optimizers()
            self._sync_delegate_param_groups_from_wrapper()
            return

        base_state = self._migrate_named_optimizer_state(
            super().state_dict(),
            {
                "state": state_dict.get("state", {}),
                "param_groups": state_dict.get("param_groups", []),
            },
            label="MuonAdamW wrapper",
        )
        super().load_state_dict(base_state)
        self._build_delegate_optimizers()
        saved_muon = state_dict.get("muon")
        saved_adamw = state_dict.get("adamw")
        if self._muon_optimizer is not None:
            if saved_muon is None:
                raise RuntimeError("checkpoint is missing the Muon delegate optimizer state.")
            self._muon_optimizer.load_state_dict(
                self._migrate_named_optimizer_state(
                    self._muon_optimizer.state_dict(),
                    saved_muon,
                    label="Muon delegate",
                )
            )
        elif saved_muon is not None and saved_muon.get("param_groups"):
            raise RuntimeError("checkpoint has Muon parameters but the current optimizer does not.")
        if self._adamw_optimizer is not None:
            if saved_adamw is None:
                raise RuntimeError("checkpoint is missing the AdamW delegate optimizer state.")
            self._adamw_optimizer.load_state_dict(
                self._migrate_named_optimizer_state(
                    self._adamw_optimizer.state_dict(),
                    saved_adamw,
                    label="AdamW delegate",
                )
            )
        elif saved_adamw is not None and saved_adamw.get("param_groups"):
            raise RuntimeError("checkpoint has AdamW parameters but the current optimizer does not.")
        self._n_step = int(state_dict.get("wrapper_step", 0))
        self._sync_delegate_param_groups_from_wrapper()


class LargeMatrixMuonParamwiseConstructor:
    """Build conservative Muon/AdamW param groups for transformer-like models.

    PyTorch's official torch.optim.Muon currently accepts only 2D parameters.
    Convolution kernels are therefore routed to AdamW unless a future optimizer
    implementation explicitly supports higher-rank tensors.
    """

    DEFAULT_EXCLUDE = (
        "bias",
        "norm",
        "bn",
        "ln",
        "gamma",
        "rope",
        "head",
        "patch_embed",
        "pos_embed",
        "cls_token",
        "class_token",
        "depth_embed",
    )
    DEFAULT_NO_DECAY = ("bias", "norm", "bn", "ln", "gamma")

    def __init__(
        self,
        base_lr: float,
        base_weight_decay: float | None,
        paramwise_cfg: dict,
        *,
        verbose: bool = False,
    ) -> None:
        self.muon_lr = float(base_lr)
        self.adamw_lr = float(paramwise_cfg.get("adamw_lr", base_lr))
        self.weight_decay = 0.0 if base_weight_decay is None else float(base_weight_decay)
        self.adamw_weight_decay = float(
            paramwise_cfg.get("adamw_weight_decay", self.weight_decay)
        )
        self.min_muon_params = int(paramwise_cfg.get("min_muon_params", 4096))
        if self.min_muon_params < 0:
            raise ValueError("min_muon_params must be non-negative.")
        self.muon_ndim = int(paramwise_cfg.get("muon_ndim", 2))
        if self.muon_ndim != 2:
            raise ValueError(
                "LargeMatrixMuonParamwiseConstructor currently supports only "
                "muon_ndim=2 because torch.optim.Muon only accepts 2D parameters."
            )
        self.include = tuple(paramwise_cfg.get("include", ()))
        self.exclude = tuple(paramwise_cfg.get("exclude", self.DEFAULT_EXCLUDE))
        self.no_decay = tuple(paramwise_cfg.get("no_decay", self.DEFAULT_NO_DECAY))
        self.verbose = bool(verbose)

    @staticmethod
    def _matches(name: str, patterns: Sequence[str]) -> bool:
        return any(pat and pat in name for pat in patterns)

    def _use_muon(self, name: str, param: Tensor) -> bool:
        return (
            param.requires_grad
            and param.ndim == self.muon_ndim
            and param.numel() >= self.min_muon_params
            and (not self.include or self._matches(name, self.include))
            and not self._matches(name, self.exclude)
        )

    def add_params(
        self,
        params: list[dict],
        module: nn.Module,
        prefix: str = "base",
    ) -> None:
        buckets: dict[tuple, dict] = {}
        for name, param in module.named_parameters(recurse=True):
            full_name = f"{prefix}.{name}" if prefix else name
            use_muon = self._use_muon(full_name, param)
            if use_muon:
                key = ("muon", self.muon_lr, self.weight_decay)
                bucket = buckets.setdefault(
                    key,
                    {
                        "params": [],
                        "param_names": [],
                        "use_muon": True,
                        "lr": self.muon_lr,
                        "weight_decay": self.weight_decay,
                    },
                )
            else:
                wd = 0.0 if self._matches(full_name, self.no_decay) or param.ndim < 2 else self.adamw_weight_decay
                key = ("adamw", self.adamw_lr, wd)
                bucket = buckets.setdefault(
                    key,
                    {
                        "params": [],
                        "param_names": [],
                        "use_muon": False,
                        "lr": self.adamw_lr,
                        "weight_decay": wd,
                    },
                )
            bucket["params"].append(param)
            bucket["param_names"].append(full_name)

        for group in buckets.values():
            params.append(group)
            if self.verbose:
                opt = "muon" if group["use_muon"] else "adamw"
                print(
                    f"paramwise_options -- {prefix}: optimizer={opt}, "
                    f"n_tensors={len(group['params'])}, lr={group['lr']}, "
                    f"weight_decay={group['weight_decay']}"
                )

    def build(self, module: nn.Module) -> list[dict]:
        params: list[dict] = []
        self.add_params(params, module, prefix="base")
        return params
