from __future__ import annotations

import os
from contextlib import nullcontext
from functools import partial
from time import perf_counter
from typing import Sequence, Tuple

import torch
import torch.distributed as dist
import torch.nn.functional as F

from octvideo.trainers.sparse_video_classifier import _batch_token_counts, _sync_if_cuda

from VAE.losses import denormalize_imagenet_video, rgb01_mae, rgb01_psnr
from VAE.trainer_base import SparseVideoReconstructionTrainer
from VAE.video_io import save_uint8_video_or_image


def _depth_token_count_status(sparse_input, sparse_depth: int) -> dict[str, torch.Tensor]:
    depth = sparse_input.meta.depth[:, 0].to(dtype=torch.long)
    bsz = max(1, int(sparse_input.meta.batch_n_token.shape[0]))
    return {
        f"tokens/depth_{d}": (depth == d).sum().to(dtype=torch.float32) / float(bsz)
        for d in range(int(sparse_depth) + 1)
    }


def _set_model_current_epoch(model, epoch: int) -> None:
    target = model.module if hasattr(model, "module") else model
    setter = getattr(target, "set_current_epoch", None)
    if setter is not None:
        setter(int(epoch))


class OctVideoVAETrainer(SparseVideoReconstructionTrainer):
    def __init__(
        self,
        *args,
        max_kl_weight: float = 1e-4,
        kl_warmup_steps: int = 10000,
        cls_loss_weight: float = 0.1,
        label_smoothing: float = 0.1,
        recon_loss_type: str = "l1",
        lpips_loss_weight: float = 0.0,
        lpips_num_frames: int = 4,
        lpips_eval_batch_size: int = 8,
        lpips_net: str = "vgg",
        grad_loss_weight: float = 0.0,
        grad_loss_axes: str = "hw",
        memory_profile_initial_steps: int = 3,
        memory_profile_sync_cuda: bool = True,
        sparse_patch_size: Tuple[int, int, int] = (2, 4, 4),
        sparse_depth: int = 6,
        sparse_full_depth: int = 3,
        initial_model_epoch: int = 0,
        **kwargs,
    ) -> None:
        self.max_kl_weight = float(max_kl_weight)
        self.kl_warmup_steps = int(kl_warmup_steps)
        self.cls_loss_weight = float(cls_loss_weight)
        self.label_smoothing = float(label_smoothing)
        self.recon_loss_type = str(recon_loss_type)
        if self.recon_loss_type not in {"l1", "mse", "charbonnier"}:
            raise ValueError("recon_loss_type must be one of 'l1', 'mse', or 'charbonnier'.")
        self.lpips_loss_weight = float(lpips_loss_weight)
        self.lpips_num_frames = int(lpips_num_frames)
        self.lpips_eval_batch_size = int(lpips_eval_batch_size)
        if self.lpips_eval_batch_size <= 0:
            raise ValueError("lpips_eval_batch_size must be positive.")
        self.lpips_net = str(lpips_net)
        self._lpips_model = None
        self.grad_loss_weight = float(grad_loss_weight)
        self.grad_loss_axes = str(grad_loss_axes).lower()
        if self.grad_loss_axes in {"", "none"}:
            self.grad_loss_axes = ""
        if any(axis not in {"h", "w", "t"} for axis in self.grad_loss_axes):
            raise ValueError("grad_loss_axes must contain only 'h', 'w', and/or 't'.")
        if len(set(self.grad_loss_axes)) != len(self.grad_loss_axes):
            raise ValueError("grad_loss_axes cannot contain duplicate axes.")
        self.memory_profile_initial_steps = int(memory_profile_initial_steps)
        self.memory_profile_sync_cuda = bool(memory_profile_sync_cuda)
        self.initial_model_epoch = int(initial_model_epoch)
        if self.initial_model_epoch < 0:
            raise ValueError("initial_model_epoch must be non-negative.")
        self._memory_profile_header_written = False
        self._memory_profile_prev_allocated_mib = None
        super().__init__(
            *args,
            sparse_patch_size=sparse_patch_size,
            sparse_depth=sparse_depth,
            sparse_full_depth=sparse_full_depth,
            **kwargs,
        )

    def _current_model_epoch(self) -> int:
        current_epoch = getattr(self, "epoch", 0)
        return self.initial_model_epoch + int(current_epoch or 0)

    def _memory_profile_is_active(self) -> bool:
        if self.memory_profile_initial_steps <= 0:
            return False
        if int(getattr(self, "step", 0)) >= self.memory_profile_initial_steps:
            return False
        device = torch.device(self.device)
        if device.type != "cuda":
            return False
        return any(model.training for model in self.models.values())

    def _memory_profile_stage(self, stage):
        if not self._memory_profile_is_active():
            return None
        device = torch.device(self.device)
        if self.memory_profile_sync_cuda:
            torch.cuda.synchronize(device)
        if stage == "step_start":
            torch.cuda.reset_peak_memory_stats(device)
            self._memory_profile_prev_allocated_mib = None

        allocated = torch.cuda.memory_allocated(device) / (1024**2)
        reserved = torch.cuda.memory_reserved(device) / (1024**2)
        peak_allocated = torch.cuda.max_memory_allocated(device) / (1024**2)
        peak_reserved = torch.cuda.max_memory_reserved(device) / (1024**2)
        prev_allocated = self._memory_profile_prev_allocated_mib
        delta = 0.0 if prev_allocated is None else allocated - float(prev_allocated)
        self._memory_profile_prev_allocated_mib = float(allocated)

        path = os.path.join(self.output_dir, f"memory_profile_rank{int(self.rank)}.txt")
        os.makedirs(self.output_dir, exist_ok=True)
        if not self._memory_profile_header_written:
            write_header = not os.path.exists(path) or os.path.getsize(path) == 0
            with open(path, "a", encoding="utf-8") as f:
                if write_header:
                    props = torch.cuda.get_device_properties(device)
                    total_mib = props.total_memory / (1024**2)
                    f.write(
                        f"# device={device} name={props.name} total_mib={total_mib:.1f}\n"
                    )
                    f.write(
                        "step,rank,stage,allocated_mib,reserved_mib,"
                        "peak_allocated_mib,peak_reserved_mib,delta_allocated_mib\n"
                    )
            self._memory_profile_header_written = True

        with open(path, "a", encoding="utf-8") as f:
            f.write(
                f"{int(self.step)},{int(self.rank)},{stage},"
                f"{allocated:.3f},{reserved:.3f},"
                f"{peak_allocated:.3f},{peak_reserved:.3f},{delta:.3f}\n"
            )
        return None

    def _save_validation_sample(
        self,
        target: torch.Tensor,
        reconstruction: torch.Tensor,
        *,
        split: str = "val",
    ) -> None:
        if not self.is_master or target.shape[0] == 0:
            return

        def video_for_save(video: torch.Tensor) -> torch.Tensor:
            video01 = denormalize_imagenet_video(video[:1])
            video01 = video01[0].permute(1, 2, 3, 0)
            return (
                video01.detach()
                .float()
                .cpu()
                .mul(255.0)
                .round()
                .clamp(0, 255)
                .to(torch.uint8)
            )

        original = video_for_save(target)
        recon = video_for_save(reconstruction)
        compare = torch.cat([original, recon], dim=2)

        split = str(split)
        suffix = f"{split}_step_{int(self.step):08d}"
        sample_dir = os.path.join(self.output_dir, "samples", suffix)
        os.makedirs(sample_dir, exist_ok=True)
        video_path = os.path.join(sample_dir, f"{split}_compare_original_reconstruction_{suffix}.mp4")
        image_path = os.path.join(sample_dir, f"{split}_compare_original_reconstruction_{suffix}.jpg")
        save_uint8_video_or_image(
            compare,
            video_path=video_path,
            image_path=image_path,
            fps=16,
            warning_prefix=f"[warn] failed to save {split} mp4 sample",
        )

    def _save_training_sample(self, model, amp_context) -> None:
        if not self.is_master:
            return
        dataloader = torch.utils.data.DataLoader(
            self.dataset,
            batch_size=1,
            num_workers=0,
            pin_memory=True,
            drop_last=False,
            shuffle=True,
            collate_fn=self.dataset.collate_fn if hasattr(self.dataset, "collate_fn") else None,
        )
        try:
            batch = next(iter(dataloader))
        except StopIteration:
            return
        image = batch["image"]
        with amp_context():
            target, sparse_input = self._prepare_dense_target_and_sparse(image)
            _set_model_current_epoch(model, self._current_model_epoch())
            out = self._forward_model(model, target, sparse_input)
        self._save_validation_sample(target, out.reconstruction, split="train")

    def _forward_model(self, model, target, sparse_input, **kwargs):
        return model(target, sparse_input, **kwargs)

    def _status_keys_for_log_detail(self):
        core = {
            "loss",
            "recon_loss",
            "lpips_loss",
            "grad_loss",
            "kl_loss",
            "kl_weight",
            "cls_loss",
            "cls_acc",
            "psnr",
            "mae",
            "avg_tokens",
            "decoder_split_loss",
            "decoder_split_weight",
            "lr",
            "grad_norm",
        }
        core |= {f"tokens/depth_{d}" for d in range(int(self.sparse_depth) + 1)}
        timing = core | {
            "time_load_data",
            "time_training_losses",
            "time_backward",
            "time_optimizer",
            "dense_preprocess_s",
            "sparse_build_s",
            "sparse_forward_s",
        }
        if self.log_detail == "core":
            return core
        if self.log_detail == "timing":
            return timing
        return None

    def _kl_weight(self) -> float:
        if self.kl_warmup_steps <= 0:
            return self.max_kl_weight
        return min(self.max_kl_weight, self.max_kl_weight * float(self.step) / float(self.kl_warmup_steps))

    def _reconstruction_loss(self, reconstruction: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        reconstruction = reconstruction.float()
        target = target.float()
        if self.recon_loss_type == "l1":
            return F.l1_loss(reconstruction, target)
        if self.recon_loss_type == "mse":
            return F.mse_loss(reconstruction, target)
        diff = reconstruction - target
        return torch.sqrt(diff.square() + 1e-6).mean()

    def _get_lpips_model(self, device: torch.device):
        if self._lpips_model is None:
            try:
                from lpips import LPIPS
            except ImportError as exc:
                raise ImportError(
                    "lpips_loss_weight > 0 requires the `lpips` package. "
                    "Install it or set lpips_loss_weight=0."
                ) from exc
            self._lpips_model = LPIPS(net=self.lpips_net).eval().to(device)
            for p in self._lpips_model.parameters():
                p.requires_grad_(False)
        return self._lpips_model.to(device)

    def _lpips_frame_loss(
        self,
        reconstruction: torch.Tensor,
        target: torch.Tensor,
        *,
        all_frames: bool = False,
    ) -> torch.Tensor:
        if self.lpips_loss_weight <= 0.0:
            return target.new_zeros(())
        if self.lpips_num_frames <= 0:
            raise ValueError("lpips_num_frames must be positive when lpips_loss_weight > 0.")
        if reconstruction.shape != target.shape:
            raise ValueError(
                f"reconstruction and target shapes must match, got "
                f"{tuple(reconstruction.shape)} and {tuple(target.shape)}."
            )
        device = reconstruction.device
        t = int(reconstruction.shape[2])
        if all_frames:
            frame_idx = torch.arange(t, device=device)
        else:
            n_frames = min(int(self.lpips_num_frames), t)
            frame_idx = torch.randperm(t, device=device)[:n_frames].sort().values

        def to_lpips_frames(video: torch.Tensor) -> torch.Tensor:
            video01 = denormalize_imagenet_video(video)
            frames = video01.index_select(2, frame_idx)
            frames = frames.permute(0, 2, 1, 3, 4).reshape(-1, 3, video.shape[3], video.shape[4])
            return frames.float().mul(2.0).sub(1.0)

        model = self._get_lpips_model(device)
        reconstruction_frames = to_lpips_frames(reconstruction)
        target_frames = to_lpips_frames(target)
        if not all_frames:
            return model(reconstruction_frames, target_frames).mean()

        total = reconstruction.new_zeros((), dtype=torch.float32)
        count = 0
        batch_size = int(self.lpips_eval_batch_size)
        for start in range(0, int(reconstruction_frames.shape[0]), batch_size):
            end = min(int(reconstruction_frames.shape[0]), start + batch_size)
            values = model(
                reconstruction_frames[start:end],
                target_frames[start:end],
            ).reshape(-1)
            total = total + values.sum()
            count += int(values.numel())
        return total / max(count, 1)

    def _gradient_loss(self, reconstruction: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        if self.grad_loss_weight <= 0.0 or not self.grad_loss_axes:
            return target.new_zeros(())
        if reconstruction.shape != target.shape:
            raise ValueError(
                f"reconstruction and target shapes must match, got "
                f"{tuple(reconstruction.shape)} and {tuple(target.shape)}."
            )
        rec = denormalize_imagenet_video(reconstruction)
        tgt = denormalize_imagenet_video(target)
        losses = []
        if "h" in self.grad_loss_axes and rec.shape[3] > 1:
            rec_dh = rec[:, :, :, 1:, :] - rec[:, :, :, :-1, :]
            tgt_dh = tgt[:, :, :, 1:, :] - tgt[:, :, :, :-1, :]
            losses.append(F.l1_loss(rec_dh, tgt_dh))
        if "w" in self.grad_loss_axes and rec.shape[4] > 1:
            rec_dw = rec[:, :, :, :, 1:] - rec[:, :, :, :, :-1]
            tgt_dw = tgt[:, :, :, :, 1:] - tgt[:, :, :, :, :-1]
            losses.append(F.l1_loss(rec_dw, tgt_dw))
        if "t" in self.grad_loss_axes and rec.shape[2] > 1:
            rec_dt = rec[:, :, 1:, :, :] - rec[:, :, :-1, :, :]
            tgt_dt = tgt[:, :, 1:, :, :] - tgt[:, :, :-1, :, :]
            losses.append(F.l1_loss(rec_dt, tgt_dt))
        if not losses:
            return target.new_zeros(())
        return sum(losses)

    def _losses(
        self,
        out,
        target: torch.Tensor,
        label: torch.Tensor | None,
        *,
        lpips_all_frames: bool = False,
    ):
        recon_loss = self._reconstruction_loss(out.reconstruction, target)
        lpips_loss = self._lpips_frame_loss(
            out.reconstruction,
            target,
            all_frames=lpips_all_frames,
        )
        grad_loss = self._gradient_loss(out.reconstruction, target)
        kl_loss = out.kl_loss
        kl_weight = self._kl_weight()
        decoder_aux = getattr(out, "decoder_aux", None) or {}
        decoder_split_loss = decoder_aux.get("split_loss", target.new_zeros(()))
        if not torch.is_tensor(decoder_split_loss):
            decoder_split_loss = target.new_tensor(float(decoder_split_loss))
        decoder_split_weight = decoder_aux.get("split_loss_weight", 0.0)
        if torch.is_tensor(decoder_split_weight):
            decoder_split_weight_value = float(decoder_split_weight.detach().float().item())
        else:
            decoder_split_weight_value = float(decoder_split_weight)
        cls_loss = target.new_zeros(())
        cls_acc = target.new_zeros(())
        if (
            label is not None
            and out.cls_logits is not None
            and self.cls_loss_weight > 0.0
        ):
            cls_loss = F.cross_entropy(
                out.cls_logits.float(),
                label,
                label_smoothing=self.label_smoothing,
            )
            cls_acc = (out.cls_logits.argmax(dim=1) == label).float().mean()
        loss = (
            recon_loss
            + float(self.lpips_loss_weight) * lpips_loss
            + float(self.grad_loss_weight) * grad_loss
            + float(kl_weight) * kl_loss
            + self.cls_loss_weight * cls_loss
            + decoder_split_weight_value * decoder_split_loss
        )
        self._last_decoder_split_loss = decoder_split_loss.detach()
        self._last_decoder_split_weight = target.new_tensor(decoder_split_weight_value)
        return loss, recon_loss, lpips_loss, grad_loss, kl_loss, target.new_tensor(float(kl_weight)), cls_loss, cls_acc

    def _decoder_aux_status(self, out, batch_size: int) -> dict[str, torch.Tensor]:
        aux = getattr(out, "decoder_aux", None) or {}
        status = {
            "decoder_split_loss": getattr(self, "_last_decoder_split_loss", out.reconstruction.new_zeros(())),
            "decoder_split_weight": getattr(self, "_last_decoder_split_weight", out.reconstruction.new_zeros(())),
        }
        denom = max(1, int(batch_size))
        for key in (
            "split_488_teacher_count",
            "split_488_pred_count",
            "split_488_used_count",
            "child_244_count",
        ):
            if key not in aux:
                continue
            value = aux[key]
            if not torch.is_tensor(value):
                value = out.reconstruction.new_tensor(float(value))
            status[f"decoder/{key}"] = value.detach().float() / float(denom)
        if "canvas_channels" in aux:
            value = aux["canvas_channels"]
            if not torch.is_tensor(value):
                value = out.reconstruction.new_tensor(float(value))
            status["decoder/canvas_channels"] = value.detach().float()
        return status

    def training_losses(self, image: torch.Tensor, label: torch.Tensor | None = None, **kwargs):
        target, sparse_input = self._prepare_dense_target_and_sparse(image)
        model = self.training_models["model"]
        _set_model_current_epoch(model, self._current_model_epoch())
        device = torch.device(self.device)
        _sync_if_cuda(device)
        t0 = perf_counter()
        out = self._forward_model(
            model,
            target,
            sparse_input,
            memory_profile_stage=self._memory_profile_stage,
        )
        _sync_if_cuda(device)
        self._last_sparse_forward_s = perf_counter() - t0

        loss, recon_loss, lpips_loss, grad_loss, kl_loss, kl_weight, cls_loss, cls_acc = self._losses(out, target, label)
        self._memory_profile_stage("after_loss")
        status = {
            "recon_loss": recon_loss,
            "lpips_loss": lpips_loss,
            "grad_loss": grad_loss,
            "kl_loss": kl_loss,
            "kl_weight": kl_weight,
            "cls_loss": cls_loss,
            "cls_acc": cls_acc,
            "psnr": rgb01_psnr(out.reconstruction, target),
            "mae": rgb01_mae(out.reconstruction, target),
            "dense_preprocess_s": getattr(self, "_last_dense_preprocess_s", 0.0),
            "sparse_build_s": getattr(self, "_last_sparse_build_s", 0.0),
            "sparse_forward_s": getattr(self, "_last_sparse_forward_s", 0.0),
        }
        status.update(self._decoder_aux_status(out, int(target.shape[0])))
        status.update(_depth_token_count_status(sparse_input, self.sparse_depth))
        token_counts = _batch_token_counts(sparse_input)
        if token_counts is not None:
            status["avg_tokens"] = token_counts.mean()
        return {
            "loss": loss,
            "recon_loss": recon_loss,
            "lpips_loss": lpips_loss,
            "grad_loss": grad_loss,
            "kl_loss": kl_loss,
            "cls_loss": cls_loss,
        }, status

    @torch.no_grad()
    def evaluate(self, **kwargs):
        if self.val_dataset is None or not hasattr(self, "val_dataloader"):
            return
        model = self.models["model"]
        model.eval()
        device = torch.device(self.device)
        amp_context = (
            partial(torch.autocast, device_type="cuda", dtype=self.mix_precision_dtype)
            if self.mix_precision_mode == "amp" and device.type == "cuda"
            else nullcontext
        )

        sums = torch.zeros(10 + int(self.sparse_depth) + 1, device=self.device, dtype=torch.float64)
        token_sum = 0.0
        token_count = 0
        total = 0
        sample_saved = False
        with amp_context():
            for batch in self.val_dataloader:
                image = batch["image"]
                label = batch.get("label", None)
                if label is not None:
                    label = label.to(self.device, non_blocking=True)
                self._set_model_input_batch_context(batch)
                try:
                    target, sparse_input = self._prepare_dense_target_and_sparse(image)
                finally:
                    self._clear_model_input_batch_context()
                _set_model_current_epoch(model, self._current_model_epoch())
                out = self._forward_model(model, target, sparse_input)
                if not sample_saved:
                    self._save_validation_sample(target, out.reconstruction, split="val")
                    sample_saved = True
                loss, recon_loss, lpips_loss, grad_loss, kl_loss, kl_weight, cls_loss, cls_acc = self._losses(
                    out,
                    target,
                    label,
                    lpips_all_frames=True,
                )
                bsz = int(target.shape[0])
                vals = [
                    float(loss.item()),
                    float(recon_loss.item()),
                    float(lpips_loss.item()),
                    float(grad_loss.item()),
                    float(kl_loss.item()),
                    float(kl_weight.item()),
                    float(cls_loss.item()),
                    float(cls_acc.item()),
                    float(rgb01_psnr(out.reconstruction, target).item()),
                    float(rgb01_mae(out.reconstruction, target).item()),
                ]
                for i, val in enumerate(vals):
                    sums[i] += val * bsz
                depth = sparse_input.meta.depth[:, 0].to(dtype=torch.long)
                for d in range(int(self.sparse_depth) + 1):
                    sums[10 + d] += float((depth == d).sum().item())
                total += bsz
                token_counts = _batch_token_counts(sparse_input)
                if token_counts is not None:
                    token_sum += token_counts.sum().item()
                    token_count += token_counts.numel()
        self._save_training_sample(model, amp_context)
        model.train()

        if dist.is_initialized():
            dist.all_reduce(sums, op=dist.ReduceOp.SUM)
            extra = torch.tensor([total, token_sum, token_count], device=self.device, dtype=torch.float64)
            dist.all_reduce(extra, op=dist.ReduceOp.SUM)
            total, token_sum, token_count = extra.tolist()

        total = int(total)
        if total <= 0:
            return
        vals = (sums[:10] / float(total)).tolist()
        depth_avg = (sums[10:] / float(total)).tolist()
        avg_tokens = token_sum / token_count if token_count > 0 else None

        if self.is_master:
            names = [
                "loss",
                "recon_loss",
                "lpips_loss",
                "grad_loss",
                "kl_loss",
                "kl_weight",
                "cls_loss",
                "cls_acc",
                "psnr",
                "mae",
            ]
            msg = (
                f"\n[Step {self.step}] Val perceiver VAE: loss={vals[0]:.6f}, "
                f"recon={vals[1]:.6f}, kl={vals[4]:.6f}, psnr={vals[8]:.2f}dB"
            )
            if avg_tokens is not None:
                msg += f", avg_tokens={avg_tokens:.1f}"
            print(msg)
            for name, value in zip(names, vals):
                self.writer.add_scalar(f"val/{name}", value, self.step)
            if avg_tokens is not None:
                self.writer.add_scalar("val/avg_tokens", avg_tokens, self.step)
            for d, value in enumerate(depth_avg):
                self.writer.add_scalar(f"val/tokens/depth_{d}", value, self.step)


# Historical trainer name retained for old configuration files.
SparseVideoPerceiverVAETrainer = OctVideoVAETrainer
