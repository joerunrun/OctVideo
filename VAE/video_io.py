from __future__ import annotations

import os

import torch
from torchvision import utils


def save_uint8_video_or_image(
    video: torch.Tensor,
    *,
    video_path: str,
    image_path: str,
    fps: int = 16,
    warning_prefix: str = "[warn] failed to save validation mp4 sample",
) -> None:
    """Save a uint8 THWC video as MP4, falling back to a few JPG frames."""
    if video.ndim != 4 or video.shape[-1] not in (1, 3, 4):
        raise ValueError(f"video must have shape (T,H,W,C), got {tuple(video.shape)}.")
    os.makedirs(os.path.dirname(video_path), exist_ok=True)
    try:
        import imageio.v2 as imageio

        imageio.mimsave(
            video_path,
            video.detach().cpu().numpy(),
            fps=int(fps),
            codec="libx264",
            macro_block_size=None,
        )
    except Exception as exc:
        print(f"{warning_prefix}: {exc}")
        n_frames = min(4, int(video.shape[0]))
        if n_frames <= 1:
            frame_indices = [0]
        else:
            frame_indices = [
                round(i * (int(video.shape[0]) - 1) / (n_frames - 1))
                for i in range(n_frames)
            ]
        frames = video[frame_indices].permute(0, 3, 1, 2).float() / 255.0
        utils.save_image(frames, image_path, nrow=1)
