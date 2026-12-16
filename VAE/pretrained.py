"""Load the released K400 VAE for either staged or end-to-end inference."""
import json
from pathlib import Path

import torch

from .inference import SparseInputBuilder, VAEInference


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_WEIGHTS = Path("checkpoints/octvideo-vae-k400.pt")
DEFAULT_CONFIG = Path(__file__).with_name("k400.json")
if not DEFAULT_CONFIG.is_file():  # Editable install / source checkout
    DEFAULT_CONFIG = ROOT / "configs/vae/k400.json"


def load_vae(checkpoint=DEFAULT_WEIGHTS, *, config=DEFAULT_CONFIG, device="cuda",
             dtype=None):
    checkpoint = Path(checkpoint).expanduser()
    if not checkpoint.is_file():
        raise FileNotFoundError(f"No VAE weights at {checkpoint}. See docs/checkpoints.md "
                                "or pass an explicit checkpoint path.")
    from .model import OctVideoVAE

    cfg = json.loads(Path(config).read_text(encoding="utf-8"))
    model_cfg = cfg["models"]["model"]
    if model_cfg["name"] != "VAE.model.OctVideoVAE":
        raise ValueError("Expected an OctVideoVAE configuration.")
    args = cfg["trainer"]["args"]
    model = OctVideoVAE(**model_cfg["args"])
    state = torch.load(checkpoint, weights_only=True, map_location="cpu")
    model.load_state_dict(state.get("state_dict", state.get("model", state)))
    model.set_current_epoch(args["max_epochs"])
    device = torch.device(device)
    model.eval().requires_grad_(False).to(device)
    gpu = device.type == "cuda"
    builder = SparseInputBuilder(
        tuple(args["sparse_patch_size"]), args["sparse_depth"], args["sparse_full_depth"],
        args["sparse_error_threshold"], args["sparse_error_norm"],
        dtype={"fp16": torch.float16, "bf16": torch.bfloat16, "fp32": torch.float32}[
            args.get("sparse_build_dtype", "fp16")] if gpu else torch.float32)
    if dtype is None:
        dtype = torch.bfloat16 if gpu and torch.cuda.is_bf16_supported() else torch.float32
    return VAEInference(model, builder, dtype)
