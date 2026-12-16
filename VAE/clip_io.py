from itertools import islice

import numpy as np
import torch


def clips(reader, device):
    frames = iter(reader)
    mean = torch.tensor([123.675, 116.28, 103.53], device=device).view(1, 3, 1, 1, 1)
    std = torch.tensor([58.395, 57.12, 57.375], device=device).view_as(mean)
    while True:
        batch = list(islice(frames, 32))
        if not batch:
            return
        valid = len(batch)
        batch.extend([batch[-1]] * (32-valid))
        video = torch.from_dlpack(np.stack(batch)).to(device, torch.float32).permute(3, 0, 1, 2)[None]
        yield video.sub_(mean).div_(std), valid
