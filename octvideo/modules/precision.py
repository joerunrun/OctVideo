from __future__ import annotations

from abc import ABC, abstractmethod

import torch
import torch.nn as nn


class PrecisionConvertibleModel(nn.Module, ABC):
    """
    Model-owned dtype conversion interface for inflat_all manual precision.

    Trainer must NOT call model.to(dtype)/half()/bfloat16() directly. Instead it
    may only call `convert_model_to()` on models that opt-in by inheriting this
    base class.
    """

    @abstractmethod
    def convert_model_to(self, dtype: torch.dtype) -> None:
        """
        Convert (some or all) trainable Parameters to the target dtype.

        Implementations may keep selected submodules/params in fp32.
        """


def str_to_dtype(dtype_str: str):
    return {
        'f16': torch.float16,
        'fp16': torch.float16,
        'float16': torch.float16,
        'bf16': torch.bfloat16,
        'bfloat16': torch.bfloat16,
        'f32': torch.float32,
        'fp32': torch.float32,
        'float32': torch.float32,
    }[dtype_str]
