from __future__ import annotations

import time
from typing import Callable, TypeVar

import torch


T = TypeVar("T")


class StageTimer:
    """Opt-in stage timer using CUDA events without per-stage synchronization."""

    def __init__(self, enabled: bool, device: torch.device) -> None:
        self.enabled = bool(enabled)
        self.device = device
        self._seconds: dict[str, float] = {}
        self._cuda_events: list[
            tuple[str, torch.cuda.Event, torch.cuda.Event]
        ] = []

    def run(self, name: str, fn: Callable[[], T]) -> T:
        if not self.enabled:
            return fn()
        if self.device.type == "cuda":
            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            start.record(torch.cuda.current_stream(self.device))
            value = fn()
            end.record(torch.cuda.current_stream(self.device))
            self._cuda_events.append((str(name), start, end))
            return value
        start = time.perf_counter()
        value = fn()
        self._seconds[name] = self._seconds.get(name, 0.0) + time.perf_counter() - start
        return value

    @property
    def seconds(self) -> dict[str, float]:
        if self._cuda_events:
            torch.cuda.synchronize(self.device)
            for name, start, end in self._cuda_events:
                self._seconds[name] = self._seconds.get(name, 0.0) + (
                    start.elapsed_time(end) / 1000.0
                )
            self._cuda_events.clear()
        return dict(self._seconds)
