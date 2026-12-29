"""ROCm helpers for speculative decoding with scheduler overlap."""

import torch


class HostSeqLensMax:
    """Snapshot one batch's maximum before queuing the draft forward.

    A later batch may publish before this result is read. Keep the pinned
    scalar and event with their batch so neither can be overwritten.
    """

    __slots__ = ("_pinned", "_done", "_value")

    def __init__(self, seq_lens: torch.Tensor):
        self._pinned = torch.empty((), dtype=seq_lens.dtype, pin_memory=True)
        self._done = torch.get_device_module(seq_lens.device).Event()
        self._pinned.copy_(seq_lens.max(), non_blocking=True)
        self._done.record()
        self._value = None

    def get(self) -> int:
        if self._value is None:
            self._done.synchronize()
            self._value = int(self._pinned)
        return self._value
