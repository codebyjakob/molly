"""Replay a streaming step as one CUDA graph (the LM's frame step, Mimi's frame encode / decode).

A step launches hundreds of small kernels; at batch size 1 launching them costs more than running
them, and a graph replay launches them all at once. The captured function must read and write
only tensors that live as long as the graph: callers copy each step's input into a static buffer
before the replay and read the static output after it.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence

import torch
from torch import Tensor


@torch.no_grad()
def capture[T](fn: Callable[[], T], state: Sequence[Tensor]) -> tuple[torch.cuda.CUDAGraph, T]:
    """Capture `fn()`; returns the graph and what `fn` returned (its static outputs). The warm-up
    runs and the capture advance the streaming `state` (caches, positions); it is restored after."""
    saved = [t.clone() for t in state]
    side = torch.cuda.Stream()
    side.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(side):  # warm up kernels, autotuning and the allocator
        for _ in range(2):
            fn()
    torch.cuda.current_stream().wait_stream(side)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out = fn()
    for dst, src in zip(state, saved, strict=True):
        dst.copy_(src)
    return graph, out
