# Copyright (c) Meta Platforms, Inc. and affiliates.
"""Issues a context's first kernel launch into a CUDA graph capture.

Nothing runs on the GPU before the capture, so the first launch of the context
is made while a stream captures in global mode (PyTorch's default). The graph
is then replayed twice. Prints DONE when the replays wrote the expected values.
"""

import torch


def main() -> None:
    out = torch.empty(1 << 16, device="cuda")  # allocates, launches nothing
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out.fill_(3.0)
    for _ in range(2):
        graph.replay()
    torch.cuda.synchronize()
    assert bool(torch.all(out == 3.0))
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
