import torch
from lightllm.platform import get_backend


class VisionGraphRunner:
    def __init__(self, forward, pixel_values, *, constants=()):
        self.backend = get_backend()
        self.constants = constants  # Keep captured auxiliary device buffers alive.
        self.input = torch.zeros_like(pixel_values)
        with torch.no_grad():
            for _ in range(2):
                forward(self.input)
            self.backend.runtime.synchronize()
            self.pool = self.backend.graph.graph_pool_handle()
            self.graph = self.backend.graph.create_graph()
            with self.backend.graph.graph(self.graph, pool=self.pool):
                self.output = forward(self.input)
        self.backend.graph.replay_graph(self.graph)
        self.backend.runtime.synchronize()

    def run(self, pixel_values):
        self.input.copy_(pixel_values)
        self.backend.graph.replay_graph(self.graph)
        return self.output
