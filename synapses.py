# synapses.py

import torch


class Synapse:
    def __init__(self, pre, post, init_scale=0.18, sparsity=0.15, device="cpu"):
        self.pre_size = pre
        self.post_size = post
        self.device = torch.device(device)

        w = torch.rand(pre, post, device=self.device) * init_scale
        mask = (torch.rand(pre, post, device=self.device) > sparsity).float()
        self.weights = w * mask

    def forward(self, spikes):
        spikes = spikes.to(self.device)
        return torch.matmul(spikes, self.weights)

    def clamp(self, low=0.0, high=1.5):
        self.weights.clamp_(low, high)

    def normalize_columns(self):
        denom = self.weights.sum(dim=0, keepdim=True) + 1e-6
        self.weights /= denom

    def get_snapshot(self):
        return self.weights.detach().cpu().clone()