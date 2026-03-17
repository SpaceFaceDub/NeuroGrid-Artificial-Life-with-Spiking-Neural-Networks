# neurons.py

import torch


class LIFNeuronLayer:
    def __init__(
        self,
        size,
        tau=20.0,
        threshold=0.35,
        reset=0.0,
        refractory_time=4,
        noise_std=0.035,
        device="cpu",
    ):
        self.size = size
        self.tau = tau
        self.threshold = threshold
        self.reset = reset
        self.refractory_time = refractory_time
        self.noise_std = noise_std
        self.device = torch.device(device)

        self.v = torch.zeros(size, device=self.device)
        self.spikes = torch.zeros(size, device=self.device)
        self.refractory = torch.zeros(size, device=self.device)

    def reset_state(self):
        self.v.zero_()
        self.spikes.zero_()
        self.refractory.zero_()

    def step(self, input_current):
        input_current = input_current.to(self.device)

        dv = (-self.v + input_current) / self.tau
        self.v += dv

        if self.noise_std > 0:
            self.v += torch.randn_like(self.v) * self.noise_std

        active = self.refractory <= 0
        self.spikes = ((self.v >= self.threshold) & active).float()

        self.v[self.spikes == 1] = self.reset
        self.refractory[self.spikes == 1] = self.refractory_time

        self.refractory -= 1
        self.refractory.clamp_(min=0)

        return self.spikes

    def get_voltage_snapshot(self):
        return self.v.detach().cpu().clone()

    def get_spike_snapshot(self):
        return self.spikes.detach().cpu().clone()