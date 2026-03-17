# brain.py

import torch
from neurons import LIFNeuronLayer
from synapses import Synapse
from plasticity import STDP, DopamineSystem


class Brain:
    def __init__(self, input_size, hidden_size, output_size, device="cpu"):
        self.device = torch.device(device)
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.output_size = output_size

        self.hidden = LIFNeuronLayer(
            hidden_size,
            tau=16.0,
            threshold=0.32,
            refractory_time=3,
            noise_std=0.03,
            device=self.device,
        )
        self.output = LIFNeuronLayer(
            output_size,
            tau=12.0,
            threshold=0.25,
            refractory_time=2,
            noise_std=0.015,
            device=self.device,
        )

        self.syn_in_h = Synapse(input_size, hidden_size, init_scale=0.20, sparsity=0.20, device=self.device)
        self.syn_h_h = Synapse(hidden_size, hidden_size, init_scale=0.10, sparsity=0.55, device=self.device)
        self.syn_h_out = Synapse(hidden_size, output_size, init_scale=0.22, sparsity=0.10, device=self.device)

        self.stdp_in_h = STDP(input_size, hidden_size, lr=0.006, device=self.device)
        self.stdp_h_h = STDP(hidden_size, hidden_size, lr=0.0035, device=self.device)
        self.stdp_h_out = STDP(hidden_size, output_size, lr=0.008, device=self.device)

        self.dopamine = DopamineSystem(gamma=0.96, value_lr=0.06)

        self.last_hidden_spikes = torch.zeros(hidden_size, device=self.device)
        self.last_output_spikes = torch.zeros(output_size, device=self.device)

    def reset_state(self):
        self.hidden.reset_state()
        self.output.reset_state()
        self.stdp_in_h.reset_state()
        self.stdp_h_h.reset_state()
        self.stdp_h_out.reset_state()
        self.dopamine.reset()
        self.last_hidden_spikes.zero_()
        self.last_output_spikes.zero_()

    def step(self, x, reward=0.0, plasticity=True):
        x = x.to(self.device)

        hidden_input = self.syn_in_h.forward(x) + self.syn_h_h.forward(self.last_hidden_spikes)
        hidden_spikes = self.hidden.step(hidden_input)

        output_input = self.syn_h_out.forward(hidden_spikes)
        output_spikes = self.output.step(output_input)

        next_value_est = float(output_spikes.sum().item()) * 0.05
        td_error = self.dopamine.compute(reward, next_value_est)

        if plasticity:
            self.stdp_in_h.update(self.syn_in_h, x, hidden_spikes, reward=td_error)
            self.stdp_h_h.update(self.syn_h_h, self.last_hidden_spikes, hidden_spikes, reward=td_error)
            self.stdp_h_out.update(self.syn_h_out, hidden_spikes, output_spikes, reward=td_error)

        self.last_hidden_spikes = hidden_spikes.detach().clone()
        self.last_output_spikes = output_spikes.detach().clone()

        return output_spikes

    def get_visual_state(self):
        return {
            "hidden_v": self.hidden.get_voltage_snapshot(),
            "hidden_spikes": self.hidden.get_spike_snapshot(),
            "output_v": self.output.get_voltage_snapshot(),
            "output_spikes": self.output.get_spike_snapshot(),
            "w_in_h": self.syn_in_h.get_snapshot(),
            "w_h_h": self.syn_h_h.get_snapshot(),
            "w_h_out": self.syn_h_out.get_snapshot(),
        }