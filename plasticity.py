# plasticity.py

import torch


class STDP:
    def __init__(
        self,
        pre,
        post,
        lr=0.01,
        tau_pre=18.0,
        tau_post=22.0,
        anti_hebb=0.15,
        device="cpu",
    ):
        self.lr = lr
        self.tau_pre = tau_pre
        self.tau_post = tau_post
        self.anti_hebb = anti_hebb
        self.device = torch.device(device)

        self.pre_trace = torch.zeros(pre, device=self.device)
        self.post_trace = torch.zeros(post, device=self.device)

    def reset_state(self):
        self.pre_trace.zero_()
        self.post_trace.zero_()

    def update(self, synapse, pre_spikes, post_spikes, reward=0.0):
        pre_spikes = pre_spikes.to(self.device)
        post_spikes = post_spikes.to(self.device)

        self.pre_trace *= (1.0 - 1.0 / self.tau_pre)
        self.post_trace *= (1.0 - 1.0 / self.tau_post)

        self.pre_trace += pre_spikes
        self.post_trace += post_spikes

        ltp = torch.outer(self.pre_trace, post_spikes)
        ltd = torch.outer(pre_spikes, self.post_trace)
        dw = ltp - (1.0 + self.anti_hebb) * ltd

        synapse.weights += self.lr * float(reward) * dw
        synapse.clamp()
        synapse.normalize_columns()


class DopamineSystem:
    def __init__(self, gamma=0.96, value_lr=0.08):
        self.gamma = gamma
        self.value_lr = value_lr
        self.value = 0.0

    def reset(self):
        self.value = 0.0

    def compute(self, reward, next_value_estimate):
        td_error = reward + self.gamma * next_value_estimate - self.value
        self.value += self.value_lr * td_error
        return td_error