# memory.py

import random


class ReplayBuffer:
    def __init__(self, size=8000):
        self.buffer = []
        self.max_size = size

    def add(self, exp):
        self.buffer.append(exp)
        if len(self.buffer) > self.max_size:
            self.buffer.pop(0)

    def sample(self, batch_size=32):
        if not self.buffer:
            return []
        return random.sample(self.buffer, min(batch_size, len(self.buffer)))

    def __len__(self):
        return len(self.buffer)