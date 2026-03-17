# environment.py

import random
import torch


class MultiAgentWorld:
    def __init__(self, size=12, obstacle_count=18, max_steps=250):
        self.size = size
        self.obstacle_count = obstacle_count
        self.max_steps = max_steps
        self.action_space = 5
        self.obstacles = set()
        self.goal = [0, 0]
        self.agent_positions = []
        self.agent_steps = []
        self.num_agents = 0

    def _random_empty_cell(self, used):
        while True:
            p = (random.randint(0, self.size - 1), random.randint(0, self.size - 1))
            if p not in self.obstacles and p not in used:
                return p

    def _build_obstacles(self, reserved):
        self.obstacles = set()
        while len(self.obstacles) < self.obstacle_count:
            p = (random.randint(0, self.size - 1), random.randint(0, self.size - 1))
            if p not in reserved:
                self.obstacles.add(p)

    def reset(self, num_agents=4):
        self.num_agents = num_agents

        reserved = set()
        self.goal = [random.randint(0, self.size - 1), random.randint(0, self.size - 1)]
        reserved.add(tuple(self.goal))

        self._build_obstacles(reserved)

        self.agent_positions = []
        self.agent_steps = [0 for _ in range(num_agents)]
        used = set(reserved)
        for _ in range(num_agents):
            p = self._random_empty_cell(used)
            used.add(p)
            self.agent_positions.append([p[0], p[1]])

    def get_state(self, agent_idx):
        channels = 4
        state = torch.zeros(channels, self.size, self.size)

        ar, ac = self.agent_positions[agent_idx]
        gr, gc = self.goal
        state[0, ar, ac] = 1.0
        state[1, gr, gc] = 1.0

        for r, c in self.obstacles:
            state[2, r, c] = 1.0

        for idx, (r, c) in enumerate(self.agent_positions):
            if idx != agent_idx:
                state[3, r, c] = 1.0

        return state.flatten()

    def _attempt_move(self, pos, action):
        r, c = pos
        if action == 0:
            r -= 1
        elif action == 1:
            r += 1
        elif action == 2:
            c -= 1
        elif action == 3:
            c += 1
        elif action == 4:
            pass

        r = max(0, min(self.size - 1, r))
        c = max(0, min(self.size - 1, c))
        return [r, c]

    def _manhattan(self, a, b):
        return abs(a[0] - b[0]) + abs(a[1] - b[1])

    def step(self, agent_idx, action):
        reward = -0.005
        done = False

        current = self.agent_positions[agent_idx]
        old_dist = self._manhattan(current, self.goal)
        proposed = self._attempt_move(current, action)

        collision_with_obstacle = tuple(proposed) in self.obstacles
        collision_with_agent = any(
            idx != agent_idx and proposed == self.agent_positions[idx]
            for idx in range(len(self.agent_positions))
        )

        if collision_with_obstacle or collision_with_agent:
            reward -= 0.08
            proposed = current
        else:
            self.agent_positions[agent_idx] = proposed

        new_dist = self._manhattan(self.agent_positions[agent_idx], self.goal)
        reward += (old_dist - new_dist) * 0.03

        self.agent_steps[agent_idx] += 1

        if self.agent_positions[agent_idx] == self.goal:
            reward += 2.0
            done = True

        if self.agent_steps[agent_idx] >= self.max_steps:
            done = True

        return reward, done

    def respawn_goal(self):
        reserved = set(self.obstacles)
        reserved.update(tuple(p) for p in self.agent_positions)
        p = self._random_empty_cell(reserved)
        self.goal = [p[0], p[1]]