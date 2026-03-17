# trainer.py

import random
import torch
from memory import ReplayBuffer
from evolution import evolve_population


class PopulationTrainer:
    def __init__(self, brains, env, device="cpu"):
        self.brains = brains
        self.env = env
        self.device = torch.device(device)
        self.memories = [ReplayBuffer(size=6000) for _ in brains]
        self.episode_scores = [0.0 for _ in brains]
        self.total_goals = [0 for _ in brains]
        self.global_step = 0
        self.generation = 0
        self.best_fitness = 0.0
        self.last_ranked = []

    def choose_action(self, output_spikes, explore_rate=0.12):
        if output_spikes.sum().item() <= 0 or random.random() < explore_rate:
            return random.randint(0, self.env.action_space - 1)
        return int(torch.argmax(output_spikes).item())

    def reset_episode(self):
        self.env.reset(num_agents=len(self.brains))
        for brain in self.brains:
            brain.reset_state()
        self.episode_scores = [0.0 for _ in self.brains]

    def train_generation(self, episodes=6, replay_batch=10, render_callback=None):
        fitnesses = [0.0 for _ in self.brains]

        for ep in range(episodes):
            self.reset_episode()
            done_flags = [False for _ in self.brains]

            while not all(done_flags):
                for i, brain in enumerate(self.brains):
                    if done_flags[i]:
                        continue

                    state = self.env.get_state(i).to(self.device)
                    output = brain.step(state, reward=0.0, plasticity=True)
                    action = self.choose_action(output, explore_rate=max(0.02, 0.14 - self.generation * 0.003))

                    reward, done = self.env.step(i, action)
                    if done and self.env.agent_positions[i] == self.env.goal:
                        self.total_goals[i] += 1
                        self.env.respawn_goal()

                    brain.step(state, reward=reward, plasticity=True)

                    self.memories[i].add((state.detach().cpu().clone(), reward))
                    for mem_state, mem_reward in self.memories[i].sample(replay_batch):
                        brain.step(mem_state.to(self.device), reward=mem_reward, plasticity=True)

                    self.episode_scores[i] += reward
                    fitnesses[i] += reward
                    self.global_step += 1
                    done_flags[i] = done

                    if render_callback is not None:
                        render_callback(
                            trainer=self,
                            active_agent=i,
                            action=action,
                            reward=reward,
                            done=done,
                        )

        self.best_fitness = max(fitnesses)
        self.brains, ranked = evolve_population(
            self.brains,
            fitnesses,
            elite_count=max(2, len(self.brains) // 3),
            mutation_rate=0.025,
            mutation_scale=0.06,
        )
        self.last_ranked = ranked
        self.memories = [ReplayBuffer(size=6000) for _ in self.brains]
        self.generation += 1
        return fitnesses