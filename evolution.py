# evolution.py

import copy
import torch


def clone_brain(brain):
    return copy.deepcopy(brain)


def mutate_tensor_(tensor, rate=0.03, scale=0.08):
    mask = (torch.rand_like(tensor) < rate).float()
    noise = torch.randn_like(tensor) * scale
    tensor += mask * noise


def mutate_brain(brain, rate=0.03, scale=0.08):
    for syn in [brain.syn_in_h, brain.syn_h_h, brain.syn_h_out]:
        mutate_tensor_(syn.weights, rate=rate, scale=scale)
        syn.clamp()
        syn.normalize_columns()

    brain.hidden.threshold = max(0.1, brain.hidden.threshold + float(torch.randn(1)) * 0.01)
    brain.output.threshold = max(0.1, brain.output.threshold + float(torch.randn(1)) * 0.01)
    return brain


def evolve_population(population, fitnesses, elite_count=2, mutation_rate=0.03, mutation_scale=0.08):
    ranked = sorted(zip(population, fitnesses), key=lambda x: x[1], reverse=True)
    elites = [clone_brain(brain) for brain, _ in ranked[:elite_count]]

    new_population = [clone_brain(brain) for brain in elites]
    while len(new_population) < len(population):
        parent = clone_brain(elites[len(new_population) % len(elites)])
        new_population.append(mutate_brain(parent, rate=mutation_rate, scale=mutation_scale))

    return new_population, ranked