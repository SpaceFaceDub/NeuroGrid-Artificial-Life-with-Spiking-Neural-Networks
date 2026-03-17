# main.py

import math
import sys
import pygame
import numpy as np

from brain import Brain
from environment import MultiAgentWorld
from trainer import PopulationTrainer

pygame.init()

GRID_SIZE = 12
NUM_AGENTS = 5
OBSTACLE_COUNT = 20
EPISODES_PER_GENERATION = 5

CELL = 42
PAD = 18

LEFT_W = GRID_SIZE * CELL + PAD * 2
RIGHT_W = 720
TOP_H = GRID_SIZE * CELL + PAD * 2
BOTTOM_H = 230

WIDTH = LEFT_W + RIGHT_W
HEIGHT = max(TOP_H, 860) + BOTTOM_H

BG = (10, 12, 18)
PANEL = (18, 22, 30)
GRID_BG = (24, 29, 40)
GRID_LINE = (55, 65, 82)
GOAL = (255, 90, 90)
OBSTACLE = (90, 96, 110)
TEXT = (235, 240, 248)
MUTED = (160, 172, 188)
REWARD_LINE = (120, 250, 170)
HEAT_NEG = np.array([50, 80, 180], dtype=np.float32)
HEAT_ZERO = np.array([28, 28, 36], dtype=np.float32)
HEAT_POS = np.array([255, 210, 90], dtype=np.float32)
AGENT_COLORS = [
    (80, 220, 120),
    (90, 180, 255),
    (240, 170, 80),
    (210, 110, 255),
    (255, 120, 170),
    (140, 255, 210),
    (255, 255, 120),
    (160, 120, 255),
]

screen = pygame.display.set_mode((WIDTH, HEIGHT))
pygame.display.set_caption("Artificial Life Lab")
clock = pygame.time.Clock()

font = pygame.font.SysFont("consolas", 18)
small = pygame.font.SysFont("consolas", 14)
title = pygame.font.SysFont("consolas", 24, bold=True)

device = "cpu"
input_size = 4 * GRID_SIZE * GRID_SIZE
hidden_size = 196
output_size = 5

brains = [Brain(input_size, hidden_size, output_size, device=device) for _ in range(NUM_AGENTS)]
env = MultiAgentWorld(size=GRID_SIZE, obstacle_count=OBSTACLE_COUNT, max_steps=180)
trainer = PopulationTrainer(brains, env, device=device)

running = True
paused = False
sim_steps_per_frame = 1

reward_history = []
latest_action = 0
latest_reward = 0.0
latest_agent = 0
latest_done = False


def draw_text(text, x, y, color=TEXT, f=font):
    surf = f.render(text, True, color)
    screen.blit(surf, (x, y))


def lerp_color(a, b, t):
    return tuple(np.clip(a + (b - a) * t, 0, 255).astype(np.uint8).tolist())


def heat_color(v, vmin, vmax):
    if math.isclose(vmin, vmax):
        return tuple(HEAT_ZERO.astype(np.uint8).tolist())
    if v >= 0:
        t = min(1.0, v / max(1e-6, vmax))
        return lerp_color(HEAT_ZERO, HEAT_POS, t)
    t = min(1.0, abs(v) / max(1e-6, abs(vmin)))
    return lerp_color(HEAT_ZERO, HEAT_NEG, t)


def draw_world():
    x0 = PAD
    y0 = PAD
    pygame.draw.rect(screen, PANEL, (x0 - 6, y0 - 6, GRID_SIZE * CELL + 12, GRID_SIZE * CELL + 12), border_radius=12)
    pygame.draw.rect(screen, GRID_BG, (x0, y0, GRID_SIZE * CELL, GRID_SIZE * CELL), border_radius=10)

    for r in range(GRID_SIZE):
        for c in range(GRID_SIZE):
            rect = pygame.Rect(x0 + c * CELL, y0 + r * CELL, CELL, CELL)
            pygame.draw.rect(screen, GRID_LINE, rect, 1)

    for r, c in env.obstacles:
        rect = pygame.Rect(x0 + c * CELL + 5, y0 + r * CELL + 5, CELL - 10, CELL - 10)
        pygame.draw.rect(screen, OBSTACLE, rect, border_radius=8)

    gr, gc = env.goal
    rect = pygame.Rect(x0 + gc * CELL + 4, y0 + gr * CELL + 4, CELL - 8, CELL - 8)
    pygame.draw.rect(screen, GOAL, rect, border_radius=9)

    for i, (r, c) in enumerate(env.agent_positions):
        cx = x0 + c * CELL + CELL // 2
        cy = y0 + r * CELL + CELL // 2
        radius = CELL // 3
        pygame.draw.circle(screen, AGENT_COLORS[i % len(AGENT_COLORS)], (cx, cy), radius)
        pygame.draw.circle(screen, (0, 0, 0), (cx, cy), radius, 2)
        label = small.render(str(i), True, (0, 0, 0))
        screen.blit(label, (cx - 5, cy - 8))


def draw_stats_panel():
    px = LEFT_W + 10
    py = PAD
    pw = RIGHT_W - 20
    ph = 130
    pygame.draw.rect(screen, PANEL, (px, py, pw, ph), border_radius=12)

    draw_text("ARTIFICIAL LIFE LAB", px + 16, py + 12, f=title)
    draw_text(f"generation: {trainer.generation}", px + 18, py + 50)
    draw_text(f"global step: {trainer.global_step}", px + 18, py + 76)
    draw_text(f"best fitness: {trainer.best_fitness:.3f}", px + 240, py + 50)
    draw_text(f"active agent: {latest_agent}", px + 240, py + 76)
    draw_text(f"latest action: {latest_action}", px + 450, py + 50)
    draw_text(f"latest reward: {latest_reward:.4f}", px + 450, py + 76)
    draw_text("SPACE pause  UP/DOWN speed", px + 18, py + 102, color=MUTED, f=small)


def draw_population_panel():
    px = LEFT_W + 10
    py = PAD + 145
    pw = 320
    ph = 250
    pygame.draw.rect(screen, PANEL, (px, py, pw, ph), border_radius=12)
    draw_text("POPULATION", px + 14, py + 10, f=title)

    y = py + 52
    for i in range(len(trainer.brains)):
        score = trainer.episode_scores[i] if i < len(trainer.episode_scores) else 0.0
        goals = trainer.total_goals[i] if i < len(trainer.total_goals) else 0
        draw_text(f"agent {i}", px + 16, y, color=AGENT_COLORS[i % len(AGENT_COLORS)])
        draw_text(f"score {score:>7.3f}", px + 110, y)
        draw_text(f"goals {goals}", px + 225, y)
        y += 34


def draw_reward_plot():
    px = LEFT_W + 340
    py = PAD + 145
    pw = RIGHT_W - 350
    ph = 250
    pygame.draw.rect(screen, PANEL, (px, py, pw, ph), border_radius=12)
    draw_text("FITNESS TREND", px + 14, py + 10, f=title)

    if len(reward_history) < 2:
        return

    values = reward_history[-400:]
    if len(values) > 12:
        kernel = np.ones(12, dtype=np.float32) / 12.0
        values = np.convolve(np.array(values, dtype=np.float32), kernel, mode="valid")
    else:
        values = np.array(values, dtype=np.float32)

    plot_x = px + 14
    plot_y = py + 48
    plot_w = pw - 28
    plot_h = ph - 62

    pygame.draw.rect(screen, GRID_BG, (plot_x, plot_y, plot_w, plot_h), border_radius=8)

    mn = min(values.min(), -0.1)
    mx = max(values.max(), 0.1)
    if math.isclose(mn, mx):
        mx = mn + 1.0

    zero_y = plot_y + plot_h - int(((0 - mn) / (mx - mn)) * plot_h)
    pygame.draw.line(screen, GRID_LINE, (plot_x, zero_y), (plot_x + plot_w, zero_y), 1)

    pts = []
    for i, v in enumerate(values):
        x = plot_x + int(i * (plot_w - 1) / max(1, len(values) - 1))
        y = plot_y + plot_h - int(((v - mn) / (mx - mn)) * plot_h)
        pts.append((x, y))

    if len(pts) > 1:
        pygame.draw.lines(screen, REWARD_LINE, False, pts, 2)


def draw_vector_panel(vec, title_text, rect, on_color=(255, 210, 80)):
    x, y, w, h = rect
    pygame.draw.rect(screen, PANEL, rect, border_radius=12)
    draw_text(title_text, x + 14, y + 10, f=title)

    if len(vec) == 0:
        return

    inner_x = x + 12
    inner_y = y + 48
    inner_w = w - 24
    inner_h = h - 60
    pygame.draw.rect(screen, GRID_BG, (inner_x, inner_y, inner_w, inner_h), border_radius=8)

    n = len(vec)
    cols = min(14, n)
    rows = int(math.ceil(n / cols))
    cell_w = max(8, inner_w // cols)
    cell_h = max(8, inner_h // rows)

    for idx, v in enumerate(vec):
        rr = idx // cols
        cc = idx % cols
        rx = inner_x + cc * cell_w
        ry = inner_y + rr * cell_h
        color = on_color if v > 0 else (52, 58, 70)
        pygame.draw.rect(screen, color, (rx + 1, ry + 1, cell_w - 2, cell_h - 2), border_radius=3)


def draw_heatmap(matrix, title_text, rect, sample_rows=40, sample_cols=40):
    x, y, w, h = rect
    pygame.draw.rect(screen, PANEL, rect, border_radius=12)
    draw_text(title_text, x + 14, y + 10, f=title)

    inner_x = x + 12
    inner_y = y + 48
    inner_w = w - 24
    inner_h = h - 60
    pygame.draw.rect(screen, GRID_BG, (inner_x, inner_y, inner_w, inner_h), border_radius=8)

    if matrix.ndim != 2:
        return

    rows, cols = matrix.shape
    row_idx = np.linspace(0, rows - 1, min(rows, sample_rows)).astype(int)
    col_idx = np.linspace(0, cols - 1, min(cols, sample_cols)).astype(int)
    sub = matrix[np.ix_(row_idx, col_idx)]

    rcount, ccount = sub.shape
    cell_w = max(2, inner_w // ccount)
    cell_h = max(2, inner_h // rcount)

    vmin = float(sub.min())
    vmax = float(sub.max())

    for r in range(rcount):
        for c in range(ccount):
            val = float(sub[r, c])
            color = heat_color(val, vmin, vmax)
            rx = inner_x + c * cell_w
            ry = inner_y + r * cell_h
            pygame.draw.rect(screen, color, (rx, ry, cell_w, cell_h))


def draw_brain_panels():
    active = trainer.brains[latest_agent]
    vis = active.get_visual_state()

    hidden_spikes = vis["hidden_spikes"].numpy()
    output_spikes = vis["output_spikes"].numpy()

    x0 = PAD
    y0 = TOP_H + 12

    draw_vector_panel(hidden_spikes, "HIDDEN SPIKES", (x0, y0, 420, 220))
    draw_vector_panel(output_spikes, "OUTPUT SPIKES", (x0 + 432, y0, 220, 220), on_color=(120, 230, 255))

    w_in_h = vis["w_in_h"].numpy()
    w_h_h = vis["w_h_h"].numpy()
    w_h_out = vis["w_h_out"].numpy()

    draw_heatmap(w_in_h, "INPUT -> HIDDEN WEIGHTS", (x0 + 664, y0, 360, 220), sample_rows=32, sample_cols=32)

    y1 = y0 + 232
    draw_heatmap(w_h_h, "HIDDEN -> HIDDEN WEIGHTS", (x0, y1, 504, 220), sample_rows=40, sample_cols=40)
    draw_heatmap(w_h_out, "HIDDEN -> OUTPUT WEIGHTS", (x0 + 516, y1, 508, 220), sample_rows=40, sample_cols=5)


def handle_events():
    global running, paused, sim_steps_per_frame
    for event in pygame.event.get():
        if event.type == pygame.QUIT:
            running = False
        elif event.type == pygame.KEYDOWN:
            if event.key == pygame.K_ESCAPE:
                running = False
            elif event.key == pygame.K_SPACE:
                paused = not paused
            elif event.key == pygame.K_UP:
                sim_steps_per_frame = min(20, sim_steps_per_frame + 1)
            elif event.key == pygame.K_DOWN:
                sim_steps_per_frame = max(1, sim_steps_per_frame - 1)


def render():
    screen.fill(BG)
    draw_world()
    draw_stats_panel()
    draw_population_panel()
    draw_reward_plot()
    draw_brain_panels()
    pygame.display.flip()


def render_callback(trainer, active_agent, action, reward, done):
    global latest_action, latest_reward, latest_agent, latest_done
    latest_action = action
    latest_reward = reward
    latest_agent = active_agent
    latest_done = done
    reward_history.append(reward)

    handle_events()
    render()
    clock.tick(60)


while running:
    handle_events()

    if not paused:
        for _ in range(sim_steps_per_frame):
            trainer.train_generation(
                episodes=EPISODES_PER_GENERATION,
                replay_batch=8,
                render_callback=render_callback,
            )
            if not running:
                break
    else:
        render()
        clock.tick(60)

pygame.quit()
sys.exit()