"""
Predictive Scheduling Allocation Visualization

Drop-in replacement: in addition to the combined 2-panel GIF, it also renders
each subpanel as its own separate plot/GIF:
  - heatmap-only GIF
  - barchart-only GIF
and also saves the final-frame PNGs for each panel.

Requirements:
    pip install numpy matplotlib pillow

Usage:
    python predictive_scheduling_animation.py
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.animation import FuncAnimation, PillowWriter
from matplotlib import font_manager
from matplotlib.lines import Line2D

# =============================================================================
# CONFIGURATION
# =============================================================================

# Path to your custom font
FONT_PATH = '/Users/aneesh/Documents/predictive-sched/BerkeleyMonoTrial-Regular.otf'

# Output paths
OUTPUT_PATH_COMBINED = './predictive_scheduling_allocation.gif'
OUTPUT_PATH_HEATMAP = './predictive_scheduling_allocation_heatmap.gif'
OUTPUT_PATH_BARS = './predictive_scheduling_allocation_bars.gif'

# Optional: also save final-frame stills
OUTPUT_PNG_HEATMAP = './predictive_scheduling_allocation_heatmap_final.png'
OUTPUT_PNG_BARS = './predictive_scheduling_allocation_bars_final.png'

# -----------------------------------------------------------------------------
# FONT SIZE CONFIGURATION
# -----------------------------------------------------------------------------
BASE_SIZE = 15

TITLE_SIZE_OFFSET = 14
AXIS_LABEL_SIZE_OFFSET = 2
TICK_LABEL_SIZE_OFFSET = 0
QUERY_LABEL_SIZE_OFFSET = 0
LEGEND_SIZE_OFFSET = -1
STEP_COUNTER_SIZE_OFFSET = 4

TITLE_SIZE = BASE_SIZE + TITLE_SIZE_OFFSET
AXIS_LABEL_SIZE = BASE_SIZE + AXIS_LABEL_SIZE_OFFSET
TICK_LABEL_SIZE = BASE_SIZE + TICK_LABEL_SIZE_OFFSET
QUERY_LABEL_SIZE = BASE_SIZE + QUERY_LABEL_SIZE_OFFSET
LEGEND_SIZE = BASE_SIZE + LEGEND_SIZE_OFFSET
STEP_COUNTER_SIZE = BASE_SIZE + STEP_COUNTER_SIZE_OFFSET

# -----------------------------------------------------------------------------
# FIGURE CONFIGURATION
# -----------------------------------------------------------------------------
FIGURE_WIDTH = 14
FIGURE_HEIGHT = 6
DPI = 100
FPS = 2.5

# Single-panel sizing (tweak if you want)
HEATMAP_FIGSIZE = (10, 6)
BARS_FIGSIZE = (6.5, 6)

# =============================================================================
# FONT SETUP
# =============================================================================
font_manager.fontManager.addfont(FONT_PATH)
font_prop = font_manager.FontProperties(fname=FONT_PATH)
font_name = font_prop.get_name()

plt.rcParams['font.family'] = font_name
plt.rcParams['font.size'] = BASE_SIZE
custom_font = font_manager.FontProperties(fname=FONT_PATH)

print(f"Loaded font: {font_name}")
print(f"Base font size: {BASE_SIZE}")

# =============================================================================
# STYLE SETUP
# =============================================================================
plt.style.use('default')
plt.rcParams['figure.facecolor'] = 'white'
plt.rcParams['axes.facecolor'] = 'white'

# =============================================================================
# DATA GENERATION
# =============================================================================

np.random.seed(42)

def generate_early_stopping_vector(difficulty):
    budgets = np.arange(16, 272, 16)  # 16 to 256 tokens

    if difficulty == 'easy':
        probs = 1 / (1 + np.exp(-0.08 * (budgets - 40)))
        probs = probs * (0.9 + 0.1 * np.random.random())
    elif difficulty == 'medium':
        probs = 1 / (1 + np.exp(-0.04 * (budgets - 100)))
        probs = probs * (0.75 + 0.2 * np.random.random())
    else:  # hard
        probs = 1 / (1 + np.exp(-0.025 * (budgets - 180)))
        probs = probs * (0.4 + 0.2 * np.random.random())

    return np.clip(probs, 0, 1)

difficulties = ['easy', 'easy', 'medium', 'medium', 'medium', 'hard', 'hard', 'hard']
labels = [
    'Q1\n(easy)', 'Q2\n(easy)', 'Q3\n(med)', 'Q4\n(med)',
    'Q5\n(med)', 'Q6\n(hard)', 'Q7\n(hard)', 'Q8\n(hard)'
]
prob_matrix = np.array([generate_early_stopping_vector(d) for d in difficulties])

# =============================================================================
# COLOR SCHEME
# =============================================================================

EASY_COLOR = '#ff9999'
MEDIUM_COLOR = '#e63946'
HARD_COLOR = '#8b0000'

def get_difficulty_color(difficulty):
    if difficulty == 'easy':
        return EASY_COLOR
    elif difficulty == 'medium':
        return MEDIUM_COLOR
    else:
        return HARD_COLOR

# =============================================================================
# GREEDY ALLOCATION ALGORITHM
# =============================================================================

def greedy_allocate(prob_matrix, total_budget, window=16, max_per_query=256):
    n_queries = prob_matrix.shape[0]
    allocations = np.ones(n_queries, dtype=int) * window
    allocation_history = [allocations.copy()]
    highlight_history = [None]

    remaining = total_budget * n_queries - np.sum(allocations)

    while remaining >= window:
        gains = np.full(n_queries, -np.inf)
        for i in range(n_queries):
            current_idx = (allocations[i] // window) - 1
            next_idx = current_idx + 1
            if next_idx < prob_matrix.shape[1]:
                gains[i] = prob_matrix[i, next_idx] - prob_matrix[i, current_idx]

        if np.max(gains) <= 0:
            break

        best = np.argmax(gains)
        allocations[best] += window
        allocations[best] = min(allocations[best], max_per_query)
        remaining -= window

        allocation_history.append(allocations.copy())
        highlight_history.append(best)

    return allocation_history, highlight_history

allocation_history, highlight_history = greedy_allocate(prob_matrix, total_budget=96)
print(f"Algorithm completed in {len(allocation_history)} steps")

# =============================================================================
# DRAW HELPERS (shared by all animations)
# =============================================================================

WINDOW = 16

def draw_heatmap_panel(ax, current_alloc, highlight, frame, total_steps):
    ax.clear()
    ax.set_facecolor('white')

    alloc_matrix = np.zeros_like(prob_matrix)
    for i, alloc in enumerate(current_alloc):
        n_windows = alloc // WINDOW
        alloc_matrix[i, :n_windows] = prob_matrix[i, :n_windows]

    ax.imshow(prob_matrix, cmap='Reds', alpha=0.15, aspect='auto', vmin=0, vmax=1)
    masked_alloc = np.ma.masked_where(alloc_matrix == 0, alloc_matrix)
    ax.imshow(masked_alloc, cmap='Reds', aspect='auto', vmin=0, vmax=1)

    for i in range(prob_matrix.shape[0] + 1):
        ax.axhline(i - 0.5, color='#cccccc', linewidth=0.5)
    for j in range(prob_matrix.shape[1] + 1):
        ax.axvline(j - 0.5, color='#cccccc', linewidth=0.5)

    if highlight is not None:
        n_windows = current_alloc[highlight] // WINDOW
        rect = patches.Rectangle(
            (n_windows - 1.5, highlight - 0.5), 1, 1,
            linewidth=3, edgecolor='#2563eb', facecolor='none'
        )
        ax.add_patch(rect)

    ax.set_xticks(range(prob_matrix.shape[1]))
    ax.set_xticklabels(
        [f'{(i+1)*WINDOW}' for i in range(prob_matrix.shape[1])],
        fontsize=TICK_LABEL_SIZE, color='black', fontproperties=custom_font
    )
    ax.set_yticks(range(len(labels)))
    ax.set_yticklabels(labels, fontsize=QUERY_LABEL_SIZE, color='black', fontproperties=custom_font)

    ax.set_xlabel('Token Budget', fontsize=AXIS_LABEL_SIZE, color='black', fontproperties=custom_font)
    ax.set_ylabel('Query', fontsize=AXIS_LABEL_SIZE, color='black', fontproperties=custom_font)
    ax.set_title(
        'Predictive Scheduling Allocation\n(darker = higher P(correct))',
        fontsize=TITLE_SIZE, color='black', pad=10, fontproperties=custom_font
    )

    ax.tick_params(colors='black')
    for spine in ax.spines.values():
        spine.set_color('#cccccc')


def draw_bars_panel(ax, current_alloc, frame, total_steps):
    ax.clear()
    ax.set_facecolor('white')

    bar_colors = [get_difficulty_color(d) for d in difficulties]
    ax.barh(range(len(current_alloc)), current_alloc, color=bar_colors, alpha=0.85)

    ax.set_xlim(0, 260)
    ax.set_yticks(range(len(labels)))
    ax.set_yticklabels(labels, fontsize=QUERY_LABEL_SIZE, color='black', fontproperties=custom_font)

    ax.set_xlabel('Tokens Allocated', fontsize=AXIS_LABEL_SIZE, color='black', fontproperties=custom_font)
    ax.set_title(
        f'Step {frame}/{total_steps}',
        fontsize=STEP_COUNTER_SIZE, color='black', pad=10, fontproperties=custom_font
    )

    ax.axvline(96, color='black', linestyle='--', alpha=0.7, linewidth=1.5)

    legend_elements = [
        Line2D([0], [0], color=EASY_COLOR, lw=6, label='Easy'),
        Line2D([0], [0], color=MEDIUM_COLOR, lw=6, label='Medium'),
        Line2D([0], [0], color=HARD_COLOR, lw=6, label='Hard'),
    ]
    ax.legend(handles=legend_elements, loc='lower right', fontsize=LEGEND_SIZE, prop=custom_font)

    ax.tick_params(colors='black')
    for spine in ax.spines.values():
        spine.set_color('#cccccc')

# =============================================================================
# ANIMATION 1: COMBINED (original behavior)
# =============================================================================

fig_combined, (ax1, ax2) = plt.subplots(
    1, 2, figsize=(FIGURE_WIDTH, FIGURE_HEIGHT),
    gridspec_kw={'width_ratios': [2, 1]}
)
fig_combined.patch.set_facecolor('white')

def init_combined():
    ax1.clear()
    ax2.clear()
    return []

def animate_combined(frame):
    idx = min(frame, len(allocation_history) - 1)
    current_alloc = allocation_history[idx]
    highlight = highlight_history[idx]
    total_steps = len(allocation_history) - 1

    draw_heatmap_panel(ax1, current_alloc, highlight, idx, total_steps)
    draw_bars_panel(ax2, current_alloc, idx, total_steps)

    fig_combined.tight_layout()
    return []

print("Creating combined animation...")
anim_combined = FuncAnimation(
    fig_combined, animate_combined, init_func=init_combined,
    frames=len(allocation_history) + 10,
    interval=400,
    blit=False
)

print(f"Saving combined GIF to {OUTPUT_PATH_COMBINED}...")
anim_combined.save(OUTPUT_PATH_COMBINED, writer=PillowWriter(fps=FPS), dpi=DPI)
plt.close(fig_combined)

# =============================================================================
# ANIMATION 2: HEATMAP-ONLY
# =============================================================================

fig_hm, ax_hm = plt.subplots(1, 1, figsize=HEATMAP_FIGSIZE)
fig_hm.patch.set_facecolor('white')

def init_hm():
    ax_hm.clear()
    return []

def animate_hm(frame):
    idx = min(frame, len(allocation_history) - 1)
    current_alloc = allocation_history[idx]
    highlight = highlight_history[idx]
    total_steps = len(allocation_history) - 1

    draw_heatmap_panel(ax_hm, current_alloc, highlight, idx, total_steps)
    fig_hm.tight_layout()
    return []

print("Creating heatmap-only animation...")
anim_hm = FuncAnimation(
    fig_hm, animate_hm, init_func=init_hm,
    frames=len(allocation_history) + 10,
    interval=400,
    blit=False
)

print(f"Saving heatmap GIF to {OUTPUT_PATH_HEATMAP}...")
anim_hm.save(OUTPUT_PATH_HEATMAP, writer=PillowWriter(fps=FPS), dpi=DPI)

# Save final-frame still
final_idx = len(allocation_history) - 1
final_alloc = allocation_history[final_idx]
final_highlight = highlight_history[final_idx]
draw_heatmap_panel(ax_hm, final_alloc, final_highlight, final_idx, final_idx)
fig_hm.tight_layout()
fig_hm.savefig(OUTPUT_PNG_HEATMAP, dpi=DPI, bbox_inches='tight')
plt.close(fig_hm)

# =============================================================================
# ANIMATION 3: BARS-ONLY
# =============================================================================

fig_bars, ax_bars = plt.subplots(1, 1, figsize=BARS_FIGSIZE)
fig_bars.patch.set_facecolor('white')

def init_bars():
    ax_bars.clear()
    return []

def animate_bars(frame):
    idx = min(frame, len(allocation_history) - 1)
    current_alloc = allocation_history[idx]
    total_steps = len(allocation_history) - 1

    draw_bars_panel(ax_bars, current_alloc, idx, total_steps)
    fig_bars.tight_layout()
    return []

print("Creating bars-only animation...")
anim_bars = FuncAnimation(
    fig_bars, animate_bars, init_func=init_bars,
    frames=len(allocation_history) + 10,
    interval=400,
    blit=False
)

print(f"Saving bars GIF to {OUTPUT_PATH_BARS}...")
anim_bars.save(OUTPUT_PATH_BARS, writer=PillowWriter(fps=FPS), dpi=DPI)

# Save final-frame still
draw_bars_panel(ax_bars, final_alloc, final_idx, final_idx)
fig_bars.tight_layout()
fig_bars.savefig(OUTPUT_PNG_BARS, dpi=DPI, bbox_inches='tight')
plt.close(fig_bars)

# =============================================================================
# DONE
# =============================================================================

print("\nSaved outputs:")
print(f"  Combined GIF : {OUTPUT_PATH_COMBINED}")
print(f"  Heatmap GIF  : {OUTPUT_PATH_HEATMAP}")
print(f"  Bars GIF     : {OUTPUT_PATH_BARS}")
print(f"  Heatmap PNG  : {OUTPUT_PNG_HEATMAP}")
print(f"  Bars PNG     : {OUTPUT_PNG_BARS}")

print(f"\nFont sizes used:")
print(f"  Title: {TITLE_SIZE}")
print(f"  Axis labels: {AXIS_LABEL_SIZE}")
print(f"  Tick labels: {TICK_LABEL_SIZE}")
print(f"  Query labels: {QUERY_LABEL_SIZE}")
print(f"  Legend: {LEGEND_SIZE}")
print(f"  Step counter: {STEP_COUNTER_SIZE}")
