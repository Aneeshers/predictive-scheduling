"""
Predictive Scheduling Allocation Visualization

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

# =============================================================================
# CONFIGURATION
# =============================================================================

# Path to your custom font
FONT_PATH = '/Users/aneesh/Documents/predictive-sched/BerkeleyMonoTrial-Regular.otf'

# Output path for the GIF
OUTPUT_PATH = './predictive_scheduling_allocation.gif'

# -----------------------------------------------------------------------------
# FONT SIZE CONFIGURATION
# -----------------------------------------------------------------------------
# BASE_SIZE controls overall text scaling. Increase for larger text everywhere.
BASE_SIZE = 15

# Individual offsets from BASE_SIZE (can be positive or negative)
TITLE_SIZE_OFFSET = 14          # Main plot titles
AXIS_LABEL_SIZE_OFFSET = 2     # "Token Budget", "Tokens Allocated", etc.
TICK_LABEL_SIZE_OFFSET = 0     # Numbers on axes
QUERY_LABEL_SIZE_OFFSET = 0    # Q1 (easy), Q2 (med), etc.
LEGEND_SIZE_OFFSET = -1        # Legend text
STEP_COUNTER_SIZE_OFFSET = 4   # "Step X/Y" text

# Computed font sizes (don't edit these)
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

# =============================================================================
# FONT SETUP
# =============================================================================

# Register the custom font
font_manager.fontManager.addfont(FONT_PATH)
font_prop = font_manager.FontProperties(fname=FONT_PATH)
font_name = font_prop.get_name()

# Set the font globally for all matplotlib text
plt.rcParams['font.family'] = font_name
plt.rcParams['font.size'] = BASE_SIZE

# Also create a FontProperties object for explicit use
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
    """
    Generate realistic early stopping probability curves.
    
    These simulate how P(correct answer) increases with more reasoning tokens:
    - Easy questions: quick rise, early plateau
    - Medium questions: gradual rise
    - Hard questions: slow rise, stays low
    """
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

# Create 8 queries with mixed difficulties
difficulties = ['easy', 'easy', 'medium', 'medium', 'medium', 'hard', 'hard', 'hard']
labels = ['Q1\n(easy)', 'Q2\n(easy)', 'Q3\n(med)', 'Q4\n(med)', 'Q5\n(med)', 'Q6\n(hard)', 'Q7\n(hard)', 'Q8\n(hard)']
prob_matrix = np.array([generate_early_stopping_vector(d) for d in difficulties])

# =============================================================================
# COLOR SCHEME
# =============================================================================

# Red colors with different intensities for difficulty levels
# Lighter red for easy, medium red for medium, darker red for hard
EASY_COLOR = '#ff9999'      # Light red
MEDIUM_COLOR = '#e63946'    # Medium red
HARD_COLOR = '#8b0000'      # Dark red (crimson)

def get_difficulty_color(difficulty):
    """Return the appropriate red shade for a difficulty level."""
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
    """
    Greedy token allocation algorithm.
    
    Starting with a minimum allocation, iteratively assigns additional tokens
    to the query with the highest expected marginal accuracy gain.
    
    Args:
        prob_matrix: (n_queries, n_budgets) array of P(correct) at each budget
        total_budget: average tokens per query
        window: token allocation increment (default 16)
        max_per_query: maximum tokens per query (default 256)
    
    Returns:
        allocation_history: list of allocation arrays at each step
        highlight_history: list of which query was updated at each step
    """
    n_queries = prob_matrix.shape[0]
    allocations = np.ones(n_queries, dtype=int) * window  # Start with minimum
    allocation_history = [allocations.copy()]
    highlight_history = [None]
    
    remaining = total_budget * n_queries - np.sum(allocations)
    
    while remaining >= window:
        # Compute marginal gains for each query
        gains = np.full(n_queries, -np.inf)
        for i in range(n_queries):
            current_idx = (allocations[i] // window) - 1
            next_idx = current_idx + 1
            if next_idx < prob_matrix.shape[1]:
                # Marginal gain = P(correct | more tokens) - P(correct | current tokens)
                gains[i] = prob_matrix[i, next_idx] - prob_matrix[i, current_idx]
        
        # Stop if no positive gains available
        if np.max(gains) <= 0:
            break
        
        # Allocate to query with highest marginal gain
        best = np.argmax(gains)
        allocations[best] += window
        remaining -= window
        
        allocation_history.append(allocations.copy())
        highlight_history.append(best)
    
    return allocation_history, highlight_history

# Run allocation with average budget of 96 tokens
allocation_history, highlight_history = greedy_allocate(prob_matrix, total_budget=96)

print(f"Algorithm completed in {len(allocation_history)} steps")

# =============================================================================
# ANIMATION
# =============================================================================

# Create the figure
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(FIGURE_WIDTH, FIGURE_HEIGHT), 
                                gridspec_kw={'width_ratios': [2, 1]})
fig.patch.set_facecolor('white')

def init():
    """Initialize animation."""
    ax1.clear()
    ax2.clear()
    return []

def animate(frame):
    """
    Animate a single frame.
    
    Left panel: Heatmap showing P(correct) with allocated regions highlighted
    Right panel: Bar chart showing current token allocation per query
    """
    ax1.clear()
    ax2.clear()
    
    # Set white background
    ax1.set_facecolor('white')
    ax2.set_facecolor('white')
    
    # Get current allocations (hold on last frame)
    current_alloc = allocation_history[min(frame, len(allocation_history)-1)]
    highlight = highlight_history[min(frame, len(highlight_history)-1)]
    
    # -------------------------------------------------------------------------
    # LEFT PLOT: Heatmap with allocation overlay
    # -------------------------------------------------------------------------
    
    # Create allocation matrix (which cells are "active")
    alloc_matrix = np.zeros_like(prob_matrix)
    for i, alloc in enumerate(current_alloc):
        n_windows = alloc // 16
        alloc_matrix[i, :n_windows] = prob_matrix[i, :n_windows]
    
    # Plot probability matrix as faded background
    ax1.imshow(prob_matrix, cmap='Reds', alpha=0.15, aspect='auto', vmin=0, vmax=1)
    
    # Overlay allocated regions with full opacity
    masked_alloc = np.ma.masked_where(alloc_matrix == 0, alloc_matrix)
    ax1.imshow(masked_alloc, cmap='Reds', aspect='auto', vmin=0, vmax=1)
    
    # Add grid lines
    for i in range(prob_matrix.shape[0] + 1):
        ax1.axhline(i - 0.5, color='#cccccc', linewidth=0.5)
    for j in range(prob_matrix.shape[1] + 1):
        ax1.axvline(j - 0.5, color='#cccccc', linewidth=0.5)
    
    # Highlight the query receiving tokens this step (blue outline)
    if highlight is not None:
        n_windows = current_alloc[highlight] // 16
        rect = patches.Rectangle(
            (n_windows - 1.5, highlight - 0.5), 1, 1,
            linewidth=3, edgecolor='#2563eb', facecolor='none'
        )
        ax1.add_patch(rect)
    
    # Labels and formatting
    ax1.set_xticks(range(prob_matrix.shape[1]))
    ax1.set_xticklabels(
        [f'{(i+1)*16}' for i in range(prob_matrix.shape[1])],
        fontsize=TICK_LABEL_SIZE, color='black', fontproperties=custom_font
    )
    ax1.set_yticks(range(len(labels)))
    ax1.set_yticklabels(labels, fontsize=QUERY_LABEL_SIZE, color='black', fontproperties=custom_font)
    ax1.set_xlabel('Token Budget', fontsize=AXIS_LABEL_SIZE, color='black', fontproperties=custom_font)
    ax1.set_ylabel('Query', fontsize=AXIS_LABEL_SIZE, color='black', fontproperties=custom_font)
    ax1.set_title(
        'Predictive Scheduling Allocation\n(darker = higher P(correct))',
        fontsize=TITLE_SIZE, color='black', pad=10, fontproperties=custom_font
    )
    
    # -------------------------------------------------------------------------
    # RIGHT PLOT: Token allocation bar chart
    # -------------------------------------------------------------------------
    
    # Bar colors based on difficulty
    bar_colors = [get_difficulty_color(d) for d in difficulties]
    ax2.barh(range(len(current_alloc)), current_alloc, color=bar_colors, alpha=0.85)
    
    ax2.set_xlim(0, 260)
    ax2.set_yticks(range(len(labels)))
    ax2.set_yticklabels(labels, fontsize=QUERY_LABEL_SIZE, color='black', fontproperties=custom_font)
    ax2.set_xlabel('Tokens Allocated', fontsize=AXIS_LABEL_SIZE, color='black', fontproperties=custom_font)
    ax2.set_title(
        f'Step {frame}/{len(allocation_history)-1}',
        fontsize=STEP_COUNTER_SIZE, color='black', pad=10, fontproperties=custom_font
    )
    
    # Black dotted line for average budget
    ax2.axvline(96, color='black', linestyle='--', alpha=0.7, linewidth=1.5)
    
    # Legend
    from matplotlib.lines import Line2D
    legend_elements = [
        Line2D([0], [0], color=EASY_COLOR, lw=6, label='Easy'),
        Line2D([0], [0], color=MEDIUM_COLOR, lw=6, label='Medium'),
        Line2D([0], [0], color=HARD_COLOR, lw=6, label='Hard'),
    ]
    ax2.legend(
        handles=legend_elements, loc='lower right', fontsize=LEGEND_SIZE,
        prop=custom_font
    )
    
    # -------------------------------------------------------------------------
    # STYLING
    # -------------------------------------------------------------------------
    
    for ax in [ax1, ax2]:
        ax.tick_params(colors='black')
        for spine in ax.spines.values():
            spine.set_color('#cccccc')
    
    plt.tight_layout()
    return []

# Create animation
print("Creating animation...")
anim = FuncAnimation(
    fig, animate, init_func=init,
    frames=len(allocation_history) + 10,  # Extra frames to hold at end
    interval=400,  # milliseconds between frames
    blit=False
)

# Save as GIF
print(f"Saving to {OUTPUT_PATH}...")
anim.save(OUTPUT_PATH, writer=PillowWriter(fps=FPS), dpi=DPI)
plt.close()

print(f"Animation saved to: {OUTPUT_PATH}")
print(f"\nFont sizes used:")
print(f"  Title: {TITLE_SIZE}")
print(f"  Axis labels: {AXIS_LABEL_SIZE}")
print(f"  Tick labels: {TICK_LABEL_SIZE}")
print(f"  Query labels: {QUERY_LABEL_SIZE}")
print(f"  Legend: {LEGEND_SIZE}")
print(f"  Step counter: {STEP_COUNTER_SIZE}")