# Draws the figures shown in the README and on the results page (docs/figures/*.png).
# The numbers are the measured results of the final Euler runs (see the README for the job list).
#
#   python docs/make_figures.py

# Standard library: build file paths that work from any folder
import os
# Plotting library (drawing only, no window is opened)
import matplotlib
# Use the file-only drawing backend so this also runs on machines without a screen
matplotlib.use("Agg")
# The plotting interface
import matplotlib.pyplot as plt

# Folder of this script, so the figures always land in docs/figures
HERE = os.path.dirname(os.path.abspath(__file__))
# Where the figures are written
OUT = os.path.join(HERE, "figures")
# Create that folder if it does not exist yet
os.makedirs(OUT, exist_ok=True)

# Colour of WarpZero in every figure (board green)
WZ = "#1f7a5c"
# Colour of AlphaZero in every figure (copper)
AZ = "#b4532a"
# Colour of reference marks and multi-GPU runs (grey)
REF = "#8a918d"
# Shared style: clean axes, readable text
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})

# Elo curves from the shared Elo pools: each point is (minutes, PFLOPs, Elo above random)
CURVES = {
    # 8x8: WarpZero job 125471, AlphaZero job 125335, pool job 125529
    "8 × 8": {
        # WarpZero checkpoints
        "wz": [(0, 0, 0), (1.21, 1.036, 555), (4.84, 4.142, 756), (7.25, 6.223, 819), (10.88, 9.324, 873),
               (13.29, 11.405, 901), (16.9, 14.527, 938), (19.31, 16.588, 953), (22.93, 19.709, 987),
               (25.35, 21.853, 1001), (28.97, 24.975, 1014)],
        # AlphaZero checkpoints
        "az": [(0, 0, 0), (1.0, 0.406, 315), (4.0, 1.4, 508), (7.01, 2.48, 574), (10.02, 3.7, 643),
               (13.02, 4.92, 648), (16.02, 6.16, 682), (19.02, 7.4, 712), (22.03, 8.19, 715),
               (25.03, 9.2, 730), (27.3, 9.77, 717)],
    },
    # 10x10: WarpZero job 125451, AlphaZero job 125379, pool job 125463
    "10 × 10": {
        # WarpZero checkpoints
        "wz": [(0, 0, 0), (2.91, 1.621, 398), (5.81, 3.247, 601), (8.71, 4.87, 705), (11.61, 6.493, 775),
               (14.51, 8.096, 838), (17.41, 9.719, 912), (20.32, 11.343, 921), (23.22, 12.966, 978),
               (26.12, 14.59, 1007), (29.02, 16.213, 1017)],
        # AlphaZero checkpoints
        "az": [(0, 0, 0), (1.0, 0.343, 144), (4.01, 1.34, 357), (7.01, 2.5, 449), (10.02, 3.7, 514),
               (13.02, 4.9, 530), (16.02, 6.1, 556), (19.03, 7.31, 609), (22.03, 8.51, 638),
               (25.04, 9.7, 652), (27.61, 10.7, 662)],
    },
    # 12x12: WarpZero job 125782, AlphaZero job 125381, pool job 125798
    "12 × 12": {
        # WarpZero checkpoints
        "wz": [(0, 0, 0), (2.54, 2.331, 311), (5.1, 4.662, 536), (7.64, 7.014, 605), (10.18, 9.345, 721),
               (12.72, 11.676, 754), (17.8, 16.338, 837), (20.34, 18.669, 837), (22.95, 21.021, 860),
               (25.49, 23.31, 905), (28.02, 25.599, 931)],
        # AlphaZero checkpoints
        "az": [(0, 0, 0), (1.0, 0.333, 17), (4.01, 1.38, 194), (7.01, 2.21, 373), (10.03, 3.28, 409),
               (13.03, 4.34, 428), (17.05, 5.76, 454), (20.06, 6.83, 496), (23.07, 7.88, 502),
               (26.07, 8.94, 537), (28.59, 9.82, 548)],
    },
}


def elo_figure(column, xlabel, filename):
    """Three panels (one per board): Elo against minutes (column 0) or PFLOPs (column 1)."""
    # One row of three panels sharing the Elo axis
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.4), sharey=True)
    # One panel per board size
    for ax, (board, runs) in zip(axes, CURVES.items()):
        # WarpZero's curve: the chosen x column against Elo, a dot per checkpoint
        ax.plot([p[column] for p in runs["wz"]], [p[2] for p in runs["wz"]],
                "-o", ms=3, color=WZ, label="WarpZero")
        # AlphaZero's curve, the same way
        ax.plot([p[column] for p in runs["az"]], [p[2] for p in runs["az"]],
                "-o", ms=3, color=AZ, label="AlphaZero")
        # Board size as the panel title
        ax.set_title(board)
        # Label the horizontal axis
        ax.set_xlabel(xlabel)
        # Light grid to read values off
        ax.grid(alpha=0.25)
    # Label the shared vertical axis once
    axes[0].set_ylabel("Elo above a random player")
    # Legend in the first panel only
    axes[0].legend(frameon=False, loc="lower right")
    # Remove extra white space
    fig.tight_layout()
    # Save the figure
    fig.savefig(os.path.join(OUT, filename), dpi=160)
    # Free its memory
    plt.close(fig)


# Figure 1: Elo over training time
elo_figure(0, "training time (minutes)", "elo_vs_time.png")
# Figure 2: Elo over training compute
elo_figure(1, "training compute (PFLOPs)", "elo_vs_flops.png")

# Figure 3: self-play throughput over whole 30-minute runs, learning included
# Board sizes on the horizontal axis
boards = ["8 × 8", "10 × 10", "12 × 12"]
# WarpZero moves per second
wz_rate = [45245, 18821, 21441]
# AlphaZero moves per second
az_rate = [4025, 2800, 1722]
# A single panel
fig, ax = plt.subplots(figsize=(5.5, 3.4))
# Bar positions for the three boards
x = range(len(boards))
# WarpZero bars, shifted left
ax.bar([i - 0.2 for i in x], wz_rate, 0.4, color=WZ, label="WarpZero")
# AlphaZero bars, shifted right
ax.bar([i + 0.2 for i in x], az_rate, 0.4, color=AZ, label="AlphaZero (32 simulations)")
# Write the speed-up ratio above each pair
for i in x:
    # Ratio label above the WarpZero bar
    ax.text(i - 0.2, wz_rate[i] * 1.02, f"{wz_rate[i] / az_rate[i]:.1f}×",
            ha="center", va="bottom", fontsize=9)
# Board names under the bars
ax.set_xticks(list(x), boards)
# Label the vertical axis
ax.set_ylabel("self-play moves per second")
# Legend without a box
ax.legend(frameon=False)
# Remove extra white space
fig.tight_layout()
# Save the figure
fig.savefig(os.path.join(OUT, "throughput.png"), dpi=160)
# Free its memory
plt.close(fig)

# Figure 4: the attribution experiments on 12x12 (score against AlphaZero with 32-simulation search)
# One label per experiment; the last one is the ablation that removes bootstrapping
labels = ["WarpZero (8-step TD, λ = 0.9)", "each position used once", "AlphaZero given the same tricks",
          "no bootstrapping (32-step real return)"]
# WarpZero's score in each experiment (jobs 125798, 128308, 128310, 128309)
scores = [87.0, 76.5, 85.8, 37.2]
# Copper for the one ablation that loses to AlphaZero, green otherwise
colours = [WZ, WZ, WZ, AZ]
# A single wide panel
fig, ax = plt.subplots(figsize=(7, 2.8))
# Horizontal bars, top to bottom in the order above
ax.barh(labels[::-1], scores[::-1], color=colours[::-1])
# Dashed line at 50%, where the two agents are even
ax.axvline(50, color=REF, ls="--", lw=1)
# Score written at the end of each bar
for i, s in enumerate(scores[::-1]):
    # Score label just right of the bar
    ax.text(s + 1, i, f"{s:.1f}%", va="center", fontsize=9)
# Fixed 0-100 scale
ax.set_xlim(0, 100)
# Label the horizontal axis
ax.set_xlabel("WarpZero's score vs AlphaZero + search, 12 × 12 (%)")
# Remove extra white space
fig.tight_layout()
# Save the figure
fig.savefig(os.path.join(OUT, "attribution.png"), dpi=160)
# Free its memory
plt.close(fig)

# Say where the figures went
print("Figures written to", OUT)
