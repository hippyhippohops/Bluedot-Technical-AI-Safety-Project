"""Figures in the style of Figure 3 of Shai et al. (2024).

  plot_generator                 A  the HMM's hidden states and arrows
  plot_mixed_state_presentation  B  one node per belief state
  plot_belief_geometry           C  the belief states as points in the triangle
  plot_projection                   activations mapped into the triangle by the fitted affine map
  make_figure3                      all of the above in one figure

Run this file to draw Figure 3 for one trained model and one layer. It reads the files saved by
data_generating_processes/z1r.py and train.py, and saves the figure in results/:

    python3 figures.py                         # d_model 64, seed 0, 3000 steps, layer 4
    python3 figures.py --layer 0               # the embeddings instead
    python3 figures.py --d_model 8 --show      # a narrower model, and open the figure in a window

It needs the untrained model too:  python3 train.py --d_model <width> --steps 0 --seed 1
"""

import argparse
import os

import matplotlib.pyplot as plt
import numpy as np

from data_generating_processes.z1r import (N_STATES, N_TOKENS, S0, S1, SR, STATE_NAMES, TOKEN_NAMES,
                                           build_mixed_state_presentation, is_certain, make_z1r)
from fitting import apply_affine_map, fit_affine_map
from probing import build_probe_data, held_out_predictions, load_X


# --------------------------------------------------------------------------------------------
# Graphs (panels A and B)
# --------------------------------------------------------------------------------------------

def draw_graph(ax, positions, arrows, node_colors, node_labels, node_size=1100, font_size=9):
    """
    Draw a directed graph.

    positions   : dict  node -> (x, y)
    arrows      : list of (source, target, label, bend, label_at)
                    bend     curves the arrow; 0 is a straight line
                    label_at is where the label sits along the arrow: 0 = start, 0.5 = middle, 1 = end
    node_colors : dict  node -> colour
    node_labels : dict  node -> text drawn inside the node
    """
    for source, target, label, bend, label_at in arrows:
        start = np.array(positions[source], dtype=float)
        end = np.array(positions[target], dtype=float)
        # An arrow from source to target. shrinkA/shrinkB stop it at the edge of the node circles.
        ax.annotate(
            "", xy=end, xytext=start,
            arrowprops=dict(arrowstyle="-|>", color="black", lw=1.0,
                            shrinkA=17, shrinkB=17,
                            connectionstyle=f"arc3,rad={bend}"),
        )
        # matplotlib draws a bent arrow as a curve pulled towards a "control point" that sits
        # beside the middle of the straight line. The same formula tells us where to put the label.
        dx, dy = end - start
        control = (start + end) / 2 + bend * np.array([dy, -dx])
        f = label_at
        label_xy = (1 - f) ** 2 * start + 2 * f * (1 - f) * control + f ** 2 * end
        ax.text(label_xy[0], label_xy[1], label, fontsize=font_size - 1, ha="center", va="center",
                bbox=dict(facecolor="white", edgecolor="none", pad=1.0))

    for node, (x, y) in positions.items():
        ax.scatter([x], [y], s=node_size, color=node_colors[node], edgecolors="black", zorder=3)
        ax.text(x, y, node_labels[node], fontsize=font_size, ha="center", va="center", zorder=4)

    ax.set_aspect("equal")
    ax.axis("off")


def percent(p):
    """0.5 -> '50%'."""
    return f"{100 * p:.0f}%"


def node_color(belief):
    """Blue for certain beliefs, green for uncertain ones (the paper's colour scheme)."""
    return "#b9c4ee" if is_certain(belief) else "#b5d6c3"


def belief_label(name):
    """'' -> pi,  '10' -> eta_10, as LaTeX."""
    return r"$\pi$" if name == "" else rf"$\eta_{{{name}}}$"


def plot_generator(ax, T):
    """Panel A: the three hidden states and the four arrows between them."""
    positions = {S0: (0.0, 1.0), SR: (2.0, 1.0), S1: (1.0, 0.0)}

    # Read the arrows straight out of T: every non-zero entry is one arrow.
    arrows = []
    for x in range(N_TOKENS):
        for i in range(N_STATES):
            for j in range(N_STATES):
                if T[x, i, j] > 0:
                    label = f"{TOKEN_NAMES[x]}:{percent(T[x, i, j])}"
                    # The two arrows from SR to S0 would overlap, so bend them in opposite directions.
                    bend = {0: 0.25, 1: -0.25}[x] if i == SR else 0.0
                    arrows.append((i, j, label, bend, 0.5))

    colors = {s: "#b9c4ee" for s in range(N_STATES)}
    labels = {s: STATE_NAMES[s] for s in range(N_STATES)}
    draw_graph(ax, positions, arrows, colors, labels)
    ax.set_xlim(-0.4, 2.4)
    ax.set_ylim(-0.4, 1.6)
    ax.set_title("A   Z1R process\n(generative structure)", fontsize=10)


def plot_mixed_state_presentation(ax, beliefs, transitions):
    """Panel B: one node per belief state, one arrow per possible (belief, token)."""
    # Hand-chosen positions for Z1R: uncertain beliefs on the left, the three certain ones on the right.
    positions = {
        "":   (0.0, 0.0),
        "0":  (1.3, 0.9),
        "1":  (1.3, -0.9),
        "10": (2.6, -0.9),
        "00": (4.2, 1.5),
        "01": (4.2, 0.0),
        "11": (4.2, -1.5),
    }
    # Bend a few arrows so they do not sit on top of each other or pass through a node.
    bends = {("01", 0): 0.35, ("01", 1): -0.35, ("11", 0): 0.9, ("1", 1): 0.35}
    # Move a few labels away from the middle of their arrow so they do not collide.
    label_positions = {("0", 0): 0.35, ("0", 1): 0.3, ("10", 0): 0.3, ("10", 1): 0.35}

    arrows = []
    for from_name, token, probability, to_name in transitions:
        label = f"{TOKEN_NAMES[token]}:{percent(probability)}"
        key = (from_name, token)
        arrows.append((from_name, to_name, label, bends.get(key, 0.0), label_positions.get(key, 0.5)))

    colors = {name: node_color(belief) for name, belief in beliefs.items()}
    labels = {name: belief_label(name) for name in beliefs}
    draw_graph(ax, positions, arrows, colors, labels)
    ax.set_xlim(-0.5, 6.1)
    ax.set_ylim(-2.1, 2.1)
    ax.set_title("B   Mixed-state presentation\n(predictive structure)", fontsize=10)


# --------------------------------------------------------------------------------------------
# The triangle (panel C and the projections)
# --------------------------------------------------------------------------------------------

# One row per state: where the certain belief in that state is drawn.
CORNERS = np.array([
    [0.0, 0.0],                  # S0: bottom left
    [1.0, 0.0],                  # S1: bottom right
    [0.5, np.sqrt(3) / 2],       # SR: top
])
CORNER_LABELS = ["100% S0", "100% S1", "100% SR"]

# Where to write each belief's label relative to its point, so that labels do not overlap.
LABEL_OFFSETS = {
    "":   (0.06, 0.0),    "0":  (0.0, 0.06),     "1":  (0.075, 0.0),   "10": (0.0, 0.06),
    "00": (-0.10, 0.05),  "01": (0.0, -0.09),    "11": (0.10, 0.05),
}

BELIEF_COLORS = {
    "": "#888888", "0": "#e69f00", "1": "#56b4e9", "10": "#cc79a7",
    "00": "#009e73", "01": "#d55e00", "11": "#0072b2",
}


def to_triangle(beliefs):
    """Map beliefs (..., 3) to points in the plane (..., 2): the weighted average of the corners."""
    return np.asarray(beliefs) @ CORNERS


def draw_triangle(ax, corner_labels=CORNER_LABELS):
    """Draw the outline of the simplex and label its corners."""
    outline = np.vstack([CORNERS, CORNERS[0]])        # repeat the first corner to close the shape
    ax.plot(outline[:, 0], outline[:, 1], color="black", lw=1.5)
    offsets = [(-0.03, -0.07), (0.03, -0.07), (0.0, 0.05)]
    alignments = ["right", "left", "center"]
    for corner, label, (dx, dy), ha in zip(CORNERS, corner_labels, offsets, alignments):
        ax.text(corner[0] + dx, corner[1] + dy, label, ha=ha, va="center", fontsize=9)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.set_xlim(-0.25, 1.25)
    ax.set_ylim(-0.18, 1.02)


def plot_belief_geometry(ax, beliefs, title="C   Belief state geometry\n(mixed-state simplex)"):
    """Panel C: the belief states as points in the triangle."""
    draw_triangle(ax)
    for name, belief in beliefs.items():
        x, y = to_triangle(belief)
        ax.scatter([x], [y], s=160, color=node_color(belief), edgecolors="black", zorder=3)
        dx, dy = LABEL_OFFSETS[name]
        ax.text(x + dx, y + dy, belief_label(name), ha="center", va="center", fontsize=10)
    ax.set_title(title, fontsize=10)


def plot_projection(ax, predicted, belief_index, named_beliefs, title, show_legend=True):
    """
    Scatter predicted beliefs in the triangle.

    predicted     : (n_points, 3) output of the affine map
    belief_index  : (n_points,)   which named belief each point SHOULD be (sets its colour)
    named_beliefs : dict name -> belief vector, in the order used by belief_index
    """
    draw_triangle(ax)
    for i, name in enumerate(named_beliefs):
        target_x, target_y = to_triangle(named_beliefs[name])
        points_of_this_belief = belief_index == i
        if points_of_this_belief.sum() == 0:
            # pi: no activation corresponds to it, so there is nothing to plot. Mark the spot.
            ax.scatter([target_x], [target_y], s=140, facecolors="none", edgecolors="gray", linestyles="dotted")
            ax.text(target_x, target_y - 0.075, r"$\pi$: no activation", fontsize=7, color="gray", ha="center", va="center")
            continue
        points = to_triangle(predicted[points_of_this_belief])
        ax.scatter(points[:, 0], points[:, 1], s=16, color=BELIEF_COLORS[name], alpha=0.7,
                   label=belief_label(name), zorder=4)
        # The ring: where this belief truly is.
        ax.scatter([target_x], [target_y], s=140, facecolors="none", edgecolors="black", lw=1.2, zorder=3)
    if show_legend:
        ax.legend(fontsize=8, loc="upper right", frameon=False, handletextpad=0.1)
    ax.set_title(title, fontsize=10)


# --------------------------------------------------------------------------------------------
# The combined figure
# --------------------------------------------------------------------------------------------

def make_figure3(T, beliefs, transitions, data, predicted_trained, predicted_untrained, held_out_trained, suptitle=None):
    """
    Top row: panels A, B and C of the paper's Figure 3.
    Bottom row: the experiment. The picture that looks like Figure 3D (D), the same recipe on a
    model that learned nothing (E), and what holds up on held-out inputs (F).
    """
    fig = plt.figure(figsize=(14, 9.6))
    grid = fig.add_gridspec(2, 12)          # 12 narrow columns so the panels can have different widths

    plot_generator(fig.add_subplot(grid[0, 0:3]), T)
    plot_mixed_state_presentation(fig.add_subplot(grid[0, 3:8]), beliefs, transitions)
    plot_belief_geometry(fig.add_subplot(grid[0, 8:12]), beliefs)
    plot_projection(fig.add_subplot(grid[1, 0:4]), predicted_trained, data.row_belief_index, beliefs,
                    "D   Trained transformer\n(map fitted on all inputs)")
    plot_projection(fig.add_subplot(grid[1, 4:8]), predicted_untrained, data.row_belief_index, beliefs,
                    "E   Untrained transformer\n(map fitted on all inputs)", show_legend=False)
    plot_projection(fig.add_subplot(grid[1, 8:12]), held_out_trained, data.distinct_belief_index, beliefs,
                    "F   Trained transformer\n(held-out inputs)", show_legend=False)

    if suptitle:
        fig.suptitle(suptitle, fontsize=12)
    fig.tight_layout()
    return fig


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Draw Figure 3 for one trained model and one layer.")
    parser.add_argument("--d_model", type=int, default=64, help="residual stream width of the trained model")
    parser.add_argument("--seed", type=int, default=0, help="seed of the trained model")
    parser.add_argument("--steps", type=int, default=3000, help="training steps of the trained model")
    parser.add_argument("--layer", type=int, default=4, help="0 = embeddings, 4 = after the last block")
    parser.add_argument("--untrained_seed", type=int, default=1, help="seed of the untrained model (made with --steps 0)")
    parser.add_argument("--show", action="store_true", help="also open the figure in a window")
    args = parser.parse_args()

    # The theory: the HMM and its belief states (panels A, B and C).
    T = make_z1r()
    beliefs, transitions = build_mixed_state_presentation(T)

    # The regression dataset and the activations, from the files saved by z1r.py and train.py.
    tokens = np.load("data/z1r/z1r_tokens_len10.npy")
    Y = np.load("data/z1r/z1r_Y_len10.npy")
    data = build_probe_data(tokens, Y, beliefs)
    X = load_X(args.d_model, args.seed, args.steps, args.layer)
    X_untrained = load_X(args.d_model, args.untrained_seed, 0, args.layer)

    # Panel D: the map fitted on all rows of the trained model. Panel E: the same for the untrained model.
    W, c = fit_affine_map(X, data.beliefs)
    predicted_trained = apply_affine_map(W, c, X)
    W_untrained, c_untrained = fit_affine_map(X_untrained, data.beliefs)
    predicted_untrained = apply_affine_map(W_untrained, c_untrained, X_untrained)

    # Panel F: every distinct input predicted by a map that never saw it.
    held_out_trained = held_out_predictions(X, data)

    fig = make_figure3(T, beliefs, transitions, data, predicted_trained, predicted_untrained, held_out_trained,
                       suptitle=f"Z1R, d_model = {args.d_model}, seed {args.seed}, {args.steps} steps, layer {args.layer}")

    os.makedirs("results", exist_ok=True)
    path = f"results/z1r_figure3_d{args.d_model}_seed{args.seed}_steps{args.steps}_layer{args.layer}.png"
    fig.savefig(path, dpi=150, bbox_inches="tight")
    print(f"Saved {path}")

    if args.show:
        plt.show()