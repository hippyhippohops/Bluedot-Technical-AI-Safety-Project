"""
Figures for Part A of the research plan.

  F1  results/mess3_F1_excess_loss_by_width.png   excess loss against width (log scale), with the width-3 limit
  F2  results/mess3_F2_three_way_split.png        one stacked bar per width-3 seed: limit, curve term, placement term
  F3  results/mess3_F3_curves.png                 the optimal predictions in the triangle, the best width-3 curve,
                                                  and one trained model's own curve

It also saves the excess loss of every model in results/mess3_excess_loss_by_width.csv (registered output R2).

Run readout_limit.py and three_way_split.py first, then:

    python3 part_a_figures.py                          # widths 2 3 4 6 8 64, seeds 0 1 2
    python3 part_a_figures.py --width3_seeds 0 1 2 3 4 # more seeds at width 3
    python3 part_a_figures.py --show                   # also open the figures in windows

Models that have not been trained yet are skipped, with a message.
"""

import argparse
import os

import matplotlib.pyplot as plt
import numpy as np

from data_generating_processes.mess3 import distinct_prefixes, make_mess3, optimal_loss
from figures import draw_triangle, to_triangle
from model import load_model
from readout_limit import circle_points, excess_loss_and_gradient, log_softmax, reachable_logits
from three_way_split import model_curve_logits, predictions_and_activations

TOKEN_CORNER_LABELS = ["100% A", "100% B", "100% C"]


def excess_loss_of_model(model, prefixes, weights, p_star):
    """Excess loss in nats: sum over prefixes of weight * KL(p_star || q)."""
    log_q, _ = predictions_and_activations(model, prefixes)
    return float(weights @ (p_star * (np.log(p_star) - log_q)).sum(axis=1))


def plot_excess_loss_by_width(ax, rows, epsilon_3, H_star):
    """
    F1: one grey dot per trained model, a black line through the median of each width,
    and a short line at the width-3 limit. Both axes are on a log scale.

    rows : array with columns (width, seed, excess loss in nats)
    """
    widths = np.unique(rows[:, 0])
    percent = 100 * rows[:, 2] / H_star
    ax.scatter(rows[:, 0], percent, s=25, color="gray", alpha=0.7, label="one trained model", zorder=3)
    medians = [np.median(percent[rows[:, 0] == w]) for w in widths]
    ax.plot(widths, medians, color="black", lw=1.2, marker="o", label="median over seeds", zorder=4)
    # The limit holds only at width 3, so it is drawn as a short line over d = 3. For d >= 4 the limit is 0.
    ax.hlines(100 * epsilon_3 / H_star, 2.6, 3.45, color="#d55e00", lw=2.5,
              label=r"readout limit at width 3, $\varepsilon^*_3$", zorder=5)
    ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    ax.set_xticks(widths)
    ax.set_xticklabels([str(int(w)) for w in widths])
    ax.set_xlabel("residual stream width $d$")
    ax.set_ylabel("excess loss (% of the optimal loss)")
    ax.set_title("F1   Excess loss against width", fontsize=10)
    ax.legend(fontsize=8, frameon=False)


def plot_three_way_split(ax, split, H_star):
    """
    F2: one stacked bar per width-3 seed.

    split : array with columns (seed, excess loss, limit, curve term, placement term, smallest s(a)),
            as saved by three_way_split.py
    """
    seeds = split[:, 0].astype(int)
    positions = np.arange(len(seeds))
    parts = [
        (split[:, 2], "limit (storage)", "#0072b2"),
        (split[:, 3], "head has a worse curve", "#e69f00"),
        (split[:, 4], "prefixes placed badly on the curve", "#009e73"),
    ]
    bottom = np.zeros(len(seeds))
    for values, label, color in parts:
        height = 100 * values / H_star
        ax.bar(positions, height, bottom=bottom, color=color, label=label, width=0.6)
        bottom = bottom + height
    ax.set_xticks(positions)
    ax.set_xticklabels([f"seed {s}" for s in seeds])
    ax.set_ylabel("excess loss (% of the optimal loss)")
    ax.set_title("F2   Three-way split at width 3", fontsize=10)
    ax.legend(fontsize=8, frameon=False, loc="upper left")
    ax.set_ylim(0, 1.35 * bottom.max())          # leave room for the legend


def plot_curves(ax, p_star, best_logits, model_logits, model_seed):
    """
    F3: the optimal predictions as points in the triangle of predictions, the best width-3 curve,
    and the curve of one trained model.
    """
    draw_triangle(ax, corner_labels=TOKEN_CORNER_LABELS)
    points = to_triangle(p_star)
    ax.scatter(points[:, 0], points[:, 1], s=0.3, color="gray", alpha=0.3, lw=0, zorder=2)
    ax.scatter([], [], s=10, color="gray", label="optimal predictions (all prefixes)")    # legend entry only
    for logits, label, style in [
        (best_logits, r"best width-3 curve ($\varepsilon^*_3$)", dict(color="black", lw=1.5)),
        (model_logits, f"curve of trained model (seed {model_seed})", dict(color="#d55e00", lw=1.5, ls="--")),
    ]:
        curve = to_triangle(np.exp(log_softmax(logits)))
        curve = np.vstack([curve, curve[0]])            # repeat the first point to close the loop
        ax.plot(curve[:, 0], curve[:, 1], label=label, zorder=3, **style)
    ax.legend(fontsize=8, frameon=False, loc="upper left", bbox_to_anchor=(-0.05, 1.0))
    ax.set_title("F3   Optimal predictions and width-3 curves", fontsize=10)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Draw the Part A figures F1, F2 and F3.")
    parser.add_argument("--widths", type=int, nargs="+", default=[2, 3, 4, 6, 8, 64], help="widths for F1")
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2], help="seeds at every width other than 3")
    parser.add_argument("--width3_seeds", type=int, nargs="+", default=[0, 1, 2], help="seeds at width 3")
    parser.add_argument("--steps", type=int, default=20000, help="training steps of the trained models")
    parser.add_argument("--n_thetas", type=int, default=2000, help="number of points drawn on each curve")
    parser.add_argument("--show", action="store_true", help="also open the figures in windows")
    args = parser.parse_args()

    CONTEXT_LENGTH = 10
    T = make_mess3()
    H_star = optimal_loss(T, CONTEXT_LENGTH)
    prefixes, weights, _, p_star = distinct_prefixes(T, CONTEXT_LENGTH)
    best_parameters = np.load("results/mess3_best_curve.npy")
    best_logits = reachable_logits(best_parameters, *circle_points(args.n_thetas))
    # The limit, recomputed from the saved curve (the same number readout_limit.py printed).
    epsilon_3, _ = excess_loss_and_gradient(best_parameters, p_star, weights, *circle_points(args.n_thetas))
    os.makedirs("results", exist_ok=True)

    # Excess loss of every trained model (registered output R2), and figure F1.
    rows = []
    for width in args.widths:
        for seed in (args.width3_seeds if width == 3 else args.seeds):
            path = f"runs/mess3_d{width}_seed{seed}_steps{args.steps}.pt"
            if not os.path.exists(path):
                print(f"Skipped {path}: not trained yet")
                continue
            epsilon = excess_loss_of_model(load_model(path), prefixes, weights, p_star)
            rows.append([width, seed, epsilon])
            print(f"width {width:>2}  seed {seed}   excess loss {epsilon:.6f} nats = {100 * epsilon / H_star:.3f}%")
    rows = np.array(rows)
    path = "results/mess3_excess_loss_by_width.csv"
    np.savetxt(path, np.column_stack([rows, 100 * rows[:, 2] / H_star]), delimiter=",",
               header="width,seed,excess_loss,percent_of_optimal", comments="", fmt=["%d", "%d", "%.8f", "%.5f"])
    print(f"Saved {path}")

    fig, ax = plt.subplots(figsize=(6, 4.5))
    plot_excess_loss_by_width(ax, rows, epsilon_3, H_star)
    fig.tight_layout()
    fig.savefig("results/mess3_F1_excess_loss_by_width.png", dpi=150, bbox_inches="tight")
    print("Saved results/mess3_F1_excess_loss_by_width.png")

    # Figure F2, from the file saved by three_way_split.py.
    split = np.atleast_2d(np.loadtxt("results/mess3_three_way_split.csv", delimiter=",", skiprows=1))
    fig, ax = plt.subplots(figsize=(1.6 + 1.1 * len(split), 4.5))
    plot_three_way_split(ax, split, H_star)
    fig.tight_layout()
    fig.savefig("results/mess3_F2_three_way_split.png", dpi=150, bbox_inches="tight")
    print("Saved results/mess3_F2_three_way_split.png")

    # Figure F3, with the curve of the median width-3 seed.
    median_seed = int(split[np.argsort(split[:, 1])[len(split) // 2], 0])
    model = load_model(f"runs/mess3_d3_seed{median_seed}_steps{args.steps}.pt")
    fig, ax = plt.subplots(figsize=(6.5, 6))
    plot_curves(ax, p_star, best_logits, model_curve_logits(model, args.n_thetas), median_seed)
    fig.tight_layout()
    fig.savefig("results/mess3_F3_curves.png", dpi=150, bbox_inches="tight")
    print("Saved results/mess3_F3_curves.png")

    if args.show:
        plt.show()
