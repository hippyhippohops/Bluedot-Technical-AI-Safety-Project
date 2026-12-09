"""
The readout-limited optimum: the lowest excess loss that any width-3 output head allows.
This is Part A of the research plan: Definition 1 and steps 1 to 4 of the procedure.

A width-3 head is a LayerNorm followed by the unembedding. With an ideal LayerNorm, the logits it can
produce lie on a closed curve

    l(theta) = m + g * cos(theta) + h * sin(theta)

where m, g and h are vectors in the plane of mean-zero logit vectors (softmax ignores the mean).
This file searches for the curve (m, g, h) with the lowest excess loss

    sum over prefixes of   weight * min over theta of KL( p_star || softmax(l(theta)) )

The inner minimum places every prefix at its best point on the curve. No trained model is needed.

    python3 readout_limit.py

It prints the result and the three code checks, and saves the best curve in results/ for three_way_split.py.
"""

import argparse
import os

import numpy as np
from scipy.optimize import minimize

from data_generating_processes.mess3 import distinct_prefixes, make_mess3, optimal_loss


# Two orthonormal vectors that span the plane of mean-zero vectors in R^3. One row per vector.
PLANE = np.array([
    [1.0, -1.0, 0.0],
    [1.0, 1.0, -2.0],
])
PLANE = PLANE / np.linalg.norm(PLANE, axis=1, keepdims=True)


def circle_points(n_thetas, n_radii=1):
    """
    Points (x, y) on the unit circle (n_radii = 1), or filling the unit disc (n_radii > 1).

    The width-3 curve uses the circle. The disc is the width >= 4 family and is only used in code check (b).
    Returns x and y, each of shape (n_radii * n_thetas,).
    """
    thetas = np.linspace(0, 2 * np.pi, n_thetas, endpoint=False)
    radii = np.linspace(0, 1, n_radii + 1)[1:]            # n_radii = 1 gives the single radius 1
    x = np.outer(radii, np.cos(thetas)).ravel()
    y = np.outer(radii, np.sin(thetas)).ravel()
    return x, y


def reachable_logits(parameters, x, y):
    """
    The logits m + x * g + y * h at every point (x, y).

    parameters : 6 numbers, the coordinates of m, g and h in PLANE (2 numbers each)
    Returns logits of shape (n_points, 3).
    """
    m, g, h = parameters.reshape(3, 2) @ PLANE
    return m + x[:, None] * g + y[:, None] * h


def log_softmax(logits):
    """Log-probabilities for each row of logits."""
    shifted = logits - logits.max(axis=1, keepdims=True)
    return shifted - np.log(np.exp(shifted).sum(axis=1, keepdims=True))


def kl_to_nearest(p_star, logits):
    """
    For each prefix, the smallest KL( p_star || softmax(logits) ) over the given logit vectors.

    p_star : (n_prefixes, 3)   optimal predictions
    logits : (n_points, 3)     the logits the head can produce
    Returns
      kl      : (n_prefixes,)  the smallest KL of each prefix
      nearest : (n_prefixes,)  which point gives it
    """
    log_q = log_softmax(logits)
    n_prefixes = len(p_star)
    cross_entropy = np.zeros(n_prefixes)
    nearest = np.zeros(n_prefixes, dtype=np.int64)
    # The table (prefix, point) has 88,572 x 2,000 entries, about 1.4 GB, so it is built 10,000 prefixes at a time.
    for start in range(0, n_prefixes, 10000):
        rows = slice(start, start + 10000)
        table = -p_star[rows] @ log_q.T                   # cross-entropy of every (prefix, point) pair
        nearest[rows] = table.argmin(axis=1)
        cross_entropy[rows] = table.min(axis=1)
    # KL = cross-entropy - entropy of p_star
    kl = cross_entropy + (p_star * np.log(p_star)).sum(axis=1)
    return kl, nearest


def excess_loss_and_gradient(parameters, p_star, weights, x, y):
    """
    The excess loss of the curve given by `parameters`, and its gradient with respect to the 6 parameters.

    Gradient: each prefix already sits at its best point, so sliding it along the curve changes nothing to
    first order. Only moving the curve itself matters. The derivative of KL with respect to the logits at
    that point is (q - p_star), where q is the prediction there.
    """
    logits = reachable_logits(parameters, x, y)
    kl, nearest = kl_to_nearest(p_star, logits)
    q = np.exp(log_softmax(logits[nearest]))
    error = weights[:, None] * (q - p_star)               # (n_prefixes, 3)
    # Derivatives with respect to m, g and h (one row each), then expressed in the coordinates of PLANE.
    gradient = np.stack([error.sum(axis=0), x[nearest] @ error, y[nearest] @ error])
    return float(weights @ kl), (gradient @ PLANE.T).ravel()


def best_curve(p_star, weights, n_thetas=2000, n_starts=20, seed=0, n_radii=1, verbose=True):
    """
    Minimise the excess loss over (m, g, h) from several random starts and keep the best.
    Returns the 6 parameters of the best curve and its excess loss in nats.
    """
    x, y = circle_points(n_thetas, n_radii)
    rng = np.random.default_rng(seed)
    best_parameters, best_loss = None, np.inf
    for start in range(n_starts):
        result = minimize(excess_loss_and_gradient, rng.normal(size=6), args=(p_star, weights, x, y),
                          jac=True, method="L-BFGS-B")
        if verbose:
            print(f"  start {start:>2}   excess loss {result.fun:.6f} nats")
        if result.fun < best_loss:
            best_parameters, best_loss = result.x, result.fun
    return best_parameters, best_loss


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Compute the lowest excess loss a width-3 head allows on Mess3.")
    parser.add_argument("--n_thetas", type=int, default=2000, help="number of grid values of theta on the curve")
    parser.add_argument("--n_starts", type=int, default=20, help="number of random starts of the optimiser")
    parser.add_argument("--seed", type=int, default=0, help="seed for the random starts")
    args = parser.parse_args()

    CONTEXT_LENGTH = 10
    T = make_mess3()
    H_star = optimal_loss(T, CONTEXT_LENGTH)

    # Step 1: the optimal prediction and the weight of every distinct prefix.
    _, weights, _, p_star = distinct_prefixes(T, CONTEXT_LENGTH)
    print(f"{len(weights)} distinct prefixes, optimal loss {H_star:.5f} nats")

    # Steps 2 and 3: the best curve.
    parameters, epsilon_3 = best_curve(p_star, weights, n_thetas=args.n_thetas, n_starts=args.n_starts, seed=args.seed)
    m, g, h = parameters.reshape(3, 2) @ PLANE
    print(f"\nReadout-limited optimum: {epsilon_3:.6f} nats = {100 * epsilon_3 / H_star:.3f}% of the optimal loss")
    print(f"  m = {m}\n  g = {g}\n  h = {h}")

    # Step 4: code checks.
    # (a) Doubling the theta grid must change the result by less than 1%.
    x, y = circle_points(2 * args.n_thetas)
    finer = minimize(excess_loss_and_gradient, parameters, args=(p_star, weights, x, y), jac=True, method="L-BFGS-B")
    change = abs(finer.fun - epsilon_3) / epsilon_3
    if change < 0.01:
        print(f"\nCheck (a) passed: {2 * args.n_thetas} grid values give {finer.fun:.6f} nats, a change of {100 * change:.3f}%")
    else:
        raise ValueError(f"Check (a) failed: doubling the grid changes the result by {100 * change:.2f}%")

    # (b) The same code with a filled ellipse (the width >= 4 family) must return a value near 0.
    _, filled_loss = best_curve(p_star, weights, n_thetas=200, n_starts=1, seed=args.seed, n_radii=40, verbose=False)
    if filled_loss < 0.01 * epsilon_3:
        print(f"Check (b) passed: a filled ellipse gives {filled_loss:.2e} nats, {100 * filled_loss / epsilon_3:.2f}% of the curve's value")
    else:
        raise ValueError(f"Check (b) failed: a filled ellipse gives {filled_loss:.6f} nats, which is not near 0")

    # (c) A curve shrunk to a single point must return the loss of the best constant prediction.
    # The best constant prediction is the average prediction, and its excess loss is its entropy minus H_star.
    average = weights @ p_star
    constant_loss = float(-(average * np.log(average)).sum()) - H_star
    point = np.zeros(6)
    point[:2] = PLANE @ np.log(average)                   # m = log of the average prediction, g = h = 0
    x, y = circle_points(args.n_thetas)
    point_loss, _ = excess_loss_and_gradient(point, p_star, weights, x, y)
    if np.isclose(point_loss, constant_loss):
        print(f"Check (c) passed: a single point gives {point_loss:.6f} nats, the best constant prediction {constant_loss:.6f}")
    else:
        raise ValueError(f"Check (c) failed: a single point gives {point_loss:.6f} nats, expected {constant_loss:.6f}")

    os.makedirs("results", exist_ok=True)
    path = "results/mess3_best_curve.npy"
    np.save(path, parameters)
    print(f"\nSaved the best curve to {path}")
