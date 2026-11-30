"""
Affine regression from residual-stream activations to beliefs.

We look for one matrix W (n_states x d_model) and one vector c, the same for every row, with

    belief ~ W @ activation + c

minimising the total squared error. Appending a 1 to every activation turns c into one more
weight, which makes it a standard least-squares problem.

W and c are only a readout. They know nothing about tokens or the HMM.
"""

import numpy as np
import argparse


def fit_affine_map(activations, beliefs, ridge=0.0):
    """
    Least-squares fit of  beliefs ~ activations @ W.T + c.

    activations : (n_rows, d_model)
    beliefs     : (n_rows, n_states)
    ridge       : optional penalty on large weights (0 = ordinary least squares)
    Returns W (n_states, d_model) and c (n_states,).
    """
    n_rows, d = activations.shape
    X = np.concatenate([activations, np.ones((n_rows, 1))], axis=1)      # add the column of ones
    if ridge == 0.0:
        # rcond=1e-6 tells lstsq to ignore directions in which the activations vary less than a millionth
        # as much as in their largest direction. Such directions are rounding noise of 32-bit floats;
        # without the cutoff, lstsq can use them (with enormous weights) to fit slightly better.
        theta, *_ = np.linalg.lstsq(X, beliefs, rcond=1e-6)
    else:
        # Ridge regression: solve (X^T X + ridge * I) theta = X^T beliefs
        theta = np.linalg.solve(X.T @ X + ridge * np.eye(d + 1), X.T @ beliefs)
    W = theta[:-1].T
    c = theta[-1]
    return W, c


def apply_affine_map(W, c, activations):
    """Predicted beliefs for the given activations."""
    return activations @ W.T + c


def mean_squared_error(predicted, true):
    """Average squared difference, over all rows and all belief coordinates."""
    return float(np.mean((predicted - true) ** 2))


def r_squared(predicted, true):
    """1 = perfect, 0 = no better than always predicting the average belief."""
    return 1.0 - mean_squared_error(predicted, true) / float(np.mean((true - true.mean(axis=0)) ** 2))

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Fit the affine map from one layer's activations to beliefs.")
    parser.add_argument("--d_model", type=int, default=64)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--steps", type=int, default=3000)
    parser.add_argument("--layer", type=int, default=4, help="0 = embeddings, 4 = after the last block")
    args = parser.parse_args()

    X_path = f"data/z1r/z1r_X_len10_d{args.d_model}_seed{args.seed}_steps{args.steps}_layer{args.layer}.npy"
    Y_path = "data/z1r/z1r_Y_len10.npy"

    X = np.load(X_path)                  # (32, 10, d_model)
    Y = np.load(Y_path)                  # (32, 10, 3)
    X = X.reshape(-1, X.shape[-1])       # (320, d_model): one row per (sequence, position)
    Y = Y.reshape(-1, Y.shape[-1])       # (320, 3)
    if X.shape[0] != Y.shape[0]:
        raise ValueError(f"X has {X.shape[0]} rows but Y has {Y.shape[0]}: they must come from the same token file")
    print(f"Loaded X {X.shape} and Y {Y.shape}")

    W, c = fit_affine_map(X, Y)
    predicted = apply_affine_map(W, c, X)

    mse = mean_squared_error(predicted, Y)
    r2 = r_squared(predicted, Y)
    print(f"Layer {args.layer}:  MSE {mse:.6f}   R squared {r2:.4f}")