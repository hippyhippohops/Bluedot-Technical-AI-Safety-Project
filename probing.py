"""
The regression dataset (activation, belief pairs) and the three controls.

Dataset: take every possible input sequence of length `context`. At each position t, the
activation is the model's residual stream there, and its label is the ideal observer's belief
after the same t tokens. The transformer never sees these labels.

Many rows are exact duplicates: two sequences that share their first t tokens have identical
activations at position t. ProbeData records which rows share a prefix, because the controls
work at the level of distinct inputs.

The three controls:
  1. Untrained model   same architecture, random weights, same regression
  2. Shuffled labels   give each distinct input the belief of a randomly chosen other input
  3. Held-out inputs   fit on some distinct inputs, test on the rest (cross-validation)
"""

from dataclasses import dataclass

import argparse
import numpy as np
from fitting import apply_affine_map, fit_affine_map, mean_squared_error, r_squared
from data_generating_processes.z1r import build_mixed_state_presentation, make_z1r, pretty


@dataclass
class ProbeData:
    sequences: np.ndarray              # (n_sequences, context)     possible input sequences
    beliefs: np.ndarray                # (n_rows, n_states)         one label per (sequence, position)
    belief_names: list                 # names of the named belief states, in a fixed order
    row_belief_index: np.ndarray       # (n_rows,)                  which named belief each row is
    row_prefix_id: np.ndarray          # (n_rows,)                  which distinct input each row is
    distinct_prefixes: list            # the distinct inputs, shortest first
    first_row_of_prefix: np.ndarray    # (n_distinct,)              one representative row per distinct input
    distinct_beliefs: np.ndarray       # (n_distinct, n_states)
    distinct_belief_index: np.ndarray  # (n_distinct,)


def find_belief_index(belief, named_beliefs, belief_names):
    """Position in belief_names of the named belief state equal to this vector."""
    for i, name in enumerate(belief_names):
        if np.allclose(named_beliefs[name], belief):
            return i
    raise ValueError("This vector is not one of the named belief states.")


def build_probe_data(tokens, Y, named_beliefs):
    """
    The regression dataset from saved files.

    tokens : (n_sequences, context)            the input sequences (z1r_tokens_len10.npy)
    Y      : (n_sequences, context, n_states)  the belief after each prefix (z1r_Y_len10.npy)
    """
    n_sequences, context_length = tokens.shape
    n_states = Y.shape[-1]
    belief_names = list(named_beliefs.keys())

    # Flatten (sequence, position) into one long list of rows.
    flat_beliefs = Y.reshape(-1, n_states)
    row_belief_index = np.array([find_belief_index(row, named_beliefs, belief_names) for row in flat_beliefs])

    # Give every row an identifier for its prefix (the tokens seen so far), to find the distinct inputs.
    row_prefix = []
    for sequence in tokens:
        for t in range(context_length):
            row_prefix.append(tuple(int(x) for x in sequence[: t + 1]))
    distinct_prefixes = sorted(set(row_prefix), key=lambda p: (len(p), p))
    prefix_to_id = {prefix: i for i, prefix in enumerate(distinct_prefixes)}
    row_prefix_id = np.array([prefix_to_id[p] for p in row_prefix])
    first_row_of_prefix = np.array([np.flatnonzero(row_prefix_id == i)[0] for i in range(len(distinct_prefixes))])

    return ProbeData(
        sequences=tokens,
        beliefs=flat_beliefs,
        belief_names=belief_names,
        row_belief_index=row_belief_index,
        row_prefix_id=row_prefix_id,
        distinct_prefixes=distinct_prefixes,
        first_row_of_prefix=first_row_of_prefix,
        distinct_beliefs=flat_beliefs[first_row_of_prefix],
        distinct_belief_index=row_belief_index[first_row_of_prefix],
    )


def shuffled_labels(data, seed):
    """Control 2: shuffle labels across distinct inputs, so identical activations still share one label."""
    permutation = np.random.default_rng(seed).permutation(len(data.distinct_prefixes))
    return data.distinct_beliefs[permutation][data.row_prefix_id]     # back to one label per row


def held_out_predictions(activations, data, n_folds=5, ridge=1e-2, seed=0):
    """
    Control 3: cross-validation over DISTINCT inputs.

    activations : (n_rows, d_model), in the same row order as data.beliefs
    Returns one predicted belief per distinct input, each made by a map that was not fitted on that input.

    A small ridge penalty is used: with about as many parameters as training points, ordinary least
    squares is unstable on unseen inputs.
    """
    distinct_activations = activations[data.first_row_of_prefix]     # one row per distinct input
    n_inputs = len(distinct_activations)

    # Put the inputs in random order and cut the list into n_folds groups.
    order = np.random.default_rng(seed).permutation(n_inputs)
    folds = np.array_split(order, n_folds)

    predictions = np.zeros_like(data.distinct_beliefs)
    for test_inputs in folds:
        train_inputs = np.setdiff1d(order, test_inputs)         # everything that is not in the test group
        W, c = fit_affine_map(distinct_activations[train_inputs], data.distinct_beliefs[train_inputs], ridge=ridge)
        predictions[test_inputs] = apply_affine_map(W, c, distinct_activations[test_inputs])
    return predictions

def load_X(d_model, seed, steps, layer):
    """One layer's activations, flattened to one row per (sequence, position)."""
    X = np.load(f"data/z1r/z1r_X_len10_d{d_model}_seed{seed}_steps{steps}_layer{layer}.npy")
    return X.reshape(-1, X.shape[-1])


def fit_and_score(activations, labels):
    """Fit the affine map on all rows and return R squared on those same rows."""
    W, c = fit_affine_map(activations, labels)
    return r_squared(apply_affine_map(W, c, activations), labels)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run the regression and the three controls on one layer.")
    parser.add_argument("--d_model", type=int, default=64, help="residual stream width of the trained model")
    parser.add_argument("--seed", type=int, default=0, help="seed of the trained model")
    parser.add_argument("--steps", type=int, default=3000, help="training steps of the trained model")
    parser.add_argument("--layer", type=int, default=4, help="0 = embeddings, 4 = after the last block")
    parser.add_argument("--untrained_seed", type=int, default=1, help="seed of the untrained model (made with --steps 0)")
    args = parser.parse_args()

    tokens = np.load("data/z1r/z1r_tokens_len10.npy")
    Y = np.load("data/z1r/z1r_Y_len10.npy")
    named_beliefs, _ = build_mixed_state_presentation(make_z1r())
    data = build_probe_data(tokens, Y, named_beliefs)

    X = load_X(args.d_model, args.seed, args.steps, args.layer)
    X_untrained = load_X(args.d_model, args.untrained_seed, 0, args.layer)

    print(f"Trained,   true labels:     R squared {fit_and_score(X, data.beliefs):.3f}")
    print(f"Untrained, true labels:     R squared {fit_and_score(X_untrained, data.beliefs):.3f}")
    print(f"Trained,   shuffled labels: R squared {fit_and_score(X, shuffled_labels(data, seed=1)):.3f}")

    held_out = held_out_predictions(X, data)
    held_out_untrained = held_out_predictions(X_untrained, data)
    print(f"\nHeld-out R squared: trained {r_squared(held_out, data.distinct_beliefs):.3f}, "
          f"untrained {r_squared(held_out_untrained, data.distinct_beliefs):.3f}")

    for i, name in enumerate(data.belief_names):
        rows = data.distinct_belief_index == i
        if rows.sum() == 0:
            continue                      # pi: no position has seen zero tokens
        e_trained = mean_squared_error(held_out[rows], data.distinct_beliefs[rows])
        e_untrained = mean_squared_error(held_out_untrained[rows], data.distinct_beliefs[rows])
        print(f"  {pretty(name):<8} {rows.sum():>3} inputs   trained {e_trained:.4f}   untrained {e_untrained:.4f}")
