"""
Generates Mess3 data set
"""
import argparse
import itertools
import numpy as np
import os

STATE_NAMES = ["S0", "S1", "S2"]
TOKEN_NAMES = ["A", "B", "C"]
N_STATES = len(STATE_NAMES)   # 3
N_TOKENS = len(TOKEN_NAMES)   # 3

# Parameters of the process, as in Shai et al. (2024), appendix A.3
X = 0.05
ALPHA = 0.85

def make_mess3(x=X, alpha=ALPHA):
    # This function returns the transition matrix T = [T^{A},T^{B},T^{C}] which characterizes the hidden markov model
    # T[k, i, j] = Pr(emit token k and go to state j | state i)
    beta = (1 - alpha) / 2
    y = 1 - 2 * x
    T = np.zeros((N_TOKENS, N_STATES, N_STATES))
    for k in range(N_TOKENS):
        for i in range(N_STATES):
            for j in range(N_STATES):
                stay_or_move = y if i == j else x          # stay in state i with probability y, move to each other state with x
                emit = alpha if j == k else beta           # the new state j emits "its own" token with probability alpha
                T[k, i, j] = stay_or_move * emit
    return T

def stationary_distribution(T):
    """
    Argument: Transition matrix characterizing the hidden markov model, T.
    Returns: Stationary distribution, pi, such that pi@T = pi.
    """
    T_sum = T.sum(axis=0)
    eigenvalues, eigenvectors = np.linalg.eig(T_sum.T)
    index = np.argmin(np.abs(eigenvalues - 1.0))
    pi = np.real(eigenvectors[:, index])
    return pi / pi.sum()

def sample_batch(T, batch_size, length, rng):
    """
    This function generates `batch_size` sequences at once. Returns tokens with shape (batch_size, length).
    For each state,
    (i) list the cumulative probabilities of its (token, next state) pairs,
    (ii) then, draw one uniform number per sequence and see which pair it falls into.
    """
    n_tokens, n_states, _ = T.shape
    pi = stationary_distribution(T)

    # joint[s, x * n_states + j] = Pr(token x, next state j | state s)
    joint = T.transpose(1, 0, 2).reshape(n_states, n_tokens * n_states)
    cumulative = np.cumsum(joint, axis=1)
    cumulative[:, -1] = 1.0                      # guard against rounding (0.9999999 instead of 1)

    states = rng.choice(n_states, size=batch_size, p=pi)
    tokens = np.zeros((batch_size, length), dtype=np.int64)

    for t in range(length):
        u = rng.random(batch_size)               # one uniform number per sequence
        # The chosen pair is the first one whose cumulative probability reaches u.
        # Counting how many cumulative values are below u gives its index.
        pair = (u[:, None] > cumulative[states]).sum(axis=1)
        tokens[:, t] = pair // n_states          # which token
        states = pair % n_states                 # which next state

    return tokens

def update_belief(belief, token, T):
    """
    This function returns the updated belief and is defined as seen in Eq. (1).
    Argument:
    (1) belief: old belief
    (2) token: 0, 1 or 2.
    Returns:
    (1) new_belief
    (2) token_probability
    """
    unnormalised = belief @ T[token]         # joint probabilities: Pr(token and now in state j)
    token_probability = unnormalised.sum()   # this is  belief @ T[token] @ ones
    new_belief = unnormalised / token_probability
    return new_belief, token_probability

# --------------------------------------------------------------------------------------------
# Exact computations over every sequence
# --------------------------------------------------------------------------------------------

def all_sequences(n_tokens, length):
    """Every token sequence of the given length, as an integer array of shape (n_tokens**length, length)."""
    return np.array(list(itertools.product(range(n_tokens), repeat=length)))

def beliefs_for_sequences(T, sequences):
    """
    Run the update rule on many sequences at once.

    sequences : int array (n_sequences, length)
    Returns
      beliefs     : (n_sequences, length, n_states)   belief AFTER each token
      token_probs : (n_sequences, length)             Pr(that token | earlier tokens)
    """
    n_sequences, length = sequences.shape
    n_states = T.shape[1]
    beliefs = np.zeros((n_sequences, length, n_states))
    token_probs = np.zeros((n_sequences, length))

    current = np.tile(stationary_distribution(T), (n_sequences, 1))   # every sequence starts at pi

    for t in range(length):
        matrices = T[sequences[:, t]]                 # the token matrix each sequence needs: (n, S, S)
        # For each sequence n:  unnormalised[n] = current[n] @ matrices[n]
        unnormalised = np.einsum("ni,nij->nj", current, matrices)
        probability = unnormalised.sum(axis=1)
        current = unnormalised / probability[:, None]
        beliefs[:, t] = current
        token_probs[:, t] = probability

    return beliefs, token_probs


def possible_sequences(T, length):
    """
    Every sequence of the given length. In Mess3 every sequence can occur, so nothing is removed.
    Arguments:
        (1) T: Transition matrix characterizing the hidden markov model.
    Returns: (sequences, sequence_probs, beliefs, token_probs)
        (1) sequences: sequences of tokens
        (2) sequence_probs: probability of token sequence
        (3) beliefs: sequence of beliefs
        (4) token_probs: Pr(each token | earlier tokens)
    """
    sequences = all_sequences(T.shape[0], length)
    beliefs, token_probs = beliefs_for_sequences(T, sequences)
    sequence_probs = token_probs.prod(axis=1)      # chain rule: product of the normalisers
    return sequences, sequence_probs, beliefs, token_probs


def optimal_loss(T, context_length):
    """
    Lowest expected next-token loss (nats per predicted token) that any predictor can reach.

    Uses sequences of length context_length + 1: tokens 1..n are inputs, tokens 2..n+1 are targets.
    """
    _, sequence_probs, _, token_probs = possible_sequences(T, context_length + 1)
    negative_log = -np.log(token_probs[:, 1:])                 # drop token 1: it is never predicted
    return float((sequence_probs[:, None] * negative_log).sum() / context_length)


def distinct_prefixes(T, context_length):
    """
    Every distinct prefix of length 1..context_length, shortest first. A prefix is what the model has
    seen when it makes one prediction, so these are all the distinct inputs to one prediction.

    Returns
      prefixes : list; prefixes[t - 1] is an int array (n_tokens**t, t) with every prefix of length t
      weights  : (n_prefixes,)            Pr(prefix) / context_length. They sum to 1.
      beliefs  : (n_prefixes, n_states)   belief after the prefix
      p_star   : (n_prefixes, n_tokens)   optimal next-token prediction after the prefix
    """
    prefixes, weights, beliefs = [], [], []
    for t in range(1, context_length + 1):
        sequences, sequence_probs, sequence_beliefs, _ = possible_sequences(T, t)
        prefixes.append(sequences)
        weights.append(sequence_probs / context_length)
        beliefs.append(sequence_beliefs[:, -1])       # the belief after the last token of the prefix
    weights = np.concatenate(weights)
    beliefs = np.concatenate(beliefs)

    # N[i, k] = Pr(next token k | state i). The optimal prediction is p_star = belief @ N.
    N = T.sum(axis=2).T
    return prefixes, weights, beliefs, beliefs @ N


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate Mess3 token sequences and their belief states.")
    parser.add_argument("--length", type=int, default=10, help="length of each sequence of tokens")
    args = parser.parse_args()

    np.set_printoptions(precision=4, suppress=True)

    # generate Mess3 dataset
    T = make_mess3()

    # Ensure probabilities leaving each state sum to 1.
    totals = T.sum(axis=(0, 2))
    if np.allclose(totals, 1.0):
        pass
    else:
        raise ValueError(f"Probabilities do not sum up to 1.0: totals per state are {totals}")

    PI = stationary_distribution(T)
    if np.allclose(PI, [1 / 3, 1 / 3, 1 / 3]):
        pass
    else:
        raise ValueError(f"Stationary distribution is not 1/3 each.: It is {PI}")

    # The optimal loss, computed in two ways that must agree: from whole sequences, and from distinct prefixes.
    prefixes, weights, beliefs, p_star = distinct_prefixes(T, args.length)
    loss_from_sequences = optimal_loss(T, args.length)
    loss_from_prefixes = float(-(weights[:, None] * p_star * np.log(p_star)).sum())
    if np.isclose(loss_from_sequences, loss_from_prefixes):
        print(f"Optimal loss for context {args.length}: {loss_from_sequences:.5f} nats   (ln 3 = {np.log(3):.5f})")
    else:
        raise ValueError(f"Optimal loss disagrees: {loss_from_sequences:.5f} from sequences, {loss_from_prefixes:.5f} from prefixes")
    print(f"Distinct prefixes: {len(weights)}   (their weights sum to {weights.sum():.6f})")

    tokens, _, Y, _ = possible_sequences(T, args.length)
    print("tokens:", tokens.shape, "  Y:", Y.shape)

    os.makedirs("data/mess3", exist_ok=True)
    tokens_path = f"data/mess3/mess3_tokens_len{args.length}.npy"
    Y_path = f"data/mess3/mess3_Y_len{args.length}.npy"
    np.save(tokens_path, tokens)
    np.save(Y_path, Y)
    print(f"Saved {len(tokens)} sequences of length {args.length} to {tokens_path} and {Y_path}")
