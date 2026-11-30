"""
Generates Z1R data set
"""
import argparse
import itertools
import numpy as np
import os

STATE_NAMES = ["S0", "S1", "SR"]
TOKEN_NAMES = ["0", "1"]
N_STATES = len(STATE_NAMES)   # 3
N_TOKENS = len(TOKEN_NAMES)   # 2

# Integer codes for the states
S0, S1, SR = 0, 1, 2

def make_z1r():
    # This function returns the transition matrix T = [T^{0},T^{1}] which characterizes the hidden markov model
    T = np.zeros((N_TOKENS, N_STATES, N_STATES))
    T[0, S0, S1] = 1.0   # from S0: emit 0, go to S1 with a probability of 1.0
    T[1, S1, SR] = 1.0   # from S1: emit 1, go to SR with a probability of 1.0
    T[0, SR, S0] = 0.5   # from SR: emit 0, go to S0 with a probability of 0.5
    T[1, SR, S0] = 0.5   # from SR: emit 1, go to S0 with a probability of 0.5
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

def sample_sequence(T, length, rng):
    """
    This function generates one sequence. 
    Arguments:
    (1) T: Transition matrix characterizing the hidden markov model.
    (2) length: length of each sequence of tokens
    (3) rng: random number generator
    Returns 
    (1) tokens: sequence of tokens
    (2) states: sequence of states.
    Slow but easy to follow. Use sample_batch for training.
    """
    n_tokens, n_states, _ = T.shape
    pi = stationary_distribution(T)

    state = rng.choice(n_states, p=pi) # starting state
    tokens = []
    states = [state]

    for _ in range(length):
        # selects the transition matrix entries corresponding to the starting state
        joint = T[:, state, :]                  # shape (tokens, states)

        # Step 2: a single random draw over all (token, next state) pairs.
        # Flattening puts pair (x, j) at position x * n_states + j.
        flat_index = rng.choice(n_tokens * n_states, p=joint.flatten())
        token, next_state = divmod(flat_index, n_states)

        # Append token and state to list of tokens, tokens, and list of states, states.
        tokens.append(token)
        states.append(next_state)
        state = next_state

    return np.array(tokens), np.array(states)

def sample_batch(T, batch_size, length, rng):
    """
    This function generates `batch_size` sequences at once. Returns tokens with shape (batch_size, length).
    It has the same distribution as sample_sequence, but handles the whole batch in one go. For each state,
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
    (2) token: either 0 or 1.
    Returns:
    (1) new_belief
    (2) token_probability
    If the token is impossible from this belief, token_probability is 0 and new_belief is None.
    """
    unnormalised = belief @ T[token]         # joint probabilities: Pr(token and now in state j)
    token_probability = unnormalised.sum()   # this is  belief @ T[token] @ ones
    if token_probability == 0:
        return None, 0.0
    new_belief = unnormalised / token_probability
    return new_belief, token_probability

def build_mixed_state_presentation(T, token_names=TOKEN_NAMES):
    """
    Breadth-first search over every belief reachable from pi. Each belief is named by the shortest token string that reaches it ("" is pi).
    Arguments:
    (1) T: Transition matrix characterizing the hidden markov model.
    (2) token_names: TOKEN_NAMES = ["0", "1"].
    Returns
    (1) beliefs: dict  name -> belief vector
    (2) transitions : list of (from_name, token, probability, to_name)
    """
    n_tokens = T.shape[0]
    beliefs = {"": stationary_distribution(T)}
    transitions = []
    to_visit = [""]                      # a queue: beliefs whose outgoing arrows we still need

    while to_visit:
        name = to_visit.pop(0)           # take the oldest entry (this makes the search breadth-first)
        for token in range(n_tokens):
            new_belief, probability = update_belief(beliefs[name], token, T)
            if new_belief is None:
                continue                 # this token cannot be seen from this belief
            # Have we met this belief before? Compare with every known belief.
            new_name = None
            for known_name, known_belief in beliefs.items():
                if np.allclose(known_belief, new_belief):
                    new_name = known_name
            if new_name is None:         # a new belief: name it and schedule it for a visit
                new_name = name + token_names[token]
                beliefs[new_name] = new_belief
                to_visit.append(new_name)

            transitions.append((name, token, probability, new_name))

    return beliefs, transitions

def pretty(name):
    """'' -> 'pi',  '10' -> 'eta_10'."""
    return "pi" if name == "" else f"eta_{name}"


def is_certain(belief):
    """True if the belief puts all its probability on one state."""
    return np.isclose(belief.max(), 1.0)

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
    A token_prob of 0 means the sequence is impossible from that point on.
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
        # Avoid dividing by zero for impossible sequences (their rows are discarded later).
        safe = np.where(probability > 0, probability, 1.0)
        current = unnormalised / safe[:, None]
        beliefs[:, t] = current
        token_probs[:, t] = probability

    return beliefs, token_probs


def possible_sequences(T, length):
    """
    Every sequence of the given length that can actually occur.
    Arguments:
        (1) T: Transition matrix characterizing the hidden markov model.
    Returns: (sequences, sequence_probs, beliefs, token_probs), restricted to possible sequences.
        (1) sequences: sequences of tokens
        (2) sequence_probs: probability of token sequence
        (3) beliefs: sequence of beliefs
        (4) token_probs: 
    """
    sequences = all_sequences(T.shape[0], length)
    beliefs, token_probs = beliefs_for_sequences(T, sequences)
    sequence_probs = token_probs.prod(axis=1)      # chain rule: product of the normalisers
    possible = sequence_probs > 0
    return sequences[possible], sequence_probs[possible], beliefs[possible], token_probs[possible]


def optimal_loss(T, context_length):
    """
    Lowest expected next-token loss (nats per predicted token) that any predictor can reach.

    Uses sequences of length context_length + 1: tokens 1..n are inputs, tokens 2..n+1 are targets.
    """
    _, sequence_probs, _, token_probs = possible_sequences(T, context_length + 1)
    negative_log = -np.log(token_probs[:, 1:])                 # drop token 1: it is never predicted
    return float((sequence_probs[:, None] * negative_log).sum() / context_length)

def walk_through(T, token_list):
    """
    This functions apply the update rule token by token, printing every step. 
    Arguments: 
    (1) Transition matrix characterizing the hidden markov model, T
    (2) Token to emit
    Returns
    (1) belief
    (2) string probability
    """
    belief = stationary_distribution(T)
    string_probability = 1.0
    print(f"{'seen so far':<14}{'eta @ T^(x)':<26}{'Pr(token)':<12}belief (S0, S1, SR)")
    print(f"{'(nothing)':<14}{'':<26}{'':<12}{belief}")
    seen = ""
    for token in token_list:
        unnormalised = belief @ T[token]
        belief, token_probability = update_belief(belief, token, T)
        string_probability *= token_probability
        seen += TOKEN_NAMES[token] + " "
        print(f"{seen:<14}{str(unnormalised):<26}{token_probability:<12.4f}{belief}")
    return belief, string_probability


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate Z1R token sequences and their belief states.")
    parser.add_argument("--length", type=int, default=10, help="length of each sequence of tokens")
    args = parser.parse_args()

    np.set_printoptions(precision=4, suppress=True)

    # generate Z1R dataset
    T = make_z1r()
    #print("The transition matrix is: \n", T)

    # Ensure probabilities leaving each state sum to 1.
    totals = T.sum(axis=(0, 2))
    if np.allclose(totals, 1.0):
        #print("Probabilities sum to 1.0")
        pass
    else:
        raise ValueError(f"Probabilities do not sum up to 1.0: totals per state are {totals}")
    
    PI = stationary_distribution(T)
    if np.allclose(PI, [1 / 3, 1 / 3, 1 / 3]):
        #print("Stationary distribution pi =", PI)
        pass
    else:
        raise ValueError(f"Stationary distribution is not 1/3 each.: It is {PI}")

    # The walk_through() function is defined to check simple cases to ensure the code matches handwritten computation
    # This can be uncommented if a simple walk through of the update belief state and token probability wants to be seen
    """
    print("\nExample A: 1 0 1")
    belief_A, probability_A = walk_through(T, [1, 0, 1])
    if np.allclose(belief_A, [0, 0, 1]) and np.isclose(probability_A, 1 / 6):
        print("Example A passed")
    else:
        raise ValueError(f"Example A failed: belief {belief_A}, probability {probability_A:.4f} "
                        f"(expected [0, 0, 1] and {1/6:.4f})")
    print("\nExample B: 0 0 1 1 0")
    belief_B, probability_B = walk_through(T, [0, 0, 1, 1, 0])
    if np.allclose(belief_B, [0, 1, 0]) and np.isclose(probability_B, 1 / 12):
        print("Example B passed")
    else:
        raise ValueError(f"Example B failed: belief {belief_B}, probability {probability_B:.4f} "
                        f"(expected [0, 1, 0] and {1/12:.4f})")
    """

    # The function below generates a set of tokens to pretrain the transformer. 
    #batch = sample_batch(T, batch_size=args.n_sequences, length=args.length, rng=rng)
    tokens, _, Y, _ = possible_sequences(T, args.length)
    print("tokens:", tokens.shape, "  Y:", Y.shape)
    #print("np.shape(batch): ", np.shape(batch))
    # Print first 5 token sequences to see what it is like
    for _ in range(5):
        #print("Sequence " + str(_+1) + ": " + str(batch[_]))
        pass

    # The function below computes all the belief states possible and the probaility of the transition.
    beliefs, transitions = build_mixed_state_presentation(T)
    #print(f"\nMixed-state presentation: {len(beliefs)} beliefs, {len(transitions)} transitions")
    if len(beliefs) == 7 and len(transitions) == 12:
        #print("Mixed-state presentation passed: 7 beliefs, 12 transitions")
        pass
    else:
        raise ValueError(f"Mixed-state presentation failed: found {len(beliefs)} beliefs and "
                        f"{len(transitions)} transitions (expected 7 and 12)")
    #print("type(beliefs): ", type(beliefs))
    #print("len(beliefs): ", len(beliefs))
    #print("type(transitions): ", type(transitions))
    #print("len(transitions): ", len(transitions))
    
    #print(f"Optimal loss for context 10: {optimal_loss(T, 10):.5f} nats   (ln 2 = {np.log(2):.5f})")

    os.makedirs("data", exist_ok=True)
    tokens_path = f"data/z1r/z1r_tokens_len{args.length}.npy"
    Y_path = f"data/z1r/z1r_Y_len{args.length}.npy"
    np.save(tokens_path, tokens)
    np.save(Y_path, Y)
    print(f"Saved {len(tokens)} sequences of length {args.length} to {tokens_path} and {Y_path}")
