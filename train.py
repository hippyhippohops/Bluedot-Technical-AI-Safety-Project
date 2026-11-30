"""
Train the transformer on next-token prediction, and score it exactly against the optimum.

Each training step:
  1. Sample a fresh batch of sequences of length context + 1 from the HMM.
  2. Use tokens 1..n as input and tokens 2..n+1 as targets.
  3. Compute the cross-entropy between the model's predictions and the targets.
  4. Backpropagate and update the weights.

Why length context + 1: with only `context` tokens there would be context - 1 targets, so the
model's last position would never receive a training signal and its activations would be meaningless.

Deviation from the paper: the paper trains with plain SGD for a million steps. This uses Adam with
a cosine-decaying learning rate, which reaches the same place in a few thousand steps.
"""

import argparse
import os

import numpy as np
import torch
import torch.nn.functional as F

from data_generating_processes.z1r import possible_sequences, sample_batch, make_z1r, optimal_loss, N_TOKENS
from model import build_model, get_activations, hook_for_layer, save_model, N_LAYERS

class ExactEvaluator:
    """
    Expected next-token loss of a model under the true process, with no sampling noise.

    The process has few possible sequences, so all of them are fed through the model and each is
    weighted by its probability. normalised_loss = model loss / optimal loss (1 = perfect).
    """

    def __init__(self, T, context_length, optimal_loss):
        sequences, probs, _, _ = possible_sequences(T, context_length + 1)
        self.sequences = sequences
        self.probs = probs
        self.optimal_loss = optimal_loss

    def loss(self, model):
        sequences = torch.as_tensor(self.sequences, device=model.cfg.device)
        inputs = sequences[:, :-1]                # tokens 1..n
        targets = sequences[:, 1:]                # tokens 2..n+1
        with torch.no_grad():                     # no gradients needed for evaluation
            logits = model(inputs)                # shape (n_sequences, n, vocabulary)
        log_probs = F.log_softmax(logits, dim=-1)
        # Pick out the log-probability the model gave to the token that actually came next.
        target_log_probs = log_probs.gather(dim=-1, index=targets[..., None]).squeeze(-1)
        loss_per_sequence = -target_log_probs.mean(dim=1).cpu().numpy()
        return float((self.probs * loss_per_sequence).sum())

    def normalised_loss(self, model):
        return self.loss(model) / self.optimal_loss


def train(model, T, rng, evaluator, n_steps=3000, batch_size=64, learning_rate=1e-3, log_every=250, verbose=True):
    """
    Train `model` in place on fresh samples from T.

    Returns history: dict with lists "step" and "normalised_loss" (exact, measured every log_every steps).
    """
    n_tokens = T.shape[0]
    sequence_length = model.cfg.n_ctx + 1
    device = model.cfg.device

    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    # Shrink the learning rate smoothly from lr to lr/100 over training. Smaller steps late in
    # training let the model settle close to the optimum instead of bouncing around it.
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=n_steps, eta_min=learning_rate * 0.01)

    history = {"step": [], "normalised_loss": []}

    for step in range(1, n_steps + 1):
        batch = torch.as_tensor(sample_batch(T, batch_size, sequence_length, rng), device=device)   # 1. fresh data
        inputs = batch[:, :-1]                                                                      # 2. inputs and targets
        targets = batch[:, 1:]
        logits = model(inputs)                                                                      # 3. loss
        loss = F.cross_entropy(logits.reshape(-1, n_tokens), targets.reshape(-1))
        optimizer.zero_grad()                                                                       # 4. update
        loss.backward()
        optimizer.step()
        scheduler.step()

        if step % log_every == 0 or step == 1 or step == n_steps:
            normalised = evaluator.normalised_loss(model)
            history["step"].append(step)
            history["normalised_loss"].append(normalised)
            if verbose:
                print(f"  step {step:>5}   normalised loss {normalised:.4f}")

    model.eval()
    return history

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train a transformer on Z1R and save its residual stream.")
    parser.add_argument("--d_model", type=int, default=64, help="residual stream width (same for every layer)")
    parser.add_argument("--seed", type=int, default=0, help="seed for training data and initial weights")
    parser.add_argument("--steps", type=int, default=3000, help="number of training steps")
    parser.add_argument("--tokens", default="data/z1r/z1r_tokens_len10.npy", help="token sequences to record activations for")
    args = parser.parse_args()

    CONTEXT_LENGTH = 10
    T = make_z1r()
    evaluator = ExactEvaluator(T, CONTEXT_LENGTH, optimal_loss(T, CONTEXT_LENGTH))

    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    model = build_model(args.d_model, N_TOKENS, n_ctx=CONTEXT_LENGTH, seed=args.seed)
    history = train(model, T, rng, evaluator, n_steps=args.steps)

    # This saves the model. This is so that activations can be recorded again later, 
    # for example from a different set of sequences, without retraining.
    os.makedirs("runs", exist_ok=True)
    save_model(model, f"runs/z1r_d{args.d_model}_seed{args.seed}_steps{args.steps}.pt")

    tokens = np.load(args.tokens)
    if tokens.shape[1] != model.cfg.n_ctx:
        raise ValueError(f"Sequences have length {tokens.shape[1]}, but the model reads {model.cfg.n_ctx} tokens")

    for layer in range(N_LAYERS + 1):          # 0, 1, 2, 3, 4
        X = get_activations(model, tokens, hook_name=hook_for_layer(layer))
        path = f"data/z1r/z1r_X_len10_d{args.d_model}_seed{args.seed}_steps{args.steps}_layer{layer}.npy"
        np.save(path, X)
        print(f"Saved {path}  shape {X.shape}")