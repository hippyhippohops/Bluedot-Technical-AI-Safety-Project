"""
Three-way split of a trained width-3 model's excess loss, and the LayerNorm loophole check.
This is Part A of the research plan: Definition 2, steps 5 and 6 of the procedure, and decision rules D1 and D2.

    excess loss  =  limit  +  (curve - limit)  +  (excess loss - curve)

  limit                   the best any width-3 head allows (from readout_limit.py)
  curve - limit           the model's own head has a worse curve than the best one
  excess loss - curve     the earlier layers place prefixes badly on the model's curve

Train the width-3 models and run readout_limit.py first:

    python3 train.py --process mess3 --d_model 3 --seed 0 --steps 20000
    python3 readout_limit.py
    python3 three_way_split.py --seeds 0 1 2
"""

import argparse

import numpy as np
import torch

from data_generating_processes.mess3 import distinct_prefixes, make_mess3, optimal_loss
from model import final_hook_name, load_model
from readout_limit import PLANE, circle_points, excess_loss_and_gradient, kl_to_nearest


def predictions_and_activations(model, prefixes, batch_size=8192):
    """
    Feed every distinct prefix through the model.

    prefixes : list of int arrays, one per prefix length (from distinct_prefixes)
    Returns
      log_q       : (n_prefixes, n_tokens)   the model's next-token log-probabilities after each prefix
      activations : (n_prefixes, d_model)    the final residual stream at the last token of each prefix
    """
    hook_name = final_hook_name(model)
    log_q, activations = [], []
    for sequences in prefixes:
        for start in range(0, len(sequences), batch_size):
            tokens = torch.as_tensor(sequences[start:start + batch_size], device=model.cfg.device)
            with torch.no_grad():
                logits, cache = model.run_with_cache(tokens, names_filter=hook_name)
            # Only the last position is kept: it is the prediction made after the whole prefix.
            log_q.append(torch.log_softmax(logits[:, -1].double(), dim=-1).cpu().numpy())
            activations.append(cache[hook_name][:, -1].cpu().numpy().astype(np.float64))
    return np.concatenate(log_q), np.concatenate(activations)


def model_curve_logits(model, n_thetas, radius=100.0):
    """
    The curve of logits that the model's own head can produce (step 5).

    Points on a circle in the mean-zero plane of the residual stream are fed through the model's final
    LayerNorm and unembedding. The radius is much larger than sqrt(eps), so the LayerNorm acts as an ideal one.
    Returns logits of shape (n_thetas, 3).
    """
    x, y = circle_points(n_thetas)
    residual = radius * (x[:, None] * PLANE[0] + y[:, None] * PLANE[1])          # (n_thetas, 3)
    residual = torch.as_tensor(residual, dtype=torch.float32, device=model.cfg.device)
    with torch.no_grad():
        logits = model.unembed(model.ln_final(residual[None]))[0]                 # [None] adds the batch dimension
    return logits.cpu().numpy().astype(np.float64)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Split the excess loss of trained width-3 Mess3 models into three parts.")
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2], help="seeds of the trained models")
    parser.add_argument("--steps", type=int, default=20000, help="training steps of the trained models")
    parser.add_argument("--n_thetas", type=int, default=2000, help="number of grid values of theta on each curve")
    args = parser.parse_args()

    CONTEXT_LENGTH = 10
    D_MODEL = 3
    T = make_mess3()
    H_star = optimal_loss(T, CONTEXT_LENGTH)
    prefixes, weights, _, p_star = distinct_prefixes(T, CONTEXT_LENGTH)

    # The limit: the excess loss of the best curve found by readout_limit.py.
    x, y = circle_points(args.n_thetas)
    epsilon_3, _ = excess_loss_and_gradient(np.load("results/mess3_best_curve.npy"), p_star, weights, x, y)
    print(f"Optimal loss {H_star:.5f} nats.  Limit: {epsilon_3:.6f} nats = {100 * epsilon_3 / H_star:.3f}% of the optimal loss\n")

    rows = []
    print(f"{'seed':<6}{'excess loss':<14}{'% of optimal':<14}{'limit':<12}{'curve':<12}{'placement':<12}{'smallest s(a)':<14}")
    for seed in args.seeds:
        model = load_model(f"runs/mess3_d{D_MODEL}_seed{seed}_steps{args.steps}.pt")
        log_q, activations = predictions_and_activations(model, prefixes)

        # Excess loss of the model: sum over prefixes of weight * KL(p_star || q).
        epsilon = float(weights @ (p_star * (np.log(p_star) - log_q)).sum(axis=1))

        # Excess loss if every prefix sat at its best point on the model's own curve.
        kl, _ = kl_to_nearest(p_star, model_curve_logits(model, args.n_thetas))
        epsilon_curve = float(weights @ kl)

        # Step 6, the loophole check: the smallest standard deviation of the coordinates of the final residual stream.
        smallest_std = activations.std(axis=1).min()

        curve_term = epsilon_curve - epsilon_3
        placement_term = epsilon - epsilon_curve
        rows.append([seed, epsilon, epsilon_3, curve_term, placement_term, smallest_std])
        print(f"{seed:<6}{epsilon:<14.6f}{100 * epsilon / H_star:<14.3f}{epsilon_3:<12.6f}{curve_term:<12.6f}{placement_term:<12.6f}{smallest_std:<14.4f}")

    rows = np.array(rows)
    epsilons, curve_terms, placement_terms, smallest_stds = rows[:, 1], rows[:, 3], rows[:, 4], rows[:, 5]

    # Step 6: if s(a) is not much larger than sqrt(eps), the model can reach points inside its curve.
    sqrt_eps = model.cfg.eps ** 0.5
    print(f"\nLoophole check: smallest s(a) over all models is {smallest_stds.min():.4f}, "
          f"{smallest_stds.min() / sqrt_eps:.0f} times sqrt(eps) = {sqrt_eps:.4f}")

    # D1 (validity): no model may beat the limit by more than 1e-5 nats.
    if (epsilons >= epsilon_3 - 1e-5).all():
        print("D1 passed: no model has an excess loss below the limit")
    else:
        print(f"D1 FAILED: seeds {rows[epsilons < epsilon_3 - 1e-5, 0].astype(int)} have an excess loss below the limit")

    # D2 (storage share): rho = median excess loss / limit.
    rho = np.median(epsilons) / epsilon_3
    if rho <= 1.25:
        outcome = "mainly the readout limit"
    elif rho >= 2:
        outcome = "most of it is not the limit"
    else:
        outcome = "mixed"
    print(f"D2: rho = {rho:.2f} for the median seed, {epsilons.min() / epsilon_3:.2f} for the best seed  ->  {outcome}")

    # H3: where does the spread between seeds sit?
    print(f"H3: spread between seeds (largest - smallest): curve term {np.ptp(curve_terms):.6f}, "
          f"placement term {np.ptp(placement_terms):.6f} nats")

    path = "results/mess3_three_way_split.csv"
    np.savetxt(path, rows, delimiter=",", header="seed,excess_loss,limit,curve_term,placement_term,smallest_std", comments="")
    print(f"\nSaved {path}")
