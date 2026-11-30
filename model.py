"""
This script builds the transformer built with TransformerLens, and helpers to read its residual stream.

The architecture is as in Shai et al. (2024), appendix A.6: 
(i) layers: 4
(ii) Attention head per layer, head size: 1, 8
(iii) MLP width: 256, ReLU, LayerNorm 
(iv) Context length: 10
(v) Vocabulary size: 2 for Z1R
(vi) Residual-stream width: d_model

TransformerLens is pinned to 3.9.0 in requirements.txt: version 4 removed HookedTransformer.

Hook names follow the pattern
    blocks.0.hook_resid_pre    the residual stream entering block 0 (token + position embeddings)
    blocks.L.hook_resid_post   the residual stream after block L
"""

import warnings

import numpy as np
import torch
from transformer_lens import HookedTransformer, HookedTransformerConfig


N_LAYERS = 4


def build_model(d_model, d_vocab, n_ctx=10, seed=0, device="cpu"):
    """Create an untrained transformer with the paper's architecture and the given residual width."""
    config = HookedTransformerConfig(
        n_layers=N_LAYERS,          # number of transformer blocks
        d_model=d_model,            # residual stream width: the number varied in the width test
        n_heads=1,                  # attention heads per block
        d_head=8,                   # width of each attention head
        d_mlp=256,                  # hidden width of the MLP in each block
        n_ctx=n_ctx,                # maximum number of input tokens
        d_vocab=d_vocab,            # vocabulary size: 2 for Z1R
        act_fn="relu",              # MLP nonlinearity
        normalization_type="LN",    # LayerNorm
        seed=seed,
        device=device,
    )
    # TransformerLens 3.x warns on every build that HookedTransformer goes away in 4.0.
    # That is why it is pinned; the warning is hidden to keep the output readable.
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="HookedTransformer is deprecated", category=DeprecationWarning)
        return HookedTransformer(config)


def final_hook_name(model):
    """The residual stream after the last block, before the final LayerNorm."""
    return f"blocks.{model.cfg.n_layers - 1}.hook_resid_post"

def hook_for_layer(layer):
    """0 = the embeddings (entering block 0); k = the residual stream after block k-1."""
    if layer == 0:
        return "blocks.0.hook_resid_pre"
    return f"blocks.{layer - 1}.hook_resid_post"

def get_activations(model, sequences, hook_name=None):
    """Residual-stream activations for a batch of sequences: array (n_sequences, positions, d_model)."""
    hook_name = hook_name or final_hook_name(model)
    tokens = torch.as_tensor(sequences, device=model.cfg.device)
    with torch.no_grad():
        _, cache = model.run_with_cache(tokens, names_filter=hook_name)
    return cache[hook_name].cpu().numpy().astype(np.float64)


def save_model(model, path):
    """Save the weights and the config, so the model can be analysed later without retraining."""
    torch.save({"config": model.cfg.to_dict(), "state_dict": model.state_dict()}, path)


def load_model(path, device="cpu"):
    checkpoint = torch.load(path, map_location=device, weights_only=False)
    config = checkpoint["config"]
    model = build_model(config["d_model"], config["d_vocab"], n_ctx=config["n_ctx"],
                        seed=config.get("seed") or 0, device=device)
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()
    return model

if __name__ == "__main__":
    model = build_model(d_model=64, d_vocab=2)
    n_parameters = sum(p.numel() for p in model.parameters())
    print(f"{n_parameters:,} parameters")
