## Introduction
Wright ([squeezing-belief-geometries](https://github.com/KyleJWright/squeezing-belief-geometries), 2026) trained a small transformer on the Mess3 process and shrank the residual stream from width 64 down to width 2. A linear probe recovers the belief geometry down to width 4 and fails at width 3. He lists 2 limitations:

1. Storage, computation or optimization? He acknowledges that a failure at width 3 could come from storage, computation or optimisation; the large spread between seeds at width 3 suggests optimisation plays a part. The readout limit explains the threshold but does not exclude the others.

2. Linear probes only. At small widths a belief may still be present but encoded nonlinearly, and a linear probe would miss it. This matters for the link to superposition, which is about features recovered nonlinearly despite interference.

This repository plans to address these 2 limitations. This work relies on the following papers:
- Shai et al. (2024), *Transformers represent belief state geometry in their residual stream*, [arXiv:2405.15943](https://arxiv.org/abs/2405.15943)
- Marzen and Crutchfield (2017), *Nearly Maximally Predictive Features and Their Dimensions*, [arXiv:1702.08565](https://arxiv.org/abs/1702.08565)
- Yang et al. (2017), *Breaking the Softmax Bottleneck: A High-Rank RNN Language Model*, [arXiv:1711.03953](https://arxiv.org/abs/1711.03953)
- Brody, Alon and Yahav (2023), *On the Expressivity Role of LayerNorm in Transformers' Attention*, [arXiv:2305.02582](https://arxiv.org/abs/2305.02582)

## Summary of experiments and results

I propose two linked pieces of work on a single Mess3 process:

1. Compute the theoretically possible lowest loss that any model with a width-3 output head could reach, and split each trained model's excess loss into 3 components:
   1. the mathematical limit
   2. the shape of the head
   3. the placement of inputs
2. Decode the belief through the model's own output head, with no fitted probe, and prove a bound that ties the error of this decode to the excess loss. Compare with the linear probe at every width.


## Acknowledgements
This project builds on Kyle J. Wright's
[squeezing-belief-geometries](https://github.com/KyleJWright/squeezing-belief-geometries)
(commit `fb1ea80`, MIT License), which replicates Shai et al. (2024),
[arXiv:2405.15943](https://arxiv.org/abs/2405.15943).