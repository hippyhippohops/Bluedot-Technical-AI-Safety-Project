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

## Part A: The best a width-3 head allows

**Claim (shape of the reachable predictions — still to be verified).**
With an ideal LayerNorm (its small constant $\epsilon_{\mathrm{LN}}$ set to 0),

```math
\mathrm{LN}(a) = \gamma \odot \frac{a - \bar a\,\mathbf{1}}{s(a)} + \beta,
```

where $\bar a$ is the mean and $s(a)$ the standard deviation of the coordinates of $a$. The normalised vector has mean zero and length $\sqrt{d}$, so it lies on a sphere $S^{d-2}$. The logits are therefore an affine image of that sphere.

- $d = 3$: the sphere is a circle. After removing the mean of the logits (which softmax ignores), the reachable logits form a closed curve $\ell(\theta) = m + g\cos\theta + h\sin\theta$, with $m, g, h$ in the 2-dimensional plane of mean-zero vectors. That is an ellipse described by 5 numbers.
- $d \ge 4$: a linear image of $S^{d-2}$ in the plane is a *filled* ellipse. Mess3's optimal logits are bounded (every optimal probability is at least $b$), so all of them are reachable.
- $d = 2$: the sphere is two points, so the head can output only two different predictions.

**Definition (readout-limited optimum).**

```math
\varepsilon^{\ast}_3 = \min_{m,\,g,\,h} \sum_{\text{prefix}} w(\text{prefix}) \min_{\theta \in [0, 2\pi)} \mathrm{KL}\left(p^{\ast}_{\text{prefix}} \,\middle\|\, \mathrm{softmax}\big(\ell(\theta)\big)\right)
```

This is the excess loss of an imaginary model whose head has the best possible curve and whose earlier layers place every prefix at its best point on that curve. No width-3 model with an ideal LayerNorm can do better. By the claim above, $\varepsilon^{\ast}_d = 0$ for $d \ge 4$.

**Definition (three-way split of a trained model's excess loss).**
For a trained width-3 model, let $\ell_{\text{model}}(\theta)$ be the curve its own head produces, and

```math
\varepsilon_{\text{curve}} = \sum w \min_\theta \mathrm{KL}\left(p^{\ast} \,\middle\|\, \mathrm{softmax}\big(\ell_{\text{model}}(\theta)\big)\right).
```

Then $\varepsilon^{\ast}_3 \le \varepsilon_{\text{curve}} \le \varepsilon$, and

```math
\varepsilon = \underbrace{\varepsilon^{\ast}_3}_{\text{limit (storage)}} + \underbrace{\left(\varepsilon_{\text{curve}} - \varepsilon^{\ast}_3\right)}_{\text{head has a worse curve}} + \underbrace{\left(\varepsilon - \varepsilon_{\text{curve}}\right)}_{\text{prefixes placed badly on the curve}}
```

The first term is a hard limit. The second is an optimisation failure of the head. The third mixes limits on what the narrow layers can compute with optimisation; this plan cannot separate those two (see the stretch goals).


## Acknowledgements
This project builds on Kyle J. Wright's
[squeezing-belief-geometries](https://github.com/KyleJWright/squeezing-belief-geometries)
(commit `fb1ea80`, MIT License), which replicates Shai et al. (2024),
[arXiv:2405.15943](https://arxiv.org/abs/2405.15943).