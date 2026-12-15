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

### Working through the claim

Notation used below:

- $d$ is the residual stream width and $a \in \mathbb{R}^d$ is the final residual stream vector.
- $\mathbf{1}$ is the vector of all ones (of whatever length the context needs).
- $W_U$ is the unembedding matrix, written as a $3 \times d$ matrix so that the logits are $z = W_U \mathrm{LN}(a) + b_U$. (TransformerLens stores its transpose, a $d \times 3$ matrix, and computes `LN(a) @ W_U + b_U`. It is the same map.)
- The head is: final LayerNorm, then unembedding, then softmax.

#### Step 1: the mean and standard deviation used by LayerNorm

For $a = (a_1, \dots, a_d)$, LayerNorm uses

```math
\bar a = \frac{1}{d}\sum_{i=1}^{d} a_i,
\qquad
s(a) = \sqrt{\frac{1}{d}\sum_{i=1}^{d}\left(a_i - \bar a\right)^2}.
```

LayerNorm divides by $d$ (the population standard deviation, as in PyTorch and TransformerLens), not by $d - 1$ (the sample standard deviation). Since $\sum_{i}(a_i - \bar a)^2 = \lVert a - \bar a \mathbf{1} \rVert_2^2$,

```math
s(a) = \sqrt{\frac{1}{d}\,\lVert a - \bar a\mathbf{1}\rVert_2^2} = \frac{\lVert a - \bar a\mathbf{1}\rVert_2}{\sqrt{d}}.
```

In the real model the denominator is $\sqrt{s(a)^2 + \epsilon_{\mathrm{LN}}}$ with $\epsilon_{\mathrm{LN}} = 10^{-5}$. The claim sets $\epsilon_{\mathrm{LN}} = 0$ ("ideal LayerNorm"). The loophole check in the procedure tests whether this matters for a trained model.

Define the normalised vector

```math
u = \frac{a - \bar a\mathbf{1}}{s(a)}, \qquad \text{so that} \qquad \mathrm{LN}(a) = \gamma \odot u + \beta .
```

This needs $s(a) \neq 0$, that is, the coordinates of $a$ are not all equal.

#### Step 2: the normalised vector has mean zero

```math
\sum_{i=1}^{d} u_i
= \frac{1}{s(a)} \sum_{i=1}^{d} \left(a_i - \bar a\right)
= \frac{1}{s(a)} \left( \sum_{i=1}^{d} a_i - d\,\bar a \right)
= \frac{1}{s(a)} \left( d\,\bar a - d\,\bar a \right)
= 0 .
```

The third equality uses $\sum_i a_i = d \bar a$, which is the definition of $\bar a$.

#### Step 3: the normalised vector has length $\sqrt{d}$

Using Step 1,

```math
\lVert u \rVert_2
= \frac{\lVert a - \bar a\mathbf{1}\rVert_2}{s(a)}
= \frac{\lVert a - \bar a\mathbf{1}\rVert_2}{\lVert a - \bar a\mathbf{1}\rVert_2 / \sqrt{d}}
= \sqrt{d} .
```

The length of $a - \bar a\mathbf{1}$ cancels, so every $a$ gives the same length.

**Worked example** ($`d = 2`$, $`a = (2, 4)`$):

```math
\bar a = \tfrac{1}{2}(2 + 4) = 3, \qquad
a - \bar a\mathbf{1} = (-1, 1), \qquad
\lVert a - \bar a\mathbf{1}\rVert_2 = \sqrt{2}, \qquad
s(a) = \frac{\sqrt{2}}{\sqrt{2}} = 1 ,
```

```math
u = (-1, 1), \qquad u_1 + u_2 = 0, \qquad \lVert u \rVert_2 = \sqrt{1 + 1} = \sqrt{2} = \sqrt{d} .
```

With the sample standard deviation (dividing by $d - 1$) the same steps would give length $\sqrt{d - 1}$, which is not what LayerNorm does.

**Mean and length are thrown away.** Adding the same number $t$ to every coordinate changes only $\bar a$, and multiplying $a$ by $\lambda > 0$ changes only $s(a)$:

```math
u(a + t\mathbf{1}) = u(a), \qquad u(\lambda a) = u(a) .
```

For example $a = (1, 2, 6)$, $a = (101, 102, 106)$ and $a = (2, 4, 12)$ all give the same $u$.

#### Step 4: why the normalised vector lies on a sphere $S^{d-2}$

Let

```math
H_d = \left\{ v \in \mathbb{R}^d : v_1 + v_2 + \dots + v_d = 0 \right\}
```

be the mean-zero subspace of $\mathbb{R}^d$. It is cut out by one linear equation, so it has dimension $d - 1$: it is a copy of $\mathbb{R}^{d-1}$ sitting inside $\mathbb{R}^d$.

- By Step 2, $u \in H_d$.
- By Step 3, $\lVert u \rVert_2 = \sqrt{d}$.

So $u$ lies on the sphere of radius $\sqrt{d}$ inside the $(d-1)$-dimensional space $H_d$. A sphere inside $\mathbb{R}^{d-1}$ is a $(d-2)$-dimensional surface, written $S^{d-2}$.

| $d$ | $H_d$ | the sphere $S^{d-2}$ of radius $\sqrt{d}$ |
|---|---|---|
| 2 | a line in $\mathbb{R}^2$ | 2 points |
| 3 | a plane in $\mathbb{R}^3$ | a circle, radius $\sqrt{3}$ |
| 4 | a 3-dimensional slice of $\mathbb{R}^4$ | an ordinary sphere $S^2$, radius 2 |

**Every point of the sphere is reached.** Take any $v \in H_d$ with $\lVert v \rVert_2 = \sqrt{d}$ and feed in $a = v$. Then $\bar a = 0$ and $s(a) = \lVert v \rVert_2 / \sqrt{d} = 1$, so $u = v$. So the set of possible $u$ is exactly the sphere, not just part of it.

#### Step 5: the logits are an affine image of the sphere

Write $\gamma \odot u = \mathrm{diag}(\gamma) u$, where $\mathrm{diag}(\gamma)$ is the $d \times d$ matrix with $\gamma$ on its diagonal. Then

```math
z = W_U \mathrm{LN}(a) + b_U
= W_U\left(\mathrm{diag}(\gamma)\, u + \beta\right) + b_U
= \underbrace{W_U \mathrm{diag}(\gamma)}_{A \;(3 \times d)}\, u + \underbrace{W_U \beta + b_U}_{z_0 \;\in\; \mathbb{R}^3} .
```

A map of the form $u \mapsto A u + z_0$ is called **affine** (linear, plus a fixed shift). So the set of reachable logits is an affine image of the sphere.

**Softmax ignores the mean of the logits.** For any number $t$,

```math
\mathrm{softmax}(z + t\mathbf{1})_k
= \frac{e^{z_k + t}}{\sum_{j} e^{z_j + t}}
= \frac{e^{t}\, e^{z_k}}{e^{t} \sum_{j} e^{z_j}}
= \mathrm{softmax}(z)_k .
```

So we may replace $z$ by its mean-zero version

```math
\ell = z - \bar z\mathbf{1} = P z, \qquad P = I - \tfrac{1}{3}\mathbf{1}\mathbf{1}^{\top},
```

without changing the prediction: $\mathrm{softmax}(\ell) = \mathrm{softmax}(z) = q$. The matrix $P$ subtracts the mean, so $\ell$ lies in $H_3$, the plane $\ell_A + \ell_B + \ell_C = 0$ of token space. Putting the steps together,

```math
\ell = P A\, u + P z_0 ,
```

which is again affine in $u$. Note that there are two different "mean-zero" spaces: $H_d$ in the residual stream (where $u$ lives) and $H_3$ in token space (where $\ell$ lives). They have the same dimension only when $d = 3$, by coincidence, because Mess3 has 3 tokens.

#### Step 6: $d = 3$ gives the closed curve $\ell(\theta)$

Here $H_3$ (in the residual stream) is a plane. Pick two perpendicular unit vectors in it, for example

```math
e_1 = \tfrac{1}{\sqrt{2}}(1, -1, 0), \qquad e_2 = \tfrac{1}{\sqrt{6}}(1, 1, -2) .
```

Check: each has coordinates summing to 0, each has length 1, and $e_1 \cdot e_2 = \tfrac{1}{\sqrt{12}}(1 - 1 + 0) = 0$.

Every point on the circle of radius $\sqrt{3}$ in this plane can be written with one angle $\theta$:

```math
u(\theta) = \sqrt{3}\left(\cos\theta\; e_1 + \sin\theta\; e_2\right),
\qquad
\lVert u(\theta) \rVert_2^2 = 3\left(\cos^2\theta + \sin^2\theta\right) = 3 .
```

So each residual vector $a$ gives exactly one angle $\theta$, and $\theta$ is all the head ever sees. Now follow $u(\theta)$ through the head.

Scale and shift (still in the residual stream):

```math
\mathrm{LN}(a) = \gamma \odot u(\theta) + \beta
= \sqrt{3}\cos\theta\,(\gamma \odot e_1) + \sqrt{3}\sin\theta\,(\gamma \odot e_2) + \beta .
```

Unembed (now in token space):

```math
z(\theta) = W_U \mathrm{LN}(a) + b_U
= \cos\theta\;\sqrt{3}\, W_U(\gamma \odot e_1) + \sin\theta\;\sqrt{3}\, W_U(\gamma \odot e_2) + \left(W_U\beta + b_U\right) .
```

Remove the mean (multiply by $P$):

```math
\ell(\theta) = P z(\theta) = m + g\cos\theta + h\sin\theta,
```

```math
m = P\left(W_U \beta + b_U\right), \qquad
g = \sqrt{3}\, P\, W_U(\gamma \odot e_1), \qquad
h = \sqrt{3}\, P\, W_U(\gamma \odot e_2) .
```

Because each is multiplied by $P$, the vectors $m$, $g$ and $h$ all lie in the mean-zero plane of token space. They depend only on the head's weights $(\gamma, \beta, W_U, b_U)$, not on the prefix.

**Why this is an ellipse.** Write $M$ for the $3 \times 2$ matrix whose columns are $g$ and $h$, the map that sends $(c_1, c_2)$ to $c_1 g + c_2 h$. Then

```math
\ell(\theta) - m = M \begin{pmatrix} \cos\theta \\ \sin\theta \end{pmatrix},
```

so the curve is the unit circle sent through the linear map $M$ and then shifted by $m$. A linear map sends a circle to an ellipse (stretched and rotated); if $g$ and $h$ are parallel it is squashed flat into a line segment, and if both are zero it is a single point.

| Step | Formula | Space | Shape as $a$ varies ($d = 3$) |
|---|---|---|---|
| Final residual stream | $a$ | $\mathbb{R}^3$ (residual stream) | anything |
| Normalise | $u = (a - \bar a\mathbf{1})/s(a)$ | plane $H_3$ of the residual stream | circle, radius $\sqrt{3}$ |
| Scale and shift | $\mathrm{LN}(a) = \gamma \odot u + \beta$ | $\mathbb{R}^3$ (residual stream) | ellipse |
| Unembed | $z = W_U \mathrm{LN}(a) + b_U$ | $\mathbb{R}^3$ (token space, one logit per token) | ellipse |
| Remove the mean | $\ell = z - \bar z\mathbf{1}$ | mean-zero plane of token space | ellipse $\ell(\theta)$ |
| Softmax | $q = \mathrm{softmax}(\ell)$ | probability triangle | closed loop |

#### Step 7: why the ellipse is described by 5 numbers

$\cos\theta$ and $\sin\theta$ are not parameters: $\theta$ is the position on the curve, and each prefix gets its own $\theta$. The head is described by $m$, $g$ and $h$. Each is a vector in a 2-dimensional plane, so each takes 2 numbers: **6 numbers** in total. One of them is redundant.

Replace $\theta$ by $\theta + \varphi$ for a fixed angle $\varphi$. Using

```math
\cos(\theta + \varphi) = \cos\theta\cos\varphi - \sin\theta\sin\varphi,
\qquad
\sin(\theta + \varphi) = \sin\theta\cos\varphi + \cos\theta\sin\varphi,
```

we get

```math
\begin{aligned}
m + g\cos(\theta + \varphi) + h\sin(\theta + \varphi)
&= m + g\cos\theta\cos\varphi - g\sin\theta\sin\varphi + h\sin\theta\cos\varphi + h\cos\theta\sin\varphi \\
&= m + \left(g\cos\varphi + h\sin\varphi\right)\cos\theta + \left(-g\sin\varphi + h\cos\varphi\right)\sin\theta \\
&= m + g'\cos\theta + h'\sin\theta,
\end{aligned}
```

with

```math
g' = g\cos\varphi + h\sin\varphi, \qquad h' = -g\sin\varphi + h\cos\varphi .
```

As $\theta$ runs over all angles, so does $\theta + \varphi$. So $(m, g, h)$ and $(m, g', h')$ trace out exactly the same set of points: we have only moved the place where $\theta = 0$ sits. A whole one-parameter family of $(g, h)$ pairs (one for each $\varphi$) gives the same ellipse, which leaves $6 - 1 = 5$ numbers that describe its shape.

Check against the usual description of an ellipse in the plane: centre (2 numbers) + two axis lengths (2 numbers) + rotation angle (1 number) = 5.

#### Step 8: $d \ge 4$ gives a filled ellipse

Take $d = 4$ first. By Step 4, $u$ lies on a sphere $S^2$ of radius 2 inside the 3-dimensional slice $H_4$ of $\mathbb{R}^4$.

| Step | Formula | Space | Shape as $a$ varies ($d = 4$) |
|---|---|---|---|
| Final residual stream | $a$ | $\mathbb{R}^4$ (residual stream) | anything |
| Normalise | $u = (a - \bar a\mathbf{1})/s(a)$ | 3-dimensional slice $H_4$ of $\mathbb{R}^4$ | sphere $S^2$, radius 2 |
| Scale and shift | $\mathrm{LN}(a) = \gamma \odot u + \beta$ | $\mathbb{R}^4$ (residual stream) | ellipsoid surface (hollow) |
| Unembed | $z = W_U \mathrm{LN}(a) + b_U$ | $\mathbb{R}^3$ (token space) | ellipsoid surface (hollow) |
| Remove the mean | $\ell = z - \bar z\mathbf{1}$ | mean-zero plane of token space | **filled** ellipse |
| Softmax | $q = \mathrm{softmax}(\ell)$ | probability triangle | filled region |

The filling-in happens when the mean is removed: a hollow shell in $\mathbb{R}^3$ is squashed flat onto a plane, like the shadow of a hollow ball, which is a solid disc. The squashed direction, $\mathbf{1} = (1, 1, 1)$, is exactly the direction softmax ignores.

**Proof that the image is filled.** By Step 5, $\ell = L u + m$ with $L = P A$ restricted to $H_d$, a linear map from the $(d-1)$-dimensional space $H_d$ to the 2-dimensional mean-zero plane of token space. Let

```math
S = \left\{ u \in H_d : \lVert u \rVert_2 = \sqrt{d} \right\} \;(\text{the sphere}), \qquad
B = \left\{ u \in H_d : \lVert u \rVert_2 \le \sqrt{d} \right\} \;(\text{the solid ball}).
```

Assume $L$ has rank 2, i.e. it reaches the whole plane (a non-degenerate head; a trained head could be degenerate, but the best possible head need not be). A linear map onto the plane sends the solid ball $B$ to a filled ellipse $L(B)$. We show the sphere alone already gives the whole filled ellipse: $L(S) = L(B)$.

1. $L(S) \subseteq L(B)$, because $S \subseteq B$.
2. For the other direction, take any point $y \in L(B)$, so $y = L v$ for some $v \in B$, i.e. $\lVert v \rVert_2 \le \sqrt{d}$.
3. By rank-nullity, the kernel of $L$ has dimension $(d - 1) - 2 = d - 3$. For $d \ge 4$ this is at least 1, so there is a vector $k \neq 0$ in $H_d$ with $L k = 0$.
4. Every point on the line $v + t k$ maps to the same point: $L(v + t k) = L v + t L k = y$.
5. Let $f(t) = \lVert v + t k \rVert_2^2$. It is continuous, $f(0) = \lVert v \rVert_2^2 \le d$, and $f(t) \to \infty$ as $t \to \infty$ because $k \neq 0$.
6. By the intermediate value theorem there is a $t^{\ast} \ge 0$ with $f(t^{\ast}) = d$. So $v + t^{\ast} k \in S$, and it maps to $y$.

So $y \in L(S)$, and the reachable logits are the filled ellipse $m + L(B)$.

For $d = 3$ the same argument fails at step 3: $H_3$ is 2-dimensional, so a rank-2 map $L$ has only the zero vector in its kernel and there is no line to slide along. The circle stays a loop.

#### Step 9: why every optimal probability is at least $b$

**Mess3.** With $x = 0.05$, $\alpha = 0.85$, $\beta_{\mathrm{M}} = (1 - \alpha)/2 = 0.075$ and $y = 1 - 2x = 0.9$ (writing $\beta_{\mathrm{M}}$ to avoid a clash with the LayerNorm shift $\beta$),

```math
T^{(k)}_{ij}
= \Pr(\text{emit token } k \text{ and move to state } j \mid \text{state } i)
= \underbrace{\left(y \text{ if } i = j, \text{ else } x\right)}_{\text{move from } i \text{ to } j}
\cdot
\underbrace{\left(\alpha \text{ if } j = k, \text{ else } \beta_{\mathrm{M}}\right)}_{\text{state } j \text{ emits token } k} .
```

In words: the hidden state stays put with probability 0.9 or jumps to each of the other two states with probability 0.05, and the new state emits its own token with probability 0.85 and each other token with probability 0.075.

**The matrix $N$.** $N_{ik} = \Pr(\text{next token } k \mid \text{state } i) = \sum_{j} T^{(k)}_{ij}$ (sum over the state you move to). There are two cases.

Own token, $k = i$: either stay in $i$ and emit its own token, or move to one of the two other states and emit a token that is not theirs:

```math
N_{ii} = y\alpha + 2x\beta_{\mathrm{M}} = 0.9 \times 0.85 + 2 \times 0.05 \times 0.075 = 0.765 + 0.0075 = 0.7725 .
```

Another token, $k \neq i$: stay in $i$ and emit $k$ (not $i$'s own); or move to $k$ and emit its own token; or move to the third state and emit $k$ (not its own):

```math
N_{ik} = y\beta_{\mathrm{M}} + x\alpha + x\beta_{\mathrm{M}} = 0.0675 + 0.0425 + 0.00375 = 0.11375 .
```

So every off-diagonal entry is $b = 0.11375$ and every diagonal entry is $0.7725 = c + b$:

```math
N = c\, I + b\, \mathbf{1}\mathbf{1}^{\top}, \qquad c = 0.7725 - 0.11375 = 0.65875, \qquad b = 0.11375 .
```

In general,

```math
c = N_{ii} - N_{ik}
= \left(y\alpha + 2x\beta_{\mathrm{M}}\right) - \left(y\beta_{\mathrm{M}} + x\alpha + x\beta_{\mathrm{M}}\right)
= y(\alpha - \beta_{\mathrm{M}}) - x(\alpha - \beta_{\mathrm{M}})
= (y - x)(\alpha - \beta_{\mathrm{M}})
= (1 - 3x)\left(\alpha - \tfrac{1 - \alpha}{2}\right).
```

Each row of $N$ sums to 1 (some token always comes next): $(c + b) + 2b = c + 3b = 1$, so $b = (1 - c)/3$. Check: $0.7725 + 2 \times 0.11375 = 1$.

**The optimal prediction.** With the belief $\eta$ as a row vector (entries $\ge 0$, summing to 1), $p^{\ast} = \eta N$. Since $\eta \mathbf{1} = 1$,

```math
p^{\ast} = \eta\left(c\, I + b\, \mathbf{1}\mathbf{1}^{\top}\right) = c\,\eta + b\,(\eta\mathbf{1})\,\mathbf{1}^{\top} = c\,\eta + b\,\mathbf{1}^{\top},
\qquad
p^{\ast}_k = c\,\eta_k + b .
```

Because $0 \le \eta_k \le 1$,

```math
b \;\le\; p^{\ast}_k \;\le\; c + b, \qquad \text{that is,} \qquad 0.11375 \le p^{\ast}_k \le 0.7725 .
```

Whatever the belief, every token has at least an 11.4% chance of coming next. Over all 88,572 prefixes of length 1 to 10 the smallest optimal probability is 0.117, which agrees.

#### Step 10: bounded logits, so every optimal prediction is reachable

The mean-zero logits of a prediction $p$ (with all $p_k > 0$) are

```math
\ell^{\ast} = \log p - \overline{\log p}\;\mathbf{1},
\qquad \overline{\log p} = \tfrac{1}{3}\left(\log p_A + \log p_B + \log p_C\right),
```

since $\mathrm{softmax}(\log p) = p$ and Step 5 lets us remove the mean. By Step 9, each $\log p^{\ast}_k$ lies in $[\log b, \log(c + b)]$, and so does their average. Two numbers in the same interval differ by at most its length, so

```math
\left| \ell^{\ast}_k \right| \le \log(c + b) - \log b = \log\frac{c + b}{b} = \log\frac{0.7725}{0.11375} \approx \log 6.79 \approx 1.92 .
```

So all optimal mean-zero logits lie in a bounded region: within distance $R = \sqrt{3} \times 1.92 \approx 3.32$ of the origin.

**Reachable.** By Step 8, the reachable logits form the filled ellipse $m + L(B)$. Multiplying $\gamma$ (or $W_U$) by $\lambda > 0$ multiplies $L$ by $\lambda$, so the ellipse can be made as large as we like. Choose $m = 0$ and $\lambda$ large enough that the ellipse contains the disc of radius $R$. Then every optimal $\ell^{\ast}$ is reachable, so every optimal prediction $p^{\ast} = \mathrm{softmax}(\ell^{\ast})$ can be produced exactly, provided the earlier layers put each prefix at the right point. That is why $\varepsilon^{\ast}_d = 0$ for $d \ge 4$.

Boundedness matters: if some optimal probability could get arbitrarily close to 0, its logit would go to $-\infty$, and no finite ellipse could contain it.

For $d = 3$, by contrast, the head can only reach the loop $\ell(\theta)$, while the 88,572 optimal predictions are spread over a 2-dimensional region. Whether a single loop can pass close to all of them is exactly what $\varepsilon^{\ast}_3$ measures.

#### Step 11: $d = 2$ gives two points

$H_2$ is the line of vectors $(v, -v)$ with $v \in \mathbb{R}$. By Steps 2 and 3, $u = (v, -v)$ with $2v^2 = 2$, so $v = \pm 1$:

```math
u \in \left\{ (1, -1),\; (-1, 1) \right\} .
```

Which one you get depends only on whether $a_1 > a_2$ or $a_1 < a_2$ (for example $a = (2, 4)$ gives $u = (-1, 1)$, as in the worked example). So $\mathrm{LN}(a)$ takes only two values, $\gamma \odot (1, -1) + \beta$ and $\gamma \odot (-1, 1) + \beta$, and so do the logits and the predictions. A width-2 head can output only two different predictions.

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

Then $`\varepsilon^{\ast}_3 \le \varepsilon_{\text{curve}} \le \varepsilon`$, and

```math
\varepsilon = \underbrace{\varepsilon^{\ast}_3}_{\text{limit (storage)}} + \underbrace{\left(\varepsilon_{\text{curve}} - \varepsilon^{\ast}_3\right)}_{\text{head has a worse curve}} + \underbrace{\left(\varepsilon - \varepsilon_{\text{curve}}\right)}_{\text{prefixes placed badly on the curve}}
```

The first term is a hard limit. The second is an optimisation failure of the head. The third mixes limits on what the narrow layers can compute with optimisation; this plan cannot separate those two (see the stretch goals).

### Part A: results

All numbers below come from `readout_limit.py`, `three_way_split.py` and `part_a_figures.py`. Every launched seed is reported.

**Setup.** Mess3 with $`(x, \alpha) = (0.05, 0.85)`$, context 10. Optimal loss $`H^{\ast}`$ = 0.80251 nats over 88,572 distinct prefixes. Each model: 4 layers, 1 attention head of width 8, MLP width 256, Adam with a cosine learning rate from $`10^{-3}`$ to $`10^{-5}`$, batch 64, 20,000 steps.

#### The readout-limited optimum (R1)

| Quantity | Value |
|---|---|
| $`\varepsilon^{\ast}_3`$ (nats) | 0.008395 |
| $`\varepsilon^{\ast}_3`$ as % of $`H^{\ast}`$ | 1.046% |
| Random starts that reached the best value | 17 out of 20 |
| Check (a): change when the $`\theta`$ grid is doubled | 0.001% |
| Check (b): filled ellipse ($`d \ge 4`$ family) | 1.60e-05 nats |
| Check (c): single point vs best constant prediction | 0.296101 vs 0.296101 nats |

#### Excess loss against width (R2, F1)

![F1: excess loss against width](results/mess3_F1_excess_loss_by_width.png)

*F1. Each grey dot is one trained model; the black line joins the medians over seeds. The short orange line over width 3 is the limit $`\varepsilon^{\ast}_3`$. For widths 4 and above the limit is 0, which cannot be drawn on a log scale.* The excess loss of every model is in [`results/mess3_excess_loss_by_width.csv`](results/mess3_excess_loss_by_width.csv).

| Width | Seeds | Excess loss (% of $`H^{\ast}`$), lowest to highest |
|---|---|---|
| 2 | 3 | 36.897, 36.897, 36.897 |
| 3 | 10 | 2.139 to 10.710 (median 2.96) |
| 4 | 3 | 0.243, 0.355, 0.558 |
| 6 | 3 | 0.031, 0.031, 0.040 |
| 8 | 3 | 0.026, 0.029, 0.032 |
| 64 | 3 | 0.017, 0.020, 0.020 |

- **Validation gate:** every width-64 model is within 0.1% of the optimal loss (largest 0.020%).
- **Width 4:** all three models are below the width-3 limit of 1.046%.
- **Width 2:** all three models have excess loss 0.296101 nats, exactly the loss of the best constant prediction (code check (c)). They output the same prediction after every prefix.

#### Three-way split at width 3 (R3, R4, F2)

![F2: three-way split of the excess loss at width 3](results/mess3_F2_three_way_split.png)

*F2. One bar per width-3 seed: the limit (blue), the extra loss because the model's head has a worse curve than the best one (orange), and the extra loss because the earlier layers place prefixes badly on the model's own curve (green).*

| Seed | Excess loss (nats) | % of $`H^{\ast}`$ | Limit | Curve term | Placement term | Smallest $`s(a)`$ |
|---|---|---|---|---|---|---|
| 0 | 0.018230 | 2.272 | 0.008395 | 0.000140 | 0.009695 | 0.3145 |
| 1 | 0.019632 | 2.446 | 0.008395 | 0.000176 | 0.011061 | 0.0647 |
| 2 | 0.017165 | 2.139 | 0.008395 | 0.000090 | 0.008680 | 0.5395 |
| 3 | 0.018367 | 2.289 | 0.008395 | 0.000145 | 0.009827 | 0.0502 |
| 4 | 0.021996 | 2.741 | 0.008395 | 0.000383 | 0.013218 | 0.4979 |
| 5 | 0.031030 | 3.867 | 0.008395 | 0.006255 | 0.016380 | 1.6932 |
| 6 | 0.025533 | 3.182 | 0.008395 | 0.005220 | 0.011918 | 1.2373 |
| 7 | 0.085948 | 10.710 | 0.008395 | 0.021457 | 0.056096 | 1.4801 |
| 8 | 0.027862 | 3.472 | 0.008395 | 0.005809 | 0.013657 | 2.8076 |
| 9 | 0.052377 | 6.527 | 0.008395 | 0.006325 | 0.037657 | 0.3280 |

The numbers are in [`results/mess3_three_way_split.csv`](results/mess3_three_way_split.csv).

- **Loophole check (R5):** smallest $`s(a)`$ over all width-3 models = 0.0502, which is 16 times $`\sqrt{\epsilon_{\mathrm{LN}}}`$ = 0.0032. At that size $`\epsilon_{\mathrm{LN}}`$ changes the normalised vector by about 0.2%.
- **D1 (validity):** passed. No model has an excess loss below the limit.
- **D2 (storage share):** $`\rho`$ = 2.83 for the median seed and 2.04 for the best seed, so by the registered rule most of the width-3 excess loss is not the limit.
- **H3:** the spread between seeds (largest minus smallest) is 0.021367 nats in the curve term and 0.047416 nats in the placement term.
- **Two groups of seeds:** seeds 0–4 have a curve term below 0.0004 nats and excess loss 2.1–2.7%; seeds 5–9 have a curve term of 0.005–0.021 nats and excess loss 3.2–10.7%.
- **Reproducibility:** seed 5 was trained a second time and gave the same excess loss (3.87%). The model files and the numbers above are from the first run.

#### The curves (F3)

![F3: optimal predictions with the best width-3 curve and a trained model's curve](results/mess3_F3_curves.png)

*F3. Grey: the optimal prediction after each of the 88,572 prefixes, drawn in the triangle of predictions over the tokens A, B and C. Black: the best curve any width-3 head can produce. Dashed: the curve of the trained width-3 model with the median excess loss (seed 6). A width-3 model can only output predictions on its own curve.*

#### What this means

A width-3 head allows much better than trained models reach. The split says whether the head or the placement is at fault.


## Acknowledgements
This project builds on Kyle J. Wright's
[squeezing-belief-geometries](https://github.com/KyleJWright/squeezing-belief-geometries)
(commit `fb1ea80`, MIT License), which replicates Shai et al. (2024),
[arXiv:2405.15943](https://arxiv.org/abs/2405.15943).