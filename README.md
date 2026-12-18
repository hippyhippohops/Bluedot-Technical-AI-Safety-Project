# How Much of a Narrow Transformer's Failure Is Forced by Its Readout?

**Aravinth Ravi** 

**[Read the full report (PDF)](report/readout_limit_report.pdf)** · [LaTeX source](report/readout_limit_report.tex)

> [!WARNING]
> **Work in progress (last updated 18 December 2026).** This project is not finished and has not been peer reviewed. It may contain mistakes in the mathematics, the code or the interpretation of the results. If you find an error, please contact the author.

## Abstract

We study in this repository how much of the prediction error of a narrow transformer trained on a hidden Markov process is forced by the geometry of its output head, and how much is due to the layers before it. Recent work has shown that transformers trained on the Mess3 process represent the belief states of the process linearly in their residual stream, and that this representation is lost when the width of the residual stream is reduced from four to three. Whether this failure is caused by storage, computation or optimization has remained open. In the first step, we characterize the set of next-token predictions that a head consisting of a final LayerNorm and an unembedding can produce. For width three this set is a closed curve described by five numbers, while for width four or more it contains every optimal prediction of Mess3. In the second step, we compute the readout-limited optimum, the smallest excess loss that any width-three head allows, by optimizing over all such curves with every prefix placed at its best point. No trained model is needed for this computation. We then split the excess loss of each trained width-three model into three terms: the readout limit, the extra loss of the model's own curve, and the extra loss from placing prefixes badly on that curve. Numerical experiments with 25 trained models show that the readout limit is 1.046% of the optimal loss, that it accounts for about one third of the median width-three excess loss, and that the remaining loss and the large spread between random seeds lie mainly in the placement of prefixes on the curve.

**Keywords:** belief states, hidden Markov models, transformers, residual stream width, LayerNorm, readout limit, interpretability

## 1 Introduction

Let $`\mathcal{S} = \{0, 1, 2\}`$ be the set of hidden states and $`\mathcal{A} = \{A, B, C\}`$ the set of tokens of the Mess3 process [8]. For parameters $`x \in (0, 1/3)`$ and $`\alpha \in (1/3, 1)`$, set $`y = 1 - 2x`$ and $`\beta_{\mathrm{M}} = (1 - \alpha)/2`$. The process is defined by the labelled transition matrices

```math
T^{(k)}_{ij} = \Pr(\text{emit token } k \text{ and move to state } j \mid \text{state } i)
= \bigl(y \text{ if } i = j, \text{ else } x\bigr)\,\bigl(\alpha \text{ if } j = k, \text{ else } \beta_{\mathrm{M}}\bigr) \qquad\qquad (1.1)
```

for $`i, j \in \mathcal{S}`$ and $`k \in \mathcal{A}`$, identified with $`\{0, 1, 2\}`$. An observer who sees the tokens $`s_1, \dots, s_t`$ but not the hidden states holds a belief $`\eta_t`$, the probability distribution over the hidden states given the tokens seen so far. Starting from the stationary distribution $`\eta_0`$, the belief is updated by

```math
\eta_t = \frac{\eta_{t-1} T^{(s_t)}}{\eta_{t-1} T^{(s_t)} \mathbf{1}}, \qquad t = 1, 2, \dots \qquad\qquad (1.2)
```

The beliefs of Mess3 form a fractal subset of the probability triangle [6, 8]. The optimal prediction of the next token after a prefix $`s = (s_1, \dots, s_t)`$ is

```math
p^{\ast}_s = \eta_t N, \qquad N_{ik} = \sum_{j} T^{(k)}_{ij} = \Pr(\text{next token } k \mid \text{state } i). \qquad\qquad (1.3)
```

We consider a transformer with residual stream width $`d`$ that reads contexts of 10 tokens and is trained to predict the next token. At each position the model has seen a prefix $`s`$ of length $`t \in \{1, \dots, 10\}`$ and outputs a prediction $`q_s`$. Its expected loss exceeds the optimal loss $`H^{\ast}`$ by

```math
\varepsilon = \sum_{s} w(s)\, \mathrm{KL}\bigl(p^{\ast}_s \,\big\|\, q_s\bigr), \qquad w(s) = \frac{\Pr(s)}{10} \qquad\qquad (1.4)
```

where the sum runs over the $`3 + 3^2 + \dots + 3^{10} = 88{,}572`$ distinct prefixes and the weights $`w`$ sum to one. We call $`\varepsilon`$ the excess loss. In this repository, we are interested in the following question.

> **Question:** *For a trained transformer of width $`d = 3`$, how much of the excess loss $`\varepsilon`$ is forced by the output head, and where does the remainder come from?*

Shai et al. [8] showed that transformers trained on Mess3 represent the belief $`\eta_t`$ linearly in their residual stream, so that a linear probe [1, 4] recovers the fractal geometry of the beliefs. Wright ([squeezing-belief-geometries](https://github.com/KyleJWright/squeezing-belief-geometries), 2026) [9] reproduced this result and reduced the width of the residual stream from 64 to 2. The linear probe recovers the belief geometry down to width 4 and fails at width 3. Wright lists two limitations of this result.

1. **Storage, computation or optimization.** A failure at width 3 could come from storage (the representation does not fit), from computation (the narrow layers cannot compute it) or from optimization (training does not find it). The large spread between seeds at width 3 suggests that optimization plays a part. A readout argument explains the threshold between widths 3 and 4 but does not exclude the other two causes.
2. **Linear probes only.** At small widths a belief may still be present but encoded nonlinearly, and a linear probe would miss it. This matters for the link to superposition, which concerns features that can be recovered despite interference.

Neither limitation can be resolved by the linear probe or by the excess loss alone. The probe measures what is decodable from the residual stream but not why the rest is missing, and the excess loss does not say where in the model it arises.

The output head of a transformer limits what it can predict. For language models, the rank of the unembedding restricts the set of reachable distributions, which is known as the softmax bottleneck [10]. LayerNorm [2] adds a second, geometric restriction: it removes the mean and the length of the residual vector, so that its output lies on a sphere [3]. For the small vocabularies and widths studied here, these two restrictions together make the set of reachable predictions explicit. To our knowledge, the smallest excess loss that this set allows on Mess3 has not been computed, and the excess loss of trained narrow models has not been split into a part forced by the head and a part caused by the earlier layers.

In this repository, we propose a two-step analysis that requires no fitted probe. In the first step, we show that the predictions reachable by a width-3 head form a closed curve in the space of logits, described by five numbers, while for width 4 or more they contain every optimal prediction of Mess3. In the second step, we compute the readout-limited optimum $`\varepsilon^{\ast}_3`$, the excess loss of an imaginary width-3 model whose head has the best possible curve and whose earlier layers place every prefix at its best point on that curve. This number depends only on the process and is obtained by exact enumeration of the prefixes, without training any model. Comparing it with the excess loss of trained models splits their loss into three terms: the limit itself, the extra loss because a model's head has a worse curve than the best one, and the extra loss because the earlier layers place prefixes badly on the model's own curve. This addresses the first limitation (Part A). The second limitation is addressed by decoding the belief through the model's own head, without a fitted probe (Part B, future work; see Section 4).

The remainder of this README is organized as follows. In Section 2, we characterize the predictions reachable by a narrow head and define the readout-limited optimum and the three-way split. Section 3 states the hypotheses we test, describes the experimental configuration and presents the numerical results. Conclusions are drawn in Section 4, and Section 5 explains how to reproduce the results.

## 2 The predictions a narrow head can reach

In this section, we characterize the set of next-token predictions that the output head of a width-$`d`$ transformer can produce. The head consists of the final LayerNorm, the unembedding and the softmax. For $`a \in \mathbb{R}^d`$, the final residual stream vector at one position, LayerNorm computes

```math
\mathrm{LN}(a) = \gamma \odot \frac{a - \bar a \mathbf{1}}{\sqrt{s(a)^2 + \epsilon_{\mathrm{LN}}}} + \beta, \qquad
\bar a = \frac{1}{d}\sum_{i=1}^{d} a_i, \qquad
s(a) = \Bigl(\frac{1}{d}\sum_{i=1}^{d}(a_i - \bar a)^2\Bigr)^{1/2} \qquad\qquad (2.1)
```

where $`\gamma, \beta \in \mathbb{R}^d`$ are learned and $`\epsilon_{\mathrm{LN}} = 10^{-5}`$ is a small constant. Note that $`s(a)`$ divides by $`d`$, as in PyTorch and TransformerLens, and not by $`d - 1`$. The logits are $`z = W_U \mathrm{LN}(a) + b_U \in \mathbb{R}^3`$, where we write $`W_U`$ as a $`3 \times d`$ matrix (TransformerLens stores its transpose and computes `LN(a) @ W_U + b_U`), and the prediction is $`q = \mathrm{softmax}(z)`$. We say that LayerNorm is *ideal* if $`\epsilon_{\mathrm{LN}} = 0`$. Throughout, $`H_n = \{v \in \mathbb{R}^n : v_1 + \dots + v_n = 0\}`$ denotes the mean-zero subspace of $`\mathbb{R}^n`$, and $`\mathbf{1}`$ denotes the vector of all ones.

Since $`\mathrm{softmax}(z + t\mathbf{1})_k = e^{t} e^{z_k} / (e^{t} \sum_j e^{z_j}) = \mathrm{softmax}(z)_k`$ for every $`t \in \mathbb{R}`$, the prediction depends on $`z`$ only through its mean-zero part

```math
\ell = P z, \qquad P = I - \tfrac{1}{3}\mathbf{1}\mathbf{1}^{\top} \qquad\qquad (2.2)
```

which lies in the plane $`H_3`$ of token space. The next theorem describes the set of mean-zero logits a head can reach.

**Theorem 2.1.** *Assume that LayerNorm is ideal and let $`u = (a - \bar a\mathbf{1})/s(a)`$ for $`a \in \mathbb{R}^d`$ with $`s(a) \neq 0`$. Then $`u \in H_d`$ and $`\lVert u \rVert_2 = \sqrt{d}`$, so $`u`$ lies on a sphere $`S^{d-2}`$ of radius $`\sqrt{d}`$ in $`H_d`$, and every point of this sphere is attained. Consequently, the reachable mean-zero logits form an affine image of $`S^{d-2}`$ in $`H_3`$. In particular:*

1. *for $`d = 3`$, the reachable mean-zero logits form the closed curve* $`\ell(\theta) = m + g\cos\theta + h\sin\theta`$, $`\theta \in [0, 2\pi)`$ **(2.3)**, *with $`m, g, h \in H_3`$ determined by $`(\gamma, \beta, W_U, b_U)`$. This curve is an ellipse, possibly degenerate, and it is described by five numbers;*
2. *for $`d \ge 4`$, if the linear part of the head has rank two on $`H_d`$, the reachable mean-zero logits form a filled ellipse;*
3. *for $`d = 2`$, the head can produce only two different predictions.*

*Proof.* Since $`\sum_i (a_i - \bar a) = \sum_i a_i - d\bar a = 0`$, we have $`u \in H_d`$. Since $`\sum_i (a_i - \bar a)^2 = \lVert a - \bar a\mathbf{1} \rVert_2^2`$, we have $`s(a) = \lVert a - \bar a\mathbf{1} \rVert_2 / \sqrt{d}`$, and therefore

```math
\lVert u \rVert_2 = \frac{\lVert a - \bar a\mathbf{1}\rVert_2}{s(a)} = \frac{\lVert a - \bar a\mathbf{1}\rVert_2}{\lVert a - \bar a\mathbf{1}\rVert_2 / \sqrt{d}} = \sqrt{d}.
```

The set $`H_d`$ is cut out by one linear equation, so it has dimension $`d - 1`$, and the sphere of radius $`\sqrt{d}`$ in it is $`(d-2)`$-dimensional. For any $`v \in H_d`$ with $`\lVert v \rVert_2 = \sqrt{d}`$, the choice $`a = v`$ gives $`\bar a = 0`$ and $`s(a) = 1`$, hence $`u = v`$. Writing $`\gamma \odot u = \mathrm{diag}(\gamma) u`$ and using (2.1) and (2.2), we obtain

```math
\ell = L u + m, \qquad L = P\, W_U \mathrm{diag}(\gamma), \qquad m = P\,(W_U \beta + b_U) \qquad\qquad (2.4)
```

which is affine in $`u`$.

(i) For $`d = 3`$, let $`e_1 = (1, -1, 0)/\sqrt{2}`$ and $`e_2 = (1, 1, -2)/\sqrt{6}`$, an orthonormal basis of $`H_3`$. Every point of the circle is $`u(\theta) = \sqrt{3}(\cos\theta\, e_1 + \sin\theta\, e_2)`$, and (2.4) gives (2.3) with $`g = \sqrt{3}\, L e_1`$ and $`h = \sqrt{3}\, L e_2`$. The curve is the image of the unit circle under the linear map $`(c_1, c_2) \mapsto c_1 g + c_2 h`$, shifted by $`m`$, which is an ellipse. The vectors $`m, g, h \in H_3`$ take six numbers. Replacing $`\theta`$ by $`\theta + \varphi`$ and using the addition formulas for cosine and sine gives

```math
m + g\cos(\theta + \varphi) + h\sin(\theta + \varphi) = m + g'\cos\theta + h'\sin\theta, \qquad
g' = g\cos\varphi + h\sin\varphi, \quad h' = -g\sin\varphi + h\cos\varphi .
```

Since $`\theta + \varphi`$ runs over all angles as $`\theta`$ does, a one-parameter family of pairs $`(g, h)`$ describes the same curve, and five numbers remain. This agrees with the usual description of an ellipse in the plane by its centre (two numbers), its two axis lengths and its rotation angle.

(ii) Let $`d \ge 4`$ and let $`B \subset H_d`$ be the closed ball of radius $`\sqrt{d}`$, so that the sphere is $`S = \partial B`$. Since $`L`$ maps $`H_d`$ onto $`H_3`$, the set $`L(B)`$ is a filled ellipse. Clearly $`L(S) \subseteq L(B)`$. Conversely, let $`y = Lv`$ with $`v \in B`$. By the rank-nullity theorem, the kernel of $`L`$ on $`H_d`$ has dimension $`(d - 1) - 2 = d - 3 \ge 1`$, so there is $`k \neq 0`$ with $`Lk = 0`$. The function $`f(t) = \lVert v + tk \rVert_2^2`$ is continuous with $`f(0) \le d`$ and $`f(t) \to \infty`$ as $`t \to \infty`$, so by the intermediate value theorem $`f(t^{\ast}) = d`$ for some $`t^{\ast} \ge 0`$. Then $`v + t^{\ast}k \in S`$ and $`L(v + t^{\ast}k) = y`$. Hence $`L(S) = L(B)`$.

(iii) For $`d = 2`$, $`H_2`$ is the line of vectors $`(v, -v)`$, and $`\lVert u \rVert_2 = \sqrt{2}`$ gives $`u = (1, -1)`$ or $`u = (-1, 1)`$, so the head produces at most two different logit vectors. ∎

For $`d = 3`$ the argument in (ii) fails, because a rank-two map $`L`$ on the two-dimensional space $`H_3`$ has a trivial kernel, so the circle remains a loop. The filling-in at $`d \ge 4`$ happens when the mean of the logits is removed: the image of the sphere in $`\mathbb{R}^3`$ is a hollow ellipsoid, and projecting it onto the plane $`H_3`$ along the direction $`\mathbf{1}`$, which softmax ignores, gives a solid ellipse, in the same way as the shadow of a hollow ball is a solid disc. Table 1 follows a residual vector through the head.

| Step | Formula | Shape when $`d = 3`$ | Shape when $`d = 4`$ |
|---|---|---|---|
| Final residual stream | $`a \in \mathbb{R}^d`$ | anything | anything |
| Normalize | $`u = (a - \bar a\mathbf{1})/s(a)`$ | circle in $`H_3`$, radius $`\sqrt{3}`$ | sphere $`S^2`$ in $`H_4`$, radius 2 |
| Scale and shift | $`\mathrm{LN}(a) = \gamma \odot u + \beta`$ | ellipse in $`\mathbb{R}^3`$ | ellipsoid surface in $`\mathbb{R}^4`$ |
| Unembed | $`z = W_U \mathrm{LN}(a) + b_U`$ | ellipse in $`\mathbb{R}^3`$ | ellipsoid surface in $`\mathbb{R}^3`$ |
| Remove the mean | $`\ell = P z`$ | ellipse $`\ell(\theta)`$ in $`H_3`$ | filled ellipse in $`H_3`$ |
| Softmax | $`q = \mathrm{softmax}(\ell)`$ | closed loop | filled region |

*Table 1: The image of the head at each step, for widths 3 and 4. The residual stream and token space are different spaces; they have the same dimension at $`d = 3`$ only because Mess3 has three tokens.*

**Remark.** Consider $`d = 2`$ and $`a = (2, 4)`$. Then $`\bar a = 3`$, $`a - \bar a\mathbf{1} = (-1, 1)`$, $`s(a) = \sqrt{2}/\sqrt{2} = 1`$ and $`u = (-1, 1)`$, which has mean zero and length $`\sqrt{2} = \sqrt{d}`$. With the sample standard deviation, dividing by $`d - 1`$, the same steps would give length $`\sqrt{d - 1}`$, which is not what LayerNorm computes. Moreover, $`u(a + t\mathbf{1}) = u(a)`$ and $`u(\lambda a) = u(a)`$ for every $`t \in \mathbb{R}`$ and $`\lambda > 0`$, so $`a = (1, 2, 6)`$, $`(101, 102, 106)`$ and $`(2, 4, 12)`$ give the same $`u`$: the mean and the length of the residual vector are discarded.

The next lemma shows that, for $`d \ge 4`$, the filled ellipse can contain every optimal prediction of Mess3.

**Lemma 2.2.** *The matrix $`N`$ in (1.3) satisfies $`N = c\, I + b\, \mathbf{1}\mathbf{1}^{\top}`$ with*

```math
c = (1 - 3x)\Bigl(\alpha - \frac{1 - \alpha}{2}\Bigr), \qquad b = \frac{1 - c}{3}. \qquad\qquad (2.5)
```

*Consequently, $`b \le p^{\ast}_{s,k} \le c + b`$ for every prefix $`s`$ and token $`k`$, and the mean-zero optimal logits $`\ell^{\ast}_s = \log p^{\ast}_s - \overline{\log p^{\ast}_s}\,\mathbf{1}`$ satisfy $`|\ell^{\ast}_{s,k}| \le \log\bigl((c + b)/b\bigr)`$.*

*Proof.* Summing (1.1) over the next state $`j`$ gives the two cases

```math
N_{ii} = y\alpha + 2x\beta_{\mathrm{M}}, \qquad N_{ik} = y\beta_{\mathrm{M}} + x\alpha + x\beta_{\mathrm{M}} \quad (k \neq i).
```

For the own token, the state either stays and emits its own token, or moves to one of the two other states, which emit a token that is not theirs. For another token, the state either stays and emits $`k`$, moves to $`k`$ and emits its own token, or moves to the third state and emits $`k`$. Hence

```math
N_{ii} - N_{ik} = y(\alpha - \beta_{\mathrm{M}}) - x(\alpha - \beta_{\mathrm{M}}) = (y - x)(\alpha - \beta_{\mathrm{M}}) = c,
```

and since each row of $`N`$ sums to one, $`(c + b) + 2b = 1`$. For a belief $`\eta`$ with nonnegative entries and $`\eta\mathbf{1} = 1`$,

```math
p^{\ast} = \eta\bigl(c\, I + b\, \mathbf{1}\mathbf{1}^{\top}\bigr) = c\,\eta + b\,(\eta\mathbf{1})\,\mathbf{1}^{\top} = c\,\eta + b\,\mathbf{1}^{\top},
```

so $`p^{\ast}_k = c\,\eta_k + b \in [b, c + b]`$. Each $`\log p^{\ast}_k`$ and their mean lie in $`[\log b, \log(c + b)]`$, and two numbers in the same interval differ by at most its length. ∎

For $`(x, \alpha) = (0.05, 0.85)`$, (2.5) gives $`N_{ii} = 0.765 + 0.0075 = 0.7725`$, $`N_{ik} = 0.0675 + 0.0425 + 0.00375 = 0.11375`$, so $`c = 0.65875`$ and $`b = 0.11375`$. Every optimal probability therefore lies in $`[0.11375, 0.7725]`$, and every mean-zero optimal logit lies within $`\log(0.7725/0.11375) \approx 1.92`$ of zero. Over all 88,572 prefixes, the smallest optimal probability is 0.117, which agrees.

**Corollary 2.3.** *For $`d \ge 4`$, there is a head whose reachable predictions contain $`p^{\ast}_s`$ for every prefix $`s`$.*

*Proof.* By Lemma 2.2, all $`\ell^{\ast}_s`$ lie in a disc of radius $`R = \sqrt{3}\log((c + b)/b) \approx 3.32`$ in $`H_3`$. Choose a head with $`m = 0`$ and $`L`$ of rank two. Multiplying $`\gamma`$ by $`\lambda > 0`$ multiplies $`L`$ by $`\lambda`$, so for $`\lambda`$ large enough the filled ellipse $`L(B)`$ of Theorem 2.1(ii) contains this disc. ∎

Boundedness is essential here: if some optimal probability could be arbitrarily close to zero, its logit would tend to $`-\infty`$, and no finite ellipse could contain it. Motivated by Theorem 2.1, we define the smallest excess loss that a width-3 head allows.

**Definition 2.4 (Readout-limited optimum).**

```math
\varepsilon^{\ast}_3 = \min_{m,\, g,\, h \,\in\, H_3} \; \sum_{s} w(s) \min_{\theta \in [0, 2\pi)} \mathrm{KL}\Bigl(p^{\ast}_s \,\Big\|\, \mathrm{softmax}\bigl(\ell(\theta)\bigr)\Bigr). \qquad\qquad (2.6)
```

The quantity $`\varepsilon^{\ast}_3`$ is the excess loss of an imaginary width-3 model whose head has the best possible curve and whose earlier layers place every prefix at its best point on that curve. By Theorem 2.1(i), no width-3 model with an ideal LayerNorm has an excess loss below $`\varepsilon^{\ast}_3`$. Defining $`\varepsilon^{\ast}_d`$ in the same way for $`d \ge 4`$, Corollary 2.3 gives $`\varepsilon^{\ast}_d = 0`$.

**Definition 2.5 (Three-way split).** For a trained width-3 model, let $`\ell_{\mathrm{model}}(\theta)`$ be the curve (2.3) of its own head and

```math
\varepsilon_{\mathrm{curve}} = \sum_{s} w(s) \min_{\theta \in [0, 2\pi)} \mathrm{KL}\Bigl(p^{\ast}_s \,\Big\|\, \mathrm{softmax}\bigl(\ell_{\mathrm{model}}(\theta)\bigr)\Bigr). \qquad\qquad (2.7)
```

The excess loss of the model is split as

```math
\varepsilon = \underbrace{\varepsilon^{\ast}_3}_{\text{limit}} + \underbrace{\bigl(\varepsilon_{\mathrm{curve}} - \varepsilon^{\ast}_3\bigr)}_{\text{curve term}} + \underbrace{\bigl(\varepsilon - \varepsilon_{\mathrm{curve}}\bigr)}_{\text{placement term}}. \qquad\qquad (2.8)
```

**Proposition 2.6.** *If LayerNorm is ideal, then $`\varepsilon^{\ast}_3 \le \varepsilon_{\mathrm{curve}} \le \varepsilon`$, so all three terms in (2.8) are nonnegative.*

*Proof.* The model's curve is one of the curves in the minimum (2.6), which gives $`\varepsilon^{\ast}_3 \le \varepsilon_{\mathrm{curve}}`$. By Theorem 2.1(i), each prediction $`q_s`$ of the model lies on its own curve, so $`\mathrm{KL}(p^{\ast}_s \Vert q_s)`$ is at least the minimum over $`\theta`$ in (2.7) for every $`s`$. Summing with the weights $`w(s)`$ gives $`\varepsilon_{\mathrm{curve}} \le \varepsilon`$. ∎

The first term in (2.8) is a hard limit, a matter of storage at the readout. The second term is an optimization failure of the head. The third term mixes what the narrow layers can compute with what training finds, and the analysis in this repository cannot separate these two.

**Remark.** With $`\epsilon_{\mathrm{LN}} > 0`$, the denominator in (2.1) exceeds $`s(a)`$, so the normalized vector has length below $`\sqrt{d}`$ and the model can reach points inside its curve. Proposition 2.6 may then fail. The size of this effect is controlled by the smallest value of $`s(a)`$ over all prefixes: if it is much larger than $`\sqrt{\epsilon_{\mathrm{LN}}} \approx 0.0032`$, the ideal-LayerNorm assumption holds to good accuracy. We check this for every trained model in Section 3.

## 3 Numerical study

In this section, we state the hypotheses we test, describe the experimental configuration, and present the readout-limited optimum and its comparison with 25 trained models.

### 3.1 Hypotheses and what they would tell us

We test the following hypotheses, which were fixed in a research plan before the full set of runs (a few preliminary test runs had been seen when the plan was written).

**H1 (mathematics).** *$`\varepsilon^{\ast}_3 > 0`$, and $`\varepsilon^{\ast}_d = 0`$ for $`d \ge 4`$.* The second half is Corollary 2.3. The first half states that a width-3 head cannot represent Mess3 exactly, however well the earlier layers work. If it holds, part of Wright's width-3 failure is forced by the readout, and the size of $`\varepsilon^{\ast}_3`$ measures how large that part is. In this repository $`\varepsilon^{\ast}_3`$ is computed numerically; a proof that it is positive remains open.

**H2 (open question).** *How much of the excess loss of trained width-3 models is the limit?* We measure this by the storage ratio

```math
\rho = \frac{\mathrm{median}_{\text{seeds}}(\varepsilon)}{\varepsilon^{\ast}_3}. \qquad\qquad (3.1)
```

This hypothesis matters because it decides between two readings of the width-3 failure. If $`\rho`$ is close to one, trained models are about as good as a width-3 head allows, and the failure is storage at the readout. If $`\rho`$ is large, a width-3 head allows much better predictions than trained models reach, and the failure lies elsewhere.

**H3 (exploratory).** *The spread between seeds at width 3 lies mostly in the placement term, not in the curve term.* Wright observed that width-3 seeds disagree. This hypothesis locates that disagreement either in the head or in the layers before it.

We use two decision rules, fixed before running.

- **D1 (validity).** If any trained model has $`\varepsilon < \varepsilon^{\ast}_3 - 10^{-5}`$ nats, either the optimization for $`\varepsilon^{\ast}_3`$ has not converged or the model exploits the constant $`\epsilon_{\mathrm{LN}}`$. In that case no conclusion is drawn before the cause is found.
- **D2 (storage share).** If $`\rho \le 1.25`$, the width-3 failure is mainly the readout limit. If $`\rho \ge 2`$, most of it is not the limit. In between, the outcome is mixed. We also report the ratio for the best seed.

The thresholds in D2 are arbitrary; they were fixed in advance so that they could not be moved after seeing the results. Table 2 summarizes what each outcome would tell us.

| Outcome | Reading |
|---|---|
| $`\rho \le 1.25`$ | Trained width-3 models are about as good as a width-3 head allows. The failure is storage at the readout. |
| $`\rho \ge 2`$ | A width-3 head allows much better predictions than trained models reach. The split (2.8) says whether the head or the placement is at fault. |
| D1 fails | A model beats the "limit". Either the optimization for $`\varepsilon^{\ast}_3`$ is wrong or models exploit $`\epsilon_{\mathrm{LN}}`$. Both are worth reporting. |
| H3 holds | Seed-to-seed variation at width 3 comes from the layers before the head, not from the head. |

*Table 2: What each outcome of the experiments would mean.*

### 3.2 Experimental configuration

We use Mess3 with $`(x, \alpha) = (0.05, 0.85)`$ [8] and contexts of 10 tokens. The optimal prediction $`p^{\ast}_s`$ and the weight $`w(s)`$ of all 88,572 distinct prefixes are computed by exact enumeration using (1.2) and (1.3). The optimal loss is $`H^{\ast} = 0.80251`$ nats per token, computed in two independent ways (from all sequences and from all prefixes) that agree.

**Models and training:** Each model is a transformer implemented in TransformerLens [7] with 4 layers, one attention head of width 8 per layer, an MLP of width 256 with ReLU activation, LayerNorm before each sublayer and before the unembedding, and residual stream width $`d \in \{2, 3, 4, 6, 8, 64\}`$. Each model is trained for 20,000 steps with Adam [5] and a learning rate that decays from $`10^{-3}`$ to $`10^{-5}`$ along a cosine schedule, on batches of 64 fresh sequences sampled from the process at every step. The random seed fixes the initialization and the training data. The excess loss (1.4) of every trained model is evaluated exactly over all prefixes. We train 3 seeds at every width other than 3. Following the plan, the number of seeds at width 3 was set by the time of one run: 10 seeds if one run takes less than 10 minutes and 5 otherwise. One run took 3 minutes, so we train 10 seeds at width 3, and every launched seed is reported.

**Computing $`\varepsilon^{\ast}_3`$:** The vectors $`m, g, h \in H_3`$ are written in an orthonormal basis of $`H_3`$, which gives six real parameters. For the inner minimum in (2.6), we use a grid of 2,000 equally spaced values of $`\theta`$. Since each prefix sits at its best point on the curve, moving it along the curve does not change the loss to first order, so the gradient with respect to $`(m, g, h)`$ is obtained from the derivative $`q - p^{\ast}_s`$ of the KL divergence with respect to the logits at that point. We minimize with L-BFGS-B from 20 random starts and keep the best value. Before trusting the number, we run three code checks: (a) doubling the $`\theta`$ grid must change $`\varepsilon^{\ast}_3`$ by less than 1%; (b) the same code applied to the filled ellipse of Theorem 2.1(ii) must return a value near zero; (c) a curve shrunk to a single point must return the excess loss of the best constant prediction.

**The curve of a trained model:** For each trained width-3 model, we feed 2,000 points of a circle of radius 100 in the mean-zero plane of the residual stream through its final LayerNorm and unembedding. Since $`100 \gg \sqrt{\epsilon_{\mathrm{LN}}}`$, LayerNorm acts as an ideal one on these points, and the resulting logits trace the curve $`\ell_{\mathrm{model}}(\theta)`$ used in (2.7).

**Metric:** We report the excess loss (1.4) in nats and as a percentage of the optimal loss,

```math
E[q] = 100 \times \frac{\varepsilon}{H^{\ast}}\;\%. \qquad\qquad (3.2)
```

This metric measures how far a model is from optimal prediction on the whole distribution of prefixes. As a validation gate for the training pipeline, every width-64 model must reach $`E < 0.1\%`$.

### 3.3 The readout-limited optimum

Table 3 reports $`\varepsilon^{\ast}_3`$ and the three code checks. Seventeen of the 20 random starts reach the same value $`\varepsilon^{\ast}_3 = 0.008395`$ nats, and the remaining three stop at a local minimum near 0.0120 nats. All three code checks pass. The best curve has $`m \approx 0`$, and $`g`$ and $`h`$ have almost the same length ($`\approx 1.35`$) and are almost orthogonal ($`g \cdot h \approx 0.002`$). The best curve is therefore close to a circle in the space of logits centred at the uniform prediction, which is consistent with the three-fold symmetry of Mess3.

| Quantity | Value |
|---|---|
| $`\varepsilon^{\ast}_3`$ (nats) | 0.008395 |
| $`\varepsilon^{\ast}_3`$ as a percentage of $`H^{\ast}`$ | 1.046% |
| Random starts that reach the best value | 17 of 20 |
| Check (a): change when the $`\theta`$ grid is doubled | 0.001% |
| Check (b): filled ellipse ($`d \ge 4`$ family) | 1.60e-05 nats |
| Check (c): single point / best constant prediction | 0.296101 / 0.296101 nats |

*Table 3: The readout-limited optimum $`\varepsilon^{\ast}_3`$ of Definition 2.4 for Mess3 with $`(x, \alpha) = (0.05, 0.85)`$ and context 10, together with the three code checks of Section 3.2.*

### 3.4 Excess loss against width

Figure 1 and Table 4 show the excess loss of all 25 trained models. All width-64 models are within 0.020% of the optimal loss, so the validation gate is passed. The excess loss falls steeply from width 2 to width 4 and flattens beyond width 6.

**Width 3 and width 4:** The 10 width-3 models lie between 2.139% and 10.710%, with median 2.96%, which is above the limit 1.046% for every seed. All three width-4 models (0.243–0.558%) lie below the width-3 limit, as predicted by Corollary 2.3.

**Width 2:** All three width-2 models have excess loss 0.296101 nats (36.897%), which is exactly the excess loss of the best constant prediction from code check (c). Although Theorem 2.1(iii) allows a width-2 head two different predictions, the trained models output the same prediction after every prefix. One possible explanation, which we have not verified, is that at width 2 the normalized vector $`u = \pm(1, -1)`$ depends on $`a`$ only through the sign of $`a_1 - a_2`$. Its gradient with respect to $`a`$ is therefore zero almost everywhere, so no training signal reaches the earlier layers through the final LayerNorm.

![Figure 1: excess loss against width](results/mess3_F1_excess_loss_by_width.png)

*Figure 1: Excess loss as a percentage of the optimal loss against the residual stream width $`d`$, on logarithmic axes. Each grey dot is one trained model, and the black line joins the medians over seeds. The short orange line over $`d = 3`$ is the readout-limited optimum $`\varepsilon^{\ast}_3`$. For $`d \ge 4`$ the limit is zero, which cannot be drawn on a logarithmic scale. The excess loss of every model is in [`results/mess3_excess_loss_by_width.csv`](results/mess3_excess_loss_by_width.csv).*

| Width $`d`$ | Seeds | Excess loss $`E`$ (%), lowest to highest |
|---|---|---|
| 2 | 3 | 36.897, 36.897, 36.897 |
| 3 | 10 | 2.139 to 10.710 (median 2.96) |
| 4 | 3 | 0.243, 0.355, 0.558 |
| 6 | 3 | 0.031, 0.031, 0.040 |
| 8 | 3 | 0.026, 0.029, 0.032 |
| 64 | 3 | 0.017, 0.020, 0.020 |

*Table 4: Excess loss (3.2) of all 25 trained models, grouped by width.*

### 3.5 Three-way split at width 3

Table 5 and Figure 2 show the three-way split (2.8) for the 10 width-3 models.

**Validity and the LayerNorm assumption:** No model has an excess loss below $`\varepsilon^{\ast}_3`$, so D1 passes. The smallest value of $`s(a)`$ over all prefixes and all width-3 models is 0.0502, which is 16 times $`\sqrt{\epsilon_{\mathrm{LN}}}`$. At this size, $`\epsilon_{\mathrm{LN}}`$ changes the length of the normalized vector by about 0.2%, so the ideal-LayerNorm assumption of Proposition 2.6 holds to good accuracy.

**Storage share (H2, D2):** The storage ratio (3.1) is $`\rho = 2.83`$ for the median seed and 2.04 for the best seed. By D2, most of the width-3 excess loss is not the limit. The limit accounts for about $`1/\rho \approx 35\%`$ of the median excess loss and for 49% of the excess loss of the best seed.

**Where the rest sits:** The placement term is the largest of the three terms for every seed. Summed over the ten seeds, the limit, the curve term and the placement term make up 26%, 14% and 59% of the total excess loss.

**Two groups of seeds:** The seeds fall into two groups. For seeds 0–4, the curve term is below 0.0004 nats, so the head has found an almost optimal curve, and the excess loss lies between 2.1% and 2.7%. For seeds 5–9, the curve term lies between 0.005 and 0.021 nats, and the excess loss lies between 3.2% and 10.7%. Seed 7, with an excess loss of 10.7%, is an outlier with the largest curve and placement terms. To check that this variation comes from the seed and not from noise between runs, we trained seed 5 a second time and obtained the same excess loss (3.87%). No code file was modified while the models were trained, and the model files and numbers reported here are from the first run.

**Spread between seeds (H3):** The difference between the largest and the smallest value over the ten seeds is 0.047 nats for the placement term and 0.021 nats for the curve term. The spread is therefore larger in the placement term, but the curve term also contributes a substantial part of it. H3 is only partly supported.

| Seed | $`\varepsilon`$ (nats) | $`E`$ (%) | Limit | Curve term | Placement term | Smallest $`s(a)`$ |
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

*Table 5: Three-way split (2.8) of the excess loss of the ten width-3 models. All terms are in nats. The last column is the smallest standard deviation $`s(a)`$ of the final residual stream over all prefixes, used for the LayerNorm check. The numbers are in [`results/mess3_three_way_split.csv`](results/mess3_three_way_split.csv).*

![Figure 2: three-way split of the excess loss at width 3](results/mess3_F2_three_way_split.png)

*Figure 2: Three-way split of the excess loss for each width-3 seed, as a percentage of the optimal loss: the readout limit $`\varepsilon^{\ast}_3`$ (blue), the extra loss because the model's head has a worse curve than the best one (orange), and the extra loss because the earlier layers place prefixes badly on the model's own curve (green).*

### 3.6 The curves

Figure 3 shows the optimal predictions of all prefixes in the triangle of predictions, together with the best width-3 curve and the curve of the trained model with the median excess loss (seed 6). The optimal predictions fill a two-dimensional fractal region, while a width-3 model can only output predictions on its own closed curve. The best curve runs close to the outer edge of this region. A single loop cannot pass through all the optimal predictions, which is the geometric reason for $`\varepsilon^{\ast}_3 > 0`$ in our computation.

![Figure 3: optimal predictions with the best width-3 curve and a trained model's curve](results/mess3_F3_curves.png)

*Figure 3: Optimal next-token predictions after each of the 88,572 prefixes (grey), drawn in the triangle of predictions over the tokens A, B and C. The solid black curve is the best curve any width-3 head can produce, which attains $`\varepsilon^{\ast}_3`$. The dashed curve is the curve of the trained width-3 model with the median excess loss (seed 6).*

Table 6 summarizes the outcome of each hypothesis and decision rule.

| Hypothesis or rule | Outcome |
|---|---|
| H1 | $`\varepsilon^{\ast}_3 = 0.008395`$ nats (1.046%) in our computation; width-4 models lie below it. A proof that $`\varepsilon^{\ast}_3 > 0`$ remains open. |
| D1 | Passed. No width-3 model is below the limit, and the LayerNorm check holds. |
| H2, D2 | $`\rho = 2.83`$ (median seed), 2.04 (best seed): most of the width-3 excess loss is not the limit. |
| H3 | Partly supported. The spread between seeds is larger in the placement term (0.047 nats) than in the curve term (0.021 nats), but both contribute. |

*Table 6: Outcome of the hypotheses and decision rules of Section 3.1.*

## 4 Conclusion

We have developed a probe-free analysis of the failure of narrow transformers trained on the Mess3 process. The approach first characterizes the predictions that a head consisting of a LayerNorm and an unembedding can reach: a closed curve described by five numbers at width 3, and a filled ellipse that contains every optimal prediction at width 4 or more. Using this characterization, we defined and computed the readout-limited optimum $`\varepsilon^{\ast}_3`$, the smallest excess loss any width-3 head allows, and split the excess loss of each trained width-3 model into the limit, a curve term and a placement term. Numerical experiments show that the readout limit is real but small: $`\varepsilon^{\ast}_3 = 1.046\%`$ of the optimal loss, while the median trained width-3 model is 2.96% above optimal, so that the limit accounts for about one third of the median excess loss. The remaining two thirds lie mainly in the placement of prefixes on the model's own curve, that is, in the layers before the head. The seeds fall into two groups: in half of them the head finds an almost optimal curve, while in the other half the curve term becomes substantial, and this variation is reproducible for a fixed seed. These results suggest that Wright's width-3 failure is partly storage at the readout, but that the median trained model loses about 2.8 times as much as the readout forces. Since all seeds share the same architecture, the large spread between them is an optimization effect. The analysis has limitations. The limit assumes an ideal LayerNorm, which we checked for every model; $`\varepsilon^{\ast}_3`$ is the best value found by a local optimizer from 20 starts; all statements are for one process and a context of 10 tokens; and the placement term mixes computation and optimization. Future work includes a proof that $`\varepsilon^{\ast}_3 > 0`$, an experiment that separates computation from optimization in the placement term, for example by training width-3 models with the head fixed at the best curve, and Part B of the plan, which addresses Wright's second limitation: decoding the belief through the model's own head, $`\hat\eta_s = (q_s - b\mathbf{1})/c`$ by Lemma 2.2, without a fitted probe. By Pinsker's inequality, this decode satisfies $`\sum_s w(s)\lVert\hat\eta_s - \eta_s\rVert_2^2 \le 2\varepsilon/c^2`$, which ties the error of the belief decode directly to the excess loss and can be compared with the linear probe at every width.

## 5 Reproducing the results

The code requires the packages in `requirements.txt` (`numpy`, `torch`, `matplotlib`, `transformer_lens`, `scipy`). From the root of the repository:

```bash
# Mess3 data, optimal loss and distinct prefixes (prints 0.80251 and 88572)
python3 data_generating_processes/mess3.py

# Train the models: 10 seeds at width 3, 3 seeds at the other widths
for seed in 0 1 2 3 4 5 6 7 8 9; do python3 train.py --process mess3 --d_model 3 --seed $seed --steps 20000 --log_every 5000; done
for width in 2 4 6 8 64; do for seed in 0 1 2; do python3 train.py --process mess3 --d_model $width --seed $seed --steps 20000 --log_every 5000; done; done

# Readout-limited optimum and code checks (Table 3)
python3 readout_limit.py

# Three-way split, loophole check, D1, D2 and H3 (Table 5)
python3 three_way_split.py --seeds 0 1 2 3 4 5 6 7 8 9

# Excess loss of every model and Figures 1-3
python3 part_a_figures.py --width3_seeds 0 1 2 3 4 5 6 7 8 9
```

| File | Purpose |
|---|---|
| `data_generating_processes/mess3.py` | The Mess3 process, beliefs, optimal loss and distinct prefixes |
| `data_generating_processes/z1r.py` | The Z1R process used in the earlier replication |
| `model.py` | The transformer (TransformerLens) |
| `train.py` | Training with exact evaluation of the loss (`--process z1r` or `mess3`) |
| `readout_limit.py` | Computation of $`\varepsilon^{\ast}_3`$ and the three code checks |
| `three_way_split.py` | Three-way split, loophole check and decision rules |
| `part_a_figures.py` | Figures 1–3 and the excess loss of every model |
| `fitting.py`, `probing.py`, `figures.py` | Linear probes and figures for the Z1R replication |

## Acknowledgment

This work was carried out as part of the BlueDot Technical AI Safety Project sprint. It builds on Kyle J. Wright's [squeezing-belief-geometries](https://github.com/KyleJWright/squeezing-belief-geometries) (commit `fb1ea80`, MIT License) [9], which replicates Shai et al. (2024) [8].

## Declaration of AI use

Claude (Anthropic) was used to aid in some of the code and to help check the mathematical statements. All experiments were run by the author. The author reviewed the code, the derivations and the text, and takes full responsibility for the content of this report.

## References

[1] G. Alain and Y. Bengio. "Understanding intermediate layers using linear classifier probes". In: [arXiv:1610.01644](https://arxiv.org/abs/1610.01644) (2016).

[2] J. L. Ba, J. R. Kiros, and G. E. Hinton. "Layer normalization". In: [arXiv:1607.06450](https://arxiv.org/abs/1607.06450) (2016).

[3] S. Brody, U. Alon, and E. Yahav. "On the expressivity role of LayerNorm in Transformers' attention". In: [arXiv:2305.02582](https://arxiv.org/abs/2305.02582) (2023).

[4] J. Hewitt and P. Liang. "Designing and interpreting probes with control tasks". In: Proceedings of EMNLP-IJCNLP (2019), pp. 2733–2743.

[5] D. P. Kingma and J. Ba. "Adam: A method for stochastic optimization". In: International Conference on Learning Representations. 2015.

[6] S. E. Marzen and J. P. Crutchfield. "Nearly maximally predictive features and their dimensions". In: [arXiv:1702.08565](https://arxiv.org/abs/1702.08565) (2017).

[7] N. Nanda and J. Bloom. TransformerLens. GitHub repository, 2022. https://github.com/TransformerLensOrg/TransformerLens

[8] A. S. Shai, S. E. Marzen, L. Teixeira, A. Gietelink Oldenziel, and P. M. Riechers. "Transformers represent belief state geometry in their residual stream". In: [arXiv:2405.15943](https://arxiv.org/abs/2405.15943) (2024).

[9] K. J. Wright. Squeezing Belief Geometries. GitHub repository, 2026, commit `fb1ea80`. https://github.com/KyleJWright/squeezing-belief-geometries

[10] Z. Yang, Z. Dai, R. Salakhutdinov, and W. W. Cohen. "Breaking the softmax bottleneck: A high-rank RNN language model". In: [arXiv:1711.03953](https://arxiv.org/abs/1711.03953) (2017).
