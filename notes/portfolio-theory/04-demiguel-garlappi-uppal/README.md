# 4. DeMiguel, Garlappi, and Uppal 2009: optimal versus naive diversification

> **Paper.** Victor DeMiguel, Lorenzo Garlappi, and Raman Uppal, "Optimal Versus Naive Diversification: How Inefficient is the 1/N Portfolio Strategy?", *Review of Financial Studies* 22(5), 2009, pages 1915-1953, [doi.org/10.1093/rfs/hhm075](https://doi.org/10.1093/rfs/hhm075). This note is based on the main text and both appendices of the published version, which [Garlappi links from his homepage](https://sites.google.com/site/lorenzogarlappi/home). It does not cover the separate appendix of robustness checks, which the authors supply on request.

## Code first

| Where | What to look for |
|---|---|
| [`code/skfolio/src/skfolio/optimization/naive/_naive.py:256-274`](https://github.com/skfolio/skfolio/blob/f12502222bce8f38522a54537272beee593bdd20/src/skfolio/optimization/naive/_naive.py#L256-L274) | `EqualWeighted.fit` uses the data only to count columns. That line is the benchmark 14 models fail to beat consistently. |
| [`code/cvxportfolio/cvxportfolio/policies.py:555-591`](https://github.com/cvxgrp/cvxportfolio/blob/351c782b9b8b395c1a5f886b77e0d55f1bc9396e/cvxportfolio/policies.py#L555-L591) | `Uniform` is the same rule as a trading policy. It must trade to get back to equal weights as prices move, so it has some turnover. |
| [`code/skfolio/src/skfolio/model_selection/_walk_forward.py:29-44`](https://github.com/skfolio/skfolio/blob/f12502222bce8f38522a54537272beee593bdd20/src/skfolio/model_selection/_walk_forward.py#L29-L44) | `WalkForward` is the rolling-window test the paper uses: estimate on the last $M$ months, hold for the next one. |
| [`code/skfolio/src/skfolio/moments/expected_returns/_shrunk_mu.py:239-249`](https://github.com/skfolio/skfolio/blob/f12502222bce8f38522a54537272beee593bdd20/src/skfolio/moments/expected_returns/_shrunk_mu.py#L239-L249) | The Bayes-Stein weight. Compare it with the paper's equation (5). The `vol_weighted_target` option gives the minimum-variance target that the paper uses. |
| [`code/PyPortfolioOpt/pypfopt/efficient_frontier/efficient_frontier.py:195-211`](https://github.com/PyPortfolio/PyPortfolioOpt/blob/a6638d2e06dae6f444fd022cfd4b3c528902a85b/pypfopt/efficient_frontier/efficient_frontier.py#L195-L211) | `min_volatility` with the default bounds of 0 to 1 is the "min-c" strategy, the best of the optimized ones in the paper by Sharpe ratio. |

The authors' homepage also links a zip of replication code and data. This note does not use it.

## Plain summary

The simplest portfolio puts $1/N$ of your money in each of $N$ assets. It ignores all data. The paper asks whether optimized portfolios beat it on data they were not fitted to.

The authors compare 14 models on seven datasets of monthly returns. The models include plain mean-variance, Bayesian and shrinkage versions, minimum variance, short-sale limits, and mixtures. They use three measures: Sharpe ratio, certainty-equivalent return (the risk-free return an investor would accept instead), and turnover (how much must be traded).

No model beats $1/N$ consistently. Here are some monthly Sharpe ratios from Table 3, using 120-month windows:

| Strategy | S&P sectors | Industries | International | 20 size and value portfolios plus market |
|---|---:|---:|---:|---:|
| $1/N$ | 0.1876 | 0.1353 | 0.1277 | 0.1623 |
| Mean-variance, in sample | 0.3848 | 0.2124 | 0.2090 | 0.5098 |
| Mean-variance, out of sample | 0.0794 | 0.0679 | -0.0332 | 0.0128 |
| Minimum variance, no short sales | 0.0834 | 0.1425 | 0.1501 | 0.1546 |

The second row shows that optimization would help a lot if the parameters were known. The third shows that estimation error removes the gain.

The authors then ask how much data mean-variance would need. With numbers matched to US stocks, the answer is more than 3,000 months for 25 assets and more than 6,000 for 50. Simulations show that models built to handle estimation error reduce this only moderately.

They do not recommend $1/N$ as a strategy. They recommend it as the first benchmark any new method should beat.

## Key equations, step by step

**Symbols.** $N$ assets, $M$ months of data. $\mu$ and $\Sigma$ are the true mean and covariance of returns above the risk-free rate. The investor maximizes $U(x)=\mu^\top x-\tfrac\gamma2x^\top\Sigma x$ with risk aversion $\gamma$. The rest of the money goes in the risk-free asset.

The paper takes the loss formulas for mean-variance from Kan and Zhou (2007). They are derived here so the page stands alone.

### Loss with known parameters

Setting the gradient $\mu-\gamma\Sigma x$ to zero gives $x^\ast =\frac1\gamma\Sigma^{-1}\mu$, and

$$U(x^\ast)=\frac{S_\ast^2}{2\gamma},\qquad S_\ast^2=\mu^\top\Sigma^{-1}\mu .$$

$S_\ast$ is the best achievable Sharpe ratio. The loss of a rule $\hat x$ is $L=U(x^\ast)-\mathbb E[U(\hat x)]$.

### Loss of the 1/N rule

1. Take $x=c\mathbf 1$ and choose the scale $c$ to maximize $U(c\mathbf 1)=c\thinspace \mathbf 1^\top\mu-\tfrac\gamma2c^2\thinspace \mathbf 1^\top\Sigma\mathbf 1$.
2. The derivative is zero at $c=\frac{\mathbf 1^\top\mu}{\gamma\thinspace \mathbf 1^\top\Sigma\mathbf 1}$.
3. Substituting back gives $U=\frac{S_{\rm ew}^2}{2\gamma}$ with $S_{\rm ew}^2=\frac{(\mathbf 1^\top\mu)^2}{\mathbf 1^\top\Sigma\mathbf 1}$. So
$$L_{\rm ew}=\frac{1}{2\gamma}\big(S_\ast^2-S_{\rm ew}^2\big).$$

### Loss of mean-variance when only the mean is unknown

Here $\hat x=\frac1\gamma\Sigma^{-1}\hat\mu$ with $\hat\mu\sim N(\mu,\Sigma/M)$.

1. $\mathbb E[\mu^\top\hat x]=\frac1\gamma S_\ast^2$, since $\hat\mu$ is unbiased.
2. $\mathbb E[\hat x^\top\Sigma\hat x]=\frac1{\gamma^2}\mathbb E[\hat\mu^\top\Sigma^{-1}\hat\mu]=\frac1{\gamma^2}\big(S_\ast^2+\frac NM\big)$.
3. So $\mathbb E[U(\hat x)]=\frac1{2\gamma}\big(S_\ast^2-\frac NM\big)$ and the loss is $\frac{1}{2\gamma}\frac NM$.

Mean-variance has the smaller loss when

$$S_\ast^2-S_{\rm ew}^2-\frac NM>0\quad\Longleftrightarrow\quad M>\frac{N}{S_\ast^2-S_{\rm ew}^2}.$$

This one line explains the paper. For $S_\ast =0.15$, $S_{\rm ew}=0.12$, and $N=25$, it gives $M>25/0.0081\approx3{,}086$ months.

### Both unknown

Now $\hat x=\frac1\gamma\hat\Sigma^{-1}\hat\mu$. With normal returns, $\hat\mu$ and $\hat\Sigma$ are independent and $M\hat\Sigma$ has a Wishart distribution with $M-1$ degrees of freedom. Two standard facts about its inverse, valid for $M>N+4$, are

$$\mathbb E[\hat\Sigma^{-1}]=\frac{M}{M-N-2}\Sigma^{-1},\qquad \mathbb E[\hat\Sigma^{-1}\Sigma\hat\Sigma^{-1}]=\frac{M^2(M-2)}{(M-N-1)(M-N-2)(M-N-4)}\Sigma^{-1}.$$

1. The return term is $\mathbb E[\mu^\top\hat x]=\frac1\gamma\frac{M}{M-N-2}S_\ast^2$.
2. For the risk term, condition on $\hat\Sigma$, then use $\mathbb E[\hat\mu\hat\mu^\top]=\mu\mu^\top+\Sigma/M$. This gives $\frac{1}{\gamma^2}\frac{M^2(M-2)}{(M-N-1)(M-N-2)(M-N-4)}\big(S_\ast^2+\frac NM\big)$.
3. Combine them: $\mathbb E[U(\hat x)]=\frac1{2\gamma}(kS_\ast^2-h)$, where
$$k=\frac{M}{M-N-2}\Big(2-\frac{M(M-2)}{(M-N-1)(M-N-4)}\Big),\qquad h=\frac{N\thinspace M(M-2)}{(M-N-1)(M-N-2)(M-N-4)} .$$

Mean-variance wins when $kS_\ast^2-h>S_{\rm ew}^2$. This is the paper's Proposition 1.

As a check on the paper, this table solves the condition numerically for the smallest $M$:

| $S_\ast$ | $S_{\rm ew}$ | $N=25$ | $N=50$ | $N=100$ |
|---:|---:|---:|---:|---:|
| 0.40 | 0.20 | 320 | 633 | 1,260 |
| 0.40 | 0.10 | 270 | 534 | 1,061 |
| 0.15 | 0.12 | 3,239 | 6,470 | 12,932 |
| 0.15 | 0.08 | 1,669 | 3,331 | 6,655 |

These agree with the figures in Section 4 of the paper. In the first row the paper says "more than 200" for 25 assets, which is true but loose. The version with $\Sigma$ known gives 208.

## What to question, and open ideas

- **The 1/N rule gets help.** Its scale $c$ is chosen using the true $\mu$ and $\Sigma$. The paper says this gives the lowest possible loss for $1/N$. A fair fight would estimate $c$ too.
- **The assets are already diversified.** They are portfolios, not single stocks. The paper finds that optimization does better when asset-specific risk is much higher (75% a year instead of 20%).
- **The result depends on a small Sharpe gap.** The required $M$ scales as $1/(S_\ast^2-S_{\rm ew}^2)$. If $1/N$ is far from optimal in your market, the conclusion changes.
- **Not finding a difference is not proof of no difference.** Many comparisons have large p-values, and the test assumes normal, independent returns. Several optimized strategies have higher Sharpe ratios on some datasets.
- **Covariance shrinkage was left out.** The authors rely on an earlier finding that short-sale limits do almost as well. So this paper does not test [Ledoit and Wolf](../03-ledoit-wolf/README.md).
- **Open idea: a robust critical window.** Repeat Proposition 1 when the data are slightly corrupted or the mean drifts by at most $\rho$. When $\Sigma$ is known, a drift $d$ adds $\frac1{2\gamma}d^\top\Sigma^{-1}d$ to the loss, and this does not go away as $M$ grows. So there is a drift size beyond which no amount of data beats $1/N$. That threshold can be written in closed form, and it needs no GPU.
- **Open idea: 1/N as the limit of robustness.** Under which uncertainty set does the worst-case optimal portfolio become exactly $1/N$? [Note 5](../05-goldfarb-iyengar/README.md) has the tools for this.

## Check yourself

1. What does the gap between in-sample and out-of-sample mean-variance measure?
2. Derive the loss $\frac{N}{2\gamma M}$. Why do the eigenvalues of $\Sigma$ not appear?
3. For $S_\ast =0.2$ and $S_{\rm ew}=0.1$, what is the critical $M$ for $N=50$ when only the mean is unknown?
4. Why does a short-sale limit act like shrinkage of the estimated means? Use the Lagrange multiplier.
5. Name two features of the datasets that favor $1/N$.
