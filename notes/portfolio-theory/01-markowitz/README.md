# 1. Markowitz: portfolio selection

> **What this note is based on.** This note does not use the 1952 article itself, because no free copy turned up from a source that clearly has the right to share it. It uses Markowitz's own 1959 book on the same theory, which the [Cowles Foundation at Yale](https://cowles.yale.edu/research/cfm-16-portfolio-selection-efficient-diversification-investments) gives away free. It covers pages 3-7, 109-111, 129-140, 154-159, 205-207, 288-290, and 309-314 of that book, not all of it. Anything said here about the 1952 article comes from the [2024 companion paper](../01b-portfolio-selection-revisited/README.md), which quotes it. The article's official page is [doi.org/10.1111/j.1540-6261.1952.tb01525.x](https://doi.org/10.1111/j.1540-6261.1952.tb01525.x). A university library login should open it.

## Code first

Read these in order. The first is the whole idea in about 20 lines.

| Where | What to look for |
|---|---|
| [`code/PyPortfolioOpt/pypfopt/efficient_frontier/efficient_frontier.py:418-470`](https://github.com/PyPortfolio/PyPortfolioOpt/blob/a6638d2e06dae6f444fd022cfd4b3c528902a85b/pypfopt/efficient_frontier/efficient_frontier.py#L418-L470) | `efficient_return` minimizes variance for a target return. Find the objective, the constraint `ret >= target_return_par`, and the sum-to-one constraint. |
| [`code/PyPortfolioOpt/pypfopt/efficient_frontier/efficient_frontier.py:195-211`](https://github.com/PyPortfolio/PyPortfolioOpt/blob/a6638d2e06dae6f444fd022cfd4b3c528902a85b/pypfopt/efficient_frontier/efficient_frontier.py#L195-L211) | `min_volatility` is the same problem with the return constraint removed. Expected returns never appear. |
| [`code/PyPortfolioOpt/pypfopt/efficient_frontier/efficient_frontier.py:284-315`](https://github.com/PyPortfolio/PyPortfolioOpt/blob/a6638d2e06dae6f444fd022cfd4b3c528902a85b/pypfopt/efficient_frontier/efficient_frontier.py#L284-L315) | `max_sharpe` rescales the weights by a variable `k`, so a ratio becomes a quadratic program. Goldfarb and Iyengar use the same trick in [note 5](../05-goldfarb-iyengar/README.md). |
| [`code/PyPortfolioOpt/pypfopt/cla.py:147-166`](https://github.com/PyPortfolio/PyPortfolioOpt/blob/a6638d2e06dae6f444fd022cfd4b3c528902a85b/pypfopt/cla.py#L147-L166) | `_compute_w` is the critical line formula. The last line adds a multiple of $\Sigma^{-1}\mathbf 1$ and a multiple of $\Sigma^{-1}\mu$. That is the equation derived below. |
| [`code/PyPortfolioOpt/pypfopt/cla.py:330-398`](https://github.com/PyPortfolio/PyPortfolioOpt/blob/a6638d2e06dae6f444fd022cfd4b3c528902a85b/pypfopt/cla.py#L330-L398) | `_solve` walks along the frontier. At each step one asset hits a bound or leaves it. |

As you read, ask where the code admits that `expected_returns` and `cov_matrix` are estimates. It does not. The rest of the reading list is about that gap.

## Plain summary

An investor picks weights for a set of assets. Two numbers describe a portfolio: its expected return, and the variance of its return. The book calls a portfolio *inefficient* if another allowed portfolio has a higher expected return with no more variance, or less variance with no less expected return (p. 129). The efficient portfolios are the ones left over. The theory narrows the choice to that set, and the investor then picks a point on it according to how much risk they can bear (pp. 6-7).

Markowitz rejects the rule "maximize expected return", because an investor who followed it would never prefer a diversified portfolio (p. 207). If one asset had the highest expected return, all the money would go there. So if diversification is sensible, expected return cannot be the only goal.

Correlation limits what diversification can do. If returns were uncorrelated, holding many assets would remove almost all risk. Because they are correlated, risk falls only to the level of the average covariance (p. 111).

Chapter 7 draws the three-asset case. Portfolios with equal expected return lie on parallel lines, and portfolios with equal variance lie on ellipses. The points where a line just touches an ellipse form a straight line, called the critical line. With no short sales, the efficient set is a chain of straight segments. Chapter 8 and Appendix A turn this picture into an algorithm.

The book is also clear about its limits. It says the results of an analysis are only the logical consequences of the information put in (p. 205), and that choosing the inputs is outside its scope (p. 206).

## Key equations, step by step

**Symbols.** There are $N$ assets. $w\in\mathbb R^N$ holds the weights, $\mu\in\mathbb R^N$ the expected returns, and $\Sigma\in\mathbb R^{N\times N}$ the covariance matrix of returns, assumed invertible. $\mathbf 1$ is the vector of ones. $E$ and $V$ are the portfolio's expected return and variance. The book writes $X$ for $w$ and $C$ for $\Sigma$.

### Mean and variance of a portfolio

Let $r$ be the random return vector. The portfolio return is $w^\top r$. By linearity of expectation,

$$E=\mathbb E[w^\top r]=w^\top\mu .$$

By the definition of variance,

$$V=\mathbb E\big[(w^\top(r-\mu))^2\big]=w^\top\thinspace \mathbb E\big[(r-\mu)(r-\mu)^\top\big]\thinspace w=w^\top\Sigma w .$$

### Why diversification stops helping

Put $w_i=1/N$. Split $w^\top\Sigma w$ into diagonal and off-diagonal terms:

$$V=\frac1{N^2}\sum_i\sigma_{ii}+\frac1{N^2}\sum_{i\ne j}\sigma_{ij}.$$

There are $N(N-1)$ off-diagonal terms. Write $\bar c$ for their average. Then

$$V=\frac1{N^2}\sum_i\sigma_{ii}+\frac{N-1}{N}\thinspace \bar c .$$

If every variance is below some bound $V^\ast$, the first term is at most $V^\ast /N$, which goes to 0. The factor $(N-1)/N$ goes to 1. So $V\to\bar c$. This is the result on p. 111. The book's example has equal variances $V_0$, all correlations $1/2$, and $N=100$. It gives $0.01V_0+0.99\cdot\tfrac12V_0=0.505\thinspace V_0$.

### The efficient frontier when short sales are allowed

This is the standard textbook derivation, in modern notation. For a target return $\alpha$, solve

$$\min_w\enspace \tfrac12 w^\top\Sigma w\quad\text{subject to}\quad \mu^\top w=\alpha,\quad \mathbf 1^\top w=1 .$$

1. Form the Lagrangian with multipliers $\lambda$ and $\theta$:
$$\mathcal L=\tfrac12w^\top\Sigma w-\lambda(\mu^\top w-\alpha)-\theta(\mathbf 1^\top w-1).$$
2. Set the gradient in $w$ to zero. Since $\Sigma$ is positive definite, this is necessary and sufficient:
$$\Sigma w=\lambda\mu+\theta\mathbf 1\quad\Longrightarrow\quad w=\lambda\thinspace \Sigma^{-1}\mu+\theta\thinspace \Sigma^{-1}\mathbf 1 .$$
3. Define $a=\mathbf 1^\top\Sigma^{-1}\mathbf 1$, $b=\mathbf 1^\top\Sigma^{-1}\mu$, $c=\mu^\top\Sigma^{-1}\mu$. Substitute $w$ into the two constraints:
$$\lambda c+\theta b=\alpha,\qquad \lambda b+\theta a=1 .$$
4. Solve the two equations. With $D=ac-b^2$, which is positive by the Cauchy-Schwarz inequality when $\mu$ is not a multiple of $\mathbf 1$,
$$\lambda=\frac{a\alpha-b}{D},\qquad \theta=\frac{c-b\alpha}{D}.$$
5. Multiply step 2 by $w^\top$ and use the constraints, so $V=\lambda\alpha+\theta$:
$$V(\alpha)=\frac{a\alpha^2-2b\alpha+c}{D}.$$

So variance is a parabola in the target return. Its lowest point is at $\alpha=b/a$, where $V=1/a$. Every frontier portfolio is a mix of the same two portfolios, $\Sigma^{-1}\mu$ and $\Sigma^{-1}\mathbf 1$.

### No short sales: the critical line

Add $w\ge0$. Following Appendix A (pp. 311-314), define for each asset

$$\eta_j=(\Sigma w)_j-\lambda\mu_j-\theta .$$

The Kuhn-Tucker conditions say $w$ is optimal exactly when $w\ge0$, the constraints hold, $\eta_j\ge0$, and $\eta_jw_j=0$. So each asset is either "in", with $\eta_j=0$, or "out", with $w_j=0$. For a fixed set of "in" assets, the equations are linear, so $w$ moves along a straight line as $\lambda$ changes. The set changes only when some $w_j$ or $\eta_j$ reaches zero. That is what the loop in `CLA._solve` tracks.

### How much the answer moves when the input moves

This step was worked out for this note, and it sets up the next ones. Fix a risk aversion $\gamma>0$ and maximize $\mu^\top w-\tfrac\gamma2w^\top\Sigma w$ with $\mathbf 1^\top w=1$. The same Lagrangian argument gives $w=\tfrac1\gamma\Sigma^{-1}(\mu-\theta\mathbf 1)$ with $\theta$ set by the budget. If $\mu$ changes by $d\mu$,

$$dw=\frac1\gamma\Big(\Sigma^{-1}-\frac{\Sigma^{-1}\mathbf 1\mathbf 1^\top\Sigma^{-1}}{a}\Big)d\mu .$$

The matrix $\Sigma^{-1}$ has eigenvalues $1/\lambda_i(\Sigma)$. A small error in $\mu$ along a direction where $\Sigma$ has a small eigenvalue produces a large change in $w$.

## What to question, and open ideas

- **The inputs are treated as known.** The companion paper quotes the 1952 article saying that better methods than past averages can be found for choosing $\mu$ and $\Sigma$. The optimizer itself has no notion of how sure those numbers are.
- **When is mean and variance enough?** The book shows that if an investor maximizes expected utility and cares only about mean and standard deviation, the utility function must be quadratic (p. 288). A quadratic utility eventually falls as return rises, which is not how people value money.
- **Open idea: adversarial inputs to an optimizer.** Treat $\mu\mapsto w(\mu)$ as a model and ask for the worst small perturbation. The formula for $dw$ gives the local answer: it is an eigenvector problem for the projected inverse covariance. With $w\ge0$ the map is piecewise linear, so its worst case depends on which assets are "in". That is close to certifying a piecewise-linear network.
- **Open idea: ensembles.** A weather ensemble also reports a mean and a covariance. You could ask which perturbation of ensemble members changes a mean-variance decision the most, and how that differs from the perturbation that changes the forecast the most.

## Check yourself

1. Why does "maximize expected return" never give a strict reason to diversify?
2. All assets have variance $V_0$ and all pairs have correlation $\rho$. What is the variance of the equal-weight portfolio for finite $N$, and what is its limit?
3. In step 2 of the frontier derivation, which two portfolios span the whole frontier? What happens to the argument if $\mu$ is a multiple of $\mathbf 1$?
4. In `cla.py`, which variable plays the role of $\lambda$, and what does it mean when the loop stops at 0?
5. Two assets have equal variance and correlation 0.99. In which direction of $d\mu$ is $w$ most sensitive, and why?
