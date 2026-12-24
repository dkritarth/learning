# 5. Goldfarb and Iyengar 2003: robust portfolio selection problems

> **Paper.** Donald Goldfarb and Garud Iyengar, *Mathematics of Operations Research* 28(1), 2003, pages 1-38, [doi.org/10.1287/moor.28.1.1.14260](https://doi.org/10.1287/moor.28.1.1.14260). This note is based on the full [Columbia technical report TR-2002-03](http://www.corc.ieor.columbia.edu/reports/techreports/tr-2002-03.pdf), last revised July 2002. Equation numbers are from the report, and the journal version may differ.

This paper is adversarial robustness for portfolios, with the threat model taken from regression statistics.

## Code first

None of the repositories in the code tour implements the paper's exact model, with uncertain factor loadings. They implement its simpler relatives.

| Where | What to look for |
|---|---|
| [`code/Riskfolio-Lib/riskfolio/src/Portfolio.py:5115-5132`](https://github.com/dcajasn/Riskfolio-Lib/blob/c710501582893bad08df3a9d02f804cb8bb8ef48/riskfolio/src/Portfolio.py#L5115-L5132) | Worst-case mean. The `box` case is `mu @ w - d_mu @ cp.abs(w)`, which is equation (15) of the paper. The `ellip` case is the ellipsoid version. |
| [`code/Riskfolio-Lib/riskfolio/src/Portfolio.py:5153-5171`](https://github.com/dcajasn/Riskfolio-Lib/blob/c710501582893bad08df3a9d02f804cb8bb8ef48/riskfolio/src/Portfolio.py#L5153-L5171) | Worst-case variance for uncertainty directly on $\Sigma$. It needs a semidefinite program, which is heavier than the paper's cone program. |
| [`code/skfolio/src/skfolio/uncertainty_set/_empirical.py:157-172`](https://github.com/skfolio/skfolio/blob/f12502222bce8f38522a54537272beee593bdd20/src/skfolio/uncertainty_set/_empirical.py#L157-L172) | How large the set is. The radius comes from a chi-squared quantile for all assets jointly. |
| [`code/skfolio/src/skfolio/optimization/convex/_base.py:1856-1878`](https://github.com/skfolio/skfolio/blob/f12502222bce8f38522a54537272beee593bdd20/src/skfolio/optimization/convex/_base.py#L1856-L1878) | The penalty $\kappa\lVert L^\top w\rVert_q$. The dual norm appears as in adversarial training of linear models. |
| [`code/cvxportfolio/cvxportfolio/returns.py:239-306`](https://github.com/cvxgrp/cvxportfolio/blob/351c782b9b8b395c1a5f886b77e0d55f1bc9396e/cvxportfolio/returns.py#L239-L306) | `ReturnsForecastError` is the box penalty $\delta^\top\lvert w\rvert$, with $\delta$ set to the standard error of the mean by default. |
| [`code/cvxportfolio/cvxportfolio/risks.py:202-220`](https://github.com/cvxgrp/cvxportfolio/blob/351c782b9b8b395c1a5f886b77e0d55f1bc9396e/cvxportfolio/risks.py#L202-L220) | `RiskForecastError` is $(\sigma^\top\lvert w\rvert)^2$, a small cousin of the $\rho^\top\lvert\phi\rvert$ term below. |
| [`code/skfolio/examples/mean_risk/plot_9_uncertainty_set.py:1-20`](https://github.com/skfolio/skfolio/blob/f12502222bce8f38522a54537272beee593bdd20/examples/mean_risk/plot_9_uncertainty_set.py#L1-L20) | A full worked example to read from top to bottom. |

One line looks wrong. [`code/Riskfolio-Lib/riskfolio/src/Portfolio.py:5165-5166`](https://github.com/dcajasn/Riskfolio-Lib/blob/c710501582893bad08df3a9d02f804cb8bb8ef48/riskfolio/src/Portfolio.py#L5165-L5166) takes `cp.trace(sigma @ w)` where `w` is a column vector, so the product is not square. By comparison with the lines around it, `W` was probably meant. The branch is reached only with no covariance uncertainty and certain network or cluster constraints. This has not been tested by running it.

## Plain summary

Instead of plugging in one estimate, the authors ask for the portfolio that does best when the parameters take their worst values inside an *uncertainty set*. They answer the two obvious objections.

**Is it hard to solve?** No. For the sets they choose, the problem becomes a second-order cone program. That is a convex problem which costs about the same as the classical quadratic program.

**Where does the set come from?** From the regression that estimates the parameters. Returns follow a factor model, and each asset's mean and factor loadings come from least squares. Least squares also gives confidence regions, and those regions have exactly the shape the method needs. You choose one number, the confidence level $\omega$.

They cover minimum variance, maximum return, maximum Sharpe ratio, and value-at-risk (a limit on the probability of a large loss). Section 6 adds uncertainty in the factor covariance.

In simulations with 500 assets and 40 factors at $\omega=0.95$, the robust portfolio gives up about 20% of the Sharpe ratio at the estimated parameters, and its worst-case Sharpe ratio is about twice the classical one. On 43 real stocks from 1997 to 2000, final wealth is 40% higher than the classical strategy at $\omega=0.95$ but 9% lower at $\omega=0.7$. The authors say plainly that performance is not monotone in $\omega$ and that choosing $\omega$ remains a "vexing problem".

## Key equations, step by step

**Symbols.** $n$ assets, $m$ factors, $p$ observations. Returns are $r=\mu+V^\top f+\epsilon$, where $f\sim N(0,F)$ are factor returns, $V\in\mathbb R^{m\times n}$ the loadings, and $\epsilon\sim N(0,D)$ noise with $D$ diagonal. $\phi\in\mathbb R^n$ is the portfolio. For a positive definite matrix $G$, $\lVert x\rVert_G=\sqrt{x^\top Gx}$. A subscript 0 marks an estimate.

The uncertainty sets are

$$\mu=\mu_0+\xi,\enspace \enspace |\xi_i|\le\gamma_i;\qquad V=V_0+W,\enspace \enspace \lVert W_i\rVert_G\le\rho_i;\qquad \underline d_i\le D_{ii}\le\bar d_i ,$$

where $W_i$ is column $i$ of $W$, the loading error of asset $i$.

### Worst-case mean

Each $\xi_i$ can be chosen separately. To minimize $\sum_i\xi_i\phi_i$, take $\xi_i=-\gamma_i\operatorname{sign}(\phi_i)$. So

$$\min_\mu\enspace \mu^\top\phi=\mu_0^\top\phi-\gamma^\top|\phi| .$$

A box adversary on the mean is a weighted $\ell_1$ penalty on the portfolio.

### Worst-case factor variance

We need $\max_W\lVert(V_0+W)\phi\rVert_F^2$.

1. By the triangle inequality, $\lVert W\phi\rVert_G\le\sum_i|\phi_i|\lVert W_i\rVert_G\le\rho^\top|\phi|=:s$.
2. So the maximum is at most $\max\lbrace \lVert V_0\phi+y\rVert_F^2:\lVert y\rVert_G\le s\rbrace$.
3. This bound is reached. Let $y^\ast$ be the maximizer. The objective is convex, so a maximizer lies on the boundary, $\lVert y^\ast \rVert_G=s$. Set $W_i=\operatorname{sign}(\phi_i)\frac{\rho_i}{s}y^\ast$, using sign $+1$ when $\phi_i=0$. Then $\lVert W_i\rVert_G=\rho_i$ and $W\phi=\frac{\sum_i\rho_i|\phi_i|}{s}y^\ast =y^\ast$.

So $n$ separate adversaries, one per asset, reduce to a single adversary with budget $\rho^\top|\phi|$ in the $m$-dimensional factor space.

### The easy case, in closed form

Suppose $F=\kappa G$. This happens when $F$ is estimated from the same data, with $\kappa=1/(p-1)$. Then $\lVert y\rVert_F=\sqrt\kappa\lVert y\rVert_G$. By the triangle inequality, with equality when $y$ is parallel to $V_0\phi$,

$$\max_{V}\enspace \lVert V\phi\rVert_F=\lVert V_0\phi\rVert_F+\sqrt\kappa\thinspace \rho^\top|\phi| .$$

The worst-case standard deviation is the estimated one plus another weighted $\ell_1$ penalty. This is equation (67).

### The general case

We want conditions for $\lVert y_0+y\rVert_F^2\le\nu$ for all $\lVert y\rVert_G\le s$, with $y_0=V_0\phi$.

1. Write $y=s\bar y$. The claim is that $\nu-\lVert y_0+s\bar y\rVert_F^2\ge0$ whenever $1-\bar y^\top G\bar y\ge0$.
2. This says one quadratic is nonnegative wherever another is. The S-procedure says that, because $\bar y=0$ is strictly feasible, it is equivalent to the existence of $\tau\ge0$ with

   ```math
   \left[\begin{array}{cc}\nu-\tau-y_0^\top F y_0 & -s y_0^\top F \cr -s F y_0 & \tau G-s^2F\end{array}\right]\succeq 0 .
   ```

3. Diagonalize: $H=G^{-1/2}FG^{-1/2}=Q\Lambda Q^\top$ and $w=Q^\top H^{1/2}G^{1/2}y_0$, so $w^\top w=y_0^\top Fy_0$. The lower-right block becomes $\tau I-s^2\Lambda$.
4. Take the Schur complement and set $\sigma=s^2/\tau$. When $\sigma\lambda_i<1$ for all $i$, the condition is
$$\nu\enspace \ge\enspace \tau+\sum_i\frac{w_i^2}{1-\sigma\lambda_i}.$$
5. Introduce $t_i\ge w_i^2/(1-\sigma\lambda_i)$. The condition becomes $\nu\ge\tau+\sum_it_i$, $s^2\le\sigma\tau$, $w_i^2\le(1-\sigma\lambda_i)t_i$, and $\sigma\le1/\lambda_{\max}(H)$.
6. Each constraint $z^2\le xy$ with $x,y\ge0$ is a second-order cone, because $4z^2\le(x+y)^2-(x-y)^2$ is the same as $\big\lVert(2z,\enspace x-y)\big\rVert\le x+y$.

This is part (i) of Lemma 1. The matrix inequality has become $m+1$ small cones, which is why the method is cheap.

### Sharpe ratio

The ratio does not change if $\phi$ is multiplied by a positive number. So drop $\mathbf 1^\top\phi=1$ and fix the worst-case excess return to 1 instead. Maximizing the ratio becomes minimizing the worst-case variance. `max_sharpe` in PyPortfolioOpt uses the same step.

### The size of the set

For asset $i$, regress its returns on a constant and the factors. Let $A$ be the $p\times(m+1)$ design matrix, $\bar x_i$ the estimate, $x_i$ the truth, and $s_i^2$ the residual variance. Regression theory gives

$$\frac{(\bar x_i-x_i)^\top A^\top A(\bar x_i-x_i)}{(m+1)s_i^2}\sim F_{m+1,\thinspace p-m-1} .$$

Cutting this at its $\omega$-quantile gives an ellipsoid for $(\mu_i,V_i)$. Projecting it onto $\mu_i$ gives $\gamma_i$, and projecting it onto $V_i$ gives $\rho_i$ and $G$. The paper treats the assets' errors as independent, so the joint confidence is $\omega^n$.

## What to question, and open ideas

- **The joint guarantee is weak at the settings used.** $\omega$ is per asset. With $n=43$ and $\omega=0.95$, $\omega^n\approx0.11$. With $n=500$ it is about $7\times10^{-12}$. The experiments use the second construction, equations (62)-(63), whose stated joint bound is $2\omega^n-1$. That is negative for both. For 95% joint confidence over 43 assets you would need $\omega\approx0.9988$.
- **"200%" should be 100%.** The report describes a worst-case Sharpe ratio that goes from about 1 to about 2 times the classical one as a 200% increase. A ratio of 2 is a 100% increase.
- **The simulation scores the method on its own objective.** The robust portfolio maximizes the worst-case Sharpe ratio, so it must win on that measure.
- **The real-data test is short.** It covers one period of four years with 10 investment periods, and the authors note survivorship bias.
- **The adversary is rectangular.** Every asset's mean may be at its worst at the same time. That is conservative. An ellipsoid limits the total error instead.
- **Open idea: the certificate and the attack.** The proof gives both a bound and the exact worst-case $W$, so robust portfolios are a case where certified and empirical robustness coincide. You could ask for the smallest $\rho$ at which the *ranking* of two portfolios flips.
- **Open idea: calibrate to a joint error rate.** Choose the set to hit a target joint coverage or a target loss, instead of a per-asset $\omega$. This connects to conformal prediction and to the critical-window argument in [note 4](../04-demiguel-garlappi-uppal/README.md).
- **Open idea: when does robustness do nothing?** With no short sales and equal $\gamma_i$, the penalty $\gamma^\top\phi$ is the same for every portfolio. Classify the uncertainty sets that leave the classical solution unchanged, and those that lead to $1/N$.

## Check yourself

1. Show that the worst-case mean over the box is $\mu_0^\top\phi-\gamma^\top|\phi|$. What is the penalty if the box is replaced by the ellipsoid $\xi^\top\Omega^{-1}\xi\le\kappa^2$?
2. In the worst-case variance argument, why is step 3 needed? What would you have without it?
3. Where does the S-procedure use strict feasibility?
4. With $n=100$ assets, what per-asset $\omega$ gives 95% joint confidence under independence?
5. The paper finds that performance is not monotone in $\omega$. Give one reason a larger set can hurt and one reason a middling set can be worse than a large one.
