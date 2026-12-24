# 3. Ledoit and Wolf 2004: Honey, I Shrunk the Sample Covariance Matrix

> **Paper.** Olivier Ledoit and Michael Wolf, *Journal of Portfolio Management* 30(4), 2004, pages 110-119. This note is based on the full author version dated November 2003, from [Ledoit's site](http://www.ledoit.net/honey.pdf). Page numbers below are from that version, and the published one may differ. The paper takes the theorem behind its formula from an earlier paper (Ledoit and Wolf 2003, *Journal of Empirical Finance*), which this note does not cover.

## Code first

| Where | What to look for |
|---|---|
| [`code/covShrinkage/covCor.py:66-117`](https://github.com/pald22/covShrinkage/blob/f33ae8c410517de0b80f505193fa88de2e439d82/covCor.py#L66-L117) | The same authors' method, translated from their Matlab code. Match `target`, `pihat`, `rhohat`, `gammahat`, and `shrinkage` with $F$, $\hat\pi$, $\hat\rho$, $\hat\gamma$, and $\hat\delta^\ast$ below. |
| [`code/PyPortfolioOpt/pypfopt/risk_models.py:602-655`](https://github.com/PyPortfolio/PyPortfolioOpt/blob/a6638d2e06dae6f444fd022cfd4b3c528902a85b/pypfopt/risk_models.py#L602-L655) | `_ledoit_wolf_constant_correlation` is the same estimator in another style. |
| [`code/PyPortfolioOpt/pypfopt/risk_models.py:509-543`](https://github.com/PyPortfolio/PyPortfolioOpt/blob/a6638d2e06dae6f444fd022cfd4b3c528902a85b/pypfopt/risk_models.py#L509-L543) | `ledoit_wolf` chooses the target. Its default is `constant_variance`, which is **not** the target in this paper. You must ask for `constant_correlation`. |
| [`code/skfolio/src/skfolio/moments/covariance/_ledoit_wolf.py:18-22`](https://github.com/skfolio/skfolio/blob/f12502222bce8f38522a54537272beee593bdd20/src/skfolio/moments/covariance/_ledoit_wolf.py#L18-L22) | skfolio's `LedoitWolf` wraps scikit-learn's estimator, which shrinks toward a multiple of the identity. Same name, different paper. |

Two details to notice:

- `covCor.py` divides by $n=T-1$ after removing the mean. PyPortfolioOpt mixes a covariance divided by $T-1$ with averages divided by $T$. The two results will differ slightly on short samples.
- `covCor.py` runs a script at the bottom of the file that opens a path on the translator's Windows computer. Importing the file as it stands will fail. Read it, do not import it.

## Plain summary

The paper's message is that nobody should use the sample covariance matrix for portfolio optimization. With many stocks and few observations, its most extreme entries are extreme mostly because of error, and the optimizer bets on exactly those entries.

The fix is to average two estimators. The sample covariance $S$ is unbiased but noisy. A structured target $F$ is stable but biased. Here $F$ keeps each stock's sample variance and gives every pair of stocks the same correlation, the average sample correlation. The estimate is $\delta F+(1-\delta)S$. The paper gives a formula for the best $\delta$ that needs only the data.

They test it on US stocks from February 1983 to December 2002. Each month, a simulated manager with noisy but informative forecasts tries to beat an index of the $N$ largest stocks, using 60 months of data for the covariance. The information ratio is average return above the index divided by its standard deviation.

| Index size $N$ | Sample covariance | This paper | One-factor target | 5 principal components |
|---:|---:|---:|---:|---:|
| 30 | 0.97 | 1.24 | 1.18 | 1.17 |
| 50 | 0.79 | 1.14 | 1.08 | 1.11 |
| 100 | 0.59 | 0.91 | 0.89 | 0.91 |
| 225 | 0.37 | 0.54 | 0.57 | 0.55 |
| 500 | 0.20 | 0.30 | 0.33 | 0.31 |

These are information ratios from the paper's Table 2, averaged over 50 random sets of forecasts. The new estimator beats the sample covariance at every size. It does not beat the other two methods at 225 and 500, and the paper says so.

## Key equations, step by step

**Symbols.** $T$ observations of $N$ stocks. $y_{it}$ is the return of stock $i$ at time $t$ and $\bar y_i$ its average. $\Sigma=(\sigma_{ij})$ is the true covariance, $S=(s_{ij})$ the sample covariance, $F=(f_{ij})$ the target, and $\Phi=(\phi_{ij})$ the matrix that $F$ estimates.

### The target

Let $r_{ij}=s_{ij}/\sqrt{s_{ii}s_{jj}}$ and let $\bar r$ be the average of $r_{ij}$ over all pairs $i\neq j$. Then

$$f_{ii}=s_{ii},\qquad f_{ij}=\bar r\sqrt{s_{ii}s_{jj}}\quad(i\ne j).$$

### The best shrinkage weight

The paper states the result and cites the 2003 paper for the proof. Here is the argument behind it, worked out for this note.

1. Measure error by the sum of squared entries, and choose $\delta$ to minimize its expectation:
$$R(\delta)=\sum_{i,j}\mathbb E\big[(\delta f_{ij}+(1-\delta)s_{ij}-\sigma_{ij})^2\big].$$
2. For any random variable $X$, $\mathbb E[(X-c)^2]=\operatorname{Var}(X)+(\mathbb E X-c)^2$. Take $\mathbb E s_{ij}=\sigma_{ij}$ and $\mathbb E f_{ij}\approx\phi_{ij}$. Then
$$R(\delta)=\sum_{i,j}\Big[\delta^2\operatorname{Var}(f_{ij})+(1-\delta)^2\operatorname{Var}(s_{ij})+2\delta(1-\delta)\operatorname{Cov}(f_{ij},s_{ij})+\delta^2(\phi_{ij}-\sigma_{ij})^2\Big].$$
3. Set $R'(\delta)=0$ and solve. The second derivative is $2\sum[\operatorname{Var}(f_{ij}-s_{ij})+(\phi_{ij}-\sigma_{ij})^2]$, which is positive, so this is the minimum:
$$\delta^\ast =\frac{\sum\big[\operatorname{Var}(s_{ij})-\operatorname{Cov}(f_{ij},s_{ij})\big]}{\sum\big[\operatorname{Var}(f_{ij}-s_{ij})+(\phi_{ij}-\sigma_{ij})^2\big]}.$$
4. Variances of averages shrink like $1/T$. Write $\pi=\sum\operatorname{AsyVar}(\sqrt T s_{ij})$, $\rho=\sum\operatorname{AsyCov}(\sqrt Tf_{ij},\sqrt Ts_{ij})$, and $\gamma=\sum(\phi_{ij}-\sigma_{ij})^2$. The numerator is about $(\pi-\rho)/T$. In the denominator the variance term is of order $1/T$ and $\gamma$ stays fixed, so $\gamma$ dominates. Hence
$$\delta^\ast \approx\frac1T\thinspace \frac{\pi-\rho}{\gamma}=\frac\kappa T .$$

Read the formula in words. Shrink more when the sample covariance is noisy (large $\pi$), less when the target shares the same noise (large $\rho$), less when the target is wrong (large $\gamma$), and less with more data (large $T$).

### Estimating the three pieces

$$\hat\pi_{ij}=\frac1T\sum_t\big\lbrace (y_{it}-\bar y_i)(y_{jt}-\bar y_j)-s_{ij}\big\rbrace ^2,\quad\hat\pi=\sum_{i,j}\hat\pi_{ij},\qquad\hat\gamma=\sum_{i,j}(f_{ij}-s_{ij})^2 .$$

For $\rho$, the diagonal terms are $\hat\pi_{ii}$ because $f_{ii}=s_{ii}$. Off the diagonal, treat $\bar r$ as fixed and apply the delta method (a first-order Taylor expansion) to $\sqrt{s_{ii}s_{jj}}$:

$$d\sqrt{s_{ii}s_{jj}}=\tfrac12\sqrt{\tfrac{s_{jj}}{s_{ii}}}\thinspace ds_{ii}+\tfrac12\sqrt{\tfrac{s_{ii}}{s_{jj}}}\thinspace ds_{jj}.$$

So, with $\hat\vartheta_{ii,ij}$ the estimated covariance between $s_{ii}$ and $s_{ij}$, scaled by $T$,

$$\hat\rho=\sum_i\hat\pi_{ii}+\sum_{i\ne j}\frac{\bar r}2\Big(\sqrt{\tfrac{s_{jj}}{s_{ii}}}\thinspace \hat\vartheta_{ii,ij}+\sqrt{\tfrac{s_{ii}}{s_{jj}}}\thinspace \hat\vartheta_{jj,ij}\Big).$$

Finally, cut off the result to stay between 0 and 1:

$$\hat\delta^\ast =\max\Big\lbrace 0,\min\Big\lbrace \frac{\hat\pi-\hat\rho}{\hat\gamma\thinspace T},\thinspace 1\Big\rbrace \Big\rbrace .$$

## What to question, and open ideas

- **The theory and the use do not match.** The formula assumes $N$ fixed and $T\to\infty$. The tests use $T=60$ and $N$ up to 500.
- **The loss ignores the optimizer.** Squared entry error treats all errors alike. A portfolio uses $\Sigma^{-1}$, so errors along small eigenvalues matter most. The authors avoid the inverse on purpose, because $S$ is singular when $N\ge T$.
- **The forecasts are built with hindsight.** They come from realized returns plus noise. The paper is open about this. It isolates the covariance question, but the information ratios are not achievable returns.
- **Independent observations with finite fourth moments.** Real returns have volatility clustering and heavy tails, which affect $\hat\pi$ directly.
- **Open idea: shrinkage under contamination.** Suppose a few of the $T$ days are corrupted. $\hat\pi$ and $\hat\rho$ use fourth powers and $\hat\gamma$ uses squares of the covariance entries, so one bad day can move $\hat\delta^\ast$ a great deal. Can an attacker push $\hat\delta^\ast$ to 0 or 1, and what does that do to the portfolio? A bound on the change in the portfolio per corrupted day would be a clean robustness result.
- **Open idea: choose $\delta$ for the worst case.** Replace the expected loss with the worst loss over a set of covariance matrices. When does the answer still have the form $\delta F+(1-\delta)S$?

## Check yourself

1. Why does the optimizer place its largest bets on the least reliable entries of $S$?
2. Derive $\delta^\ast$ from $R(\delta)$. Which assumption lets you drop $\operatorname{Var}(f_{ij}-s_{ij})$ from the denominator?
3. Suppose the true correlations are all equal, so $\gamma=0$. What does the formula say to do, and does it make sense?
4. Footnote 5 says the estimator is always positive definite. What must be true of $\bar r$ and $\hat\delta^\ast$ for that to hold?
5. In `covCor.py`, find the line that computes $\hat\rho$ off the diagonal. Why is one sum enough when the formula has two?
