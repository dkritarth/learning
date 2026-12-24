# 2. Michaud 1989: the Markowitz optimization enigma

> **Paper.** Richard O. Michaud, "The Markowitz Optimization Enigma: Is 'Optimized' Optimal?", *Financial Analysts Journal* 45(1), 1989, pages 31-42, [doi.org/10.2469/faj.v45.n1.31](https://doi.org/10.2469/faj.v45.n1.31). This note is based on all 12 pages of the scan on the site of [Michaud's firm, New Frontier Advisors](https://newfrontieradvisors.com/media/t04a3oct/the-markowitz-optimization-enigma.pdf). The paper is mostly words. The derivations marked "not in the paper" were worked out for this note.

## Code first

| Where | What to look for |
|---|---|
| [`code/PyPortfolioOpt/pypfopt/efficient_frontier/efficient_frontier.py:472-511`](https://github.com/PyPortfolio/PyPortfolioOpt/blob/a6638d2e06dae6f444fd022cfd4b3c528902a85b/pypfopt/efficient_frontier/efficient_frontier.py#L472-L511) | `portfolio_performance` reports return, risk, and Sharpe ratio using the same estimates the optimizer just used. This is the number Michaud warns about. |
| [`code/PyPortfolioOpt/pypfopt/risk_models.py:172-204`](https://github.com/PyPortfolio/PyPortfolioOpt/blob/a6638d2e06dae6f444fd022cfd4b3c528902a85b/pypfopt/risk_models.py#L172-L204) | `sample_cov` is the plain input. Nothing records how many observations it came from. |
| [`code/Riskfolio-Lib/riskfolio/src/ParamsEstimation.py:1999-2050`](https://github.com/dcajasn/Riskfolio-Lib/blob/c710501582893bad08df3a9d02f804cb8bb8ef48/riskfolio/src/ParamsEstimation.py#L1999-L2050) | `bootstrapping` resamples the return history to see how far the mean and covariance could move. It puts a size on the error that the first two rows ignore. |
| [`code/skfolio/src/skfolio/moments/expected_returns/_shrunk_mu.py:239-249`](https://github.com/skfolio/skfolio/blob/f12502222bce8f38522a54537272beee593bdd20/src/skfolio/moments/expected_returns/_shrunk_mu.py#L239-L249) | The Bayes-Stein case, one of the fixes Michaud recommends. The weight on the target grows with the number of assets and falls with the number of observations. |
| [`code/skfolio/src/skfolio/model_selection/_walk_forward.py:29-44`](https://github.com/skfolio/skfolio/blob/f12502222bce8f38522a54537272beee593bdd20/src/skfolio/model_selection/_walk_forward.py#L29-L44) | `WalkForward` tests on data after the training window. It is the honest alternative to `portfolio_performance`. |

## Plain summary

By 1989 mean-variance optimization had been available for decades, yet many professional investors did not use it. Michaud calls this the enigma and asks whether they were right.

He lists real benefits first: optimizers handle constraints, control risk exposures, and process information quickly. He then sets aside the political explanations. If optimizers added value, he argues, firms that used them would eventually displace the others (p. 33).

His main point is that optimizers are "estimation-error maximizers" (p. 33). An optimizer overweights assets with large estimated returns, negative correlations, and small variances. Those are the assets most likely to have large estimation errors.

His evidence comes from a simulation by Jobson and Korkie with 20 stocks and 60 months of data. The true Sharpe ratio (expected return above the risk-free rate, divided by standard deviation) was:

| Portfolio | True Sharpe ratio |
|---|---:|
| Optimal with known parameters | 0.34 |
| Equal weights | 0.27 |
| Average of the portfolios optimized on estimates | 0.08 |

He notes a caveat: these portfolios allowed short sales, and a no-short-sale rule would narrow the gap (p. 34).

Other problems he raises are missing factors such as liquidity, inputs with very different reliability treated alike, unstable solutions from ill-conditioned covariance matrices, and non-uniqueness. The last one means many quite different portfolios are statistically as good as the "optimal" one (pp. 35-36).

He does not reject optimization. He recommends better inputs, such as Bayes-Stein shrinkage, a benchmark, and constraints that carry real information. He also allows that if so many priors and constraints are needed, simpler methods may often be better (p. 40).

## Key equations, step by step

**Symbols.** $\mu$ is the vector of true expected excess returns, $\Sigma$ the true covariance, $\gamma$ risk aversion, $N$ the number of assets, and $M$ the number of observations. A hat marks an estimate. $U(w)=\mu^\top w-\tfrac\gamma2w^\top\Sigma w$ is the investor's true utility.

### Error amplification with two assets (not in the paper)

Let both assets have standard deviation $\sigma$ and correlation $\rho$. The weights that sum to one are proportional to $\Sigma^{-1}\mu$, and

$$\Sigma^{-1}=\frac{1}{\sigma^2(1-\rho^2)}\begin{pmatrix}1&-\rho\cr -\rho&1\end{pmatrix}.$$

So $\Sigma^{-1}\mu\propto(\mu_1-\rho\mu_2,\enspace \mu_2-\rho\mu_1)^\top$. The two entries add up to $(1-\rho)(\mu_1+\mu_2)$. Therefore

$$w_1=\frac{\mu_1-\rho\mu_2}{(1-\rho)(\mu_1+\mu_2)} .$$

Suppose the truth is $\mu_1=\mu_2=8\%$ with $\rho=0.99$, so $w_1=1/2$. Estimate $\mu_1$ as 9% by mistake. Then $w_1=0.0108/0.0017\approx6.35$. A one-point error moves the weight from 50% to 635%. DeMiguel, Garlappi, and Uppal give this example in their footnote 8.

### Optimized performance is biased upward (not in the paper)

Assume $\Sigma$ is known and $\hat\mu$ has mean $\mu$ and covariance $\Sigma/M$.

1. The plug-in weights are $\hat w=\tfrac1\gamma\Sigma^{-1}\hat\mu$. The true optimum is $w^\ast =\tfrac1\gamma\Sigma^{-1}\mu$.
2. Let $S^2=\mu^\top\Sigma^{-1}\mu$. Substituting $w^\ast$ into $U$ gives $U(w^\ast)=S^2/(2\gamma)$.
3. The utility the optimizer *reports* uses $\hat\mu$ in place of $\mu$. It equals $\hat\mu^\top\Sigma^{-1}\hat\mu/(2\gamma)$.
4. For a random vector with mean $\mu$ and covariance $\Sigma/M$, $\mathbb E[\hat\mu^\top\Sigma^{-1}\hat\mu]=S^2+\operatorname{tr}(\Sigma^{-1}\Sigma)/M=S^2+N/M$. So the reported utility averages $\frac{1}{2\gamma}\big(S^2+\frac NM\big)$.
5. The utility the investor *gets* is $U(\hat w)=\tfrac1\gamma\mu^\top\Sigma^{-1}\hat\mu-\tfrac1{2\gamma}\hat\mu^\top\Sigma^{-1}\hat\mu$. Its average is $\frac{1}{2\gamma}\big(S^2-\frac NM\big)$.

The report is too high by $\frac{N}{2\gamma M}$ and the outcome is too low by the same amount. The gap of $\frac{N}{\gamma M}$ depends only on assets per observation. This makes Michaud's statement on p. 34 precise: measured characteristics of an optimized portfolio may be significantly biased if they are part of the objective.

### The information coefficient adjustment (Michaud's appendix)

A forecast $\alpha_i$ for stock $i$ should be on the same scale as the outcome $A_i$. Regress outcomes on forecasts, with both having cross-sectional mean zero: $A_i=d\thinspace \alpha_i+\varepsilon_i$. The least-squares slope is

$$d=\frac{\operatorname{Cov}(A,\alpha)}{\operatorname{Var}(\alpha)}=\frac{{\rm IC}\thinspace \sigma(A)\thinspace \sigma(\alpha)}{\sigma(\alpha)^2}={\rm IC}\thinspace \frac{\sigma(A)}{\sigma(\alpha)} .$$

IC, the information coefficient, is the correlation between forecast and outcome. In his example $\sigma(\alpha)=3\%$, $\sigma(A)=30\%$, and ${\rm IC}=0.1$, so $d=1$. No shrinkage is needed. Multiplying by IC alone would be a mistake there.

## What to question, and open ideas

- **The main evidence is one simulation by other authors.** It uses 20 stocks, 60 months, and no short-sale limit. The paper reports it but does not extend it.
- **"Maximizer" is used loosely.** The optimizer does not maximize error. It maximizes estimated utility, and the error comes along. The derivation above gives the average effect. It is not the worst case.
- **Non-uniqueness cuts both ways.** If a whole region of portfolios is equally good, you can pick the one that is easiest to explain or cheapest to trade. Michaud says this himself (p. 37).
- **Open idea: average error against worst-case error.** For any mean error $\epsilon=\hat\mu-\mu$ with known $\Sigma$, the utility lost is exactly $\frac1{2\gamma}\epsilon^\top\Sigma^{-1}\epsilon$. If $\epsilon$ is sampling noise, its covariance is $\Sigma/M$ and the average is $\frac N{2\gamma M}$, whatever the eigenvalues of $\Sigma$ are. If an adversary picks $\epsilon$ with $|\epsilon|\le\rho$, the loss is $\frac{\rho^2}{2\gamma\thinspace \lambda_{\min}(\Sigma)}$. So ill-conditioning costs nothing on average in this model and everything in the worst case. A theory paper could work out which of the two describes real forecast errors, for example errors from a learned model.

## Check yourself

1. Which assets does an optimizer tend to overweight, and why are those the ones with large errors?
2. Why does equal weighting have a true Sharpe ratio of 0.27 in the Jobson-Korkie simulation with no estimation at all, while the optimized portfolio has 0.08?
3. In the two-asset formula, what happens to the sensitivity of $w_1$ as $\rho\to1$? Connect this to the eigenvalues of $\Sigma$.
4. Reproduce steps 3-5 of the bias derivation. Where does the assumption that $\Sigma$ is known enter?
5. When does the IC adjustment not shrink the forecasts?
