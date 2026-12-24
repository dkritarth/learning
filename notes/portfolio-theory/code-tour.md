# Code tour

Five repositories, chosen so that each one teaches something the others do not. Links point to the exact version these notes were written against, so line numbers will not drift. After running the fetch script you have the same files under `code/`.

Read the code. Do not install or run it from here.

## The repositories

| Repository | License | Why it is here | Used in notes |
|---|---|---|---|
| [PyPortfolioOpt](https://github.com/PyPortfolio/PyPortfolioOpt) | MIT | The clearest classical mean-variance code. Start here. | 1, 2, 3, 4 |
| [covShrinkage](https://github.com/pald22/covShrinkage) | MIT, with BSD notices in files | Ledoit and Wolf's own estimators, translated from their Matlab code. Tiny. | 3 |
| [skfolio](https://github.com/skfolio/skfolio) | BSD-3-Clause | scikit-learn style. Best source for uncertainty sets, equal weights, and walk-forward testing. | 1b, 2, 3, 4, 5 |
| [Riskfolio-Lib](https://github.com/dcajasn/Riskfolio-Lib) | BSD-3-Clause | Worst-case mean-variance written out with box and ellipsoid sets, plus bootstrap estimates of their size. | 2, 5 |
| [cvxportfolio](https://github.com/cvxgrp/cvxportfolio) | GPL-3.0 | From Stephen Boyd's group at Stanford. Shows forecast-error penalties and factor models inside a trading simulator. | 1b, 4, 5 |

The cvxportfolio license matters if you reuse code. A program that includes GPL code must be shared under the GPL if you distribute it.

## A route through the code

1. **The classical problem.** [`code/PyPortfolioOpt/pypfopt/efficient_frontier/efficient_frontier.py:418-470`](https://github.com/PyPortfolio/PyPortfolioOpt/blob/a6638d2e06dae6f444fd022cfd4b3c528902a85b/pypfopt/efficient_frontier/efficient_frontier.py#L418-L470). Find the objective and the two constraints. Then read [note 1](01-markowitz/README.md).
2. **The input.** [`code/PyPortfolioOpt/pypfopt/risk_models.py:172-204`](https://github.com/PyPortfolio/PyPortfolioOpt/blob/a6638d2e06dae6f444fd022cfd4b3c528902a85b/pypfopt/risk_models.py#L172-L204). Notice that the sample covariance is one line of real work and carries no error estimate.
3. **The problem.** [`code/PyPortfolioOpt/pypfopt/efficient_frontier/efficient_frontier.py:472-511`](https://github.com/PyPortfolio/PyPortfolioOpt/blob/a6638d2e06dae6f444fd022cfd4b3c528902a85b/pypfopt/efficient_frontier/efficient_frontier.py#L472-L511). The reported performance uses the same estimates as the optimizer. Then read [note 2](02-michaud/README.md).
4. **Fix the covariance.** [`code/covShrinkage/covCor.py:66-117`](https://github.com/pald22/covShrinkage/blob/f33ae8c410517de0b80f505193fa88de2e439d82/covCor.py#L66-L117). Follow `target`, `pihat`, `rhohat`, `gammahat`, `shrinkage`. Then read [note 3](03-ledoit-wolf/README.md).
5. **The benchmark to beat.** [`code/skfolio/src/skfolio/optimization/naive/_naive.py:256-274`](https://github.com/skfolio/skfolio/blob/f12502222bce8f38522a54537272beee593bdd20/src/skfolio/optimization/naive/_naive.py#L256-L274). Then read [note 4](04-demiguel-garlappi-uppal/README.md).
6. **Fix the optimizer.** [`code/Riskfolio-Lib/riskfolio/src/Portfolio.py:5115-5132`](https://github.com/dcajasn/Riskfolio-Lib/blob/c710501582893bad08df3a9d02f804cb8bb8ef48/riskfolio/src/Portfolio.py#L5115-L5132) and [`code/skfolio/src/skfolio/uncertainty_set/_model/_uncertainty_set.py:21-75`](https://github.com/skfolio/skfolio/blob/f12502222bce8f38522a54537272beee593bdd20/src/skfolio/uncertainty_set/_model/_uncertainty_set.py#L21-L75). The second has a good explanation of norm balls and dual norms in its comments. Then read [note 5](05-goldfarb-iyengar/README.md).

## The same idea in different repositories

| Idea | Compare |
|---|---|
| Bayes-Stein or James-Stein means | [`code/skfolio/src/skfolio/moments/expected_returns/_shrunk_mu.py:223-249`](https://github.com/skfolio/skfolio/blob/f12502222bce8f38522a54537272beee593bdd20/src/skfolio/moments/expected_returns/_shrunk_mu.py#L223-L249) |
| Constant-correlation shrinkage | [`code/covShrinkage/covCor.py:66-117`](https://github.com/pald22/covShrinkage/blob/f33ae8c410517de0b80f505193fa88de2e439d82/covCor.py#L66-L117) and [`code/PyPortfolioOpt/pypfopt/risk_models.py:602-655`](https://github.com/PyPortfolio/PyPortfolioOpt/blob/a6638d2e06dae6f444fd022cfd4b3c528902a85b/pypfopt/risk_models.py#L602-L655) |
| Box uncertainty on the mean | [`code/Riskfolio-Lib/riskfolio/src/Portfolio.py:5115-5132`](https://github.com/dcajasn/Riskfolio-Lib/blob/c710501582893bad08df3a9d02f804cb8bb8ef48/riskfolio/src/Portfolio.py#L5115-L5132) and [`code/cvxportfolio/cvxportfolio/returns.py:239-306`](https://github.com/cvxgrp/cvxportfolio/blob/351c782b9b8b395c1a5f886b77e0d55f1bc9396e/cvxportfolio/returns.py#L239-L306) |
| Ellipsoid uncertainty on the mean | [`code/skfolio/src/skfolio/uncertainty_set/_empirical.py:157-172`](https://github.com/skfolio/skfolio/blob/f12502222bce8f38522a54537272beee593bdd20/src/skfolio/uncertainty_set/_empirical.py#L157-L172) and [`code/Riskfolio-Lib/riskfolio/src/Portfolio.py:5115-5132`](https://github.com/dcajasn/Riskfolio-Lib/blob/c710501582893bad08df3a9d02f804cb8bb8ef48/riskfolio/src/Portfolio.py#L5115-L5132) |
| Worst case over several risk models | [`code/cvxportfolio/cvxportfolio/risks.py:474-521`](https://github.com/cvxgrp/cvxportfolio/blob/351c782b9b8b395c1a5f886b77e0d55f1bc9396e/cvxportfolio/risks.py#L474-L521) |
| Equal weights | [`code/skfolio/src/skfolio/optimization/naive/_naive.py:256-274`](https://github.com/skfolio/skfolio/blob/f12502222bce8f38522a54537272beee593bdd20/src/skfolio/optimization/naive/_naive.py#L256-L274) and [`code/cvxportfolio/cvxportfolio/policies.py:555-591`](https://github.com/cvxgrp/cvxportfolio/blob/351c782b9b8b395c1a5f886b77e0d55f1bc9396e/cvxportfolio/policies.py#L555-L591) |

## Traps to know about

- "Ledoit-Wolf" names several estimators. The default in PyPortfolioOpt and the class in skfolio shrink toward a multiple of the identity, not toward constant correlation.
- `covCor.py` runs code at import time that opens a file on its translator's computer.
- In Riskfolio-Lib, `cp.trace(sigma @ w)` at [`code/Riskfolio-Lib/riskfolio/src/Portfolio.py:5165-5166`](https://github.com/dcajasn/Riskfolio-Lib/blob/c710501582893bad08df3a9d02f804cb8bb8ef48/riskfolio/src/Portfolio.py#L5165-L5166) looks like a typo for `W`. This has not been tested by running it.
