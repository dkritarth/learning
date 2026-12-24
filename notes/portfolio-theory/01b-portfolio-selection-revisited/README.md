# 1b. Portfolio Selection Revisited (companion to Markowitz)

> **Paper.** Alex Shkolnik, Alec Kercheval, Hubeyb Gurdogan, Lisa R. Goldberg, and Haim Bar, "Portfolio Selection Revisited: In memory of Harry M. Markowitz", *Annals of Operations Research*, 2024, [doi.org/10.1007/s10479-024-06340-7](https://doi.org/10.1007/s10479-024-06340-7). This note is based on the full [copy from Berkeley's Consortium for Data Analytics in Risk (CDAR)](https://cdar.econ.berkeley.edu/sites/default/files/publications/portfolio_selection_revisited.pdf), marked "forthcoming", including its appendices.

## Code first

None of the repositories in the code tour appears to implement this paper's method. They do contain the two pieces it modifies, so you can see exactly where the change would go.

| Where | What to look for |
|---|---|
| [`code/cvxportfolio/cvxportfolio/risks.py:415-448`](https://github.com/cvxgrp/cvxportfolio/blob/351c782b9b8b395c1a5f886b77e0d55f1bc9396e/cvxportfolio/risks.py#L415-L448) | `FactorModelCovariance.values_in_time` builds a covariance from the top eigenvectors plus a diagonal. This is close to the paper's Recipe 1 (principal component analysis, PCA). |
| [`code/cvxportfolio/cvxportfolio/risks.py:450-471`](https://github.com/cvxgrp/cvxportfolio/blob/351c782b9b8b395c1a5f886b77e0d55f1bc9396e/cvxportfolio/risks.py#L450-L471) | The risk becomes a small sum of squares, one per factor, plus a diagonal part. Only the span of the factors matters to the optimizer's hedging. |
| [`code/skfolio/src/skfolio/moments/expected_returns/_shrunk_mu.py:223-238`](https://github.com/skfolio/skfolio/blob/f12502222bce8f38522a54537272beee593bdd20/src/skfolio/moments/expected_returns/_shrunk_mu.py#L223-L238) | The James-Stein case shrinks the sample means toward a target. The paper's Recipe 2 starts from this idea, with a different formula for the amount of shrinkage. |

A useful exercise is to write the paper's equations (17)-(19) as a function that takes the eigenvector matrix from the first row and returns a corrected one.

## Plain summary

The paper asks what goes wrong when you estimate a covariance matrix with a factor model and then optimize against it. A factor model says each return is driven by a few common factors plus independent noise. PCA estimates the factors from the top eigenvectors of the sample covariance.

The authors measure the damage with the *volatility ratio*: the risk the optimizer reports, divided by the true risk of the portfolio it chose. A value of 1 is honest. They show that under their conditions the ratio falls toward 0 at rate $1/\sqrt p$, where $p$ is the number of assets. More assets make the risk report worse.

The cause is specific. Errors in the factor variances and in the specific (asset-level) variances do not cause the collapse. Errors in the *directions* of the factors do. The optimizer thinks it has hedged the factors, but it has hedged slightly wrong directions, and the leftover factor risk does not diversify away.

The fix is James-Stein-Markowitz (JSM). It shrinks the sample eigenvectors toward the span of the constraint vectors, which here are the expected-return vector and the vector of ones. The optimizer's own constraints tell you where to shrink.

In simulations with seven factors, 125 daily observations, and 400 repetitions, the results are:

| Assets $p$ | True risk, oracle | True risk, PCA | Ratio, PCA | True risk, JSM | Ratio, JSM |
|---:|---:|---:|---:|---:|---:|
| 500 | 6.33 | 8.66 | 0.77 | 7.93 | 1.26 |
| 1,000 | 4.73 | 7.78 | 0.61 | 6.10 | 1.17 |
| 3,000 | 2.78 | 6.68 | 0.40 | 3.80 | 1.09 |
| 100,000 | 0.50 | 6.29 | 0.07 | 0.81 | 1.02 |

Risks are annual percentages from the paper's Table 1. "Oracle" means the optimizer was given the true parameters.

## Key equations, step by step

**Symbols.** $p$ is the number of assets and $n$ the number of observations. $r=\beta f+\epsilon$ is the factor model with $k$ factors $f$, exposures $\beta\in\mathbb R^{p\times k}$, factor covariance $\Phi$, and diagonal noise covariance $\Delta$. The true covariance is $\Sigma=\beta\Phi\beta^\top+\Delta$. Hats mark estimates. $e$ is the vector of ones.

### The volatility ratio

For the optimized portfolio $w$, the reported variance is $w^\top\hat\Sigma w$ and the true variance is $w^\top\Sigma w$. So

$$\mathcal V^2=\frac{w^\top\hat\beta\hat\Phi\hat\beta^\top w+w^\top\hat\Delta w}{w^\top\beta\Phi\beta^\top w+w^\top\Delta w}.$$

### Why it collapses: the one-factor case

The paper treats the general case in Appendix A. Here is the same argument for one factor, $\hat\Delta=\Delta=\delta^2I$, and the minimum variance portfolio. This reduction was worked out for this note.

1. Let $b=\beta/|\beta|$ be the true direction, $h$ the estimated unit eigenvector, and $q=e/\sqrt p$.
2. The minimum variance weights are proportional to $\hat\Sigma^{-1}e$. By the Sherman-Morrison formula, for a large factor variance, $\hat\Sigma^{-1}e$ is close to $\delta^{-2}(e-(h^\top e)h)$. Normalizing so that $e^\top w=1$,
$$w\approx\frac1{\sqrt p}\thinspace \frac{q-(h^\top q)h}{1-(h^\top q)^2}.$$
3. The optimizer believes it has no factor risk, because $h^\top w\approx0$. Its reported variance is mostly noise, $\delta^2|w|^2=O(1/p)$.
4. The true factor exposure is $b^\top w=\mathcal E/\sqrt p$ with
$$\mathcal E=\frac{b^\top q-(h^\top q)(h^\top b)}{1-(h^\top q)^2}.$$
5. The true factor variance is $\sigma_f^2|\beta|^2(b^\top w)^2=\sigma_f^2\thinspace \frac{|\beta|^2}{p}\thinspace \mathcal E^2$. Since $|\beta|^2$ grows like $p$, this does not shrink unless $\mathcal E\to0$.
6. Divide step 3 by step 5. The squared ratio is of order $1/(p\thinspace \mathcal E^2)$, so $\mathcal V$ falls like $1/\sqrt p$. This is the paper's equation (7), where the bias is called $M_p$.

You can check the rate against the table. Multiplying the PCA ratio by $\sqrt p$ gives about 17, 19, 22, and 22, so it levels off as predicted.

### Why PCA has this bias, and why shrinking the vector fixes it

With $n$ fixed and $p$ large, the noise in $h$ is almost orthogonal to any fixed direction. So $h^\top q\approx\psi\thinspace b^\top q$ and $h^\top b\approx\psi$ for some $\psi<1$. The numerator of $\mathcal E$ becomes $(1-\psi^2)\thinspace b^\top q$, which is not zero.

Now replace $h$ by $\tilde h$, the normalized projection of $b$ onto the span of $h$ and $q$. Then $b=c\tilde h+u$ with $u$ orthogonal to both $\tilde h$ and $q$. So $b^\top q=c\thinspace \tilde h^\top q$ and $b^\top\tilde h=c$. The numerator is $c\thinspace \tilde h^\top q-(\tilde h^\top q)\thinspace c=0$. The bias is gone. The remaining work is to estimate that projection from data.

### The recipe

For the means, with $\bar r$ the sample mean, target $m$, and estimated noise level $\nu^2$ (equations 11-14):

$$\hat\mu_{\rm JS}=c\thinspace \bar r+(1-c)\thinspace m,\qquad c=1-\frac{\nu^2}{|\bar r-m|^2}.$$

For the matrix $\bar H$ of scaled eigenvectors the form is the same, with a matrix in place of $c$ (equations 17-19):

$$H_{\rm JSM}=\bar H C+M(I-C),\qquad C=I-\nu^2J^{-1},\qquad J=(\bar H-M)^\top\Delta^{-1}(\bar H-M),$$

$$M=A(A^\top\Delta^{-1}A)^{-1}A^\top\Delta^{-1}\bar H,\qquad A=(\hat\mu\enspace \enspace e).$$

$M$ is the projection of $\bar H$ onto the span of the constraint vectors, measured in the $\Delta^{-1}$ inner product.

## What to question, and open ideas

- **The simulations match the assumptions.** Returns are normal, independent over time, with constant parameters, and $k$ is known. The paper says it does not address a wrong number of factors. There is no test on real data.
- **The Sharpe ratio is still overstated.** The ratio of reported to true Sharpe ratio for JSM rises from 1.17 to 1.42 as $p$ grows. The text says it is "close to 1". Risk is fixed, but the error in the means is not.
- **The proof does not cover the case they run.** The bias is proved to vanish when $\hat\Delta$ is a scalar matrix or independent of the data. The recipe uses a data-dependent $\hat\Delta$, and the paper relies on the simulations for that case.
- **A likely typo.** After equation (30), the text calls $\beta^+$ the pseudo-inverse of $\Delta$. The projection only makes sense with the pseudo-inverse of $\beta$.
- **Open idea: worst-case directions.** The bias $\mathcal E$ measures how far one estimated direction is from the truth, seen through the constraint. An adversary who can rotate $h$ by a small angle will choose the rotation that maximizes $\mathcal E$. Is the JSM direction also the minimax answer over a cone of directions around $h$? If so, shrinkage and robust optimization agree here.
- **Open idea: ensembles.** A weather ensemble has few members and a very large state, the same $n\ll p$ setting. A linear functional of the state, such as regional rainfall, plays the role of the constraint vector.

## Check yourself

1. The PCA portfolio's reported risk is far below its true risk. Which term of the true variance fails to shrink with $p$?
2. Why does getting the factor variance $\Phi$ exactly right not fix the volatility ratio?
3. In the one-factor case, show that $\mathcal E=0$ when $h=b$.
4. Why is the vector of ones a sensible shrinkage target for the eigenvectors here? What would you use if the problem had a sector constraint?
5. Using the table, compare JSM with the oracle at $p=3{,}000$. How much of the gap between PCA and the oracle does JSM close?
