# ml-from-scratch

Machine learning and the math underneath it, implemented from scratch in Python
and checked against NumPy and closed-form answers. The goal is to understand
*why* a method works, not just call a library.

Each folder is self-contained, with its own README, code and tests.

## Index

| Topic | What it shows | Source |
|-------|---------------|--------|
| [MLE → least squares](mle-least-squares/) | Likelihood, the log trick, Gaussian MLE, why least squares *is* MLE, gradient-descent step sizes | DX601 Week 7 |
| [Vector similarity](vector-similarity/) | L1/L2/max norms, Euclidean vs cosine, nearest neighbors in pure Python and NumPy, why feature scaling matters | DX601 Week 8 |
| [Gaussian elimination](gaussian-elimination/) | Row reduction with exact fractions and a step trace; 0/1/∞ solutions, parametric form, inverse via `[A \| I]`; messy equations → `Ax = b`; row vs column view of `Ax`; triangular solves, LU and the n³ vs n² cost; quadratic minima | DX601 Week 9 |
| [Vector spaces](vector-spaces/) | Null spaces, pivots and columns − rank; equations for a span; intersections; span, rank and coordinates; Gram-Schmidt (classical vs modified, and where classical breaks); projections onto lines and subspaces; why `PP = P` isn't enough for the closest point; PCA preview and why it centers | DX601 Week 10 |
| [Determinants](determinants/) | Determinant as an area scale factor, the box proof of ad − bc, signed area and mirroring, exact det from LU pivots and row swaps, row-operation rules, why rows of A⁻¹ are recipes; cofactor expansion and Cramer's rule with measured n! vs n³ vs n⁴ costs; det vs area | DX601 Week 11 |
| [Eigenvalues and eigenvectors](eigen/) | 2×2 eigenvalues from trace and det (exact when clean), eigenvectors with the swap-and-negate rule, rotations, shears and repeated eigenvalues, power iteration for λ₁ | DX601 Week 12 |
| [Markov chains](markov/) | Exact steady states (swap-and-flip, normalize by the sum), chains that never settle, how fast a chain forgets its start (\|λ₂\|), Aᵏy from eigen-pieces, eigenvalue rules for A², A + cI, cA, A⁻¹ | DX601 Week 12 |
| [PCA](pca/) | PCA from the covariance matrix with its invariants checked on random data, how many components, why units matter, coordinates and reconstruction error, random projection, two-class LDA | DX601 Week 13 |
| [Choosing a loss](losses/) | MSE, MAE, RMSE, Huber and cross-entropy written out; the constant each prefers (mean, median, Huber's); ERM by search, gradient descent and the normal equation; where the 2/n comes from; the step-size limit 2/λ_max; parameters vs flexibility | DX601 Week 14 |

## Run it

```bash
pip install -r requirements-dev.txt
ruff check .
pytest
```

## Workflow

Work happens on `feat/*` branches off `dev`, then is promoted `dev` → `qa` → `main`
through pull requests. CI runs ruff and pytest on every PR.
