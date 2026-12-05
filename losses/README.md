# Choosing a loss, and minimizing it

A model is one hypothesis picked from a hypothesis space, and the loss decides which
one gets picked. This folder writes out the common losses, shows which single
prediction each one prefers, runs empirical risk minimization (ERM) three ways on one
problem, and works out how big a gradient-descent step can be before it blows up.

> Concept from BU DX601 (Math for Data Science), Week 14: hypotheses, loss functions and
> empirical risk minimization. Builds on [`mle-least-squares/`](../mle-least-squares/)
> (why squared error = Gaussian likelihood) and [`eigen/`](../eigen/).

## What's inside (`loss_functions.py`)

| Function | What it does |
|----------|--------------|
| `mse`, `mae`, `rmse` | squared, absolute and root-mean-squared error |
| `huber(y, yhat, delta)` | ½r² for small misses, δ(\|r\| − δ/2) for big ones |
| `bce(t, p)` | binary cross-entropy: −ln of the probability given to what happened |
| `best_constant(y, loss)` | the one number to predict everywhere: mean, median, or Huber's |
| `erm_search(menu, y)` | ERM by trying every hypothesis on the menu |
| `normal_equation(X, y)` | exact least squares, solving (XᵀX)θ = Xᵀy |
| `mse_gradient`, `gradient_descent` | (2/n)Xᵀ(Xθ − y), and θ ← θ − η∇L |
| `max_stable_step(X)` | 2/λ_max of the MSE's curvature: the step size limit |
| `polynomial_terms(k, d)`, `collapse_bilinear` | counting parameters, and why the count can lie |

## Run it

```bash
pip install -r requirements-dev.txt
python losses/loss_functions.py
pytest losses
```

```
best constant       mean     median   huber(δ=5)
          clean     30.12    30.29    30.10
  + one outlier     36.70    30.46    30.25
outcome 1, predicted P(1) = 0.40: cross-entropy 0.92
outcome 1, predicted P(1) = 0.10: cross-entropy 2.30
outcome 1, predicted P(1) = 0.01: cross-entropy 4.61

normal equation  [ 3.812  1.534 -1.975]
gradient descent [ 3.812  1.534 -1.975]  (η = 0.9 × limit)
search over the slope of x1: b=1.5
residuals sum to -3.3e-14 (there's an intercept)
η = 0.50 × 2/λmax: loss after 300 steps 1.49
η = 0.99 × 2/λmax: loss after 300 steps 1.19
η = 1.01 × 2/λmax: loss after 300 steps 3.68e+04
```

One value of 300 among forty values near 30 drags the mean up by 6.6. The median and
Huber's constant barely move.

## Which loss, when

| Loss | Best constant | Use it when |
|------|---------------|-------------|
| **MSE** | the mean | big misses really are worse than several small ones (a forecast that's off by 10 causes far more than 10× the trouble), and the noise is roughly bell-shaped. It's also what least squares and the normal equation solve |
| **RMSE** | the mean | the same choice as MSE; report it when you want the error in y's units |
| **MAE** | the median | each unit of error costs the same: minutes late, dollars over budget. It's also the safer choice when a few values are wild |
| **Huber** | median-like for small δ, the mean for large δ | most errors are ordinary noise but a few are spikes you don't want to steer the fit: sensor glitches, a holiday in sales data. δ is "how big a miss still counts as normal" |
| **Cross-entropy** | the share of 1s | the model outputs a probability. It charges a lot for confidence in the wrong answer: 4.61 for putting 1% on what happened, 0.92 for 40% |

Beyond "outliers are data errors": pick the loss whose cost matches what a mistake
costs **you**. If being 20 minutes late costs twice what 10 minutes does, that's MAE. If
it costs four times as much, that's MSE. If small misses are fine but every big miss
costs about the same, that's Huber.

Huber's best constant is **not** always between the median and the mean. On a skewed
sample it can land just outside, which is why `best_constant` computes it (bisection
on the slope) instead of assuming. The tests check it against a brute-force search.

## ERM three ways, one answer

Empirical risk minimization means picking the hypothesis with the lowest training loss.
The tests run all three ways on random regression problems and get the same θ:

1. **Search** a menu of candidates (`erm_search`). Exact, but only for a small menu.
2. **Gradient descent**: walk downhill, θ ← θ − η∇L.
3. **The normal equation**: solve (XᵀX)θ = Xᵀy directly. It matches `np.linalg.lstsq`.

With an intercept column, the residuals of the least-squares fit sum to exactly 0: the
intercept's row of the normal equation says Σ(yᵢ − ŷᵢ) = 0. Without one they don't,
and a test shows it.

## Where the 2/n comes from

MSE is L(θ) = (1/n)·Σ(xᵢ·θ − yᵢ)². Differentiating a square brings down a 2, and the 1/n
average just comes along:

```
∂L/∂θ = (1/n)·Σ 2(xᵢ·θ − yᵢ)·xᵢ = (2/n)·Xᵀ(Xθ − y)
```

A test checks this against a numerical derivative. Some books minimize ½·MSE or the sum
instead of the mean. That changes the gradient's size, so the same η behaves
differently.

## How big a step is too big

MSE is a bowl with the same curvature everywhere, the Hessian H = (2/n)·XᵀX. From the
optimum, the error after one step is e ← (I − ηH)·e. Along each eigenvector of H it's
multiplied by (1 − ηλ) every step, so it shrinks only if |1 − ηλ| < 1:

```
gradient descent on MSE converges  ⇔  η < 2 / λ_max(H)
```

The steepest direction sets the limit. The demo shows it: at 1.01 × the limit the loss
reaches 36,800 after 300 steps, and at 0.99 × it converges. Below the limit, every step
lowers the loss, and a test checks that on every step.

**Too small is slow, though.** The flattest direction (λ_min) shrinks by (1 − ηλ_min)
per step. With η = 0.5 × the limit, the demo is still at 1.49 after 300 steps, while
0.99 × the limit has reached 1.19. The ratio λ_max/λ_min (the condition number) is why
unscaled features make gradient descent crawl. The 1-D version of this,
on (x − 3)², is in [`mle-least-squares/`](../mle-least-squares/).

## Parameters vs flexibility

- A degree-d polynomial in one input has d + 1 parameters and can pass through any d + 1
  points with different x's. With k inputs, a full degree-d polynomial has C(k + d, d)
  terms; the tests count them by listing every term.
- The count can overstate flexibility. θᵀ(Ax) has k + k² parameters, but
  θᵀ(Ax) = (Aᵀθ)ᵀx, so it's the k-parameter linear function βᵀx with β = Aᵀθ. A test
  shows that a different (θ, A) with the same Aᵀθ gives exactly the same predictions.

## Tests

`tests/test_loss_functions.py` (40 tests), on random data:
- **The losses:** by hand; MSE charging 10× for one big miss; Huber's two pieces meeting
  smoothly and reducing to ½·MSE and δ·MAE; cross-entropy never negative, equal to the
  Bernoulli negative log-likelihood, and largest for confident wrong answers.
- **Best constants:** mean, median and Huber's against a brute-force search, including the
  flat stretch an even count gives MAE; one outlier moving the mean by about 100 and the
  median by less than 1.
- **ERM:** search, gradient descent and the normal equation agreeing; residuals summing to
  0 only with an intercept; the gradient against a numerical derivative.
- **Step size:** every step lowering the loss below the limit, blow-ups just above it, and
  small steps being slower.
- **Flexibility:** polynomial term counts, exact fits through d + 1 points, and the
  bilinear model collapsing to a linear one.
