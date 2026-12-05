"""Losses, the constant each one prefers, and empirical risk minimization (ERM).

    mse, mae, rmse, huber, bce        the losses, written out
    best_constant(y, loss)            the single prediction with the lowest loss:
                                      mean (MSE), median (MAE); Huber acts like the
                                      median for small δ and the mean for large δ
    erm_search(menu, y, loss)         pick the hypothesis with the lowest training loss
    mse_gradient(theta, X, y)         (2/n) Xᵀ(Xθ − y): where the 2/n comes from
    max_stable_step(X)                2 / λ_max of the MSE Hessian: the largest step
                                      size gradient descent can take without blowing up
    gradient_descent(X, y, eta)       θ ← θ − η ∇L, with the loss after every step
    normal_equation(X, y)             the exact least-squares answer

Every prediction here is yhat = X @ theta with a column of ones in X for the
intercept (with_intercept adds it).
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from math import comb

import numpy as np

Loss = Callable[[np.ndarray, np.ndarray], float]


# --- the losses -----------------------------------------------------------------------

def mse(y, yhat) -> float:
    """Mean squared error: a miss of 10 costs 100 times a miss of 1."""
    return float(np.mean((np.asarray(yhat, float) - np.asarray(y, float)) ** 2))


def mae(y, yhat) -> float:
    """Mean absolute error: every unit of error costs the same."""
    return float(np.mean(np.abs(np.asarray(yhat, float) - np.asarray(y, float))))


def rmse(y, yhat) -> float:
    """√MSE: the MSE story, back in y's units."""
    return float(np.sqrt(mse(y, yhat)))


def huber(y, yhat, delta: float = 1.0) -> float:
    """Squared for small misses, linear for big ones; δ is where it switches.

    ½r² when |r| ≤ δ, δ(|r| − δ/2) beyond: the two pieces meet with the same value
    and slope at |r| = δ, so it's smooth like MSE near 0 and calm like MAE far out.
    """
    if delta <= 0:
        raise ValueError("delta must be positive")
    r = np.abs(np.asarray(yhat, float) - np.asarray(y, float))
    return float(np.mean(np.where(r <= delta, 0.5 * r**2, delta * (r - delta / 2))))


def bce(t, p, eps: float = 1e-12) -> float:
    """Binary cross-entropy: −ln of the probability given to what actually happened.

    t holds 0/1 outcomes, p the predicted P(t = 1). Probabilities are clipped to
    [eps, 1 − eps] so a certain-and-wrong prediction costs a lot, not infinity.
    """
    t = np.asarray(t, float)
    if not np.isin(t, (0.0, 1.0)).all():
        raise ValueError("outcomes must be 0 or 1")
    p = np.clip(np.asarray(p, float), eps, 1 - eps)
    return float(-np.mean(t * np.log(p) + (1 - t) * np.log(1 - p)))


LOSSES: dict[str, Loss] = {"mse": mse, "mae": mae, "rmse": rmse, "huber": huber}


# --- the best constant --------------------------------------------------------------

def huber_constant(y, delta: float = 1.0, tol: float = 1e-10) -> float:
    """The constant c with the lowest Huber loss.

    The loss is convex in c and its slope is −mean(clip(y − c, −δ, δ)), which only
    rises as c grows, so bisection on the slope between min(y) and max(y) finds it.
    """
    y = np.asarray(y, float)
    lo, hi = float(y.min()), float(y.max())
    while hi - lo > tol * max(1.0, abs(lo), abs(hi)):
        mid = (lo + hi) / 2
        if np.mean(np.clip(y - mid, -delta, delta)) > 0:  # loss still falling: go right
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


def best_constant(y, loss: str = "mse", delta: float = 1.0) -> float:
    """The single number to predict for every row: mean (MSE), median (MAE) or Huber's.

    Huber's is the mean when δ is larger than every distance from it, and behaves like
    the median as δ shrinks. It is NOT always between the two (a skewed sample can put
    it outside), so it's computed, not guessed.

    For MAE with an even count, every value between the two middle numbers ties;
    the median (their midpoint) is the usual pick.
    """
    y = np.asarray(y, float)
    if loss in ("mse", "rmse"):
        return float(y.mean())
    if loss == "mae":
        return float(np.median(y))
    if loss == "huber":
        return huber_constant(y, delta)
    raise ValueError(f"unknown loss {loss!r}; choose from {sorted(LOSSES)}")


# --- empirical risk minimization ------------------------------------------------------

def erm_search(menu: Mapping[str, np.ndarray], y, loss: Loss = mse
               ) -> tuple[str, dict[str, float]]:
    """ERM by trying every option: each menu item is a hypothesis's predictions."""
    if not menu:
        raise ValueError("the menu of hypotheses is empty")
    losses = {name: loss(y, yhat) for name, yhat in menu.items()}
    return min(losses, key=losses.get), losses


def with_intercept(X) -> np.ndarray:
    """Put a column of ones in front, so θ₀ works as the intercept."""
    X = np.asarray(X, float)
    X = X[:, None] if X.ndim == 1 else X
    return np.column_stack([np.ones(len(X)), X])


def normal_equation(X, y) -> np.ndarray:
    """Exact least squares: solve (XᵀX) θ = Xᵀy (no explicit inverse)."""
    X, y = np.asarray(X, float), np.asarray(y, float)
    return np.linalg.solve(X.T @ X, X.T @ y)


def mse_gradient(theta, X, y) -> np.ndarray:
    """∇ of (1/n)·Σ(xᵢ·θ − yᵢ)² is (2/n)·Xᵀ(Xθ − y).

    The 2 comes from differentiating the square; the 1/n is the averaging, carried
    through unchanged. Drop either and the step size you need changes with it.
    """
    X, y = np.asarray(X, float), np.asarray(y, float)
    return (2 / len(y)) * X.T @ (X @ np.asarray(theta, float) - y)


def mse_hessian(X) -> np.ndarray:
    """The MSE's curvature, the same everywhere: (2/n)·XᵀX."""
    X = np.asarray(X, float)
    return (2 / len(X)) * X.T @ X


def max_stable_step(X) -> float:
    """The step size η above which gradient descent on MSE blows up: 2 / λ_max.

    The error from the optimum evolves as e ← (I − ηH)e with H the Hessian, so along
    each eigenvector it's multiplied by (1 − ηλ) every step. That shrinks only if
    |1 − ηλ| < 1, i.e. η < 2/λ, and the steepest direction (λ_max) sets the limit.
    """
    return float(2 / np.linalg.eigvalsh(mse_hessian(X)).max())


def gradient_descent(X, y, eta: float, steps: int = 500, theta0=None
                     ) -> tuple[np.ndarray, list[float]]:
    """θ ← θ − η∇L, returning the final θ and the loss before each step and at the end."""
    if steps < 1:
        raise ValueError("steps must be at least 1")
    X, y = np.asarray(X, float), np.asarray(y, float)
    theta = np.zeros(X.shape[1]) if theta0 is None else np.asarray(theta0, float).copy()
    history = [mse(y, X @ theta)]
    for _ in range(steps):
        theta = theta - eta * mse_gradient(theta, X, y)
        history.append(mse(y, X @ theta))
        if not np.isfinite(history[-1]):
            break
    return theta, history


# --- how flexible is a hypothesis space? --------------------------------------------

def polynomial_terms(inputs: int, degree: int) -> int:
    """Parameters of a full polynomial: every term of every degree up to `degree`.

    With k inputs that's C(k + d, d): 1 constant, k linear terms, then all squares
    and pair products, and so on. One input gives the familiar d + 1.
    """
    return comb(inputs + degree, degree)


def collapse_bilinear(theta, A) -> np.ndarray:
    """θᵀ(Ax) = (Aᵀθ)ᵀx: k + k² parameters, but only a k-parameter linear function."""
    return np.asarray(A, float).T @ np.asarray(theta, float)


if __name__ == "__main__":
    np.set_printoptions(precision=3, suppress=True)
    rng = np.random.default_rng(14)

    # Best constant, and what one outlier does to it.
    y = rng.normal(30, 4, size=40)
    spiked = np.append(y, 300.0)
    print("best constant       mean     median   huber(δ=5)")
    for label, v in [("clean", y), ("+ one outlier", spiked)]:
        print(f"{label:>15}  {best_constant(v, 'mse'):8.2f} {best_constant(v, 'mae'):8.2f} "
              f"{best_constant(v, 'huber', delta=5):8.2f}")

    # Cross-entropy: a confident wrong answer costs much more than a hesitant one.
    for p in (0.6, 0.9, 0.99):
        print(f"outcome 1, predicted P(1) = {1 - p:.2f}: cross-entropy {bce([1], [1 - p]):.2f}")

    # ERM three ways on one regression problem.
    X = with_intercept(rng.uniform(0, 10, size=(60, 2)))
    y = X @ np.array([4.0, 1.5, -2.0]) + rng.normal(0, 1, size=60)
    exact = normal_equation(X, y)
    eta = 0.9 * max_stable_step(X)
    gd, hist = gradient_descent(X, y, eta, steps=5000)
    grid = {f"b={b:.1f}": X @ np.array([exact[0], b, exact[2]]) for b in np.arange(1.0, 2.01, 0.1)}
    best, _ = erm_search(grid, y)
    print(f"\nnormal equation  {exact}\ngradient descent {gd}  (η = 0.9 × limit)")
    print(f"search over the slope of x1: {best}")
    print(f"residuals sum to {np.sum(y - X @ exact):.1e} (there's an intercept)")

    limit = max_stable_step(X)
    for k in (0.5, 0.99, 1.01):
        _, h = gradient_descent(X, y, k * limit, steps=300)
        print(f"η = {k:.2f} × 2/λmax: loss after 300 steps {h[-1]:.3g}")
