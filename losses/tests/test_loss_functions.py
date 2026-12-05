"""Losses, best constants and ERM, checked on random data rather than one worked example."""

import numpy as np
import pytest
from loss_functions import (
    bce,
    best_constant,
    collapse_bilinear,
    erm_search,
    gradient_descent,
    huber,
    mae,
    max_stable_step,
    mse,
    mse_gradient,
    mse_hessian,
    normal_equation,
    polynomial_terms,
    rmse,
    with_intercept,
)

rng = np.random.default_rng(1405)


def regression(n=50, k=3, seed=0, noise=1.0):
    local = np.random.default_rng(seed)
    X = with_intercept(local.normal(size=(n, k)) * local.uniform(0.5, 5, size=k))
    theta = local.normal(size=k + 1) * 3
    return X, X @ theta + local.normal(0, noise, size=n)


# --- the losses -----------------------------------------------------------------------

def test_losses_by_hand():
    y, yhat = [1, 4, 6, 10], [2, 4, 3, 12]  # errors 1, 0, -3, 2
    assert mse(y, yhat) == (1 + 0 + 9 + 4) / 4
    assert mae(y, yhat) == (1 + 0 + 3 + 2) / 4
    assert rmse(y, yhat) == pytest.approx(np.sqrt(3.5))


def test_mse_punishes_one_big_miss_more_than_mae():
    y = np.zeros(10)
    spread = np.ones(10)  # ten misses of 1
    single = np.r_[np.zeros(9), 10.0]  # one miss of 10
    assert mae(y, spread) == mae(y, single)  # same total absolute error
    assert mse(y, single) == 10 * mse(y, spread)  # but MSE charges 10x


@pytest.mark.parametrize("delta", [0.5, 1.0, 3.0])
def test_huber_is_squared_then_linear(delta):
    r = np.linspace(-10, 10, 2001)
    pieces = np.where(np.abs(r) <= delta, 0.5 * r**2, delta * (np.abs(r) - delta / 2))
    assert huber(np.zeros(1), [r[0]], delta) == pytest.approx(pieces[0])
    each = [huber([0.0], [x], delta) for x in r]
    assert np.allclose(each, pieces)
    # same value and same slope where the pieces meet, so there's no kink
    assert 0.5 * delta**2 == pytest.approx(delta * (delta - delta / 2))


def test_huber_between_mse_and_mae():
    y, yhat = rng.normal(size=200), rng.normal(size=200) * 3
    assert huber(y, yhat, delta=1e6) == pytest.approx(mse(y, yhat) / 2)  # huge δ: ½·MSE
    tiny = 1e-6
    assert huber(y, yhat, delta=tiny) / tiny == pytest.approx(mae(y, yhat), rel=1e-4)


def test_huber_needs_a_positive_delta():
    with pytest.raises(ValueError):
        huber([0.0], [1.0], delta=0)


def test_cross_entropy_is_never_negative_and_zero_only_when_certain_and_right():
    p = rng.uniform(0, 1, size=5000)
    t = rng.integers(0, 2, size=5000)
    each = [bce([ti], [pi]) for ti, pi in zip(t, p, strict=True)]
    assert min(each) >= 0
    assert bce([1, 0], [1.0, 0.0]) == pytest.approx(0, abs=1e-9)


def test_confident_and_wrong_costs_the_most():
    costs = [bce([1], [p]) for p in (0.6, 0.4, 0.1, 0.01)]
    assert costs == sorted(costs)  # the less probability on the truth, the more it costs
    assert bce([1], [0.01]) > 5 * bce([1], [0.6])


def test_cross_entropy_is_the_bernoulli_negative_log_likelihood():
    t = rng.integers(0, 2, size=300)
    p = rng.uniform(0.05, 0.95, size=300)
    likelihood = np.prod(np.where(t == 1, p, 1 - p))
    assert bce(t, p) == pytest.approx(-np.log(likelihood) / len(t))


def test_certain_and_wrong_is_large_not_infinite():
    assert np.isfinite(bce([1], [0.0])) and bce([1], [0.0]) > 20


def test_cross_entropy_needs_0_1_outcomes():
    with pytest.raises(ValueError):
        bce([2], [0.5])


# --- the best constant --------------------------------------------------------------

def grid_best(y, loss, grid):
    return grid[np.argmin([loss(y, np.full(len(y), c)) for c in grid])]


@pytest.mark.parametrize("seed", range(3))
def test_best_constants_match_a_brute_force_search(seed):
    local = np.random.default_rng(seed)
    y = np.r_[local.normal(20, 3, size=31), local.uniform(60, 200, size=3)]  # some outliers
    grid = np.linspace(y.min(), y.max(), 40001)
    step = grid[1] - grid[0]
    assert abs(grid_best(y, mse, grid) - best_constant(y, "mse")) <= step
    # an even count makes MAE flat between the middle two values: compare losses
    at_median = mae(y, np.full(len(y), best_constant(y, "mae")))
    assert at_median == pytest.approx(mae(y, np.full(len(y), grid_best(y, mae, grid))))
    assert abs(grid_best(y, lambda a, b: huber(a, b, 2.0), grid)
               - best_constant(y, "huber", delta=2.0)) <= step


def test_with_an_even_count_any_value_between_the_middle_two_ties_for_mae():
    y = np.array([1.0, 2, 5, 9])  # middle two: 2 and 5
    at = [mae(y, np.full(4, c)) for c in (2.0, 3.5, 5.0)]
    assert np.allclose(at, at[0])
    assert mae(y, np.full(4, 1.9)) > at[0]


def test_one_outlier_drags_the_mean_not_the_median():
    y = rng.normal(50, 5, size=99)
    spiked = np.append(y, 10_000.0)
    mean_move = best_constant(spiked, "mse") - best_constant(y, "mse")
    median_move = best_constant(spiked, "mae") - best_constant(y, "mae")
    huber_move = best_constant(spiked, "huber", delta=5) - best_constant(y, "huber", delta=5)
    assert mean_move > 90  # about 10,000 / 100
    assert abs(median_move) < 1  # moves by at most half a gap between neighbours
    assert abs(huber_move) < 1


def test_huber_constant_is_the_mean_for_large_delta_and_median_like_for_small():
    y = rng.exponential(5, size=201)  # skewed, odd count: one median
    assert best_constant(y, "huber", delta=1e6) == pytest.approx(best_constant(y, "mse"))
    assert best_constant(y, "huber", delta=1e-9) == pytest.approx(
        best_constant(y, "mae"), abs=1e-6)
    # in between it is computed, and it really is the minimum
    c = best_constant(y, "huber", delta=3)
    for nudge in (-0.01, 0.01):
        assert huber(y, np.full(201, c), 3) < huber(y, np.full(201, c + nudge), 3)


def test_unknown_loss_is_rejected():
    with pytest.raises(ValueError, match="unknown loss"):
        best_constant([1.0, 2.0], "hinge")


# --- empirical risk minimization ------------------------------------------------------

def test_erm_search_picks_the_lowest_training_loss():
    y = rng.normal(size=20)
    menu = {f"h{i}": y + rng.normal(0, s, size=20) for i, s in enumerate([3, 0.1, 1])}
    best, losses = erm_search(menu, y)
    assert best == "h1" and losses[best] == min(losses.values())
    with pytest.raises(ValueError):
        erm_search({}, y)


@pytest.mark.parametrize("seed", range(3))
def test_three_ways_of_erm_agree(seed):
    X, y = regression(seed=seed)
    exact = normal_equation(X, y)
    assert np.allclose(exact, np.linalg.lstsq(X, y, rcond=None)[0])
    gd, _ = gradient_descent(X, y, 0.9 * max_stable_step(X), steps=20000)
    assert np.allclose(gd, exact, atol=1e-6)
    # a search over one coefficient, the others fixed at the answer, lands on it too
    grid = np.linspace(exact[1] - 1, exact[1] + 1, 2001)
    menu = {b: X @ np.r_[exact[0], b, exact[2:]] for b in grid}
    best, _ = erm_search(menu, y)
    assert abs(best - exact[1]) <= grid[1] - grid[0]


def test_residuals_sum_to_zero_with_an_intercept_but_not_without():
    X, y = regression(seed=4)
    assert abs(np.sum(y - X @ normal_equation(X, y))) < 1e-9
    no_icpt = X[:, 1:]
    y_shift = y + 50  # a big offset that a line through the origin can't absorb
    assert abs(np.sum(y_shift - no_icpt @ normal_equation(no_icpt, y_shift))) > 1


def test_gradient_matches_finite_differences():
    """The (2/n) factor is right: compare with a numerical derivative of the MSE."""
    X, y = regression(seed=5)
    theta = rng.normal(size=X.shape[1])
    h = 1e-6
    numeric = np.array([
        (mse(y, X @ (theta + h * e)) - mse(y, X @ (theta - h * e))) / (2 * h)
        for e in np.eye(len(theta))
    ])
    assert np.allclose(mse_gradient(theta, X, y), numeric, rtol=1e-5, atol=1e-6)


@pytest.mark.parametrize("seed", range(3))
def test_steps_below_the_limit_lower_the_loss_every_time(seed):
    X, y = regression(seed=seed)
    _, hist = gradient_descent(X, y, 0.99 * max_stable_step(X), steps=300)
    assert all(b <= a + 1e-12 for a, b in zip(hist, hist[1:], strict=False))


@pytest.mark.parametrize("seed", range(3))
def test_steps_above_the_limit_blow_up(seed):
    X, y = regression(seed=seed)
    _, hist = gradient_descent(X, y, 1.02 * max_stable_step(X), steps=2000)
    assert not np.isfinite(hist[-1]) or hist[-1] > 1e6 * hist[0]


def test_the_limit_is_two_over_the_biggest_curvature():
    X, _ = regression(seed=6)
    lam = np.linalg.eigvalsh(mse_hessian(X))
    assert max_stable_step(X) == pytest.approx(2 / lam.max())
    assert np.allclose(mse_hessian(X), (2 / len(X)) * X.T @ X)


def test_too_small_a_step_is_slow_because_of_the_flattest_direction():
    X, y = regression(seed=7)
    best = mse(y, X @ normal_equation(X, y))
    _, slow = gradient_descent(X, y, 0.1 * max_stable_step(X), steps=200)
    _, fast = gradient_descent(X, y, 0.9 * max_stable_step(X), steps=200)
    assert fast[-1] - best < slow[-1] - best


def test_gradient_descent_needs_a_step():
    X, y = regression()
    with pytest.raises(ValueError):
        gradient_descent(X, y, 0.1, steps=0)


# --- flexibility ------------------------------------------------------------------------

@pytest.mark.parametrize("k, d, expected", [(1, 3, 4), (2, 2, 6), (3, 2, 10), (2, 3, 10)])
def test_polynomial_term_counts(k, d, expected):
    assert polynomial_terms(k, d) == expected
    # enumerate the terms directly: exponent tuples summing to at most d
    import itertools
    terms = [e for e in itertools.product(range(d + 1), repeat=k) if sum(e) <= d]
    assert len(terms) == expected


def test_degree_d_polynomial_passes_through_d_plus_1_points():
    for d in (1, 3, 6):
        x = np.sort(rng.uniform(-2, 2, size=d + 1))
        y = rng.normal(size=d + 1)
        V = np.vander(x, d + 1)
        coef = np.linalg.solve(V, y)
        assert np.allclose(V @ coef, y)


def test_bilinear_has_k_plus_k_squared_parameters_but_is_just_linear():
    k = 4
    theta, A = rng.normal(size=k), rng.normal(size=(k, k))
    X = rng.normal(size=(30, k))
    beta = collapse_bilinear(theta, A)
    assert np.allclose(X @ A.T @ theta, X @ beta)  # θᵀ(Ax) for every row = βᵀx
    # a different (θ, A) with the same Aᵀθ gives exactly the same function
    A2 = A + 0.5 * np.eye(k)  # a different matrix
    theta2 = np.linalg.solve(A2.T, beta)
    assert np.allclose(X @ A2.T @ theta2, X @ beta)
    assert theta.size + A.size == k + k * k
