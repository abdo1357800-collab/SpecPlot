import numpy as np
from specplot_core import (
    fit_kinetics_orders,
    fit_linear,
    solve_standard_addition,
    solve_unknown_concentration,
)


def test_linear_fit_and_unknown():
    x = np.array([0.0, 1.0, 2.0, 3.0, 4.0])
    y = 2.0 * x + 1.0
    fit = fit_linear(x, y)
    assert np.isclose(fit.slope, 2.0)
    assert np.isclose(fit.intercept, 1.0)
    assert np.isclose(fit.r_squared, 1.0)
    assert np.isclose(solve_unknown_concentration(fit, 5.0), 2.0)
    assert np.isclose(solve_standard_addition(fit), 0.5)


def test_first_order_kinetics():
    t = np.array([0.0, 10.0, 20.0, 30.0, 40.0])
    c = np.exp(-0.05 * t)
    summary = fit_kinetics_orders(t, c)
    best = summary.iloc[0]
    assert best["Order"] == "1st Order"
    assert np.isclose(best["Rate Constant (k)"], 0.05, atol=1e-4)
    assert np.isclose(best["Half-Life (t½)"], np.log(2.0) / 0.05, atol=1e-3)
