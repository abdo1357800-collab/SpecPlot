from __future__ import annotations

from dataclasses import dataclass
import numpy as np
import pandas as pd


@dataclass
class LinearFitResult:
    slope: float
    intercept: float
    r_squared: float
    slope_se: float
    intercept_se: float
    y_pred: np.ndarray
    residuals: np.ndarray


def fit_linear(x: np.ndarray, y: np.ndarray) -> LinearFitResult:
    """Fit y = m*x + b via ordinary least squares with standard errors."""
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    if x.size != y.size or x.size < 3:
        raise ValueError("Need at least 3 paired data points for linear regression.")

    n = x.size
    x_mean = np.mean(x)
    y_mean = np.mean(y)
    sxx = np.sum((x - x_mean) ** 2)
    if sxx == 0:
        raise ValueError("All x values are identical; cannot fit a line.")

    sxy = np.sum((x - x_mean) * (y - y_mean))
    slope = sxy / sxx
    intercept = y_mean - slope * x_mean
    y_pred = slope * x + intercept
    residuals = y - y_pred

    ss_res = np.sum(residuals ** 2)
    ss_tot = np.sum((y - y_mean) ** 2)
    r_squared = 1.0 - (ss_res / ss_tot) if ss_tot > 0 else 1.0

    dof = n - 2
    s_err_sq = ss_res / dof if dof > 0 else 0.0
    slope_se = float(np.sqrt(s_err_sq / sxx))
    intercept_se = float(np.sqrt(s_err_sq * (1.0 / n + (x_mean ** 2) / sxx)))

    return LinearFitResult(
        slope=float(slope),
        intercept=float(intercept),
        r_squared=float(r_squared),
        slope_se=slope_se,
        intercept_se=intercept_se,
        y_pred=y_pred,
        residuals=residuals,
    )


def solve_unknown_concentration(fit: LinearFitResult, measured_y: float) -> float:
    """Compute unknown concentration x from measured signal y = m*x + b."""
    if fit.slope == 0:
        raise ValueError("Slope is zero; cannot compute unknown concentration.")
    return (measured_y - fit.intercept) / fit.slope


def fit_kinetics_orders(time: np.ndarray, concentration: np.ndarray) -> pd.DataFrame:
    """Compare 0th, 1st, and 2nd order integrated rate laws."""
    t = np.asarray(time, dtype=float)
    c = np.asarray(concentration, dtype=float)
    if np.any(c <= 0):
        raise ValueError("All concentration values must be > 0 for 1st/2nd order fits.")

    models = [
        ("0th Order", "[A] = [A]₀ - k·t", c, -1.0, "[A]"),
        ("1st Order", "ln[A] = ln[A]₀ - k·t", np.log(c), -1.0, "ln[A]"),
        ("2nd Order", "1/[A] = 1/[A]₀ + k·t", 1.0 / c, 1.0, "1/[A]"),
    ]

    rows = []
    for name, eq, y_transformed, k_sign, y_label in models:
        res = fit_linear(t, y_transformed)
        rows.append(
            {
                "Order": name,
                "Equation": eq,
                "Rate Constant (k)": k_sign * res.slope,
                "Intercept": res.intercept,
                "R^2": res.r_squared,
                "Y_Label": y_label,
                "fit": res,
                "y_data": y_transformed,
            }
        )

    return pd.DataFrame(rows).sort_values("R^2", ascending=False).reset_index(drop=True)
