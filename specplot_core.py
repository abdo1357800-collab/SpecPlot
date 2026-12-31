"""Core numerical fitting utilities for SpecPlot."""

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
    residual_se: float
    lod: float
    loq: float
    y_pred: np.ndarray
    residuals: np.ndarray


def fit_linear(x: np.ndarray, y: np.ndarray) -> LinearFitResult:
    """Fit y = m*x + b via ordinary least squares with SE, LOD, and LOQ."""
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
    residual_se = float(np.sqrt(s_err_sq))
    slope_se = float(np.sqrt(s_err_sq / sxx))
    intercept_se = float(np.sqrt(s_err_sq * (1.0 / n + (x_mean ** 2) / sxx)))

    abs_slope = abs(float(slope))
    lod = float(3.3 * residual_se / abs_slope) if abs_slope > 0 else float("inf")
    loq = float(10.0 * residual_se / abs_slope) if abs_slope > 0 else float("inf")

    return LinearFitResult(
        slope=float(slope),
        intercept=float(intercept),
        r_squared=float(r_squared),
        slope_se=slope_se,
        intercept_se=intercept_se,
        residual_se=residual_se,
        lod=lod,
        loq=loq,
        y_pred=y_pred,
        residuals=residuals,
    )


def solve_unknown_concentration(fit: LinearFitResult, measured_y: float) -> float:
    """Compute unknown concentration x from measured signal y = m*x + b."""
    if fit.slope == 0:
        raise ValueError("Slope is zero; cannot compute unknown concentration.")
    return (measured_y - fit.intercept) / fit.slope


def solve_standard_addition(fit: LinearFitResult) -> float:
    """Compute unknown concentration from standard addition (|x-intercept| = b/m)."""
    if fit.slope == 0:
        raise ValueError("Slope is zero; cannot compute standard addition concentration.")
    return float(abs(fit.intercept / fit.slope))


def compute_half_life(order: str, rate_constant: float, intercept: float) -> float:
    """Compute half-life t_1/2 for 0th, 1st, or 2nd order reactions."""
    if rate_constant <= 0:
        return float("nan")
    if order == "0th Order":
        c0 = intercept
        return float(c0 / (2.0 * rate_constant)) if c0 > 0 else float("nan")
    if order == "1st Order":
        return float(np.log(2.0) / rate_constant)
    if order == "2nd Order":
        c0 = 1.0 / intercept if intercept > 0 else float("nan")
        return float(1.0 / (rate_constant * c0)) if c0 > 0 else float("nan")
    return float("nan")


def fit_kinetics_orders(time: np.ndarray, concentration: np.ndarray) -> pd.DataFrame:
    """Compare 0th, 1st, and 2nd order integrated rate laws with half-life."""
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
        k_val = k_sign * res.slope
        t_half = compute_half_life(name, k_val, res.intercept)
        rows.append(
            {
                "Order": name,
                "Equation": eq,
                "Rate Constant (k)": k_val,
                "Half-Life (t½)": t_half,
                "Intercept": res.intercept,
                "R^2": res.r_squared,
                "Y_Label": y_label,
                "fit": res,
                "y_data": y_transformed,
            }
        )

    return pd.DataFrame(rows).sort_values("R^2", ascending=False).reset_index(drop=True)
