"""Portfolio risk, tail-loss, drawdown, and risk-adjusted performance metrics."""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd
from scipy.stats import kurtosis, skew

from cvar_opt.config import DEFAULT_ALPHA, DEFAULT_RISK_FREE_RATE, TRADING_DAYS_PER_YEAR


@dataclass(frozen=True)
class RiskMetrics:
    """Comprehensive return, volatility, tail-risk, and drawdown diagnostics."""

    n_observations: int
    total_return: float
    cagr: float
    annualized_return: float
    annualized_volatility: float
    sharpe_ratio: float
    downside_deviation: float
    sortino_ratio: float
    daily_var: float
    annualized_var: float
    daily_cvar: float
    annualized_cvar: float
    starr_ratio: float
    max_drawdown: float
    calmar_ratio: float
    skewness: float
    excess_kurtosis: float
    alpha: float

    def to_dict(self) -> dict[str, float | int]:
        """Convert metrics dataclass to a plain dictionary."""
        return asdict(self)


def _validate_alpha(alpha: float) -> float:
    """Validate tail probability ``alpha`` in ``(0, 1)``."""
    if not (0.0 < alpha < 1.0):
        raise ValueError(f"Tail probability alpha must be strictly in (0, 1); got {alpha}.")
    return float(alpha)


def _as_1d_returns(returns: np.ndarray | pd.Series) -> np.ndarray:
    """Convert return sequence to clean 1D float64 array."""
    arr = np.asarray(returns, dtype=float).ravel()
    if arr.size == 0:
        raise ValueError("Return series is empty.")
    if not np.all(np.isfinite(arr)):
        raise ValueError("Return series contains NaN or infinite values.")
    return arr


def empirical_cvar_tail_weights(
    losses: np.ndarray,
    alpha: float = DEFAULT_ALPHA,
    tie_tol: float = 1e-12,
) -> np.ndarray:
    """Compute exact normalized tail probability weights for Rockafellar-Uryasev CVaR.

    Handles both fractional ``alpha * N`` and boundary loss ties symmetrically via
    exact subgradient averaging so that ``weights @ losses == empirical_cvar(-losses, alpha)``
    to machine precision and ``sum(weights) == 1.0``.

    Parameters
    ----------
    losses : np.ndarray
        1D array of portfolio losses ``L = -r`` of length ``N``.
    alpha : float, default=0.05
        Tail probability in ``(0, 1)``.
    tie_tol : float, default=1e-12
        Numerical tolerance for treating ordered boundary losses as tied.

    Returns
    -------
    np.ndarray
        Non-negative scenario weights of length ``N`` summing to ``1.0``.
    """
    _validate_alpha(alpha)
    loss_arr = np.asarray(losses, dtype=float).ravel()
    n = loss_arr.size
    if n == 0:
        raise ValueError("Loss array is empty.")

    order = np.argsort(-loss_arr, kind="mergesort")
    sorted_losses = loss_arr[order]

    tail_mass = alpha * n
    k = min(int(np.floor(tail_mass + 1e-12)), n)

    sorted_weights = np.zeros(n, dtype=float)
    if k > 0:
        sorted_weights[:k] = 1.0 / tail_mass
    if k < n:
        remainder = max(0.0, tail_mass - k)
        sorted_weights[k] = remainder / tail_mass

    # Average weights across tied loss levels so Euler attribution is permutation-invariant.
    start = 0
    while start < n:
        end = start + 1
        anchor = sorted_losses[start]
        while end < n and (anchor - sorted_losses[end]) <= tie_tol:
            end += 1
        if end - start > 1:
            sorted_weights[start:end] = float(np.mean(sorted_weights[start:end]))
        start = end

    weights = np.empty(n, dtype=float)
    weights[order] = sorted_weights
    total = float(np.sum(weights))
    if total > 0.0:
        weights /= total
    return weights


def empirical_var(returns: np.ndarray | pd.Series, alpha: float = DEFAULT_ALPHA) -> float:
    """Compute empirical Value at Risk (positive loss magnitude) at tail level ``alpha``.

    Matches the exact left-endpoint quantile definition:
    ``VaR_{1-alpha}(L) = inf { l in R : P(L <= l) >= 1 - alpha }`` where ``L = -r``.
    """
    _validate_alpha(alpha)
    arr = _as_1d_returns(returns)
    losses = -arr
    sorted_desc = np.sort(losses)[::-1]
    idx = min(int(np.floor(alpha * arr.size + 1e-12)), arr.size - 1)
    return float(sorted_desc[idx])


def empirical_cvar(returns: np.ndarray | pd.Series, alpha: float = DEFAULT_ALPHA) -> float:
    """Compute exact generalized Conditional Value at Risk (Expected Shortfall).

    Returns the positive expected loss in the worst ``alpha`` tail, matching the
    minimum of the Rockafellar-Uryasev objective ``min_eta { eta + (1/(alpha*N)) sum [L_i - eta]_+ }``
    exactly for both integer and fractional ``alpha * N``.
    """
    _validate_alpha(alpha)
    arr = _as_1d_returns(returns)
    losses = -arr
    tail_weights = empirical_cvar_tail_weights(losses, alpha=alpha)
    return float(tail_weights @ losses)


def compute_drawdown_series(returns: np.ndarray | pd.Series) -> np.ndarray | pd.Series:
    """Compute underwater drawdown series ``<= 0`` from simple periodic returns."""
    if isinstance(returns, pd.Series):
        wealth = (1.0 + returns).cumprod()
        peak = wealth.cummax()
        return wealth / peak - 1.0

    arr = _as_1d_returns(returns)
    wealth = np.cumprod(1.0 + arr)
    peak = np.maximum.accumulate(wealth)
    return wealth / peak - 1.0


def compute_max_drawdown(returns: np.ndarray | pd.Series) -> float:
    """Compute maximum peak-to-trough drawdown (negative float, e.g. ``-0.25``)."""
    dd = compute_drawdown_series(returns)
    return float(np.min(dd))


def compute_risk_metrics(
    returns: np.ndarray | pd.Series,
    alpha: float = DEFAULT_ALPHA,
    risk_free_rate: float = DEFAULT_RISK_FREE_RATE,
    periods_per_year: int = TRADING_DAYS_PER_YEAR,
) -> RiskMetrics:
    """Compute comprehensive annualized return, volatility, tail-risk, and drawdown metrics."""
    _validate_alpha(alpha)
    arr = _as_1d_returns(returns)
    n_obs = int(arr.size)

    # Compounded total return & CAGR
    gross_factors = 1.0 + arr
    if np.any(gross_factors <= 0.0):
        total_ret = -1.0
        cagr = -1.0
    else:
        log_cum = float(np.sum(np.log(gross_factors)))
        total_ret = float(np.expm1(log_cum))
        cagr = float(np.expm1(log_cum * (periods_per_year / n_obs)))

    ann_ret = float(np.mean(arr) * periods_per_year)
    ann_vol = float(np.std(arr, ddof=1) * np.sqrt(periods_per_year)) if n_obs > 1 else 0.0
    sharpe = (ann_ret - risk_free_rate) / ann_vol if ann_vol > 1e-12 else 0.0

    daily_rf = risk_free_rate / periods_per_year
    downside = np.minimum(arr - daily_rf, 0.0)
    downside_dev = float(np.sqrt(np.mean(downside**2) * periods_per_year))
    sortino = (ann_ret - risk_free_rate) / downside_dev if downside_dev > 1e-12 else 0.0

    d_var = empirical_var(arr, alpha=alpha)
    a_var = float(d_var * np.sqrt(periods_per_year))
    d_cvar = empirical_cvar(arr, alpha=alpha)
    a_cvar = float(d_cvar * np.sqrt(periods_per_year))

    starr = (ann_ret - risk_free_rate) / a_cvar if a_cvar > 1e-12 else 0.0
    mdd = compute_max_drawdown(arr)
    calmar = cagr / abs(mdd) if mdd < -1e-12 else 0.0

    if n_obs > 3 and float(np.std(arr)) > 1e-12:
        skew_val = float(skew(arr, bias=False))
        kurt_val = float(kurtosis(arr, fisher=True, bias=False))
    elif n_obs > 2 and float(np.std(arr)) > 1e-12:
        skew_val = float(skew(arr, bias=False))
        kurt_val = 0.0
    else:
        skew_val = 0.0
        kurt_val = 0.0

    return RiskMetrics(
        n_observations=n_obs,
        total_return=total_ret,
        cagr=cagr,
        annualized_return=ann_ret,
        annualized_volatility=ann_vol,
        sharpe_ratio=sharpe,
        downside_deviation=downside_dev,
        sortino_ratio=sortino,
        daily_var=d_var,
        annualized_var=a_var,
        daily_cvar=d_cvar,
        annualized_cvar=a_cvar,
        starr_ratio=starr,
        max_drawdown=mdd,
        calmar_ratio=calmar,
        skewness=skew_val,
        excess_kurtosis=kurt_val,
        alpha=alpha,
    )
