"""Dual Efficient Frontier generator comparing Mean-Variance vs. Mean-CVaR across matched return targets."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd

from cvar_opt.analytics.risk_metrics import empirical_cvar, empirical_var
from cvar_opt.config import DEFAULT_ALPHA, DEFAULT_RISK_FREE_RATE, TRADING_DAYS_PER_YEAR
from cvar_opt.optimization._common import (
    GroupCapSpec,
    compute_max_feasible_return,
    parse_return_matrix,
    resolve_bounds,
    resolve_group_caps,
)
from cvar_opt.optimization.cvar import CVaROptimizer, CVaRResult
from cvar_opt.optimization.mean_variance import MeanVarianceOptimizer, MeanVarianceResult


@dataclass
class DualFrontierResult:
    """Matched Mean-Variance and Mean-CVaR efficient frontiers plus anchor portfolios."""

    mv_frontier: pd.DataFrame
    cvar_frontier: pd.DataFrame
    asset_stats: pd.DataFrame
    min_cvar_result: CVaRResult
    max_starr_result: CVaRResult
    min_vol_result: MeanVarianceResult
    max_sharpe_result: MeanVarianceResult
    mv_weights: np.ndarray
    cvar_weights: np.ndarray
    target_returns: np.ndarray
    alpha: float


def compute_dual_frontier(
    returns: pd.DataFrame | np.ndarray,
    n_points: int = 25,
    alpha: float = DEFAULT_ALPHA,
    risk_free_rate: float = DEFAULT_RISK_FREE_RATE,
    periods_per_year: int = TRADING_DAYS_PER_YEAR,
    expected_returns: np.ndarray | Sequence[float] | None = None,
    w_min: float | Sequence[float] | np.ndarray = 0.0,
    w_max: float | Sequence[float] | np.ndarray = 1.0,
    gross_leverage: float | None = None,
    group_caps: GroupCapSpec | None = None,
    asset_names: Sequence[str] | None = None,
) -> DualFrontierResult:
    """Trace matched 25-point Mean-Variance and Mean-CVaR efficient frontiers.

    Evaluates every portfolio along both frontiers in both Annualized Volatility space
    and Daily / Annualized CVaR space so frontier dominance and tail-trimming are directly
    observable.
    """
    if n_points < 5:
        raise ValueError("n_points must be at least 5.")

    r_mat, names = parse_return_matrix(returns, asset_names=asset_names)
    _, n_assets = r_mat.shape
    lb, ub = resolve_bounds(n_assets, w_min, w_max)
    resolved_groups = resolve_group_caps(names, group_caps)

    mu_daily = (
        np.mean(r_mat, axis=0)
        if expected_returns is None
        else np.asarray(expected_returns, dtype=float).ravel()
    )

    cvar_opt = CVaROptimizer(
        alpha=alpha,
        risk_free_rate=risk_free_rate,
        periods_per_year=periods_per_year,
    )
    mv_opt = MeanVarianceOptimizer(
        alpha=alpha,
        risk_free_rate=risk_free_rate,
        periods_per_year=periods_per_year,
    )
    sigma = mv_opt.estimate_covariance(r_mat)

    min_cvar_res = cvar_opt.solve(
        r_mat,
        mode="min_cvar",
        expected_returns=mu_daily,
        w_min=lb,
        w_max=ub,
        gross_leverage=gross_leverage,
        group_caps=group_caps,
        asset_names=names,
    )
    max_starr_res = cvar_opt.solve(
        r_mat,
        mode="max_starr",
        expected_returns=mu_daily,
        w_min=lb,
        w_max=ub,
        gross_leverage=gross_leverage,
        group_caps=group_caps,
        asset_names=names,
    )
    min_vol_res = mv_opt.solve(
        r_mat,
        mode="min_vol",
        expected_returns=mu_daily,
        cov_matrix=sigma,
        w_min=lb,
        w_max=ub,
        gross_leverage=gross_leverage,
        group_caps=group_caps,
        asset_names=names,
    )
    max_sharpe_res = mv_opt.solve(
        r_mat,
        mode="max_sharpe",
        expected_returns=mu_daily,
        cov_matrix=sigma,
        w_min=lb,
        w_max=ub,
        gross_leverage=gross_leverage,
        group_caps=group_caps,
        asset_names=names,
    )

    mu_max_daily, _ = compute_max_feasible_return(
        mu_daily,
        lb,
        ub,
        gross_leverage=gross_leverage,
        resolved_groups=resolved_groups,
    )
    mu_max_ann = mu_max_daily * periods_per_year
    mu_min_ann = min(min_cvar_res.expected_return, min_vol_res.expected_return)

    if mu_max_ann <= mu_min_ann + 1e-6:
        targets = np.full(n_points, mu_min_ann, dtype=float)
    else:
        targets = np.linspace(mu_min_ann, mu_max_ann - 1e-6, n_points)

    mv_rows: list[dict[str, float]] = []
    cvar_rows: list[dict[str, float]] = []
    mv_weights_list: list[np.ndarray] = []
    cvar_weights_list: list[np.ndarray] = []

    for tgt in targets:
        mv_pt = mv_opt.solve(
            r_mat,
            mode="target_return",
            target_annual_return=float(tgt),
            expected_returns=mu_daily,
            cov_matrix=sigma,
            w_min=lb,
            w_max=ub,
            gross_leverage=gross_leverage,
            group_caps=group_caps,
            asset_names=names,
            clamp_infeasible_target=True,
        )
        cvar_pt = cvar_opt.solve(
            r_mat,
            mode="target_return",
            target_annual_return=float(tgt),
            expected_returns=mu_daily,
            w_min=lb,
            w_max=ub,
            gross_leverage=gross_leverage,
            group_caps=group_caps,
            asset_names=names,
            clamp_infeasible_target=True,
        )

        mv_rows.append(
            {
                "Target_Return": float(tgt),
                "Expected_Return": mv_pt.expected_return,
                "Volatility": mv_pt.annualized_volatility,
                "Sample_Volatility": mv_pt.sample_annualized_volatility,
                "Daily_VaR": mv_pt.var_alpha,
                "Daily_CVaR": mv_pt.cvar_alpha,
                "Annualized_VaR": mv_pt.annualized_var,
                "Annualized_CVaR": mv_pt.annualized_cvar,
                "Sharpe": mv_pt.sharpe_ratio,
                "STARR": mv_pt.starr_ratio,
            }
        )
        cvar_rows.append(
            {
                "Target_Return": float(tgt),
                "Expected_Return": cvar_pt.expected_return,
                "Volatility": cvar_pt.annualized_volatility,
                "Sample_Volatility": cvar_pt.annualized_volatility,
                "Daily_VaR": cvar_pt.var_alpha,
                "Daily_CVaR": cvar_pt.cvar_alpha,
                "Annualized_VaR": cvar_pt.annualized_var,
                "Annualized_CVaR": cvar_pt.annualized_cvar,
                "Sharpe": cvar_pt.sharpe_ratio,
                "STARR": cvar_pt.starr_ratio,
            }
        )
        mv_weights_list.append(mv_pt.weights)
        cvar_weights_list.append(cvar_pt.weights)

    asset_records: list[dict[str, float | str]] = []
    for idx, name in enumerate(names):
        col = r_mat[:, idx]
        ann_ret = float(mu_daily[idx] * periods_per_year)
        ann_vol = float(np.sqrt(max(sigma[idx, idx], 0.0) * periods_per_year))
        d_var = empirical_var(col, alpha=alpha)
        d_cvar = empirical_cvar(col, alpha=alpha)
        asset_records.append(
            {
                "Asset": name,
                "Expected_Return": ann_ret,
                "Volatility": ann_vol,
                "Daily_VaR": d_var,
                "Daily_CVaR": d_cvar,
                "Annualized_VaR": float(d_var * np.sqrt(periods_per_year)),
                "Annualized_CVaR": float(d_cvar * np.sqrt(periods_per_year)),
            }
        )

    return DualFrontierResult(
        mv_frontier=pd.DataFrame(mv_rows),
        cvar_frontier=pd.DataFrame(cvar_rows),
        asset_stats=pd.DataFrame(asset_records).set_index("Asset"),
        min_cvar_result=min_cvar_res,
        max_starr_result=max_starr_res,
        min_vol_result=min_vol_res,
        max_sharpe_result=max_sharpe_res,
        mv_weights=np.vstack(mv_weights_list),
        cvar_weights=np.vstack(cvar_weights_list),
        target_returns=targets,
        alpha=alpha,
    )
