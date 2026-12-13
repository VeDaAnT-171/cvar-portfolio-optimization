"""Markowitz Mean-Variance CVXPY QP Optimizer with Ledoit-Wolf Shrinkage Covariance."""

from __future__ import annotations

import time
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

import cvxpy as cp
import numpy as np
import pandas as pd
from sklearn.covariance import LedoitWolf

from cvar_opt.analytics.risk_metrics import empirical_cvar, empirical_var
from cvar_opt.config import DEFAULT_ALPHA, DEFAULT_RISK_FREE_RATE, TRADING_DAYS_PER_YEAR
from cvar_opt.optimization._common import (
    GroupCapSpec,
    build_portfolio_constraints,
    compute_max_feasible_return,
    parse_return_matrix,
    resolve_bounds,
    resolve_group_caps,
    solve_with_fallback,
)

MeanVarianceMode = Literal["min_vol", "target_return", "max_sharpe"]
CovarianceMethod = Literal["ledoit_wolf", "sample"]


@dataclass
class MeanVarianceResult:
    """Result container from Mean-Variance QP optimization."""

    weights: np.ndarray
    asset_names: list[str]
    expected_return: float
    daily_expected_return: float
    annualized_volatility: float
    sample_annualized_volatility: float
    var_alpha: float
    cvar_alpha: float
    annualized_var: float
    annualized_cvar: float
    sharpe_ratio: float
    starr_ratio: float
    cov_matrix: np.ndarray
    cov_method: str
    solver_name: str
    solver_status: str
    solve_time_ms: float
    n_variables: int
    n_constraints: int
    sum_weights_error: float
    bound_violation: float
    mode: str
    alpha: float
    target_clamped: bool = False

    def weights_series(self) -> pd.Series:
        """Return portfolio weights indexed by asset ticker/name."""
        return pd.Series(self.weights, index=self.asset_names, name="MV_Weight")


class MeanVarianceOptimizer:
    """Markowitz Mean-Variance QP Portfolio Optimizer using Ledoit-Wolf Shrinkage."""

    def __init__(
        self,
        alpha: float = DEFAULT_ALPHA,
        risk_free_rate: float = DEFAULT_RISK_FREE_RATE,
        periods_per_year: int = TRADING_DAYS_PER_YEAR,
        cov_method: CovarianceMethod = "ledoit_wolf",
        solvers: tuple[str, ...] = ("CLARABEL", "OSQP", "SCS"),
    ) -> None:
        if not (0.0 < alpha < 1.0):
            raise ValueError(f"alpha must lie strictly in (0, 1); got {alpha}.")
        if cov_method not in {"ledoit_wolf", "sample"}:
            raise ValueError(
                f"Unknown cov_method '{cov_method}'. Expected 'ledoit_wolf' or 'sample'."
            )
        self.alpha = float(alpha)
        self.risk_free_rate = float(risk_free_rate)
        self.periods_per_year = int(periods_per_year)
        self.cov_method = cov_method
        self.solvers = tuple(solvers)

    def estimate_covariance(
        self,
        returns: np.ndarray,
        cov_override: np.ndarray | None = None,
    ) -> np.ndarray:
        """Estimate symmetric PSD daily covariance matrix."""
        if cov_override is not None:
            sigma = np.asarray(cov_override, dtype=float)
        elif self.cov_method == "ledoit_wolf":
            sigma = LedoitWolf().fit(returns).covariance_
        else:
            sigma = np.cov(returns, rowvar=False)

        sigma = 0.5 * (sigma + sigma.T)
        min_eig = float(np.min(np.linalg.eigvalsh(sigma)))
        if min_eig < 1e-12:
            sigma = sigma + (1e-12 - min_eig) * np.eye(sigma.shape[0])
        return sigma

    def _build_result(
        self,
        w_opt: np.ndarray,
        r_mat: np.ndarray,
        mu_daily: np.ndarray,
        sigma: np.ndarray,
        names: list[str],
        lb: np.ndarray,
        ub: np.ndarray,
        solver_name: str,
        solver_status: str,
        solve_time_ms: float,
        n_variables: int,
        n_constraints: int,
        mode: str,
        target_clamped: bool = False,
    ) -> MeanVarianceResult:
        """Compute risk, volatility, tail risk, and solver telemetry for MV weights."""
        port_ret = r_mat @ w_opt
        d_exp = float(mu_daily @ w_opt)
        a_exp = float(d_exp * self.periods_per_year)

        est_var = float(w_opt @ sigma @ w_opt)
        a_vol = float(np.sqrt(max(est_var, 0.0) * self.periods_per_year))
        sample_vol = float(np.std(port_ret, ddof=1) * np.sqrt(self.periods_per_year))

        d_var = empirical_var(port_ret, alpha=self.alpha)
        d_cvar = empirical_cvar(port_ret, alpha=self.alpha)
        a_var = float(d_var * np.sqrt(self.periods_per_year))
        a_cvar = float(d_cvar * np.sqrt(self.periods_per_year))

        sharpe = (a_exp - self.risk_free_rate) / a_vol if a_vol > 1e-12 else 0.0
        starr = (a_exp - self.risk_free_rate) / a_cvar if a_cvar > 1e-12 else 0.0

        sum_err = float(abs(np.sum(w_opt) - 1.0))
        lb_viol = float(max(0.0, np.max(lb - w_opt)))
        ub_viol = float(max(0.0, np.max(w_opt - ub)))

        return MeanVarianceResult(
            weights=w_opt,
            asset_names=names,
            expected_return=a_exp,
            daily_expected_return=d_exp,
            annualized_volatility=a_vol,
            sample_annualized_volatility=sample_vol,
            var_alpha=d_var,
            cvar_alpha=d_cvar,
            annualized_var=a_var,
            annualized_cvar=a_cvar,
            sharpe_ratio=sharpe,
            starr_ratio=starr,
            cov_matrix=sigma,
            cov_method=self.cov_method,
            solver_name=solver_name,
            solver_status=solver_status,
            solve_time_ms=solve_time_ms,
            n_variables=n_variables,
            n_constraints=n_constraints,
            sum_weights_error=sum_err,
            bound_violation=max(lb_viol, ub_viol),
            mode=mode,
            alpha=self.alpha,
            target_clamped=target_clamped,
        )

    def solve(
        self,
        returns: pd.DataFrame | np.ndarray,
        mode: MeanVarianceMode = "min_vol",
        target_annual_return: float | None = None,
        expected_returns: np.ndarray | Sequence[float] | None = None,
        cov_matrix: np.ndarray | None = None,
        w_min: float | Sequence[float] | np.ndarray = 0.0,
        w_max: float | Sequence[float] | np.ndarray = 1.0,
        gross_leverage: float | None = None,
        group_caps: GroupCapSpec | None = None,
        w_prev: np.ndarray | Sequence[float] | None = None,
        turnover_penalty: float = 0.0,
        l2_reg: float = 0.0,
        asset_names: Sequence[str] | None = None,
        clamp_infeasible_target: bool = False,
    ) -> MeanVarianceResult:
        """Optimize portfolio weights via Mean-Variance Quadratic Programming."""
        r_mat, names = parse_return_matrix(returns, asset_names=asset_names)
        _, n_assets = r_mat.shape
        lb, ub = resolve_bounds(n_assets, w_min, w_max)
        resolved_groups = resolve_group_caps(names, group_caps)

        mu_daily = (
            np.mean(r_mat, axis=0)
            if expected_returns is None
            else np.asarray(expected_returns, dtype=float).ravel()
        )
        if mu_daily.size != n_assets:
            raise ValueError("expected_returns length must match number of assets.")

        sigma = self.estimate_covariance(r_mat, cov_override=cov_matrix)

        if w_prev is not None:
            w_prev_arr = np.asarray(w_prev, dtype=float).ravel()
            if w_prev_arr.size != n_assets:
                raise ValueError("w_prev length must match number of assets.")
        else:
            w_prev_arr = None

        if mode == "max_sharpe":
            return self._solve_max_sharpe(
                r_mat=r_mat,
                mu_daily=mu_daily,
                sigma=sigma,
                names=names,
                lb=lb,
                ub=ub,
                gross_leverage=gross_leverage,
                resolved_groups=resolved_groups,
                w_prev_arr=w_prev_arr,
                turnover_penalty=turnover_penalty,
                l2_reg=l2_reg,
            )

        if mode not in {"min_vol", "target_return"}:
            raise ValueError(
                f"Unknown mode '{mode}'. Expected 'min_vol', 'target_return', or 'max_sharpe'."
            )

        target_clamped = False
        daily_target: float | None = None
        if mode == "target_return":
            if target_annual_return is None:
                raise ValueError("target_annual_return must be provided when mode='target_return'.")
            daily_target = float(target_annual_return) / self.periods_per_year
            if clamp_infeasible_target:
                mu_max, _ = compute_max_feasible_return(
                    mu_daily,
                    lb,
                    ub,
                    gross_leverage=gross_leverage,
                    resolved_groups=resolved_groups,
                )
                if daily_target > mu_max - 1e-8:
                    daily_target = mu_max - 1e-8
                    target_clamped = True

        w = cp.Variable(n_assets)
        # Scale daily variance by 252 inside objective for numerical conditioning parity
        annual_sigma = sigma * self.periods_per_year
        obj_expr = cp.quad_form(w, cp.psd_wrap(annual_sigma))
        if turnover_penalty > 0.0 and w_prev_arr is not None:
            obj_expr = obj_expr + float(turnover_penalty) * cp.norm1(w - w_prev_arr)
        if l2_reg > 0.0:
            obj_expr = obj_expr + float(l2_reg) * cp.sum_squares(w)

        constraints = build_portfolio_constraints(
            w_expr=w,
            scale_expr=1.0,
            lb=lb,
            ub=ub,
            gross_leverage=gross_leverage,
            resolved_groups=resolved_groups,
        )
        if daily_target is not None:
            constraints.append(mu_daily @ w >= daily_target)

        prob = cp.Problem(cp.Minimize(obj_expr), constraints)
        t0 = time.perf_counter()
        solver_name, status = solve_with_fallback(prob, self.solvers)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        w_opt = np.asarray(w.value, dtype=float).ravel()
        n_vars = sum(v.size for v in prob.variables())
        n_cons = sum(c.size for c in prob.constraints)

        return self._build_result(
            w_opt=w_opt,
            r_mat=r_mat,
            mu_daily=mu_daily,
            sigma=sigma,
            names=names,
            lb=lb,
            ub=ub,
            solver_name=solver_name,
            solver_status=status,
            solve_time_ms=elapsed_ms,
            n_variables=n_vars,
            n_constraints=n_cons,
            mode=mode,
            target_clamped=target_clamped,
        )

    def _solve_max_sharpe(
        self,
        r_mat: np.ndarray,
        mu_daily: np.ndarray,
        sigma: np.ndarray,
        names: list[str],
        lb: np.ndarray,
        ub: np.ndarray,
        gross_leverage: float | None,
        resolved_groups: list[tuple[str, np.ndarray, float]],
        w_prev_arr: np.ndarray | None,
        turnover_penalty: float,
        l2_reg: float,
    ) -> MeanVarianceResult:
        """Maximize Sharpe Ratio via Charnes-Cooper QP transformation."""
        daily_rf = self.risk_free_rate / self.periods_per_year
        mu_max, w_max_ret = compute_max_feasible_return(
            mu_daily,
            lb,
            ub,
            gross_leverage=gross_leverage,
            resolved_groups=resolved_groups,
        )

        if mu_max <= daily_rf + 1e-9 or turnover_penalty > 0.0 or l2_reg > 0.0:
            return self._solve_max_sharpe_grid(
                r_mat=r_mat,
                mu_daily=mu_daily,
                sigma=sigma,
                names=names,
                lb=lb,
                ub=ub,
                gross_leverage=gross_leverage,
                resolved_groups=resolved_groups,
                w_prev_arr=w_prev_arr,
                turnover_penalty=turnover_penalty,
                l2_reg=l2_reg,
                mu_max=mu_max,
                w_max_ret=w_max_ret,
            )

        n_assets = r_mat.shape[1]
        y = cp.Variable(n_assets)
        kappa = cp.Variable(nonneg=True)
        annual_sigma = sigma * self.periods_per_year

        constraints = [
            mu_daily @ y - daily_rf * kappa == 1.0 / self.periods_per_year,
            kappa >= 1e-8,
        ]
        constraints.extend(
            build_portfolio_constraints(
                w_expr=y,
                scale_expr=kappa,
                lb=lb,
                ub=ub,
                gross_leverage=gross_leverage,
                resolved_groups=resolved_groups,
            )
        )

        prob = cp.Problem(cp.Minimize(cp.quad_form(y, cp.psd_wrap(annual_sigma))), constraints)
        t0 = time.perf_counter()
        try:
            solver_name, status = solve_with_fallback(prob, self.solvers)
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            kappa_val = float(kappa.value) if kappa.value is not None else 0.0
            if kappa_val <= 1e-8:
                raise RuntimeError("Degenerate Charnes-Cooper scaling factor in Max-Sharpe.")
            w_opt = np.asarray(y.value, dtype=float).ravel() / kappa_val

            n_vars = sum(v.size for v in prob.variables())
            n_cons = sum(c.size for c in prob.constraints)
            return self._build_result(
                w_opt=w_opt,
                r_mat=r_mat,
                mu_daily=mu_daily,
                sigma=sigma,
                names=names,
                lb=lb,
                ub=ub,
                solver_name=solver_name,
                solver_status=status,
                solve_time_ms=elapsed_ms,
                n_variables=n_vars,
                n_constraints=n_cons,
                mode="max_sharpe",
            )
        except Exception:
            return self._solve_max_sharpe_grid(
                r_mat=r_mat,
                mu_daily=mu_daily,
                sigma=sigma,
                names=names,
                lb=lb,
                ub=ub,
                gross_leverage=gross_leverage,
                resolved_groups=resolved_groups,
                w_prev_arr=w_prev_arr,
                turnover_penalty=turnover_penalty,
                l2_reg=l2_reg,
                mu_max=mu_max,
                w_max_ret=w_max_ret,
            )

    def _solve_max_sharpe_grid(
        self,
        r_mat: np.ndarray,
        mu_daily: np.ndarray,
        sigma: np.ndarray,
        names: list[str],
        lb: np.ndarray,
        ub: np.ndarray,
        gross_leverage: float | None,
        resolved_groups: list[tuple[str, np.ndarray, float]],
        w_prev_arr: np.ndarray | None,
        turnover_penalty: float,
        l2_reg: float,
        mu_max: float,
        w_max_ret: np.ndarray,
    ) -> MeanVarianceResult:
        """Fallback grid search along the Mean-Variance frontier for Max-Sharpe."""
        raw_group_caps = {g: (idx.tolist(), cap) for g, idx, cap in resolved_groups}
        min_res = self.solve(
            r_mat,
            mode="min_vol",
            expected_returns=mu_daily,
            cov_matrix=sigma,
            w_min=lb,
            w_max=ub,
            gross_leverage=gross_leverage,
            group_caps=raw_group_caps or None,
            w_prev=w_prev_arr,
            turnover_penalty=turnover_penalty,
            l2_reg=l2_reg,
            asset_names=names,
        )
        mu_low = min_res.daily_expected_return
        if mu_max <= mu_low + 1e-8:
            min_res.mode = "max_sharpe"
            return min_res

        targets = np.linspace(mu_low, mu_max - 1e-8, 15) * self.periods_per_year
        best_res = min_res
        best_score = min_res.sharpe_ratio
        for tgt in targets[1:]:
            try:
                cand = self.solve(
                    r_mat,
                    mode="target_return",
                    target_annual_return=float(tgt),
                    expected_returns=mu_daily,
                    cov_matrix=sigma,
                    w_min=lb,
                    w_max=ub,
                    gross_leverage=gross_leverage,
                    group_caps=raw_group_caps or None,
                    w_prev=w_prev_arr,
                    turnover_penalty=turnover_penalty,
                    l2_reg=l2_reg,
                    asset_names=names,
                )
                if cand.sharpe_ratio > best_score:
                    best_score = cand.sharpe_ratio
                    best_res = cand
            except Exception:
                continue

        if best_res.expected_return <= self.risk_free_rate:
            best_res = self._build_result(
                w_opt=w_max_ret,
                r_mat=r_mat,
                mu_daily=mu_daily,
                sigma=sigma,
                names=names,
                lb=lb,
                ub=ub,
                solver_name=best_res.solver_name,
                solver_status=f"{best_res.solver_status} (grid_fallback)",
                solve_time_ms=best_res.solve_time_ms,
                n_variables=best_res.n_variables,
                n_constraints=best_res.n_constraints,
                mode="max_sharpe",
            )
        else:
            best_res.mode = "max_sharpe"
        return best_res

    def optimize_min_vol(
        self,
        returns: pd.DataFrame | np.ndarray,
        **kwargs: object,
    ) -> MeanVarianceResult:
        """Convenience wrapper for Minimum-Volatility optimization."""
        return self.solve(returns, mode="min_vol", **kwargs)  # type: ignore[arg-type]

    def optimize_target_return(
        self,
        returns: pd.DataFrame | np.ndarray,
        target_annual_return: float,
        **kwargs: object,
    ) -> MeanVarianceResult:
        """Convenience wrapper for target-return Mean-Variance optimization."""
        return self.solve(
            returns,
            mode="target_return",
            target_annual_return=target_annual_return,
            **kwargs,  # type: ignore[arg-type]
        )

    def optimize_max_sharpe(
        self,
        returns: pd.DataFrame | np.ndarray,
        **kwargs: object,
    ) -> MeanVarianceResult:
        """Convenience wrapper for Maximum Sharpe Ratio optimization."""
        return self.solve(returns, mode="max_sharpe", **kwargs)  # type: ignore[arg-type]
