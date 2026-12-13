"""Exact Rockafellar-Uryasev Conditional Value at Risk (CVaR) CVXPY LP Optimizer."""

from __future__ import annotations

import time
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

import cvxpy as cp
import numpy as np
import pandas as pd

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

CVaRMode = Literal["min_cvar", "target_return", "max_starr"]


@dataclass
class CVaRResult:
    """Result container from Rockafellar-Uryasev CVaR optimization."""

    weights: np.ndarray
    asset_names: list[str]
    var_alpha: float
    cvar_alpha: float
    annualized_var: float
    annualized_cvar: float
    lp_eta: float
    lp_cvar_objective: float
    expected_return: float
    daily_expected_return: float
    annualized_volatility: float
    sharpe_ratio: float
    starr_ratio: float
    solver_name: str
    solver_status: str
    solve_time_ms: float
    n_variables: int
    n_constraints: int
    sum_weights_error: float
    bound_violation: float
    cvar_consistency_error: float
    mode: str
    alpha: float
    target_clamped: bool = False

    def weights_series(self) -> pd.Series:
        """Return portfolio weights indexed by asset ticker/name."""
        return pd.Series(self.weights, index=self.asset_names, name="CVaR_Weight")


class CVaROptimizer:
    """Rockafellar-Uryasev Linear Programming CVaR Portfolio Optimizer in CVXPY.

    Solves:
    ``min_{w, eta, u} eta + (1 / (alpha * N)) * sum(u) + lambda_tc * ||w - w_prev||_1 + lambda_2 * ||w||_2^2``
    subject to ``u >= -R w - eta``, ``u >= 0``, ``1^T w = 1``, ``w_min <= w <= w_max``,
    plus optional gross leverage, group caps, and expected-return target constraints.
    """

    def __init__(
        self,
        alpha: float = DEFAULT_ALPHA,
        risk_free_rate: float = DEFAULT_RISK_FREE_RATE,
        periods_per_year: int = TRADING_DAYS_PER_YEAR,
        solvers: tuple[str, ...] = ("CLARABEL", "HIGHS", "SCIPY", "SCS"),
    ) -> None:
        if not (0.0 < alpha < 1.0):
            raise ValueError(f"alpha must lie strictly in (0, 1); got {alpha}.")
        self.alpha = float(alpha)
        self.risk_free_rate = float(risk_free_rate)
        self.periods_per_year = int(periods_per_year)
        self.solvers = tuple(solvers)

    def _build_result(
        self,
        w_opt: np.ndarray,
        r_mat: np.ndarray,
        mu_daily: np.ndarray,
        names: list[str],
        lp_eta: float,
        lp_cvar_obj: float,
        lb: np.ndarray,
        ub: np.ndarray,
        solver_name: str,
        solver_status: str,
        solve_time_ms: float,
        n_variables: int,
        n_constraints: int,
        mode: str,
        target_clamped: bool = False,
    ) -> CVaRResult:
        """Evaluate exact empirical portfolio metrics and solver telemetry."""
        port_ret = r_mat @ w_opt
        d_var = empirical_var(port_ret, alpha=self.alpha)
        d_cvar = empirical_cvar(port_ret, alpha=self.alpha)
        a_var = float(d_var * np.sqrt(self.periods_per_year))
        a_cvar = float(d_cvar * np.sqrt(self.periods_per_year))

        d_exp = float(mu_daily @ w_opt)
        a_exp = float(d_exp * self.periods_per_year)
        a_vol = float(np.std(port_ret, ddof=1) * np.sqrt(self.periods_per_year))
        sharpe = (a_exp - self.risk_free_rate) / a_vol if a_vol > 1e-12 else 0.0
        starr = (a_exp - self.risk_free_rate) / a_cvar if a_cvar > 1e-12 else 0.0

        sum_err = float(abs(np.sum(w_opt) - 1.0))
        lb_viol = float(max(0.0, np.max(lb - w_opt)))
        ub_viol = float(max(0.0, np.max(w_opt - ub)))
        bound_viol = max(lb_viol, ub_viol)
        cvar_err = float(abs(lp_cvar_obj - d_cvar))

        return CVaRResult(
            weights=w_opt,
            asset_names=names,
            var_alpha=d_var,
            cvar_alpha=d_cvar,
            annualized_var=a_var,
            annualized_cvar=a_cvar,
            lp_eta=lp_eta,
            lp_cvar_objective=lp_cvar_obj,
            expected_return=a_exp,
            daily_expected_return=d_exp,
            annualized_volatility=a_vol,
            sharpe_ratio=sharpe,
            starr_ratio=starr,
            solver_name=solver_name,
            solver_status=solver_status,
            solve_time_ms=solve_time_ms,
            n_variables=n_variables,
            n_constraints=n_constraints,
            sum_weights_error=sum_err,
            bound_violation=bound_viol,
            cvar_consistency_error=cvar_err,
            mode=mode,
            alpha=self.alpha,
            target_clamped=target_clamped,
        )

    def solve(
        self,
        returns: pd.DataFrame | np.ndarray,
        mode: CVaRMode = "min_cvar",
        target_annual_return: float | None = None,
        expected_returns: np.ndarray | Sequence[float] | None = None,
        w_min: float | Sequence[float] | np.ndarray = 0.0,
        w_max: float | Sequence[float] | np.ndarray = 1.0,
        gross_leverage: float | None = None,
        group_caps: GroupCapSpec | None = None,
        w_prev: np.ndarray | Sequence[float] | None = None,
        turnover_penalty: float = 0.0,
        l2_reg: float = 0.0,
        asset_names: Sequence[str] | None = None,
        clamp_infeasible_target: bool = False,
    ) -> CVaRResult:
        """Optimize portfolio weights using the exact Rockafellar-Uryasev CVaR formulation."""
        r_mat, names = parse_return_matrix(returns, asset_names=asset_names)
        n_scen, n_assets = r_mat.shape
        lb, ub = resolve_bounds(n_assets, w_min, w_max)
        resolved_groups = resolve_group_caps(names, group_caps)

        mu_daily = (
            np.mean(r_mat, axis=0)
            if expected_returns is None
            else np.asarray(expected_returns, dtype=float).ravel()
        )
        if mu_daily.size != n_assets:
            raise ValueError(
                f"expected_returns length ({mu_daily.size}) must match n_assets ({n_assets})."
            )

        if w_prev is not None:
            w_prev_arr = np.asarray(w_prev, dtype=float).ravel()
            if w_prev_arr.size != n_assets:
                raise ValueError("w_prev length must match number of assets.")
        else:
            w_prev_arr = None

        if mode == "max_starr":
            return self._solve_max_starr(
                r_mat=r_mat,
                mu_daily=mu_daily,
                names=names,
                lb=lb,
                ub=ub,
                gross_leverage=gross_leverage,
                resolved_groups=resolved_groups,
                w_prev_arr=w_prev_arr,
                turnover_penalty=turnover_penalty,
                l2_reg=l2_reg,
            )

        if mode not in {"min_cvar", "target_return"}:
            raise ValueError(
                f"Unknown mode '{mode}'. Expected 'min_cvar', 'target_return', or 'max_starr'."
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
                    solvers=self.solvers,
                )
                if daily_target > mu_max - 1e-8:
                    daily_target = mu_max - 1e-8
                    target_clamped = True

        w = cp.Variable(n_assets)
        eta = cp.Variable()
        u = cp.Variable(n_scen, nonneg=True)

        cvar_expr = eta + (1.0 / (self.alpha * n_scen)) * cp.sum(u)
        obj_expr = cvar_expr
        if turnover_penalty > 0.0 and w_prev_arr is not None:
            obj_expr = obj_expr + float(turnover_penalty) * cp.norm1(w - w_prev_arr)
        if l2_reg > 0.0:
            obj_expr = obj_expr + float(l2_reg) * cp.sum_squares(w)

        constraints = [u >= -r_mat @ w - eta]
        constraints.extend(
            build_portfolio_constraints(
                w_expr=w,
                scale_expr=1.0,
                lb=lb,
                ub=ub,
                gross_leverage=gross_leverage,
                resolved_groups=resolved_groups,
            )
        )
        if daily_target is not None:
            constraints.append(mu_daily @ w >= daily_target)

        problem = cp.Problem(cp.Minimize(obj_expr), constraints)
        solver_order = (
            ("CLARABEL", "OSQP", "SCS")
            if l2_reg > 0.0
            else self.solvers
        )

        t0 = time.perf_counter()
        solver_name, status = solve_with_fallback(problem, solver_order)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        w_opt = np.asarray(w.value, dtype=float).ravel()
        eta_val = float(eta.value)
        u_val = np.asarray(u.value, dtype=float).ravel()
        lp_cvar_val = float(eta_val + np.sum(u_val) / (self.alpha * n_scen))

        n_vars = sum(v.size for v in problem.variables())
        n_cons = sum(c.size for c in problem.constraints)

        return self._build_result(
            w_opt=w_opt,
            r_mat=r_mat,
            mu_daily=mu_daily,
            names=names,
            lp_eta=eta_val,
            lp_cvar_obj=lp_cvar_val,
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

    def _solve_max_starr(
        self,
        r_mat: np.ndarray,
        mu_daily: np.ndarray,
        names: list[str],
        lb: np.ndarray,
        ub: np.ndarray,
        gross_leverage: float | None,
        resolved_groups: list[tuple[str, np.ndarray, float]],
        w_prev_arr: np.ndarray | None,
        turnover_penalty: float,
        l2_reg: float,
    ) -> CVaRResult:
        """Maximize STARR Ratio via Charnes-Cooper LP (with frontier fallback)."""
        daily_rf = self.risk_free_rate / self.periods_per_year
        mu_max, w_max_ret = compute_max_feasible_return(
            mu_daily,
            lb,
            ub,
            gross_leverage=gross_leverage,
            resolved_groups=resolved_groups,
            solvers=self.solvers,
        )

        # If no feasible portfolio exceeds risk-free rate, fallback to max-return / min-cvar grid.
        if mu_max <= daily_rf + 1e-9 or turnover_penalty > 0.0 or l2_reg > 0.0:
            return self._solve_max_starr_grid(
                r_mat=r_mat,
                mu_daily=mu_daily,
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

        n_scen, n_assets = r_mat.shape
        y = cp.Variable(n_assets)
        kappa = cp.Variable(nonneg=True)
        eta_tilde = cp.Variable()
        u_tilde = cp.Variable(n_scen, nonneg=True)

        constraints = [
            eta_tilde + (1.0 / (self.alpha * n_scen)) * cp.sum(u_tilde) <= 1.0,
            u_tilde >= -r_mat @ y - eta_tilde,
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

        prob = cp.Problem(cp.Maximize(mu_daily @ y - daily_rf * kappa), constraints)
        t0 = time.perf_counter()
        try:
            solver_name, status = solve_with_fallback(prob, self.solvers)
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            kappa_val = float(kappa.value) if kappa.value is not None else 0.0
            if kappa_val <= 1e-6:
                raise RuntimeError("Degenerate Charnes-Cooper scaling factor.")
            w_opt = np.asarray(y.value, dtype=float).ravel() / kappa_val
            eta_val = float(eta_tilde.value) / kappa_val
            u_val = np.asarray(u_tilde.value, dtype=float).ravel() / kappa_val
            lp_cvar_val = float(eta_val + np.sum(u_val) / (self.alpha * n_scen))

            n_vars = sum(v.size for v in prob.variables())
            n_cons = sum(c.size for c in prob.constraints)
            return self._build_result(
                w_opt=w_opt,
                r_mat=r_mat,
                mu_daily=mu_daily,
                names=names,
                lp_eta=eta_val,
                lp_cvar_obj=lp_cvar_val,
                lb=lb,
                ub=ub,
                solver_name=solver_name,
                solver_status=status,
                solve_time_ms=elapsed_ms,
                n_variables=n_vars,
                n_constraints=n_cons,
                mode="max_starr",
            )
        except Exception:
            return self._solve_max_starr_grid(
                r_mat=r_mat,
                mu_daily=mu_daily,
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

    def _solve_max_starr_grid(
        self,
        r_mat: np.ndarray,
        mu_daily: np.ndarray,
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
    ) -> CVaRResult:
        """Fallback STARR maximizer across feasible frontier return targets."""
        raw_group_caps = {g: (idx.tolist(), cap) for g, idx, cap in resolved_groups}
        min_res = self.solve(
            r_mat,
            mode="min_cvar",
            expected_returns=mu_daily,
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
            min_res.mode = "max_starr"
            return min_res

        targets = np.linspace(mu_low, mu_max - 1e-8, 15) * self.periods_per_year
        best_res = min_res
        best_score = min_res.starr_ratio
        for tgt in targets[1:]:
            try:
                cand = self.solve(
                    r_mat,
                    mode="target_return",
                    target_annual_return=float(tgt),
                    expected_returns=mu_daily,
                    w_min=lb,
                    w_max=ub,
                    gross_leverage=gross_leverage,
                    group_caps=raw_group_caps or None,
                    w_prev=w_prev_arr,
                    turnover_penalty=turnover_penalty,
                    l2_reg=l2_reg,
                    asset_names=names,
                )
                if cand.starr_ratio > best_score:
                    best_score = cand.starr_ratio
                    best_res = cand
            except Exception:
                continue

        # Also check max-return portfolio in negative-excess regime
        if best_res.expected_return <= self.risk_free_rate:
            d_cvar_max = empirical_cvar(r_mat @ w_max_ret, alpha=self.alpha)
            best_res = self._build_result(
                w_opt=w_max_ret,
                r_mat=r_mat,
                mu_daily=mu_daily,
                names=names,
                lp_eta=empirical_var(r_mat @ w_max_ret, alpha=self.alpha),
                lp_cvar_obj=d_cvar_max,
                lb=lb,
                ub=ub,
                solver_name=best_res.solver_name,
                solver_status=f"{best_res.solver_status} (grid_fallback)",
                solve_time_ms=best_res.solve_time_ms,
                n_variables=best_res.n_variables,
                n_constraints=best_res.n_constraints,
                mode="max_starr",
            )
        else:
            best_res.mode = "max_starr"
        return best_res

    def optimize_min_cvar(
        self,
        returns: pd.DataFrame | np.ndarray,
        **kwargs: object,
    ) -> CVaRResult:
        """Convenience wrapper for minimum-CVaR optimization."""
        return self.solve(returns, mode="min_cvar", **kwargs)  # type: ignore[arg-type]

    def optimize_target_return(
        self,
        returns: pd.DataFrame | np.ndarray,
        target_annual_return: float,
        **kwargs: object,
    ) -> CVaRResult:
        """Convenience wrapper for target-return Mean-CVaR optimization."""
        return self.solve(
            returns,
            mode="target_return",
            target_annual_return=target_annual_return,
            **kwargs,  # type: ignore[arg-type]
        )

    def optimize_max_starr(
        self,
        returns: pd.DataFrame | np.ndarray,
        **kwargs: object,
    ) -> CVaRResult:
        """Convenience wrapper for Maximum STARR Ratio optimization."""
        return self.solve(returns, mode="max_starr", **kwargs)  # type: ignore[arg-type]
