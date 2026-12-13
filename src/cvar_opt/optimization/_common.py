"""Shared convex constraint builders, solver dispatch, and feasibility helpers."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import cvxpy as cp
import numpy as np
import pandas as pd

GroupCapSpec = Mapping[str, tuple[Sequence[int] | Sequence[str], float]]


def parse_return_matrix(
    returns: pd.DataFrame | np.ndarray,
    asset_names: Sequence[str] | None = None,
) -> tuple[np.ndarray, list[str]]:
    """Validate scenario/return matrix and extract asset names."""
    if isinstance(returns, pd.DataFrame):
        r_mat = returns.to_numpy(dtype=float)
        names = [str(c) for c in returns.columns] if asset_names is None else list(asset_names)
    else:
        r_mat = np.asarray(returns, dtype=float)
        if r_mat.ndim != 2:
            raise ValueError(f"Expected 2D return matrix (N, n_assets), got shape {r_mat.shape}.")
        names = (
            [f"Asset_{i}" for i in range(r_mat.shape[1])]
            if asset_names is None
            else list(asset_names)
        )

    if r_mat.shape[0] < 2 or r_mat.shape[1] < 2:
        raise ValueError(
            f"Return matrix must have at least 2 rows and 2 assets; got {r_mat.shape}."
        )
    if not np.all(np.isfinite(r_mat)):
        raise ValueError("Return matrix contains NaN or infinite values.")
    if len(names) != r_mat.shape[1]:
        raise ValueError("Length of asset_names must match number of columns in returns.")
    return r_mat, names


def resolve_bounds(
    n_assets: int,
    w_min: float | Sequence[float] | np.ndarray,
    w_max: float | Sequence[float] | np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Expand scalar or vector weight bounds and verify box feasibility."""
    lb = np.full(n_assets, float(w_min), dtype=float) if np.isscalar(w_min) else np.asarray(w_min, dtype=float).ravel()
    ub = np.full(n_assets, float(w_max), dtype=float) if np.isscalar(w_max) else np.asarray(w_max, dtype=float).ravel()

    if lb.size != n_assets or ub.size != n_assets:
        raise ValueError(
            f"Bounds length ({lb.size}, {ub.size}) must match n_assets ({n_assets})."
        )
    if np.any(lb > ub + 1e-12):
        raise ValueError("Lower bound w_min exceeds upper bound w_max for at least one asset.")
    if float(np.sum(lb)) > 1.0 + 1e-9 or float(np.sum(ub)) < 1.0 - 1e-9:
        raise ValueError(
            f"Weight bounds infeasible for unit sum: sum(w_min)={np.sum(lb):.4f}, sum(w_max)={np.sum(ub):.4f}."
        )
    return lb, ub


def resolve_group_caps(
    asset_names: Sequence[str],
    group_caps: GroupCapSpec | None,
) -> list[tuple[str, np.ndarray, float]]:
    """Resolve group/asset-class cap specifications into index arrays."""
    if not group_caps:
        return []
    name_to_idx = {name: i for i, name in enumerate(asset_names)}
    resolved: list[tuple[str, np.ndarray, float]] = []
    for group_name, (members, cap) in group_caps.items():
        if not members:
            continue
        indices: list[int] = []
        for m in members:
            if isinstance(m, (int, np.integer)):
                idx = int(m)
                if idx < 0 or idx >= len(asset_names):
                    raise ValueError(f"Group '{group_name}' index {idx} out of bounds.")
                indices.append(idx)
            else:
                if str(m) not in name_to_idx:
                    raise ValueError(f"Group '{group_name}' asset '{m}' not found in asset_names.")
                indices.append(name_to_idx[str(m)])
        resolved.append((group_name, np.asarray(sorted(set(indices)), dtype=int), float(cap)))
    return resolved


def build_portfolio_constraints(
    w_expr: cp.Expression,
    scale_expr: cp.Expression | float,
    lb: np.ndarray,
    ub: np.ndarray,
    gross_leverage: float | None = None,
    resolved_groups: Sequence[tuple[str, np.ndarray, float]] = (),
) -> list[cp.Constraint]:
    """Build standard or Charnes-Cooper scaled linear weight constraints."""
    constraints: list[cp.Constraint] = [
        cp.sum(w_expr) == scale_expr,
        w_expr >= scale_expr * lb,
        w_expr <= scale_expr * ub,
    ]
    if gross_leverage is not None:
        if gross_leverage < 1.0 - 1e-9:
            raise ValueError(f"gross_leverage must be >= 1.0; got {gross_leverage}.")
        constraints.append(cp.norm1(w_expr) <= float(gross_leverage) * scale_expr)
    for _, idx_arr, cap in resolved_groups:
        constraints.append(cp.sum(w_expr[idx_arr]) <= cap * scale_expr)
    return constraints


def solve_with_fallback(
    problem: cp.Problem,
    solvers: Sequence[str],
    **solver_kwargs: Any,
) -> tuple[str, str]:
    """Solve a CVXPY problem trying available open-source solvers in priority order."""
    installed = set(cp.installed_solvers())
    candidates = [s for s in solvers if s in installed]
    if not candidates:
        candidates = sorted(installed)

    last_error: Exception | None = None
    best_status = "UNKNOWN"
    used_solver = ""

    for solver_name in candidates:
        try:
            problem.solve(solver=solver_name, **solver_kwargs)
            status = str(problem.status)
            best_status = status
            used_solver = solver_name
            if status in {cp.OPTIMAL, cp.OPTIMAL_INACCURATE}:
                return solver_name, status
        except Exception as exc:  # pragma: no cover - fallback guard
            last_error = exc
            continue

    if best_status in {cp.INFEASIBLE, cp.INFEASIBLE_INACCURATE}:
        raise ValueError(
            f"Optimization problem is infeasible (solver={used_solver}, status={best_status})."
        )
    if last_error is not None:
        raise RuntimeError(f"All CVXPY solvers failed; last error: {last_error}") from last_error
    raise RuntimeError(
        f"CVXPY optimization did not reach optimality (solver={used_solver}, status={best_status})."
    )


def compute_max_feasible_return(
    mu: np.ndarray,
    lb: np.ndarray,
    ub: np.ndarray,
    gross_leverage: float | None = None,
    resolved_groups: Sequence[tuple[str, np.ndarray, float]] = (),
    solvers: Sequence[str] = ("HIGHS", "CLARABEL", "SCIPY", "SCS"),
) -> tuple[float, np.ndarray]:
    """Compute maximum feasible daily expected return and achieving weights via LP."""
    n = mu.size
    w = cp.Variable(n)
    constraints = build_portfolio_constraints(
        w_expr=w,
        scale_expr=1.0,
        lb=lb,
        ub=ub,
        gross_leverage=gross_leverage,
        resolved_groups=resolved_groups,
    )
    prob = cp.Problem(cp.Maximize(mu @ w), constraints)
    solve_with_fallback(prob, solvers)
    w_opt = np.asarray(w.value, dtype=float).ravel()
    return float(mu @ w_opt), w_opt
