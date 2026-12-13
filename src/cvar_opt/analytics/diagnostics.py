"""Scenario stress diagnostics, solver telemetry helpers, and coherent risk subadditivity checks."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from cvar_opt.analytics.risk_metrics import empirical_cvar, empirical_var
from cvar_opt.config import DEFAULT_ALPHA, DEFAULT_RISK_FREE_RATE, TRADING_DAYS_PER_YEAR
from cvar_opt.data.scenarios import ScenarioMethod, generate_scenarios
from cvar_opt.optimization.cvar import CVaRMode, CVaROptimizer, CVaRResult


@dataclass
class ScenarioSensitivityResult:
    """Comparison of optimal CVaR allocations and tail estimates across 3 scenario engines."""

    results_by_engine: dict[ScenarioMethod, CVaRResult]
    weights_table: pd.DataFrame
    metrics_table: pd.DataFrame


@dataclass
class SubadditivityCheckResult:
    """Numerical demonstration contrasting VaR non-subadditivity vs. CVaR subadditivity."""

    label: str
    var_a: float
    var_b: float
    var_avg_bound: float
    var_merged: float
    var_violates_subadditivity: bool
    cvar_a: float
    cvar_b: float
    cvar_avg_bound: float
    cvar_merged: float
    cvar_obeys_subadditivity: bool


def run_scenario_sensitivity(
    returns: pd.DataFrame,
    alpha: float = DEFAULT_ALPHA,
    risk_free_rate: float = DEFAULT_RISK_FREE_RATE,
    mode: CVaRMode = "min_cvar",
    target_annual_return: float | None = None,
    w_min: float = 0.0,
    w_max: float = 1.0,
    gross_leverage: float | None = None,
    n_scenarios: int = 2000,
    block_length: int = 10,
    student_t_df: float = 5.0,
    seed: int = 42,
) -> ScenarioSensitivityResult:
    """Solve CVaR optimization across Empirical, Block Bootstrap, and Student-t engines."""
    opt = CVaROptimizer(
        alpha=alpha,
        risk_free_rate=risk_free_rate,
        periods_per_year=TRADING_DAYS_PER_YEAR,
    )
    engine_labels: dict[ScenarioMethod, str] = {
        "empirical": "Historical Empirical",
        "block_bootstrap": f"Block Bootstrap (L={block_length})",
        "student_t": f"Student-t (df={student_t_df:.0f})",
    }
    results: dict[ScenarioMethod, CVaRResult] = {}
    weight_cols: dict[str, np.ndarray] = {}
    metric_rows: list[dict[str, float | str | int]] = []

    for method in ("empirical", "block_bootstrap", "student_t"):
        scen_set = generate_scenarios(
            returns,
            method=method,
            n_scenarios=n_scenarios,
            block_length=block_length,
            df=student_t_df,
            seed=seed,
        )
        res = opt.solve(
            scen_set.scenarios,
            mode=mode,
            target_annual_return=target_annual_return,
            expected_returns=scen_set.mean_returns,
            w_min=w_min,
            w_max=w_max,
            gross_leverage=gross_leverage,
            asset_names=scen_set.asset_names,
            clamp_infeasible_target=True,
        )
        results[method] = res
        label = engine_labels[method]
        weight_cols[label] = res.weights
        metric_rows.append(
            {
                "Scenario_Engine": label,
                "Scenarios_N": scen_set.n_scenarios,
                "Mean_Excess_Kurtosis": float(scen_set.metadata.get("mean_excess_kurtosis", 0.0)),
                "Expected_Return": res.expected_return,
                "Ann_Volatility": res.annualized_volatility,
                "Daily_VaR": res.var_alpha,
                "Daily_CVaR": res.cvar_alpha,
                "STARR_Ratio": res.starr_ratio,
                "Solver": res.solver_name,
                "Solve_Time_ms": res.solve_time_ms,
            }
        )

    weights_table = pd.DataFrame(weight_cols, index=list(returns.columns))
    metrics_table = pd.DataFrame(metric_rows).set_index("Scenario_Engine")
    return ScenarioSensitivityResult(
        results_by_engine=results,
        weights_table=weights_table,
        metrics_table=metrics_table,
    )


def evaluate_subadditivity_pair(
    returns_a: np.ndarray,
    returns_b: np.ndarray,
    alpha: float = DEFAULT_ALPHA,
    label: str = "Portfolio Pair",
) -> SubadditivityCheckResult:
    """Evaluate VaR and CVaR subadditivity for ``0.5 * A + 0.5 * B``."""
    r_a = np.asarray(returns_a, dtype=float).ravel()
    r_b = np.asarray(returns_b, dtype=float).ravel()
    r_mix = 0.5 * r_a + 0.5 * r_b

    var_a = empirical_var(r_a, alpha=alpha)
    var_b = empirical_var(r_b, alpha=alpha)
    var_mix = empirical_var(r_mix, alpha=alpha)
    var_bound = 0.5 * (var_a + var_b)

    cvar_a = empirical_cvar(r_a, alpha=alpha)
    cvar_b = empirical_cvar(r_b, alpha=alpha)
    cvar_mix = empirical_cvar(r_mix, alpha=alpha)
    cvar_bound = 0.5 * (cvar_a + cvar_b)

    return SubadditivityCheckResult(
        label=label,
        var_a=var_a,
        var_b=var_b,
        var_avg_bound=var_bound,
        var_merged=var_mix,
        var_violates_subadditivity=bool(var_mix > var_bound + 1e-10),
        cvar_a=cvar_a,
        cvar_b=cvar_b,
        cvar_avg_bound=cvar_bound,
        cvar_merged=cvar_mix,
        cvar_obeys_subadditivity=bool(cvar_mix <= cvar_bound + 1e-8),
    )


def build_var_violation_counterexample(alpha: float = DEFAULT_ALPHA) -> SubadditivityCheckResult:
    """Construct classic discrete jump-credit example where VaR breaks subadditivity but CVaR holds.

    Two mutually exclusive tail-default assets A and B each default with probability
    ``0.8 * alpha`` (below the ``alpha`` VaR threshold, so standalone ``VaR_{1-alpha}``
    remains small or zero), yet merging them produces a combined tail probability of
    ``1.6 * alpha > alpha`` and causes merged VaR to jump sharply while CVaR remains subadditive.
    """
    n = 1000
    k = max(1, int(round(0.8 * alpha * n)))
    r_a = np.full(n, 0.01, dtype=float)
    r_b = np.full(n, 0.01, dtype=float)
    r_a[:k] = -0.50
    r_b[k : 2 * k] = -0.50
    return evaluate_subadditivity_pair(
        r_a,
        r_b,
        alpha=alpha,
        label=f"Skewed Credit Default Counterexample (alpha={alpha:.0%})",
    )


def build_universe_subadditivity_check(
    returns: pd.DataFrame,
    alpha: float = DEFAULT_ALPHA,
    seed: int = 42,
) -> SubadditivityCheckResult:
    """Verify CVaR subadditivity on two random portfolios drawn from the active universe."""
    rng = np.random.default_rng(seed)
    n_assets = returns.shape[1]
    w1 = rng.dirichlet(np.ones(n_assets))
    w2 = rng.dirichlet(np.ones(n_assets))
    r_mat = returns.to_numpy(dtype=float)
    return evaluate_subadditivity_pair(
        r_mat @ w1,
        r_mat @ w2,
        alpha=alpha,
        label="Active Universe Random 50/50 Blend",
    )
