"""Risk metrics, Euler tail-risk attribution, and rolling walk-forward backtesting."""

from cvar_opt.analytics.attribution import (
    CVaRAttribution,
    VarianceAttribution,
    compute_cvar_attribution,
    compute_full_risk_attribution,
    compute_variance_attribution,
)
from cvar_opt.analytics.backtest import (
    STRATEGIES,
    BacktestResult,
    RebalanceFreq,
    StrategyBacktest,
    WalkForwardBacktester,
)
from cvar_opt.analytics.diagnostics import (
    ScenarioSensitivityResult,
    SubadditivityCheckResult,
    build_universe_subadditivity_check,
    build_var_violation_counterexample,
    evaluate_subadditivity_pair,
    run_scenario_sensitivity,
)
from cvar_opt.analytics.risk_metrics import (
    RiskMetrics,
    compute_drawdown_series,
    compute_max_drawdown,
    compute_risk_metrics,
    empirical_cvar,
    empirical_cvar_tail_weights,
    empirical_var,
)

__all__ = [
    "BacktestResult",
    "CVaRAttribution",
    "RebalanceFreq",
    "RiskMetrics",
    "STRATEGIES",
    "ScenarioSensitivityResult",
    "StrategyBacktest",
    "SubadditivityCheckResult",
    "VarianceAttribution",
    "WalkForwardBacktester",
    "build_universe_subadditivity_check",
    "build_var_violation_counterexample",
    "compute_cvar_attribution",
    "compute_drawdown_series",
    "compute_full_risk_attribution",
    "compute_max_drawdown",
    "compute_risk_metrics",
    "compute_variance_attribution",
    "empirical_cvar",
    "empirical_cvar_tail_weights",
    "empirical_var",
    "evaluate_subadditivity_pair",
    "run_scenario_sensitivity",
]
