"""End-to-end orchestration pipeline keeping UI layers free of optimization and math."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
import pandas as pd

from cvar_opt.analytics.attribution import compute_full_risk_attribution
from cvar_opt.analytics.backtest import BacktestResult, RebalanceFreq, WalkForwardBacktester
from cvar_opt.analytics.diagnostics import (
    ScenarioSensitivityResult,
    SubadditivityCheckResult,
    build_universe_subadditivity_check,
    build_var_violation_counterexample,
    run_scenario_sensitivity,
)
from cvar_opt.analytics.risk_metrics import RiskMetrics, compute_risk_metrics
from cvar_opt.config import (
    CONSTRAINT_PRESETS,
    DEFAULT_ALPHA,
    DEFAULT_LOOKBACK_DAYS,
    DEFAULT_TXN_COST_BPS,
    TRADING_DAYS_PER_YEAR,
)
from cvar_opt.data.loader import MarketData, load_market_data
from cvar_opt.data.scenarios import ScenarioMethod, ScenarioSet, generate_scenarios
from cvar_opt.optimization.cvar import CVaRMode, CVaROptimizer, CVaRResult
from cvar_opt.optimization.frontier import DualFrontierResult, compute_dual_frontier
from cvar_opt.optimization.mean_variance import (
    MeanVarianceMode,
    MeanVarianceOptimizer,
    MeanVarianceResult,
)

ObjectiveChoice = Literal["min_risk", "target_return", "max_ratio"]


@dataclass(frozen=True)
class TerminalConfig:
    """User configuration parameters for the Tail-Risk Optimization Terminal."""

    universe_key: str = "us_multi_asset"
    data_source: Literal["snapshot", "live"] = "snapshot"
    custom_tickers: str | None = None
    alpha: float = DEFAULT_ALPHA
    scenario_method: ScenarioMethod = "empirical"
    constraint_key: str = "long_only_capped"
    objective_choice: ObjectiveChoice = "target_return"
    target_annual_return: float = 0.09
    lookback_days: int = DEFAULT_LOOKBACK_DAYS
    rebalance_freq: RebalanceFreq = "quarterly"
    txn_cost_bps: float = DEFAULT_TXN_COST_BPS
    n_scenarios: int = 2000
    block_length: int = 10
    student_t_df: float = 5.0
    l2_reg: float = 0.0
    turnover_penalty: float = 0.0
    seed: int = 42


@dataclass
class TerminalResults:
    """Complete precomputed analytics payload consumed by the thin Streamlit UI."""

    config: TerminalConfig
    market_data: MarketData
    scenario_set: ScenarioSet
    cvar_result: CVaRResult
    mv_result: MeanVarianceResult
    cvar_portfolio_returns: np.ndarray
    mv_portfolio_returns: np.ndarray
    cvar_metrics: RiskMetrics
    mv_metrics: RiskMetrics
    frontier: DualFrontierResult
    cvar_attribution: pd.DataFrame
    mv_attribution: pd.DataFrame
    head_to_head_table: pd.DataFrame
    weights_comparison_table: pd.DataFrame
    backtest: BacktestResult
    scenario_sensitivity: ScenarioSensitivityResult
    counterexample_subadditivity: SubadditivityCheckResult
    universe_subadditivity: SubadditivityCheckResult


def _map_objective_modes(choice: ObjectiveChoice) -> tuple[CVaRMode, MeanVarianceMode]:
    """Translate unified UI objective selector to CVaR LP and MV QP modes."""
    if choice == "min_risk":
        return "min_cvar", "min_vol"
    if choice == "max_ratio":
        return "max_starr", "max_sharpe"
    return "target_return", "target_return"


def _build_head_to_head_table(
    cvar_metrics: RiskMetrics,
    mv_metrics: RiskMetrics,
    cvar_res: CVaRResult,
    mv_res: MeanVarianceResult,
    alpha: float,
) -> pd.DataFrame:
    """Assemble side-by-side in-sample comparison table for CVaR vs. Mean-Variance."""
    rows = [
        ("Expected Return (Ann.)", cvar_res.expected_return, mv_res.expected_return),
        ("Volatility (Ann.)", cvar_res.annualized_volatility, mv_res.annualized_volatility),
        (f"Daily VaR ({1 - alpha:.0%})", cvar_res.var_alpha, mv_res.var_alpha),
        (f"Daily CVaR ({1 - alpha:.0%})", cvar_res.cvar_alpha, mv_res.cvar_alpha),
        (f"Annualised CVaR ({1 - alpha:.0%})", cvar_res.annualized_cvar, mv_res.annualized_cvar),
        ("Sharpe Ratio", cvar_res.sharpe_ratio, mv_res.sharpe_ratio),
        ("STARR Ratio", cvar_res.starr_ratio, mv_res.starr_ratio),
        ("Sortino Ratio", cvar_metrics.sortino_ratio, mv_metrics.sortino_ratio),
        ("Scenario Skewness", cvar_metrics.skewness, mv_metrics.skewness),
        ("Excess Kurtosis", cvar_metrics.excess_kurtosis, mv_metrics.excess_kurtosis),
        ("Solver Latency (ms)", cvar_res.solve_time_ms, mv_res.solve_time_ms),
    ]
    df = pd.DataFrame(rows, columns=["Metric", "CVaR_Optimal", "Mean_Variance"]).set_index("Metric")
    df["Delta (CVaR - MV)"] = df["CVaR_Optimal"] - df["Mean_Variance"]
    return df


def run_terminal_pipeline(config: TerminalConfig) -> TerminalResults:
    """Execute the full optimization, frontier, attribution, backtest, and stress pipeline."""
    market_data = load_market_data(
        universe_key=config.universe_key,
        source=config.data_source,
        custom_tickers=config.custom_tickers if config.universe_key == "custom" else None,
    )
    constraint = CONSTRAINT_PRESETS[config.constraint_key]
    scenario_set = generate_scenarios(
        market_data.returns,
        method=config.scenario_method,
        n_scenarios=config.n_scenarios,
        block_length=config.block_length,
        df=config.student_t_df,
        seed=config.seed,
    )

    cvar_mode, mv_mode = _map_objective_modes(config.objective_choice)
    cvar_opt = CVaROptimizer(
        alpha=config.alpha,
        risk_free_rate=market_data.risk_free_rate,
        periods_per_year=TRADING_DAYS_PER_YEAR,
    )
    mv_opt = MeanVarianceOptimizer(
        alpha=config.alpha,
        risk_free_rate=market_data.risk_free_rate,
        periods_per_year=TRADING_DAYS_PER_YEAR,
        cov_method="ledoit_wolf",
    )

    cvar_res = cvar_opt.solve(
        scenario_set.scenarios,
        mode=cvar_mode,
        target_annual_return=config.target_annual_return if cvar_mode == "target_return" else None,
        expected_returns=scenario_set.mean_returns,
        w_min=constraint.w_min,
        w_max=constraint.w_max,
        gross_leverage=constraint.gross_leverage,
        l2_reg=config.l2_reg,
        asset_names=scenario_set.asset_names,
        clamp_infeasible_target=True,
    )
    mv_res = mv_opt.solve(
        scenario_set.scenarios,
        mode=mv_mode,
        target_annual_return=config.target_annual_return if mv_mode == "target_return" else None,
        expected_returns=scenario_set.mean_returns,
        cov_matrix=scenario_set.cov_matrix,
        w_min=constraint.w_min,
        w_max=constraint.w_max,
        gross_leverage=constraint.gross_leverage,
        l2_reg=config.l2_reg,
        asset_names=scenario_set.asset_names,
        clamp_infeasible_target=True,
    )

    cvar_port_rets = scenario_set.scenarios @ cvar_res.weights
    mv_port_rets = scenario_set.scenarios @ mv_res.weights
    cvar_metrics = compute_risk_metrics(
        cvar_port_rets,
        alpha=config.alpha,
        risk_free_rate=market_data.risk_free_rate,
    )
    mv_metrics = compute_risk_metrics(
        mv_port_rets,
        alpha=config.alpha,
        risk_free_rate=market_data.risk_free_rate,
    )

    frontier = compute_dual_frontier(
        scenario_set.scenarios,
        n_points=25,
        alpha=config.alpha,
        risk_free_rate=market_data.risk_free_rate,
        expected_returns=scenario_set.mean_returns,
        w_min=constraint.w_min,
        w_max=constraint.w_max,
        gross_leverage=constraint.gross_leverage,
        asset_names=scenario_set.asset_names,
    )

    cvar_attr = compute_full_risk_attribution(
        cvar_res.weights,
        scenario_set.scenarios,
        cov_matrix=scenario_set.cov_matrix,
        alpha=config.alpha,
        asset_names=scenario_set.asset_names,
    )
    mv_attr = compute_full_risk_attribution(
        mv_res.weights,
        scenario_set.scenarios,
        cov_matrix=scenario_set.cov_matrix,
        alpha=config.alpha,
        asset_names=scenario_set.asset_names,
    )

    head_to_head = _build_head_to_head_table(
        cvar_metrics=cvar_metrics,
        mv_metrics=mv_metrics,
        cvar_res=cvar_res,
        mv_res=mv_res,
        alpha=config.alpha,
    )
    weights_table = pd.DataFrame(
        {
            "Asset_Class": [market_data.asset_classes.get(t, "Other") for t in market_data.tickers],
            "Mean_Variance_Weight": mv_res.weights,
            "CVaR_Optimal_Weight": cvar_res.weights,
            "Diff (CVaR - MV)": cvar_res.weights - mv_res.weights,
        },
        index=market_data.tickers,
    )

    backtester = WalkForwardBacktester(
        alpha=config.alpha,
        risk_free_rate=market_data.risk_free_rate,
        periods_per_year=TRADING_DAYS_PER_YEAR,
        lookback_days=config.lookback_days,
        rebalance_freq=config.rebalance_freq,
        txn_cost_bps=config.txn_cost_bps,
        scenario_method=config.scenario_method,
        n_scenarios=config.n_scenarios,
        block_length=config.block_length,
        student_t_df=config.student_t_df,
        seed=config.seed,
    )
    bt_mean_cvar_mode: Literal["target_return", "max_starr"] = (
        "max_starr" if config.objective_choice == "max_ratio" else "target_return"
    )
    backtest_res = backtester.run(
        market_data.returns,
        target_annual_return=config.target_annual_return,
        mean_cvar_mode=bt_mean_cvar_mode,
        mv_mode=mv_mode,
        w_min=constraint.w_min,
        w_max=constraint.w_max,
        gross_leverage=constraint.gross_leverage,
        turnover_penalty=config.turnover_penalty,
        l2_reg=config.l2_reg,
    )

    sensitivity = run_scenario_sensitivity(
        market_data.returns,
        alpha=config.alpha,
        risk_free_rate=market_data.risk_free_rate,
        mode=cvar_mode,
        target_annual_return=config.target_annual_return if cvar_mode == "target_return" else None,
        w_min=constraint.w_min,
        w_max=constraint.w_max,
        gross_leverage=constraint.gross_leverage,
        n_scenarios=config.n_scenarios,
        block_length=config.block_length,
        student_t_df=config.student_t_df,
        seed=config.seed,
    )

    counterexample = build_var_violation_counterexample(alpha=config.alpha)
    universe_subadd = build_universe_subadditivity_check(
        market_data.returns,
        alpha=config.alpha,
        seed=config.seed,
    )

    return TerminalResults(
        config=config,
        market_data=market_data,
        scenario_set=scenario_set,
        cvar_result=cvar_res,
        mv_result=mv_res,
        cvar_portfolio_returns=cvar_port_rets,
        mv_portfolio_returns=mv_port_rets,
        cvar_metrics=cvar_metrics,
        mv_metrics=mv_metrics,
        frontier=frontier,
        cvar_attribution=cvar_attr,
        mv_attribution=mv_attr,
        head_to_head_table=head_to_head,
        weights_comparison_table=weights_table,
        backtest=backtest_res,
        scenario_sensitivity=sensitivity,
        counterexample_subadditivity=counterexample,
        universe_subadditivity=universe_subadd,
    )
