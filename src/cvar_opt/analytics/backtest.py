"""Strictly causal rolling walk-forward out-of-sample backtester with weight drift and transaction costs."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

import numpy as np
import pandas as pd

from cvar_opt.analytics.risk_metrics import (
    RiskMetrics,
    compute_drawdown_series,
    compute_max_drawdown,
    compute_risk_metrics,
    empirical_cvar,
)
from cvar_opt.config import (
    CRASH_WINDOWS,
    DEFAULT_ALPHA,
    DEFAULT_LOOKBACK_DAYS,
    DEFAULT_RISK_FREE_RATE,
    DEFAULT_TXN_COST_BPS,
    TRADING_DAYS_PER_YEAR,
)
from cvar_opt.data.scenarios import ScenarioMethod, generate_scenarios
from cvar_opt.optimization._common import GroupCapSpec
from cvar_opt.optimization.cvar import CVaROptimizer
from cvar_opt.optimization.mean_variance import MeanVarianceMode, MeanVarianceOptimizer

RebalanceFreq = Literal["monthly", "quarterly"]
STRATEGIES: tuple[str, ...] = (
    "Min-CVaR",
    "Mean-CVaR",
    "Mean-Variance",
    "Equal Weight (1/N)",
)


@dataclass
class StrategyBacktest:
    """Out-of-sample return, wealth, turnover, and allocation history for one strategy."""

    name: str
    gross_returns: pd.Series
    net_returns: pd.Series
    wealth_index: pd.Series
    drawdown: pd.Series
    weights_history: pd.DataFrame
    rebalance_weights: pd.DataFrame
    turnover_series: pd.Series
    cost_series: pd.Series
    metrics: RiskMetrics
    total_turnover: float
    total_cost_drag: float
    worst_30d_return: float
    worst_30d_end_date: pd.Timestamp | None


@dataclass
class BacktestResult:
    """Multi-strategy walk-forward out-of-sample backtest output and crash stress table."""

    strategies: dict[str, StrategyBacktest]
    wealth_df: pd.DataFrame
    drawdown_df: pd.DataFrame
    net_returns_df: pd.DataFrame
    summary_table: pd.DataFrame
    crash_stress_table: pd.DataFrame
    rebalance_dates: pd.DatetimeIndex
    lookback_days: int
    rebalance_freq: RebalanceFreq
    txn_cost_bps: float
    alpha: float
    scenario_method: ScenarioMethod


class WalkForwardBacktester:
    """Leakage-free rolling walk-forward out-of-sample portfolio backtester."""

    def __init__(
        self,
        alpha: float = DEFAULT_ALPHA,
        risk_free_rate: float = DEFAULT_RISK_FREE_RATE,
        periods_per_year: int = TRADING_DAYS_PER_YEAR,
        lookback_days: int = DEFAULT_LOOKBACK_DAYS,
        rebalance_freq: RebalanceFreq = "quarterly",
        txn_cost_bps: float = DEFAULT_TXN_COST_BPS,
        scenario_method: ScenarioMethod = "empirical",
        n_scenarios: int = 2000,
        block_length: int = 10,
        student_t_df: float = 5.0,
        seed: int = 42,
    ) -> None:
        if lookback_days < 20:
            raise ValueError(f"lookback_days must be >= 20; got {lookback_days}.")
        if rebalance_freq not in {"monthly", "quarterly"}:
            raise ValueError("rebalance_freq must be 'monthly' or 'quarterly'.")
        if txn_cost_bps < 0.0:
            raise ValueError("txn_cost_bps cannot be negative.")

        self.alpha = float(alpha)
        self.risk_free_rate = float(risk_free_rate)
        self.periods_per_year = int(periods_per_year)
        self.lookback_days = int(lookback_days)
        self.rebalance_freq: RebalanceFreq = rebalance_freq
        self.txn_cost_bps = float(txn_cost_bps)
        self.scenario_method: ScenarioMethod = scenario_method
        self.n_scenarios = int(n_scenarios)
        self.block_length = int(block_length)
        self.student_t_df = float(student_t_df)
        self.seed = int(seed)

    def _get_rebalance_indices(self, dates: pd.DatetimeIndex) -> list[int]:
        """Determine strictly calendar-based rebalance indices from ``lookback_days`` onward."""
        if len(dates) <= self.lookback_days:
            raise ValueError(
                f"Need more than lookback_days ({self.lookback_days}) rows; got {len(dates)}."
            )
        freq_code = "M" if self.rebalance_freq == "monthly" else "Q"
        periods = dates.to_period(freq_code)

        rebal_indices = [self.lookback_days]
        for idx in range(self.lookback_days + 1, len(dates)):
            if periods[idx] != periods[idx - 1]:
                rebal_indices.append(idx)
        return rebal_indices

    def run(
        self,
        returns: pd.DataFrame,
        target_annual_return: float = 0.10,
        mean_cvar_mode: Literal["target_return", "max_starr"] = "target_return",
        mv_mode: MeanVarianceMode = "min_vol",
        w_min: float | Sequence[float] | np.ndarray = 0.0,
        w_max: float | Sequence[float] | np.ndarray = 1.0,
        gross_leverage: float | None = None,
        group_caps: GroupCapSpec | None = None,
        turnover_penalty: float = 0.0,
        l2_reg: float = 0.0,
    ) -> BacktestResult:
        """Run rolling walk-forward backtest across Min-CVaR, Mean-CVaR, Mean-Variance, and 1/N."""
        if not isinstance(returns, pd.DataFrame):
            raise TypeError("returns must be a pandas DataFrame with a DatetimeIndex.")
        if returns.empty:
            raise ValueError("returns DataFrame is empty.")

        clean_rets = returns.sort_index().astype(float)
        if not isinstance(clean_rets.index, pd.DatetimeIndex):
            clean_rets.index = pd.to_datetime(clean_rets.index)

        dates = clean_rets.index
        asset_names = [str(c) for c in clean_rets.columns]
        n_assets = len(asset_names)
        ret_values = clean_rets.to_numpy(dtype=float)

        rebal_indices = self._get_rebalance_indices(dates)
        rebal_set = set(rebal_indices)
        rebal_step_map = {idx: step for step, idx in enumerate(rebal_indices)}

        oos_slice = slice(self.lookback_days, len(dates))
        oos_dates = dates[oos_slice]
        n_oos = len(oos_dates)

        cvar_opt = CVaROptimizer(
            alpha=self.alpha,
            risk_free_rate=self.risk_free_rate,
            periods_per_year=self.periods_per_year,
        )
        mv_opt = MeanVarianceOptimizer(
            alpha=self.alpha,
            risk_free_rate=self.risk_free_rate,
            periods_per_year=self.periods_per_year,
            cov_method="ledoit_wolf",
        )

        equal_w = np.full(n_assets, 1.0 / n_assets, dtype=float)
        cost_rate = self.txn_cost_bps / 10_000.0

        # Allocate per-strategy state arrays
        current_w: dict[str, np.ndarray | None] = {s: None for s in STRATEGIES}
        gross_arr: dict[str, np.ndarray] = {s: np.zeros(n_oos, dtype=float) for s in STRATEGIES}
        net_arr: dict[str, np.ndarray] = {s: np.zeros(n_oos, dtype=float) for s in STRATEGIES}
        turn_arr: dict[str, np.ndarray] = {s: np.zeros(n_oos, dtype=float) for s in STRATEGIES}
        cost_arr: dict[str, np.ndarray] = {s: np.zeros(n_oos, dtype=float) for s in STRATEGIES}
        w_hist_arr: dict[str, np.ndarray] = {
            s: np.zeros((n_oos, n_assets), dtype=float) for s in STRATEGIES
        }
        rebal_w_records: dict[str, list[np.ndarray]] = {s: [] for s in STRATEGIES}

        for t in range(self.lookback_days, len(dates)):
            oos_idx = t - self.lookback_days
            day_ret = ret_values[t]

            if t in rebal_set:
                step_num = rebal_step_map[t]
                # Strictly causal estimation window [t - lookback_days, t - 1]
                train_window = ret_values[t - self.lookback_days : t]
                scen_set = generate_scenarios(
                    train_window,
                    method=self.scenario_method,
                    n_scenarios=self.n_scenarios,
                    block_length=self.block_length,
                    df=self.student_t_df,
                    seed=self.seed + step_num,
                    asset_names=asset_names,
                )
                scen_mat = scen_set.scenarios
                mu_est = scen_set.mean_returns
                cov_est = scen_set.cov_matrix

                w_min_cvar = cvar_opt.solve(
                    scen_mat,
                    mode="min_cvar",
                    expected_returns=mu_est,
                    w_min=w_min,
                    w_max=w_max,
                    gross_leverage=gross_leverage,
                    group_caps=group_caps,
                    w_prev=current_w["Min-CVaR"],
                    turnover_penalty=turnover_penalty,
                    l2_reg=l2_reg,
                    asset_names=asset_names,
                ).weights

                if mean_cvar_mode == "max_starr":
                    w_mean_cvar = cvar_opt.solve(
                        scen_mat,
                        mode="max_starr",
                        expected_returns=mu_est,
                        w_min=w_min,
                        w_max=w_max,
                        gross_leverage=gross_leverage,
                        group_caps=group_caps,
                        w_prev=current_w["Mean-CVaR"],
                        turnover_penalty=turnover_penalty,
                        l2_reg=l2_reg,
                        asset_names=asset_names,
                    ).weights
                else:
                    w_mean_cvar = cvar_opt.solve(
                        scen_mat,
                        mode="target_return",
                        target_annual_return=target_annual_return,
                        expected_returns=mu_est,
                        w_min=w_min,
                        w_max=w_max,
                        gross_leverage=gross_leverage,
                        group_caps=group_caps,
                        w_prev=current_w["Mean-CVaR"],
                        turnover_penalty=turnover_penalty,
                        l2_reg=l2_reg,
                        asset_names=asset_names,
                        clamp_infeasible_target=True,
                    ).weights

                w_mv = mv_opt.solve(
                    scen_mat,
                    mode=mv_mode,
                    target_annual_return=target_annual_return if mv_mode == "target_return" else None,
                    expected_returns=mu_est,
                    cov_matrix=cov_est,
                    w_min=w_min,
                    w_max=w_max,
                    gross_leverage=gross_leverage,
                    group_caps=group_caps,
                    w_prev=current_w["Mean-Variance"],
                    turnover_penalty=turnover_penalty,
                    l2_reg=l2_reg,
                    asset_names=asset_names,
                    clamp_infeasible_target=True,
                ).weights

                targets_by_strategy = {
                    "Min-CVaR": w_min_cvar,
                    "Mean-CVaR": w_mean_cvar,
                    "Mean-Variance": w_mv,
                    "Equal Weight (1/N)": equal_w.copy(),
                }

                for strat_name, target_w in targets_by_strategy.items():
                    prev_w = current_w[strat_name]
                    if prev_w is None:
                        turnover = 0.0
                    else:
                        turnover = 0.5 * float(np.sum(np.abs(target_w - prev_w)))
                    cost = turnover * cost_rate
                    turn_arr[strat_name][oos_idx] = turnover
                    cost_arr[strat_name][oos_idx] = cost
                    current_w[strat_name] = target_w
                    rebal_w_records[strat_name].append(target_w)

            for strat_name in STRATEGIES:
                held_w = current_w[strat_name]
                assert held_w is not None
                w_hist_arr[strat_name][oos_idx] = held_w

                gross_r = float(held_w @ day_ret)
                c = cost_arr[strat_name][oos_idx]
                net_r = (1.0 - c) * (1.0 + gross_r) - 1.0
                gross_arr[strat_name][oos_idx] = gross_r
                net_arr[strat_name][oos_idx] = net_r

                denom = 1.0 + gross_r
                if denom > 1e-12:
                    current_w[strat_name] = (held_w * (1.0 + day_ret)) / denom

        rebal_dates = dates[rebal_indices]
        strategies_out: dict[str, StrategyBacktest] = {}
        wealth_cols: dict[str, pd.Series] = {}
        dd_cols: dict[str, pd.Series] = {}
        net_cols: dict[str, pd.Series] = {}
        summary_rows: list[dict[str, float | str]] = []

        for strat_name in STRATEGIES:
            gross_s = pd.Series(gross_arr[strat_name], index=oos_dates, name=strat_name)
            net_s = pd.Series(net_arr[strat_name], index=oos_dates, name=strat_name)
            wealth_s = 100.0 * (1.0 + net_s).cumprod()
            wealth_s.name = strat_name
            dd_s = compute_drawdown_series(net_s)
            assert isinstance(dd_s, pd.Series)
            dd_s.name = strat_name

            turn_s = pd.Series(turn_arr[strat_name], index=oos_dates, name="Turnover")
            cost_s = pd.Series(cost_arr[strat_name], index=oos_dates, name="Transaction_Cost")
            w_hist_df = pd.DataFrame(w_hist_arr[strat_name], index=oos_dates, columns=asset_names)
            rebal_w_df = pd.DataFrame(
                np.vstack(rebal_w_records[strat_name]),
                index=rebal_dates,
                columns=asset_names,
            )

            metrics = compute_risk_metrics(
                net_s,
                alpha=self.alpha,
                risk_free_rate=self.risk_free_rate,
                periods_per_year=self.periods_per_year,
            )
            total_turn = float(turn_s.sum())
            gross_cum = float((1.0 + gross_s).prod() - 1.0)
            net_cum = float((1.0 + net_s).prod() - 1.0)
            cost_drag = gross_cum - net_cum

            if n_oos >= 30:
                roll_30 = (1.0 + net_s).rolling(30).apply(np.prod, raw=True) - 1.0
                worst_30d_ret = float(roll_30.min())
                worst_30d_date = pd.Timestamp(roll_30.idxmin())
            else:
                worst_30d_ret = float(net_s.min())
                worst_30d_date = pd.Timestamp(net_s.idxmin())

            strategies_out[strat_name] = StrategyBacktest(
                name=strat_name,
                gross_returns=gross_s,
                net_returns=net_s,
                wealth_index=wealth_s,
                drawdown=dd_s,
                weights_history=w_hist_df,
                rebalance_weights=rebal_w_df,
                turnover_series=turn_s,
                cost_series=cost_s,
                metrics=metrics,
                total_turnover=total_turn,
                total_cost_drag=cost_drag,
                worst_30d_return=worst_30d_ret,
                worst_30d_end_date=worst_30d_date,
            )
            wealth_cols[strat_name] = wealth_s
            dd_cols[strat_name] = dd_s
            net_cols[strat_name] = net_s

            summary_rows.append(
                {
                    "Strategy": strat_name,
                    "CAGR": metrics.cagr,
                    "Ann_Return": metrics.annualized_return,
                    "Ann_Vol": metrics.annualized_volatility,
                    "Sharpe": metrics.sharpe_ratio,
                    "Sortino": metrics.sortino_ratio,
                    "Daily_VaR": metrics.daily_var,
                    "Daily_CVaR": metrics.daily_cvar,
                    "STARR": metrics.starr_ratio,
                    "Max_Drawdown": metrics.max_drawdown,
                    "Calmar": metrics.calmar_ratio,
                    "Total_Turnover": total_turn,
                    "Txn_Cost_Drag": cost_drag,
                }
            )

        summary_table = pd.DataFrame(summary_rows).set_index("Strategy")
        crash_stress_table = self._compute_crash_stress_table(strategies_out)

        return BacktestResult(
            strategies=strategies_out,
            wealth_df=pd.DataFrame(wealth_cols),
            drawdown_df=pd.DataFrame(dd_cols),
            net_returns_df=pd.DataFrame(net_cols),
            summary_table=summary_table,
            crash_stress_table=crash_stress_table,
            rebalance_dates=rebal_dates,
            lookback_days=self.lookback_days,
            rebalance_freq=self.rebalance_freq,
            txn_cost_bps=self.txn_cost_bps,
            alpha=self.alpha,
            scenario_method=self.scenario_method,
        )

    def _compute_crash_stress_table(
        self,
        strategies: dict[str, StrategyBacktest],
    ) -> pd.DataFrame:
        """Compute crash-regime stress metrics for COVID-2020, 2022 Rate-Hike, and Worst 30D."""
        rows: list[dict[str, object]] = []
        for regime_name, (start_str, end_str) in CRASH_WINDOWS.items():
            for strat_name, strat in strategies.items():
                window_ret = strat.net_returns.loc[start_str:end_str]
                if len(window_ret) < 5:
                    continue
                cum_ret = float((1.0 + window_ret).prod() - 1.0)
                mdd = compute_max_drawdown(window_ret)
                vol = float(window_ret.std(ddof=1) * np.sqrt(self.periods_per_year))
                d_cvar = empirical_cvar(window_ret, alpha=self.alpha)
                rows.append(
                    {
                        "Regime": regime_name,
                        "Strategy": strat_name,
                        "Trading_Days": int(len(window_ret)),
                        "Cumulative_Return": cum_ret,
                        "Max_Drawdown": mdd,
                        "Ann_Volatility": vol,
                        "Daily_CVaR": d_cvar,
                    }
                )

        # Append Worst 30-Day Rolling Window per strategy
        for strat_name, strat in strategies.items():
            end_dt = strat.worst_30d_end_date
            end_label = end_dt.strftime("%Y-%m-%d") if end_dt is not None else "N/A"
            rows.append(
                {
                    "Regime": "Worst 30-Day Rolling Window",
                    "Strategy": strat_name,
                    "Trading_Days": 30,
                    "Cumulative_Return": strat.worst_30d_return,
                    "Max_Drawdown": strat.worst_30d_return,
                    "Ann_Volatility": np.nan,
                    "Daily_CVaR": np.nan,
                    "Window_End": end_label,
                }
            )

        if not rows:
            return pd.DataFrame()
        df = pd.DataFrame(rows)
        if "Window_End" not in df.columns:
            df["Window_End"] = ""
        else:
            df["Window_End"] = df["Window_End"].fillna("")
        return df
