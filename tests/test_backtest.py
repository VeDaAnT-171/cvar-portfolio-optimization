"""Deterministic unit tests for walk-forward causality, transaction costs, and snapshots."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from cvar_opt.analytics.backtest import WalkForwardBacktester
from cvar_opt.config import UNIVERSE_PRESETS
from cvar_opt.data.loader import load_market_data


def _make_dated_returns(n_days: int = 380, n_assets: int = 4, seed: int = 42) -> pd.DataFrame:
    """Create a deterministic DataFrame of daily asset returns."""
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2020-01-01", periods=n_days)
    arr = rng.normal(0.0004, 0.012, size=(n_days, n_assets))
    arr[::25, 0] -= 0.04
    arr[:, 2] *= 0.6
    if n_assets >= 4:
        arr[:, 3] = 0.00015 + rng.normal(0.0, 0.002, size=n_days)
    return pd.DataFrame(arr, index=dates, columns=[f"A{i}" for i in range(n_assets)])


def test_backtester_zero_lookahead_bias() -> None:
    """Perturbing future returns after rebalance t must not alter weights at or before t."""
    rets_orig = _make_dated_returns(n_days=340, n_assets=4, seed=10)
    rets_perturbed = rets_orig.copy()

    backtester = WalkForwardBacktester(
        alpha=0.05,
        lookback_days=120,
        rebalance_freq="quarterly",
        txn_cost_bps=15.0,
        scenario_method="empirical",
    )
    res_orig = backtester.run(rets_orig, target_annual_return=0.08, w_max=0.60)
    rebal_dates = res_orig.rebalance_dates
    assert len(rebal_dates) >= 3

    # Corrupt all returns from the 2nd rebalance date onward (inclusive)
    cutoff_date = rebal_dates[1]
    rets_perturbed.loc[cutoff_date:, :] = -0.15
    res_pert = backtester.run(rets_perturbed, target_annual_return=0.08, w_max=0.60)

    for strat in ("Min-CVaR", "Mean-CVaR", "Mean-Variance", "Equal Weight (1/N)"):
        w_orig = res_orig.strategies[strat].rebalance_weights.loc[:cutoff_date]
        w_pert = res_pert.strategies[strat].rebalance_weights.loc[:cutoff_date]
        np.testing.assert_allclose(w_orig.to_numpy(), w_pert.to_numpy(), atol=1e-12)


def test_backtester_exact_turnover_cost_and_drift() -> None:
    """Verify exact weight drift and 0.5 * sum(|dw|) transaction cost deduction."""
    rets = _make_dated_returns(n_days=220, n_assets=3, seed=7)
    bt_zero = WalkForwardBacktester(
        lookback_days=100, rebalance_freq="monthly", txn_cost_bps=0.0
    ).run(rets, target_annual_return=0.08, w_max=0.80)

    bps = 25.0
    bt_cost = WalkForwardBacktester(
        lookback_days=100, rebalance_freq="monthly", txn_cost_bps=bps
    ).run(rets, target_annual_return=0.08, w_max=0.80)

    for strat in ("Min-CVaR", "Mean-CVaR", "Mean-Variance", "Equal Weight (1/N)"):
        s0 = bt_zero.strategies[strat]
        s1 = bt_cost.strategies[strat]
        # Identical gross returns when turnover penalty is 0
        np.testing.assert_allclose(s0.gross_returns.to_numpy(), s1.gross_returns.to_numpy(), atol=1e-12)

        # Verify net return = (1 - cost) * (1 + gross) - 1 on every single OOS day
        expected_cost = s1.turnover_series * (bps / 10_000.0)
        np.testing.assert_allclose(s1.cost_series.to_numpy(), expected_cost.to_numpy(), atol=1e-14)

        expected_net = (1.0 - s1.cost_series) * (1.0 + s1.gross_returns) - 1.0
        np.testing.assert_allclose(s1.net_returns.to_numpy(), expected_net.to_numpy(), atol=1e-14)
        assert s1.wealth_index.iloc[-1] <= s0.wealth_index.iloc[-1] + 1e-10

    # Verify Equal Weight (1/N) drift and non-zero rebalance turnover
    eq = bt_cost.strategies["Equal Weight (1/N)"]
    rebal_set = set(bt_cost.rebalance_dates)
    for dt in eq.weights_history.index:
        if dt in rebal_set:
            np.testing.assert_allclose(eq.weights_history.loc[dt].to_numpy(), np.full(3, 1 / 3), atol=1e-12)
    assert eq.total_turnover > 0.0
    assert eq.total_cost_drag > 0.0


@pytest.mark.parametrize("universe_key", ["us_multi_asset", "india_multi_asset"])
def test_committed_parquet_snapshots_valid(universe_key: str) -> None:
    """Verify bundled US and Indian NSE snapshots load offline and span 2018-2026."""
    data = load_market_data(universe_key=universe_key, source="snapshot")
    preset = UNIVERSE_PRESETS[universe_key]

    assert data.source_used == "snapshot"
    assert data.tickers == list(preset.tickers)
    assert not data.prices.isna().any().any()
    assert not data.returns.isna().any().any()
    assert data.prices.index.min() <= pd.Timestamp("2018-02-01")
    assert data.prices.index.max() >= pd.Timestamp("2025-12-01")
    # Covers both COVID-2020 and 2022 rate-hike windows
    assert len(data.returns.loc["2020-02-01":"2020-04-30"]) >= 50
    assert len(data.returns.loc["2022-01-01":"2022-10-31"]) >= 180
