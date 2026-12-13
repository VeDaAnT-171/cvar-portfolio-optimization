"""Integration smoke tests for the end-to-end terminal orchestration pipeline."""

from __future__ import annotations

import ast
from pathlib import Path

import pytest

from cvar_opt.pipeline import TerminalConfig, run_terminal_pipeline


@pytest.mark.parametrize("universe_key", ["us_multi_asset", "india_multi_asset"])
@pytest.mark.parametrize("objective_choice", ["target_return", "min_risk", "max_ratio"])
def test_terminal_pipeline_runs_end_to_end_on_snapshots(
    universe_key: str,
    objective_choice: str,
) -> None:
    """Verify full optimization, frontier, attribution, backtest, and stress pipeline."""
    cfg = TerminalConfig(
        universe_key=universe_key,
        data_source="snapshot",
        alpha=0.05,
        scenario_method="empirical",
        constraint_key="long_only_capped",
        objective_choice=objective_choice,  # type: ignore[arg-type]
        target_annual_return=0.09,
        lookback_days=252,
        rebalance_freq="quarterly",
        txn_cost_bps=15.0,
    )
    res = run_terminal_pipeline(cfg)

    assert len(res.frontier.cvar_frontier) == 25
    assert len(res.frontier.mv_frontier) == 25
    assert abs(float(res.cvar_attribution["CVaR_Risk_Share"].sum()) - 1.0) < 1e-6
    assert abs(float(res.cvar_attribution["Variance_Risk_Share"].sum()) - 1.0) < 1e-6
    assert res.cvar_result.cvar_consistency_error < 1e-5
    assert res.backtest.wealth_df.shape[1] == 4
    assert not res.backtest.crash_stress_table.empty
    assert res.counterexample_subadditivity.var_violates_subadditivity
    assert res.counterexample_subadditivity.cvar_obeys_subadditivity
    assert res.universe_subadditivity.cvar_obeys_subadditivity


def test_dashboard_is_decoupled_from_cvxpy() -> None:
    """Ensure app/dashboard.py contains zero CVXPY imports or inline solver logic."""
    dash_path = Path(__file__).resolve().parents[1] / "app" / "dashboard.py"
    tree = ast.parse(dash_path.read_text(encoding="utf-8"))
    imported_modules: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                imported_modules.add(alias.name.split(".")[0])
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported_modules.add(node.module.split(".")[0])

    assert "cvxpy" not in imported_modules
    assert "scipy" not in imported_modules
    assert "sklearn" not in imported_modules
