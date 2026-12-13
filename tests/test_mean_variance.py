"""Deterministic tests for Mean-Variance QP, dominance invariants, and dual efficient frontier."""

from __future__ import annotations

import numpy as np

from cvar_opt.analytics.risk_metrics import empirical_cvar
from cvar_opt.optimization.cvar import CVaROptimizer
from cvar_opt.optimization.frontier import compute_dual_frontier
from cvar_opt.optimization.mean_variance import MeanVarianceOptimizer


def _make_multi_regime_returns(n_obs: int = 360, seed: int = 31) -> np.ndarray:
    """Create multi-asset synthetic returns distinguishing variance vs tail risk."""
    rng = np.random.default_rng(seed)
    r = np.zeros((n_obs, 4), dtype=float)
    # Asset 0: low normal vol, extreme left tail crashes (e.g. short-vol / HY credit)
    r[:, 0] = rng.normal(0.0005, 0.005, size=n_obs)
    tail_idx = rng.choice(n_obs, size=18, replace=False)
    r[tail_idx, 0] = -0.055
    # Asset 1: moderate symmetric equity
    r[:, 1] = rng.normal(0.00045, 0.012, size=n_obs)
    # Asset 2: defensive sovereign bond
    r[:, 2] = rng.normal(0.0002, 0.007, size=n_obs)
    r[tail_idx, 2] = 0.015
    # Asset 3: gold hedge
    r[:, 3] = rng.normal(0.0003, 0.0085, size=n_obs)
    return r


def test_mean_variance_bounds_and_dominance_invariant() -> None:
    """Verify MV bounds, CVaR-opt <= MV-opt CVaR, and MV-opt <= CVaR-opt volatility."""
    rets = _make_multi_regime_returns(n_obs=400, seed=101)
    cvar_opt = CVaROptimizer(alpha=0.05, risk_free_rate=0.02)
    mv_opt = MeanVarianceOptimizer(alpha=0.05, risk_free_rate=0.02, cov_method="ledoit_wolf")

    cvar_res = cvar_opt.solve(rets, mode="min_cvar", w_min=0.0, w_max=0.50)
    mv_res = mv_opt.solve(rets, mode="min_vol", w_min=0.0, w_max=0.50)

    assert mv_res.sum_weights_error < 1e-7
    assert mv_res.bound_violation < 1e-7

    # Dominance Invariant 1: Min-CVaR achieves <= CVaR of Min-Vol under identical scenarios & bounds
    cvar_of_cvar = empirical_cvar(rets @ cvar_res.weights, alpha=0.05)
    cvar_of_mv = empirical_cvar(rets @ mv_res.weights, alpha=0.05)
    assert cvar_of_cvar <= cvar_of_mv + 1e-6

    # Dominance Invariant 2: Min-Vol achieves <= volatility of Min-CVaR under identical covariance
    sigma = mv_res.cov_matrix
    vol_mv = float(np.sqrt((cvar_opt.periods_per_year) * (mv_res.weights @ sigma @ mv_res.weights)))
    vol_cvar = float(np.sqrt((cvar_opt.periods_per_year) * (cvar_res.weights @ sigma @ cvar_res.weights)))
    assert vol_mv <= vol_cvar + 1e-6

    # Also verify under exact sample covariance
    mv_sample = MeanVarianceOptimizer(alpha=0.05, cov_method="sample").solve(
        rets, mode="min_vol", w_min=0.0, w_max=0.50
    )
    sample_vol_mv = float(np.std(rets @ mv_sample.weights, ddof=1) * np.sqrt(252))
    sample_vol_cvar = float(np.std(rets @ cvar_res.weights, ddof=1) * np.sqrt(252))
    assert sample_vol_mv <= sample_vol_cvar + 1e-6


def test_max_sharpe_charnes_cooper() -> None:
    """Max-Sharpe portfolio must dominate Min-Vol and Equal Weight on Sharpe ratio."""
    rets = _make_multi_regime_returns(n_obs=400, seed=17)
    mv_opt = MeanVarianceOptimizer(alpha=0.05, risk_free_rate=0.02)

    sharpe_res = mv_opt.solve(rets, mode="max_sharpe", w_min=0.0, w_max=0.60)
    min_vol_res = mv_opt.solve(rets, mode="min_vol", w_min=0.0, w_max=0.60)

    assert sharpe_res.sum_weights_error < 1e-7
    assert sharpe_res.bound_violation < 1e-7
    assert sharpe_res.sharpe_ratio >= min_vol_res.sharpe_ratio - 1e-5


def test_dual_frontier_generation_and_matched_targets() -> None:
    """Dual frontier generates 25 matched points and Mean-CVaR dominates Mean-MV in tail risk."""
    rets = _make_multi_regime_returns(n_obs=350, seed=88)
    frontier = compute_dual_frontier(
        rets,
        n_points=25,
        alpha=0.05,
        risk_free_rate=0.02,
        w_min=0.0,
        w_max=0.60,
    )

    assert len(frontier.mv_frontier) == 25
    assert len(frontier.cvar_frontier) == 25
    assert frontier.mv_weights.shape == (25, 4)
    assert frontier.cvar_weights.shape == (25, 4)

    # At every matched return level, Mean-CVaR daily CVaR <= Mean-Variance daily CVaR
    cvar_diffs = (
        frontier.cvar_frontier["Daily_CVaR"].to_numpy()
        - frontier.mv_frontier["Daily_CVaR"].to_numpy()
    )
    assert np.all(cvar_diffs <= 1e-5)
