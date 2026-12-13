"""Deterministic unit tests for Rockafellar-Uryasev CVaR LP optimization and coherence."""

from __future__ import annotations

import numpy as np
import pytest

from cvar_opt.analytics.risk_metrics import empirical_cvar
from cvar_opt.optimization.cvar import CVaROptimizer


def _make_skewed_returns(n_obs: int = 300, n_assets: int = 5, seed: int = 123) -> np.ndarray:
    """Create deterministic synthetic multi-asset returns with asymmetric negative tails."""
    rng = np.random.default_rng(seed)
    base = rng.normal(0.0004, 0.01, size=(n_obs, n_assets))
    # Asset 0: high-yield-like negative jump risk
    crashes = (rng.random(n_obs) < 0.06) * rng.uniform(-0.08, -0.03, size=n_obs)
    base[:, 0] += crashes + 0.0006
    # Asset 1: high-beta equity
    base[:, 1] *= 1.6
    # Asset 2: crisis-decorrelated bond/gold proxy
    base[:, 2] = 0.0002 - 0.35 * crashes + rng.normal(0.0, 0.006, size=n_obs)
    # Asset 3: low-vol cash proxy
    base[:, 3] = 0.00015 + rng.normal(0.0, 0.001, size=n_obs)
    # Asset 4: moderate asset
    base[:, 4] = 0.0003 + rng.normal(0.0, 0.009, size=n_obs)
    return base


@pytest.mark.parametrize("alpha", [0.05, 0.01])
@pytest.mark.parametrize("n_obs", [200, 252])  # integer & fractional alpha*N
def test_rockafellar_uryasev_exactness_and_feasibility(alpha: float, n_obs: int) -> None:
    """LP objective must match empirical CVaR within 1e-5 and obey sum/box constraints."""
    rets = _make_skewed_returns(n_obs=n_obs, n_assets=5, seed=7)
    opt = CVaROptimizer(alpha=alpha, risk_free_rate=0.03)
    res = opt.solve(rets, mode="min_cvar", w_min=0.0, w_max=0.45)

    emp_cvar = empirical_cvar(rets @ res.weights, alpha=alpha)
    assert res.sum_weights_error < 1e-7
    assert res.bound_violation < 1e-7
    assert abs(res.lp_cvar_objective - emp_cvar) < 1e-5
    assert abs(res.cvar_alpha - emp_cvar) < 1e-12
    assert res.cvar_consistency_error < 1e-5


def test_long_short_130_30_and_group_caps() -> None:
    """Verify 130/30 gross leverage and group cap linear constraints are respected."""
    rets = _make_skewed_returns(n_obs=252, n_assets=5, seed=19)
    names = ["HY", "EQ", "GLD", "CASH", "MOD"]
    opt = CVaROptimizer(alpha=0.05)
    res = opt.solve(
        rets,
        mode="min_cvar",
        w_min=-0.30,
        w_max=0.50,
        gross_leverage=1.60,
        group_caps={"RiskAssets": (["HY", "EQ"], 0.40)},
        asset_names=names,
    )

    assert abs(np.sum(res.weights) - 1.0) < 1e-7
    assert np.all(res.weights >= -0.30 - 1e-7)
    assert np.all(res.weights <= 0.50 + 1e-7)
    assert np.sum(np.abs(res.weights)) <= 1.60 + 1e-6
    assert res.weights[0] + res.weights[1] <= 0.40 + 1e-6


def test_target_return_and_turnover_penalty() -> None:
    """Target return constraint and l1 turnover penalty behave monotonically."""
    rets = _make_skewed_returns(n_obs=300, n_assets=5, seed=42)
    opt = CVaROptimizer(alpha=0.05)

    target_ann = 0.09
    res_target = opt.solve(rets, mode="target_return", target_annual_return=target_ann, w_max=0.60)
    assert res_target.expected_return >= target_ann - 1e-6

    w_prev = np.array([0.2, 0.2, 0.2, 0.2, 0.2])
    res_no_tc = opt.solve(rets, mode="min_cvar", w_max=0.60)
    res_with_tc = opt.solve(
        rets,
        mode="min_cvar",
        w_max=0.60,
        w_prev=w_prev,
        turnover_penalty=0.05,
    )
    dist_no_tc = np.sum(np.abs(res_no_tc.weights - w_prev))
    dist_with_tc = np.sum(np.abs(res_with_tc.weights - w_prev))
    assert dist_with_tc <= dist_no_tc + 1e-7

    with pytest.raises(ValueError, match="infeasible"):
        opt.solve(rets, mode="target_return", target_annual_return=5.0, w_max=0.50)


def test_cvar_coherence_subadditivity_and_homogeneity() -> None:
    """Verify CVaR satisfies coherence subadditivity and positive homogeneity."""
    rets = _make_skewed_returns(n_obs=400, n_assets=5, seed=99)
    rng = np.random.default_rng(11)

    for _ in range(10):
        w1 = rng.dirichlet(np.ones(5))
        w2 = rng.dirichlet(np.ones(5))
        w_mix = 0.5 * w1 + 0.5 * w2

        cvar_1 = empirical_cvar(rets @ w1, alpha=0.05)
        cvar_2 = empirical_cvar(rets @ w2, alpha=0.05)
        cvar_mix = empirical_cvar(rets @ w_mix, alpha=0.05)
        assert cvar_mix <= 0.5 * cvar_1 + 0.5 * cvar_2 + 1e-6

    w_test = np.array([0.3, 0.2, 0.2, 0.1, 0.2])
    assert abs(empirical_cvar(2.5 * (rets @ w_test), alpha=0.05) - 2.5 * empirical_cvar(rets @ w_test, alpha=0.05)) < 1e-10


def test_max_starr_beats_equal_weight_and_min_cvar_starr() -> None:
    """Charnes-Cooper Max-STARR should achieve at least as high STARR as Min-CVaR and 1/N."""
    rets = _make_skewed_returns(n_obs=350, n_assets=5, seed=55)
    opt = CVaROptimizer(alpha=0.05, risk_free_rate=0.02)

    starr_res = opt.solve(rets, mode="max_starr", w_min=0.0, w_max=0.60)
    min_cvar_res = opt.solve(rets, mode="min_cvar", w_min=0.0, w_max=0.60)

    w_eq = np.full(5, 0.2)
    eq_ret = float(np.mean(rets @ w_eq) * 252)
    eq_cvar_ann = empirical_cvar(rets @ w_eq, alpha=0.05) * np.sqrt(252)
    eq_starr = (eq_ret - 0.02) / eq_cvar_ann

    assert starr_res.sum_weights_error < 1e-7
    assert starr_res.bound_violation < 1e-7
    assert starr_res.starr_ratio >= min_cvar_res.starr_ratio - 1e-5
    assert starr_res.starr_ratio >= eq_starr - 1e-5
