"""Deterministic unit tests for Euler Component CVaR and Variance Risk Attribution."""

from __future__ import annotations

import numpy as np
import pytest

from cvar_opt.analytics.attribution import (
    compute_cvar_attribution,
    compute_full_risk_attribution,
    compute_variance_attribution,
)
from cvar_opt.analytics.risk_metrics import empirical_cvar


@pytest.mark.parametrize("alpha", [0.05, 0.01, 0.10])
def test_euler_component_cvar_sums_to_portfolio_cvar(alpha: float) -> None:
    """Euler CCVaR must sum to portfolio CVaR within 1e-5 even with fractional alpha*N."""
    rng = np.random.default_rng(2025)
    rets = rng.standard_t(df=4.5, size=(252, 6)) * 0.012
    # Inject a few skewed drops
    rets[::25, 0] -= 0.05

    weights = np.array([0.25, 0.20, 0.15, 0.20, 0.15, 0.05])
    attr = compute_cvar_attribution(weights, rets, alpha=alpha)
    port_cvar = empirical_cvar(rets @ weights, alpha=alpha)

    assert abs(np.sum(attr.component_cvar) - port_cvar) < 1e-5
    assert abs(attr.portfolio_cvar - port_cvar) < 1e-10
    assert abs(np.sum(attr.pct_contribution) - 1.0) < 1e-7


def test_euler_cvar_handles_exact_var_ties_and_long_short_weights() -> None:
    """Tie-averaging guarantees permutation invariance and exact Euler additivity."""
    # Construct scenario matrix with repeated identical boundary losses
    rets = np.array(
        [
            [-0.08, -0.02, 0.01],
            [-0.04, -0.01, 0.005],
            [-0.04, -0.03, 0.015],  # ties with row 1 for w=[0.5, 0.5, 0] -> loss 0.025 vs 0.035? Let's craft exact tie!
            [-0.02, -0.02, 0.01],
            [-0.02, -0.02, 0.01],
            [-0.02, -0.02, 0.01],
            [0.01, 0.01, 0.002],
            [0.02, 0.015, 0.003],
            [0.03, 0.02, 0.001],
            [0.01, 0.02, 0.002],
        ],
        dtype=float,
    )
    # Long-short 130/30 weights summing to 1.0
    weights = np.array([0.70, 0.60, -0.30])
    attr_orig = compute_cvar_attribution(weights, rets, alpha=0.25)

    # Permute rows and confirm exact invariance
    perm = np.array([5, 0, 8, 3, 2, 9, 4, 1, 7, 6])
    attr_perm = compute_cvar_attribution(weights, rets[perm], alpha=0.25)

    port_cvar = empirical_cvar(rets @ weights, alpha=0.25)
    assert abs(np.sum(attr_orig.component_cvar) - port_cvar) < 1e-12
    np.testing.assert_allclose(attr_orig.marginal_cvar, attr_perm.marginal_cvar, atol=1e-12)
    np.testing.assert_allclose(attr_orig.component_cvar, attr_perm.component_cvar, atol=1e-12)


def test_variance_pcr_sums_to_one_and_contrasts_tail_share() -> None:
    """Variance PCR sums to 1.0 and full attribution exposes hidden crash concentration."""
    rng = np.random.default_rng(77)
    n = 400
    rets = np.column_stack(
        [
            rng.normal(0.0003, 0.005, n),   # Asset 0: low normal vol
            rng.normal(0.0004, 0.012, n),   # Asset 1: higher normal vol
            rng.normal(0.0002, 0.003, n),   # Asset 2: defensive bond
        ]
    )
    # Inject severe crash days exclusively in Asset 0
    crash_days = rng.choice(n, size=16, replace=False)
    rets[crash_days, 0] = -0.075

    weights = np.array([0.33, 0.34, 0.33])
    cov = np.cov(rets, rowvar=False)

    var_attr = compute_variance_attribution(weights, cov)
    assert abs(np.sum(var_attr.pct_contribution) - 1.0) < 1e-7

    full = compute_full_risk_attribution(weights, rets, cov_matrix=cov, alpha=0.05)
    assert abs(float(full["Variance_Risk_Share"].sum()) - 1.0) < 1e-7
    assert abs(float(full["CVaR_Risk_Share"].sum()) - 1.0) < 1e-7
    # Asset 0 dominates crash tail share relative to its capital weight
    assert full.loc["Asset_0", "CVaR_Risk_Share"] > full.loc["Asset_0", "Capital_Weight"]
