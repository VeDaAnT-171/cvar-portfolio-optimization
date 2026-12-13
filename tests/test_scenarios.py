"""Deterministic tests for empirical, stationary block bootstrap, and Student-t scenario engines."""

from __future__ import annotations

import numpy as np
from scipy.stats import kurtosis

from cvar_opt.data.scenarios import (
    generate_block_bootstrap_scenarios,
    generate_empirical_scenarios,
    generate_gaussian_scenarios,
    generate_scenarios,
    generate_student_t_scenarios,
)


def _make_clustered_returns(n_obs: int = 500, n_assets: int = 4, seed: int = 42) -> np.ndarray:
    """Generate returns with strong regime-switching volatility clustering."""
    rng = np.random.default_rng(seed)
    rets = np.zeros((n_obs, n_assets), dtype=float)
    for t in range(n_obs):
        regime_vol = 0.032 if (t // 50) % 2 == 1 else 0.005
        rets[t] = 0.0003 + regime_vol * rng.normal(0.0, 1.0, size=n_assets)
    return rets


def test_student_t_exhibits_higher_excess_kurtosis_than_gaussian() -> None:
    """Multivariate Student-t (df=5) must exhibit markedly fatter tails than Gaussian."""
    hist = _make_clustered_returns(n_obs=600, n_assets=4, seed=10)
    t_scen = generate_student_t_scenarios(hist, n_scenarios=4000, df=5.0, seed=77)
    g_scen = generate_gaussian_scenarios(hist, n_scenarios=4000, seed=77)

    assert t_scen.shape == (4000, 4)
    assert g_scen.shape == (4000, 4)

    t_kurt = kurtosis(t_scen, axis=0, fisher=True, bias=False)
    g_kurt = kurtosis(g_scen, axis=0, fisher=True, bias=False)

    assert float(np.mean(t_kurt)) > float(np.mean(g_kurt)) + 1.5
    assert np.all(t_kurt > 1.0)


def test_block_bootstrap_preserves_shape_reproducibility_and_clustering() -> None:
    """Block bootstrap must preserve volatility clustering (abs return lag-1 autocorr)."""
    hist = _make_clustered_returns(n_obs=800, n_assets=3, seed=21)
    boot_1 = generate_block_bootstrap_scenarios(hist, n_scenarios=2000, block_length=15, seed=9)
    boot_2 = generate_block_bootstrap_scenarios(hist, n_scenarios=2000, block_length=15, seed=9)
    iid_boot = generate_block_bootstrap_scenarios(hist, n_scenarios=2000, block_length=1, seed=9)

    assert boot_1.shape == (2000, 3)
    np.testing.assert_allclose(boot_1, boot_2)

    abs_boot = np.abs(boot_1[:, 0])
    abs_iid = np.abs(iid_boot[:, 0])
    ac_boot = float(np.corrcoef(abs_boot[:-1], abs_boot[1:])[0, 1])
    ac_iid = float(np.corrcoef(abs_iid[:-1], abs_iid[1:])[0, 1])
    assert ac_boot > ac_iid


def test_scenario_dispatcher_all_modes() -> None:
    """Verify generate_scenarios dispatches cleanly for all three scenario engines."""
    hist = _make_clustered_returns(n_obs=250, n_assets=4, seed=5)
    emp = generate_empirical_scenarios(hist)
    assert emp.shape == (250, 4)
    np.testing.assert_allclose(emp, hist)

    for method in ("empirical", "block_bootstrap", "student_t"):
        res = generate_scenarios(hist, method=method, n_scenarios=1000, seed=123)
        assert res.method == method
        assert res.n_assets == 4
        assert np.all(np.isfinite(res.scenarios))
