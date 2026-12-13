"""Scenario generation engines: Historical, Stationary Block Bootstrap, and Multivariate Student-t."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any, Literal

import numpy as np
import pandas as pd
from scipy.stats import kurtosis
from sklearn.covariance import LedoitWolf

ScenarioMethod = Literal["empirical", "block_bootstrap", "student_t"]


@dataclass
class ScenarioSet:
    """Generated return scenarios and summary distribution statistics."""

    scenarios: np.ndarray
    method: ScenarioMethod
    asset_names: list[str]
    mean_returns: np.ndarray
    cov_matrix: np.ndarray
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def n_scenarios(self) -> int:
        """Number of return scenarios ``N``."""
        return int(self.scenarios.shape[0])

    @property
    def n_assets(self) -> int:
        """Number of assets ``n``."""
        return int(self.scenarios.shape[1])


def _extract_array_and_names(
    returns: pd.DataFrame | np.ndarray,
    asset_names: Sequence[str] | None = None,
) -> tuple[np.ndarray, list[str]]:
    """Validate return matrix and resolve asset column labels."""
    if isinstance(returns, pd.DataFrame):
        arr = returns.to_numpy(dtype=float)
        names = [str(c) for c in returns.columns] if asset_names is None else list(asset_names)
    else:
        arr = np.asarray(returns, dtype=float)
        if arr.ndim != 2:
            raise ValueError(f"Expected 2D return matrix (T, n_assets), got shape {arr.shape}.")
        names = (
            [f"Asset_{i}" for i in range(arr.shape[1])]
            if asset_names is None
            else list(asset_names)
        )

    if arr.shape[0] < 2 or arr.shape[1] < 2:
        raise ValueError(
            f"Return matrix must have at least 2 observations and 2 assets; got {arr.shape}."
        )
    if not np.all(np.isfinite(arr)):
        raise ValueError("Return matrix contains NaN or infinite values.")
    if len(names) != arr.shape[1]:
        raise ValueError("Length of asset_names must match number of columns in returns.")
    return arr, names


def _estimate_covariance(arr: np.ndarray, use_ledoit_wolf: bool = True) -> np.ndarray:
    """Estimate symmetric positive semi-definite daily covariance matrix."""
    cov = LedoitWolf().fit(arr).covariance_ if use_ledoit_wolf else np.cov(arr, rowvar=False)
    cov = 0.5 * (cov + cov.T)
    return cov


def _psd_factor(matrix: np.ndarray, jitter: float = 1e-12) -> np.ndarray:
    """Compute symmetric PSD square-root factor ``L`` such that ``L @ L.T == matrix``."""
    sym = 0.5 * (matrix + matrix.T)
    eigvals, eigvecs = np.linalg.eigh(sym)
    eigvals_clipped = np.maximum(eigvals, jitter)
    return eigvecs * np.sqrt(eigvals_clipped)


def generate_empirical_scenarios(returns: pd.DataFrame | np.ndarray) -> np.ndarray:
    """Return raw historical daily return scenarios of shape ``(T, n_assets)``."""
    arr, _ = _extract_array_and_names(returns)
    return arr.copy()


def generate_block_bootstrap_scenarios(
    returns: pd.DataFrame | np.ndarray,
    n_scenarios: int = 2000,
    block_length: int = 10,
    seed: int | None = 42,
) -> np.ndarray:
    """Generate scenarios via Stationary Circular Block Bootstrap (Politis & Romano, 1994).

    At each simulated day, the process restarts at a uniformly random date with
    probability ``p = 1 / block_length`` and otherwise continues sequentially
    (wrapping circularly), preserving volatility clustering and serial crash dynamics.

    Parameters
    ----------
    returns : pd.DataFrame or np.ndarray
        Historical daily returns of shape ``(T, n_assets)``.
    n_scenarios : int, default=2000
        Number of bootstrap scenarios to draw.
    block_length : int, default=10
        Expected block length in trading days.
    seed : int or None, default=42
        Random seed for reproducibility.

    Returns
    -------
    np.ndarray
        Bootstrapped return matrix of shape ``(n_scenarios, n_assets)``.
    """
    if n_scenarios < 1:
        raise ValueError("n_scenarios must be positive.")
    if block_length < 1:
        raise ValueError("block_length must be >= 1.")

    arr, _ = _extract_array_and_names(returns)
    n_obs = arr.shape[0]
    rng = np.random.default_rng(seed)

    restart_prob = 1.0 / float(block_length)
    restarts = rng.random(n_scenarios) < restart_prob
    restarts[0] = True
    random_starts = rng.integers(0, n_obs, size=n_scenarios)

    indices = np.empty(n_scenarios, dtype=np.int64)
    current_idx = 0
    for t in range(n_scenarios):
        current_idx = int(random_starts[t]) if restarts[t] else (current_idx + 1) % n_obs
        indices[t] = current_idx

    return arr[indices].copy()


def generate_student_t_scenarios(
    returns: pd.DataFrame | np.ndarray,
    n_scenarios: int = 2000,
    df: float = 5.0,
    use_ledoit_wolf: bool = True,
    seed: int | None = 42,
) -> np.ndarray:
    """Generate Multivariate Student-t fat-tail return scenarios.

    Matches the sample mean ``mu`` and Ledoit-Wolf shrinkage covariance ``Sigma``
    by setting the Student-t scale matrix to ``((df - 2) / df) * Sigma`` so that
    ``Cov(X) = (df / (df - 2)) * scale == Sigma`` for ``df > 2``, while inducing
    heavy joint tails and tail co-dependence via a shared chi-squared mixer.

    Parameters
    ----------
    returns : pd.DataFrame or np.ndarray
        Historical daily returns of shape ``(T, n_assets)``.
    n_scenarios : int, default=2000
        Number of synthetic scenarios to simulate.
    df : float, default=5.0
        Student-t degrees of freedom (must be > 2.0; smaller values fatten tails).
    use_ledoit_wolf : bool, default=True
        Use Ledoit-Wolf shrinkage covariance instead of raw sample covariance.
    seed : int or None, default=42
        Random seed for reproducibility.

    Returns
    -------
    np.ndarray
        Simulated fat-tailed return matrix of shape ``(n_scenarios, n_assets)``.
    """
    if n_scenarios < 1:
        raise ValueError("n_scenarios must be positive.")
    if df <= 2.0:
        raise ValueError("Degrees of freedom 'df' must be strictly > 2.0 for finite variance.")

    arr, _ = _extract_array_and_names(returns)
    n_assets = arr.shape[1]
    rng = np.random.default_rng(seed)

    mu = np.mean(arr, axis=0)
    sigma = _estimate_covariance(arr, use_ledoit_wolf=use_ledoit_wolf)
    scale_matrix = ((df - 2.0) / df) * sigma
    factor = _psd_factor(scale_matrix)

    z = rng.standard_normal((n_scenarios, n_assets)) @ factor.T
    chi2 = rng.chisquare(df, size=n_scenarios)
    tail_mixer = np.sqrt(df / chi2)[:, np.newaxis]

    return mu[np.newaxis, :] + z * tail_mixer


def generate_gaussian_scenarios(
    returns: pd.DataFrame | np.ndarray,
    n_scenarios: int = 2000,
    use_ledoit_wolf: bool = True,
    seed: int | None = 42,
) -> np.ndarray:
    """Generate Multivariate Normal baseline scenarios matching sample mean & covariance."""
    if n_scenarios < 1:
        raise ValueError("n_scenarios must be positive.")

    arr, _ = _extract_array_and_names(returns)
    n_assets = arr.shape[1]
    rng = np.random.default_rng(seed)

    mu = np.mean(arr, axis=0)
    sigma = _estimate_covariance(arr, use_ledoit_wolf=use_ledoit_wolf)
    factor = _psd_factor(sigma)
    z = rng.standard_normal((n_scenarios, n_assets)) @ factor.T
    return mu[np.newaxis, :] + z


def generate_scenarios(
    returns: pd.DataFrame | np.ndarray,
    method: ScenarioMethod = "empirical",
    n_scenarios: int = 2000,
    block_length: int = 10,
    df: float = 5.0,
    seed: int | None = 42,
    asset_names: Sequence[str] | None = None,
) -> ScenarioSet:
    """Dispatch scenario generation and return a structured :class:`ScenarioSet`.

    Parameters
    ----------
    returns : pd.DataFrame or np.ndarray
        Historical daily return matrix ``(T, n_assets)``.
    method : {"empirical", "block_bootstrap", "student_t"}, default="empirical"
        Scenario generation engine.
    n_scenarios : int, default=2000
        Target scenario count for synthetic engines (ignored by ``"empirical"``).
    block_length : int, default=10
        Expected block length in days for ``"block_bootstrap"``.
    df : float, default=5.0
        Degrees of freedom for ``"student_t"``.
    seed : int or None, default=42
        RNG seed for reproducible bootstrap / Monte Carlo simulations.
    asset_names : Sequence[str], optional
        Override column names when ``returns`` is a NumPy array.

    Returns
    -------
    ScenarioSet
        Generated scenarios alongside mean vector, Ledoit-Wolf covariance, and metadata.
    """
    arr, names = _extract_array_and_names(returns, asset_names=asset_names)

    if method == "empirical":
        scen = generate_empirical_scenarios(arr)
    elif method == "block_bootstrap":
        scen = generate_block_bootstrap_scenarios(
            arr, n_scenarios=n_scenarios, block_length=block_length, seed=seed
        )
    elif method == "student_t":
        scen = generate_student_t_scenarios(
            arr, n_scenarios=n_scenarios, df=df, use_ledoit_wolf=True, seed=seed
        )
    else:
        raise ValueError(
            f"Unknown scenario method '{method}'. "
            "Expected 'empirical', 'block_bootstrap', or 'student_t'."
        )

    mean_vec = np.mean(arr, axis=0)
    cov_mat = _estimate_covariance(arr, use_ledoit_wolf=True)
    col_kurts = [
        float(kurtosis(scen[:, j], fisher=True, bias=False))
        if scen.shape[0] > 3 and float(np.std(scen[:, j])) > 1e-12
        else 0.0
        for j in range(scen.shape[1])
    ]
    avg_kurtosis = float(np.mean(col_kurts))

    return ScenarioSet(
        scenarios=scen,
        method=method,
        asset_names=names,
        mean_returns=mean_vec,
        cov_matrix=cov_mat,
        metadata={
            "n_historical_obs": int(arr.shape[0]),
            "n_scenarios": int(scen.shape[0]),
            "block_length": block_length if method == "block_bootstrap" else None,
            "df": df if method == "student_t" else None,
            "seed": seed,
            "mean_excess_kurtosis": avg_kurtosis,
        },
    )
