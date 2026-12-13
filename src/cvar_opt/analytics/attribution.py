"""Euler Tail-Risk Decomposition (Component CVaR / Marginal CVaR) and Euler Variance PCR."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd

from cvar_opt.analytics.risk_metrics import empirical_cvar_tail_weights, empirical_var
from cvar_opt.config import DEFAULT_ALPHA, TRADING_DAYS_PER_YEAR


@dataclass
class CVaRAttribution:
    """Euler Component and Marginal CVaR decomposition across portfolio assets."""

    asset_names: list[str]
    weights: np.ndarray
    marginal_cvar: np.ndarray
    component_cvar: np.ndarray
    pct_contribution: np.ndarray
    portfolio_cvar: float
    portfolio_var: float
    alpha: float

    def to_dataframe(self) -> pd.DataFrame:
        """Convert CVaR attribution into an indexed DataFrame."""
        return pd.DataFrame(
            {
                "Weight": self.weights,
                "Marginal_CVaR": self.marginal_cvar,
                "Component_CVaR": self.component_cvar,
                "CVaR_Risk_Share": self.pct_contribution,
            },
            index=self.asset_names,
        )


@dataclass
class VarianceAttribution:
    """Euler Variance / Volatility Percentage Contribution to Risk (PCR)."""

    asset_names: list[str]
    weights: np.ndarray
    marginal_vol: np.ndarray
    component_vol: np.ndarray
    pct_contribution: np.ndarray
    portfolio_vol: float

    def to_dataframe(self) -> pd.DataFrame:
        """Convert Variance PCR attribution into an indexed DataFrame."""
        return pd.DataFrame(
            {
                "Weight": self.weights,
                "Marginal_Vol": self.marginal_vol,
                "Component_Vol": self.component_vol,
                "Variance_Risk_Share": self.pct_contribution,
            },
            index=self.asset_names,
        )


def _prepare_weights_and_matrix(
    weights: np.ndarray | Sequence[float] | pd.Series,
    returns: np.ndarray | pd.DataFrame,
    asset_names: Sequence[str] | None = None,
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """Validate and align weight vector with return scenario matrix."""
    w = np.asarray(weights, dtype=float).ravel()
    if isinstance(returns, pd.DataFrame):
        r_mat = returns.to_numpy(dtype=float)
        names = [str(c) for c in returns.columns] if asset_names is None else list(asset_names)
    else:
        r_mat = np.asarray(returns, dtype=float)
        if r_mat.ndim != 2:
            raise ValueError(f"Expected 2D return matrix, got shape {r_mat.shape}.")
        names = (
            [f"Asset_{i}" for i in range(r_mat.shape[1])]
            if asset_names is None
            else list(asset_names)
        )

    if w.size != r_mat.shape[1]:
        raise ValueError(
            f"Weight length ({w.size}) does not match number of assets ({r_mat.shape[1]})."
        )
    if len(names) != r_mat.shape[1]:
        raise ValueError("Length of asset_names must match number of assets.")
    return w, r_mat, names


def compute_cvar_attribution(
    weights: np.ndarray | Sequence[float] | pd.Series,
    returns: np.ndarray | pd.DataFrame,
    alpha: float = DEFAULT_ALPHA,
    asset_names: Sequence[str] | None = None,
) -> CVaRAttribution:
    """Compute exact Euler Marginal CVaR and Component CVaR decomposition.

    By Euler's theorem for positively homogeneous functions of degree 1:
    ``MCVaR_j = E[-r_j | -w^T r >= VaR_{1-alpha}(w)]`` (with exact subgradient
    tie-averaging at the VaR boundary) and ``CCVaR_j = w_j * MCVaR_j``,
    guaranteeing ``sum_j CCVaR_j == CVaR_{1-alpha}(w)`` exactly.
    """
    w, r_mat, names = _prepare_weights_and_matrix(weights, returns, asset_names)
    port_returns = r_mat @ w
    losses = -port_returns

    tail_weights = empirical_cvar_tail_weights(losses, alpha=alpha)
    port_var = empirical_var(port_returns, alpha=alpha)

    marginal_cvar = -(tail_weights @ r_mat)
    component_cvar = w * marginal_cvar
    port_cvar = float(np.sum(component_cvar))

    if abs(port_cvar) > 1e-12:
        pct_contrib = component_cvar / port_cvar
    else:
        pct_contrib = np.zeros_like(component_cvar)

    return CVaRAttribution(
        asset_names=names,
        weights=w,
        marginal_cvar=marginal_cvar,
        component_cvar=component_cvar,
        pct_contribution=pct_contrib,
        portfolio_cvar=port_cvar,
        portfolio_var=port_var,
        alpha=alpha,
    )


def compute_variance_attribution(
    weights: np.ndarray | Sequence[float] | pd.Series,
    cov_matrix: np.ndarray | pd.DataFrame,
    asset_names: Sequence[str] | None = None,
    annualize: bool = True,
    periods_per_year: int = TRADING_DAYS_PER_YEAR,
) -> VarianceAttribution:
    """Compute Euler Volatility / Variance Risk Contribution (PCR) across assets.

    ``PCR_j = w_j * (Sigma @ w)_j / (w^T Sigma w)`` guarantees ``sum_j PCR_j == 1.0``.
    """
    w = np.asarray(weights, dtype=float).ravel()
    if isinstance(cov_matrix, pd.DataFrame):
        sigma = cov_matrix.to_numpy(dtype=float)
        names = [str(c) for c in cov_matrix.columns] if asset_names is None else list(asset_names)
    else:
        sigma = np.asarray(cov_matrix, dtype=float)
        names = (
            [f"Asset_{i}" for i in range(sigma.shape[0])]
            if asset_names is None
            else list(asset_names)
        )

    if sigma.shape[0] != sigma.shape[1] or sigma.shape[0] != w.size:
        raise ValueError(
            f"Covariance matrix shape {sigma.shape} incompatible with weights of size {w.size}."
        )

    sigma_sym = 0.5 * (sigma + sigma.T)
    if annualize:
        sigma_sym = sigma_sym * periods_per_year

    port_var = float(w @ sigma_sym @ w)
    port_vol = float(np.sqrt(max(port_var, 0.0)))

    if port_vol > 1e-12:
        sigma_w = sigma_sym @ w
        marginal_vol = sigma_w / port_vol
        component_vol = w * marginal_vol
        pct_contrib = (w * sigma_w) / port_var
    else:
        marginal_vol = np.zeros_like(w)
        component_vol = np.zeros_like(w)
        pct_contrib = np.zeros_like(w)

    return VarianceAttribution(
        asset_names=names,
        weights=w,
        marginal_vol=marginal_vol,
        component_vol=component_vol,
        pct_contribution=pct_contrib,
        portfolio_vol=port_vol,
    )


def compute_full_risk_attribution(
    weights: np.ndarray | Sequence[float] | pd.Series,
    returns: np.ndarray | pd.DataFrame,
    cov_matrix: np.ndarray | pd.DataFrame | None = None,
    alpha: float = DEFAULT_ALPHA,
    asset_names: Sequence[str] | None = None,
) -> pd.DataFrame:
    """Combine Capital Weight, Euler Variance PCR, and Euler Component CVaR into one table."""
    w, r_mat, names = _prepare_weights_and_matrix(weights, returns, asset_names)
    cov = np.cov(r_mat, rowvar=False) if cov_matrix is None else cov_matrix

    cvar_attr = compute_cvar_attribution(w, r_mat, alpha=alpha, asset_names=names)
    var_attr = compute_variance_attribution(w, cov, asset_names=names, annualize=True)

    df = pd.DataFrame(
        {
            "Capital_Weight": cvar_attr.weights,
            "Variance_Risk_Share": var_attr.pct_contribution,
            "CVaR_Risk_Share": cvar_attr.pct_contribution,
            "Marginal_CVaR": cvar_attr.marginal_cvar,
            "Component_CVaR": cvar_attr.component_cvar,
            "Component_Vol_Ann": var_attr.component_vol,
        },
        index=names,
    )
    df["Tail_to_Capital_Ratio"] = np.where(
        np.abs(df["Capital_Weight"]) > 1e-6,
        df["CVaR_Risk_Share"] / df["Capital_Weight"],
        0.0,
    )
    return df
