"""Reusable dark-theme Plotly chart builders for tail-risk & convex optimization analytics."""

from __future__ import annotations

from typing import Literal

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from cvar_opt.analytics.backtest import BacktestResult
from cvar_opt.analytics.risk_metrics import empirical_cvar, empirical_var
from cvar_opt.optimization.cvar import CVaRResult
from cvar_opt.optimization.frontier import DualFrontierResult
from cvar_opt.optimization.mean_variance import MeanVarianceResult

BG_PRIMARY = "#0B0F19"
BG_SURFACE = "#111827"
GRID_COLOR = "rgba(148, 163, 184, 0.14)"
TEXT_COLOR = "#E2E8F0"
MUTED_TEXT = "#94A3B8"

STRATEGY_COLORS: dict[str, str] = {
    "Min-CVaR": "#00D4FF",
    "Mean-CVaR": "#10B981",
    "Mean-Variance": "#F59E0B",
    "Equal Weight (1/N)": "#A78BFA",
}

ASSET_PALETTE: tuple[str, ...] = (
    "#00D4FF",
    "#10B981",
    "#F59E0B",
    "#A78BFA",
    "#FB7185",
    "#38BDF8",
    "#FBBF24",
    "#34D399",
    "#C084FC",
    "#F472B6",
)


def _apply_terminal_layout(
    fig: go.Figure,
    title: str,
    xaxis_title: str = "",
    yaxis_title: str = "",
    height: int = 460,
) -> go.Figure:
    """Apply consistent high-density dark quantitative terminal styling."""
    fig.update_layout(
        title=dict(text=title, font=dict(size=15, color=TEXT_COLOR), x=0.01, xanchor="left"),
        paper_bgcolor=BG_PRIMARY,
        plot_bgcolor=BG_SURFACE,
        font=dict(family="Inter, Segoe UI, sans-serif", size=12, color=TEXT_COLOR),
        height=height,
        margin=dict(l=55, r=25, t=52, b=48),
        legend=dict(
            bgcolor="rgba(15, 23, 42, 0.78)",
            bordercolor="rgba(148, 163, 184, 0.2)",
            borderwidth=1,
            font=dict(size=11),
        ),
        hovermode="closest",
    )
    fig.update_xaxes(
        title_text=xaxis_title,
        gridcolor=GRID_COLOR,
        zerolinecolor="rgba(148, 163, 184, 0.25)",
        tickfont=dict(color=MUTED_TEXT),
    )
    fig.update_yaxes(
        title_text=yaxis_title,
        gridcolor=GRID_COLOR,
        zerolinecolor="rgba(148, 163, 184, 0.25)",
        tickfont=dict(color=MUTED_TEXT),
    )
    return fig


def plot_dual_frontier(
    frontier: DualFrontierResult,
    x_axis: Literal["volatility", "daily_cvar", "annualized_cvar"] = "volatility",
    active_cvar: CVaRResult | None = None,
    active_mv: MeanVarianceResult | None = None,
) -> go.Figure:
    """Plot Mean-Variance vs. Mean-CVaR efficient frontiers in Vol or CVaR space."""
    if x_axis == "volatility":
        x_col = "Volatility"
        x_label = "Annualised Volatility (%)"
        cvar_x_attr = "annualized_volatility"
        mv_x_attr = "annualized_volatility"
    elif x_axis == "daily_cvar":
        x_col = "Daily_CVaR"
        x_label = f"Daily CVaR ({(1 - frontier.alpha):.0%} Conf., % Loss)"
        cvar_x_attr = "cvar_alpha"
        mv_x_attr = "cvar_alpha"
    else:
        x_col = "Annualized_CVaR"
        x_label = f"Annualised CVaR ({(1 - frontier.alpha):.0%} Conf., √252 Scaled %)"
        cvar_x_attr = "annualized_cvar"
        mv_x_attr = "annualized_cvar"

    fig = go.Figure()

    mv_df = frontier.mv_frontier
    cvar_df = frontier.cvar_frontier
    assets_df = frontier.asset_stats

    fig.add_trace(
        go.Scatter(
            x=mv_df[x_col] * 100.0,
            y=mv_df["Expected_Return"] * 100.0,
            mode="lines+markers",
            name="Mean-Variance Frontier (LW QP)",
            line=dict(color="#F59E0B", width=2.5, dash="dash"),
            marker=dict(size=5, color="#F59E0B"),
            hovertemplate=(
                "<b>Mean-Variance Frontier</b><br>"
                f"{x_label}: %{{x:.2f}}%<br>"
                "Exp. Return: %{y:.2f}%<extra></extra>"
            ),
        )
    )

    fig.add_trace(
        go.Scatter(
            x=cvar_df[x_col] * 100.0,
            y=cvar_df["Expected_Return"] * 100.0,
            mode="lines+markers",
            name="Mean-CVaR Frontier (R-U LP)",
            line=dict(color="#00D4FF", width=3.0),
            marker=dict(size=5, color="#00D4FF"),
            hovertemplate=(
                "<b>Mean-CVaR Frontier</b><br>"
                f"{x_label}: %{{x:.2f}}%<br>"
                "Exp. Return: %{y:.2f}%<extra></extra>"
            ),
        )
    )

    fig.add_trace(
        go.Scatter(
            x=assets_df[x_col] * 100.0,
            y=assets_df["Expected_Return"] * 100.0,
            mode="markers+text",
            name="Individual Assets",
            text=list(assets_df.index),
            textposition="top center",
            textfont=dict(size=10, color=MUTED_TEXT),
            marker=dict(size=8, color="#CBD5E1", symbol="diamond", line=dict(width=1, color="#0B0F19")),
            hovertemplate=(
                "<b>%{text}</b><br>"
                f"{x_label}: %{{x:.2f}}%<br>"
                "Exp. Return: %{y:.2f}%<extra></extra>"
            ),
        )
    )

    # Anchor portfolios
    anchors = [
        ("Min-CVaR", frontier.min_cvar_result, "#00D4FF", "star", 14),
        ("Max-STARR", frontier.max_starr_result, "#10B981", "triangle-up", 13),
        ("Min-Vol", frontier.min_vol_result, "#F59E0B", "star", 14),
        ("Max-Sharpe", frontier.max_sharpe_result, "#FB923C", "triangle-up", 13),
    ]
    for label, res, color, symbol, size in anchors:
        x_val = float(getattr(res, cvar_x_attr if isinstance(res, CVaRResult) else mv_x_attr)) * 100.0
        y_val = float(res.expected_return) * 100.0
        fig.add_trace(
            go.Scatter(
                x=[x_val],
                y=[y_val],
                mode="markers",
                name=label,
                marker=dict(size=size, color=color, symbol=symbol, line=dict(width=1.5, color="#FFFFFF")),
                hovertemplate=(
                    f"<b>{label}</b><br>"
                    f"{x_label}: %{{x:.2f}}%<br>"
                    "Exp. Return: %{y:.2f}%<extra></extra>"
                ),
            )
        )

    if active_cvar is not None:
        fig.add_trace(
            go.Scatter(
                x=[float(getattr(active_cvar, cvar_x_attr)) * 100.0],
                y=[float(active_cvar.expected_return) * 100.0],
                mode="markers",
                name="Selected CVaR Portfolio",
                marker=dict(size=15, color="#38BDF8", symbol="circle-open", line=dict(width=3, color="#38BDF8")),
            )
        )
    if active_mv is not None:
        fig.add_trace(
            go.Scatter(
                x=[float(getattr(active_mv, mv_x_attr)) * 100.0],
                y=[float(active_mv.expected_return) * 100.0],
                mode="markers",
                name="Selected MV Portfolio",
                marker=dict(size=15, color="#FBBF24", symbol="circle-open", line=dict(width=3, color="#FBBF24")),
            )
        )

    return _apply_terminal_layout(
        fig,
        title=f"Dual Efficient Frontier: Mean-Variance QP vs. Mean-CVaR LP ({x_label.split(' (')[0]} Space)",
        xaxis_title=x_label,
        yaxis_title="Annualised Expected Return (%)",
        height=490,
    )


def plot_weight_comparison(
    cvar_weights: pd.Series,
    mv_weights: pd.Series,
    title: str = "Asset Allocation Comparison: Mean-Variance vs. CVaR",
) -> go.Figure:
    """Create grouped horizontal bar chart comparing optimal asset allocations."""
    assets = list(cvar_weights.index)
    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            y=assets,
            x=mv_weights.to_numpy() * 100.0,
            name="Mean-Variance",
            orientation="h",
            marker_color="#F59E0B",
            hovertemplate="<b>%{y}</b> (MV): %{x:.2f}%<extra></extra>",
        )
    )
    fig.add_trace(
        go.Bar(
            y=assets,
            x=cvar_weights.to_numpy() * 100.0,
            name="CVaR Optimal",
            orientation="h",
            marker_color="#00D4FF",
            hovertemplate="<b>%{y}</b> (CVaR): %{x:.2f}%<extra></extra>",
        )
    )
    fig.update_layout(barmode="group")
    return _apply_terminal_layout(
        fig,
        title=title,
        xaxis_title="Portfolio Weight (%)",
        yaxis_title="",
        height=420,
    )


def plot_tail_loss_distribution(
    cvar_returns: np.ndarray,
    mv_returns: np.ndarray,
    alpha: float = 0.05,
    cvar_label: str = "CVaR Portfolio",
    mv_label: str = "Mean-Variance Portfolio",
) -> go.Figure:
    """Plot overlaid return histograms with VaR/CVaR vertical markers and tail shading."""
    r_cvar = np.asarray(cvar_returns, dtype=float) * 100.0
    r_mv = np.asarray(mv_returns, dtype=float) * 100.0

    var_cvar = empirical_var(cvar_returns, alpha=alpha) * 100.0
    es_cvar = empirical_cvar(cvar_returns, alpha=alpha) * 100.0
    var_mv = empirical_var(mv_returns, alpha=alpha) * 100.0
    es_mv = empirical_cvar(mv_returns, alpha=alpha) * 100.0

    min_x = float(min(np.min(r_cvar), np.min(r_mv)))
    max_x = float(max(np.max(r_cvar), np.max(r_mv)))
    bins = dict(start=min_x, end=max_x, size=(max_x - min_x) / 60.0)

    fig = go.Figure()
    fig.add_trace(
        go.Histogram(
            x=r_mv,
            histnorm="probability density",
            name=mv_label,
            marker_color="rgba(245, 158, 11, 0.45)",
            xbins=bins,
        )
    )
    fig.add_trace(
        go.Histogram(
            x=r_cvar,
            histnorm="probability density",
            name=cvar_label,
            marker_color="rgba(0, 212, 255, 0.50)",
            xbins=bins,
        )
    )

    # Shaded worst-alpha tail region beyond CVaR portfolio VaR
    worst_var = max(var_mv, var_cvar)
    fig.add_vrect(
        x0=min_x - 0.5,
        x1=-worst_var,
        fillcolor="rgba(239, 68, 68, 0.14)",
        line_width=0,
        annotation_text=f"Worst {alpha:.0%} Tail Zone",
        annotation_position="top left",
        annotation_font=dict(size=10, color="#FCA5A5"),
    )

    fig.add_vline(
        x=-var_cvar,
        line_dash="dash",
        line_color="#00D4FF",
        line_width=2,
        annotation_text=f"CVaR-Opt VaR: -{var_cvar:.2f}%",
        annotation_position="top right",
        annotation_font=dict(size=10, color="#00D4FF"),
    )
    fig.add_vline(
        x=-es_cvar,
        line_dash="solid",
        line_color="#10B981",
        line_width=2,
        annotation_text=f"CVaR-Opt CVaR: -{es_cvar:.2f}%",
        annotation_position="bottom left",
        annotation_font=dict(size=10, color="#10B981"),
    )
    fig.add_vline(
        x=-var_mv,
        line_dash="dot",
        line_color="#F59E0B",
        line_width=2,
        annotation_text=f"MV VaR: -{var_mv:.2f}%",
        annotation_position="top left",
        annotation_font=dict(size=10, color="#F59E0B"),
    )
    fig.add_vline(
        x=-es_mv,
        line_dash="solid",
        line_color="#EF4444",
        line_width=2,
        annotation_text=f"MV CVaR: -{es_mv:.2f}%",
        annotation_position="bottom right",
        annotation_font=dict(size=10, color="#FCA5A5"),
    )

    fig.update_layout(barmode="overlay")
    return _apply_terminal_layout(
        fig,
        title=f"Daily Return Distribution & Left-Tail VaR / CVaR Comparison (α = {alpha:.0%})",
        xaxis_title="Daily Portfolio Return (%)",
        yaxis_title="Probability Density",
        height=440,
    )


def plot_euler_risk_attribution(
    attribution_df: pd.DataFrame,
    portfolio_label: str = "Portfolio",
) -> go.Figure:
    """Plot Capital Weight vs. Variance PCR vs. Euler CVaR Tail-Risk Share."""
    assets = list(attribution_df.index)
    fig = go.Figure()
    series_specs = [
        ("Capital_Weight", "Capital Weight (%)", "#94A3B8"),
        ("Variance_Risk_Share", "Variance Risk Share (PCR %)", "#F59E0B"),
        ("CVaR_Risk_Share", "CVaR Tail-Risk Share (CCVaR %)", "#00D4FF"),
    ]
    for col, label, color in series_specs:
        fig.add_trace(
            go.Bar(
                x=assets,
                y=attribution_df[col].to_numpy() * 100.0,
                name=label,
                marker_color=color,
                hovertemplate=f"<b>%{{x}}</b><br>{label}: %{{y:.2f}}%<extra></extra>",
            )
        )
    fig.update_layout(barmode="group")
    return _apply_terminal_layout(
        fig,
        title=f"Euler Risk Decomposition ({portfolio_label}): Capital vs. Variance vs. Tail-Risk Share",
        xaxis_title="Asset",
        yaxis_title="Share of Total (%)",
        height=440,
    )


def plot_walkforward_backtest(backtest_result: BacktestResult) -> go.Figure:
    """Create synchronised 2-row OOS Cumulative Wealth and Underwater Drawdown chart."""
    fig = make_subplots(
        rows=2,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.07,
        row_heights=[0.62, 0.38],
        subplot_titles=(
            "Out-of-Sample Cumulative Wealth (Growth of 100, Net of Transaction Costs)",
            "Underwater Drawdown (%)",
        ),
    )

    wealth_df = backtest_result.wealth_df
    dd_df = backtest_result.drawdown_df

    for strat_name in wealth_df.columns:
        color = STRATEGY_COLORS.get(strat_name, "#E2E8F0")
        width = 2.6 if "CVaR" in strat_name else 2.0
        dash = "dot" if "1/N" in strat_name else "solid"

        fig.add_trace(
            go.Scatter(
                x=wealth_df.index,
                y=wealth_df[strat_name],
                name=strat_name,
                mode="lines",
                line=dict(color=color, width=width, dash=dash),
                hovertemplate=f"<b>{strat_name}</b><br>%{{x|%Y-%m-%d}}: %{{y:.2f}}<extra></extra>",
            ),
            row=1,
            col=1,
        )
        fig.add_trace(
            go.Scatter(
                x=dd_df.index,
                y=dd_df[strat_name] * 100.0,
                name=strat_name,
                mode="lines",
                line=dict(color=color, width=1.8, dash=dash),
                showlegend=False,
                hovertemplate=f"<b>{strat_name} DD</b><br>%{{x|%Y-%m-%d}}: %{{y:.2f}}%<extra></extra>",
            ),
            row=2,
            col=1,
        )

    # Highlight COVID-2020 and 2022 crash windows when within OOS date range
    oos_start = wealth_df.index.min()
    oos_end = wealth_df.index.max()
    crash_bands = [
        ("2020-02-01", "2020-04-30", "COVID-19 Crash"),
        ("2022-01-01", "2022-10-31", "2022 Rate-Hike Shock"),
    ]
    for s_dt, e_dt, label in crash_bands:
        ts_s, ts_e = pd.Timestamp(s_dt), pd.Timestamp(e_dt)
        if ts_e >= oos_start and ts_s <= oos_end:
            x0 = max(ts_s, oos_start)
            x1 = min(ts_e, oos_end)
            for row_idx in (1, 2):
                fig.add_vrect(
                    x0=x0,
                    x1=x1,
                    fillcolor="rgba(239, 68, 68, 0.10)",
                    line_width=0,
                    row=row_idx,
                    col=1,
                )
            fig.add_annotation(
                x=x0,
                y=1.0,
                yref="y domain",
                text=label,
                showarrow=False,
                xanchor="left",
                yanchor="top",
                font=dict(size=10, color="#FCA5A5"),
            )

    fig.update_layout(
        paper_bgcolor=BG_PRIMARY,
        plot_bgcolor=BG_SURFACE,
        font=dict(family="Inter, Segoe UI, sans-serif", size=12, color=TEXT_COLOR),
        height=600,
        margin=dict(l=55, r=25, t=45, b=40),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.04,
            xanchor="left",
            x=0.0,
            bgcolor="rgba(15, 23, 42, 0.78)",
        ),
        hovermode="x unified",
    )
    fig.update_xaxes(gridcolor=GRID_COLOR, tickfont=dict(color=MUTED_TEXT))
    fig.update_yaxes(gridcolor=GRID_COLOR, tickfont=dict(color=MUTED_TEXT))
    fig.update_yaxes(title_text="Wealth Index", row=1, col=1)
    fig.update_yaxes(title_text="Drawdown (%)", row=2, col=1)
    return fig


def plot_historical_weights(
    weights_history: pd.DataFrame,
    strategy_name: str = "Mean-CVaR",
) -> go.Figure:
    """Plot historical asset allocation over time (stacked area for long-only, lines for 130/30)."""
    fig = go.Figure()
    has_shorts = bool((weights_history.to_numpy() < -1e-6).any())

    for idx, col in enumerate(weights_history.columns):
        color = ASSET_PALETTE[idx % len(ASSET_PALETTE)]
        if has_shorts:
            fig.add_trace(
                go.Scatter(
                    x=weights_history.index,
                    y=weights_history[col] * 100.0,
                    mode="lines",
                    name=str(col),
                    line=dict(width=2.0, color=color),
                )
            )
        else:
            fig.add_trace(
                go.Scatter(
                    x=weights_history.index,
                    y=weights_history[col] * 100.0,
                    mode="lines",
                    name=str(col),
                    stackgroup="one",
                    line=dict(width=0.6, color=color),
                    fillcolor=color,
                )
            )

    title_mode = "Lines (Long/Short)" if has_shorts else "Stacked Area"
    return _apply_terminal_layout(
        fig,
        title=f"Historical Portfolio Weights ({strategy_name} — {title_mode})",
        xaxis_title="Date",
        yaxis_title="Allocation Weight (%)",
        height=390,
    )


def plot_scenario_sensitivity(weights_table: pd.DataFrame) -> go.Figure:
    """Plot CVaR optimal asset weights across Historical, Block Bootstrap, and Student-t."""
    fig = go.Figure()
    colors = ["#00D4FF", "#10B981", "#F59E0B"]
    for idx, col in enumerate(weights_table.columns):
        fig.add_trace(
            go.Bar(
                x=list(weights_table.index),
                y=weights_table[col].to_numpy() * 100.0,
                name=str(col),
                marker_color=colors[idx % len(colors)],
                hovertemplate=f"<b>%{{x}}</b> ({col}): %{{y:.2f}}%<extra></extra>",
            )
        )
    fig.update_layout(barmode="group")
    return _apply_terminal_layout(
        fig,
        title="CVaR Allocation Sensitivity Across Scenario Engines",
        xaxis_title="Asset",
        yaxis_title="Optimal Weight (%)",
        height=410,
    )
