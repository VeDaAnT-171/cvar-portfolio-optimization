"""Dark-theme Plotly visualizers for frontiers, risk attribution, and walk-forward backtests."""

from cvar_opt.visualization.plots import (
    plot_dual_frontier,
    plot_euler_risk_attribution,
    plot_historical_weights,
    plot_scenario_sensitivity,
    plot_tail_loss_distribution,
    plot_walkforward_backtest,
    plot_weight_comparison,
)

__all__ = [
    "plot_dual_frontier",
    "plot_euler_risk_attribution",
    "plot_historical_weights",
    "plot_scenario_sensitivity",
    "plot_tail_loss_distribution",
    "plot_walkforward_backtest",
    "plot_weight_comparison",
]
