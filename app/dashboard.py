"""Thin, high-density 4-tab Streamlit Tail-Risk & Convex Optimisation Terminal."""

from __future__ import annotations

import sys
from pathlib import Path

SRC_DIR = Path(__file__).resolve().parents[1] / "src"
if SRC_DIR.exists() and str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import pandas as pd
import streamlit as st

from cvar_opt.analytics.backtest import STRATEGIES
from cvar_opt.config import CONSTRAINT_PRESETS
from cvar_opt.pipeline import (
    ObjectiveChoice,
    TerminalConfig,
    TerminalResults,
    run_terminal_pipeline,
)
from cvar_opt.visualization.plots import (
    plot_dual_frontier,
    plot_euler_risk_attribution,
    plot_historical_weights,
    plot_scenario_sensitivity,
    plot_tail_loss_distribution,
    plot_walkforward_backtest,
    plot_weight_comparison,
)

st.set_page_config(
    page_title="CVaR Portfolio Optimisation & Tail-Risk Terminal",
    page_icon="📉",
    layout="wide",
    initial_sidebar_state="expanded",
)

CUSTOM_CSS = """
<style>
    .stApp {
        background-color: #0B0F19;
        color: #E2E8F0;
    }
    section[data-testid="stSidebar"] {
        background-color: #0F1624;
        border-right: 1px solid rgba(148, 163, 184, 0.16);
    }
    .block-container {
        padding-top: 1.25rem;
        padding-bottom: 1.25rem;
        max-width: 100%;
    }
    div[data-testid="stMetric"] {
        background-color: #111827;
        border: 1px solid rgba(148, 163, 184, 0.16);
        border-radius: 8px;
        padding: 10px 14px;
    }
    div[data-testid="stMetricLabel"] {
        color: #94A3B8;
        font-size: 0.78rem;
        text-transform: uppercase;
        letter-spacing: 0.04em;
    }
    div[data-testid="stMetricValue"] {
        color: #F8FAFC;
        font-size: 1.35rem;
        font-weight: 600;
    }
    .terminal-banner {
        background: linear-gradient(90deg, rgba(0,212,255,0.08) 0%, rgba(16,185,129,0.06) 100%);
        border: 1px solid rgba(0, 212, 255, 0.22);
        border-radius: 8px;
        padding: 10px 16px;
        margin-bottom: 12px;
    }
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

UNIVERSE_LABELS = {
    "US / Global Multi-Asset": "us_multi_asset",
    "Indian NSE Multi-Asset": "india_multi_asset",
    "Custom Tickers": "custom",
}
SOURCE_LABELS = {
    "Bundled Snapshot (Instant)": "snapshot",
    "Live Yahoo Finance": "live",
}
ALPHA_LABELS = {
    "5% (95% Conf.)": 0.05,
    "1% (99% Conf.)": 0.01,
}
SCENARIO_LABELS = {
    "Historical Empirical": "empirical",
    "Block Bootstrap": "block_bootstrap",
    "Student-t Fat Tails": "student_t",
}
CONSTRAINT_LABELS = {preset.label: key for key, preset in CONSTRAINT_PRESETS.items()}
OBJECTIVE_LABELS: dict[str, ObjectiveChoice] = {
    "Target Return": "target_return",
    "Min Risk (Min-CVaR vs Min-Vol)": "min_risk",
    "Max STARR / Max Sharpe": "max_ratio",
}


def _render_sidebar_form() -> tuple[TerminalConfig, bool]:
    """Render sidebar controls inside st.form so CVXPY only runs on submit."""
    with st.sidebar:
        st.markdown("### Tail-Risk Terminal Controls")
        with st.form("optimizer_controls"):
            univ_label = st.selectbox("Universe Preset", list(UNIVERSE_LABELS.keys()), index=0)
            custom_tickers = st.text_input(
                "Custom Tickers (Yahoo Finance)",
                value="SPY, QQQ, TLT, GLD, HYG",
                help="Used only when 'Custom Tickers' is selected above.",
            )
            source_label = st.radio("Data Source", list(SOURCE_LABELS.keys()), index=0)
            alpha_label = st.radio("Tail Probability α", list(ALPHA_LABELS.keys()), index=0)
            scen_label = st.selectbox("Scenario Engine", list(SCENARIO_LABELS.keys()), index=0)
            cons_label = st.selectbox("Constraint Preset", list(CONSTRAINT_LABELS.keys()), index=0)
            obj_label = st.selectbox("Objective Mode", list(OBJECTIVE_LABELS.keys()), index=0)
            target_ret_pct = st.slider(
                "Target Annual Return (%)",
                min_value=2.0,
                max_value=20.0,
                value=9.0,
                step=0.5,
            )

            st.markdown("---")
            st.markdown("**Walk-Forward Backtest Settings**")
            lookback_label = st.radio("Lookback Window", ["252d (1Y)", "504d (2Y)"], index=0)
            rebal_label = st.radio("Rebalance Frequency", ["Quarterly", "Monthly"], index=0)
            txn_bps = st.number_input(
                "Transaction Cost (bps)",
                min_value=0.0,
                max_value=100.0,
                value=15.0,
                step=2.5,
            )

            submitted = st.form_submit_button(
                "Optimise & Run Backtest",
                type="primary",
                width="stretch",
            )

    univ_key = UNIVERSE_LABELS[univ_label]
    source_val = "live" if univ_key == "custom" else SOURCE_LABELS[source_label]
    cfg = TerminalConfig(
        universe_key=univ_key,
        data_source=source_val,  # type: ignore[arg-type]
        custom_tickers=custom_tickers if univ_key == "custom" else None,
        alpha=ALPHA_LABELS[alpha_label],
        scenario_method=SCENARIO_LABELS[scen_label],  # type: ignore[arg-type]
        constraint_key=CONSTRAINT_LABELS[cons_label],
        objective_choice=OBJECTIVE_LABELS[obj_label],
        target_annual_return=target_ret_pct / 100.0,
        lookback_days=252 if lookback_label.startswith("252") else 504,
        rebalance_freq="quarterly" if rebal_label == "Quarterly" else "monthly",
        txn_cost_bps=float(txn_bps),
    )
    return cfg, submitted


def _format_pct_frame(df: pd.DataFrame, pct_cols: list[str], decimals: int = 2) -> pd.DataFrame:
    """Format selected fractional columns as readable percentage strings."""
    out = df.copy()
    for col in pct_cols:
        if col in out.columns:
            out[col] = out[col].map(lambda v: f"{v * 100:.{decimals}f}%" if pd.notna(v) else "—")
    return out


def _render_tab1_frontier(res: TerminalResults) -> None:
    """Tab 1: Mean-Variance vs. CVaR Frontier & Comparison."""
    cvar_r = res.cvar_result
    mv_r = res.mv_result
    oos_cvar_strat = res.backtest.strategies["Mean-CVaR" if res.config.objective_choice != "min_risk" else "Min-CVaR"]
    oos_mv_strat = res.backtest.strategies["Mean-Variance"]

    k1, k2, k3, k4, k5, k6 = st.columns(6)
    k1.metric(
        "Expected Return (CVaR)",
        f"{cvar_r.expected_return * 100:.2f}%",
        delta=f"{(cvar_r.expected_return - mv_r.expected_return) * 100:+.2f}% vs MV",
    )
    k2.metric(
        "Ann. Volatility (CVaR)",
        f"{cvar_r.annualized_volatility * 100:.2f}%",
        delta=f"{(cvar_r.annualized_volatility - mv_r.annualized_volatility) * 100:+.2f}% vs MV",
        delta_color="inverse",
    )
    k3.metric(
        f"Daily VaR ({1 - res.config.alpha:.0%})",
        f"{cvar_r.var_alpha * 100:.2f}%",
        delta=f"{(cvar_r.var_alpha - mv_r.var_alpha) * 100:+.2f}% vs MV",
        delta_color="inverse",
    )
    k4.metric(
        f"Daily CVaR ({1 - res.config.alpha:.0%})",
        f"{cvar_r.cvar_alpha * 100:.2f}%",
        delta=f"{(cvar_r.cvar_alpha - mv_r.cvar_alpha) * 100:+.2f}% vs MV",
        delta_color="inverse",
    )
    k5.metric(
        "OOS Max Drawdown",
        f"{oos_cvar_strat.metrics.max_drawdown * 100:.2f}%",
        delta=f"{(oos_cvar_strat.metrics.max_drawdown - oos_mv_strat.metrics.max_drawdown) * 100:+.2f}% vs MV",
    )
    k6.metric(
        "STARR Ratio (CVaR)",
        f"{cvar_r.starr_ratio:.3f}",
        delta=f"{(cvar_r.starr_ratio - mv_r.starr_ratio):+.3f} vs MV",
    )

    axis_choice = st.radio(
        "Frontier Risk X-Axis",
        ["Annualised Volatility (%)", "Daily CVaR (%)", "Annualised CVaR (%)"],
        horizontal=True,
        key="frontier_x_axis",
    )
    x_mode = (
        "volatility"
        if axis_choice.startswith("Annualised Volatility")
        else ("daily_cvar" if axis_choice.startswith("Daily") else "annualized_cvar")
    )
    st.plotly_chart(
        plot_dual_frontier(
            res.frontier,
            x_axis=x_mode,  # type: ignore[arg-type]
            active_cvar=cvar_r,
            active_mv=mv_r,
        ),
        width="stretch",
    )

    c_left, c_right = st.columns([1.05, 1.15])
    with c_left:
        st.markdown("#### Head-to-Head Diagnostics")
        h2h = res.head_to_head_table.copy()
        pct_rows = {
            "Expected Return (Ann.)",
            "Volatility (Ann.)",
            f"Daily VaR ({1 - res.config.alpha:.0%})",
            f"Daily CVaR ({1 - res.config.alpha:.0%})",
            f"Annualised CVaR ({1 - res.config.alpha:.0%})",
        }
        disp_rows = []
        for idx_name, row in h2h.iterrows():
            if idx_name in pct_rows:
                disp_rows.append(
                    {
                        "Metric": idx_name,
                        "CVaR Optimal": f"{row['CVaR_Optimal'] * 100:.2f}%",
                        "Mean-Variance": f"{row['Mean_Variance'] * 100:.2f}%",
                        "Delta (CVaR - MV)": f"{row['Delta (CVaR - MV)'] * 100:+.2f}%",
                    }
                )
            elif "Latency" in str(idx_name):
                disp_rows.append(
                    {
                        "Metric": idx_name,
                        "CVaR Optimal": f"{row['CVaR_Optimal']:.2f} ms",
                        "Mean-Variance": f"{row['Mean_Variance']:.2f} ms",
                        "Delta (CVaR - MV)": f"{row['Delta (CVaR - MV)']:+.2f} ms",
                    }
                )
            else:
                disp_rows.append(
                    {
                        "Metric": idx_name,
                        "CVaR Optimal": f"{row['CVaR_Optimal']:.3f}",
                        "Mean-Variance": f"{row['Mean_Variance']:.3f}",
                        "Delta (CVaR - MV)": f"{row['Delta (CVaR - MV)']:+.3f}",
                    }
                )
        st.dataframe(pd.DataFrame(disp_rows).set_index("Metric"), width="stretch")

        st.markdown("#### Optimal Weights Comparison")
        w_disp = _format_pct_frame(
            res.weights_comparison_table,
            ["Mean_Variance_Weight", "CVaR_Optimal_Weight", "Diff (CVaR - MV)"],
        )
        st.dataframe(w_disp, width="stretch")

    with c_right:
        st.plotly_chart(
            plot_weight_comparison(
                cvar_r.weights_series(),
                mv_r.weights_series(),
                title="Optimal Asset Weights: Mean-Variance vs. CVaR",
            ),
            width="stretch",
        )


def _render_tab2_attribution(res: TerminalResults) -> None:
    """Tab 2: Tail Loss Distribution & Euler Risk Attribution."""
    st.plotly_chart(
        plot_tail_loss_distribution(
            res.cvar_portfolio_returns,
            res.mv_portfolio_returns,
            alpha=res.config.alpha,
            cvar_label="CVaR Optimal",
            mv_label="Mean-Variance",
        ),
        width="stretch",
    )

    port_choice = st.radio(
        "Inspect Euler Risk Decomposition For",
        ["CVaR Optimal Portfolio", "Mean-Variance Portfolio"],
        horizontal=True,
        key="euler_port_choice",
    )
    attr_df = res.cvar_attribution if port_choice.startswith("CVaR") else res.mv_attribution

    c1, c2 = st.columns([1.2, 1.0])
    with c1:
        st.plotly_chart(
            plot_euler_risk_attribution(attr_df, portfolio_label=port_choice),
            width="stretch",
        )
    with c2:
        st.markdown("#### Euler Component CVaR & Variance PCR Table")
        disp = attr_df.copy()
        disp = _format_pct_frame(
            disp,
            [
                "Capital_Weight",
                "Variance_Risk_Share",
                "CVaR_Risk_Share",
                "Marginal_CVaR",
                "Component_CVaR",
                "Component_Vol_Ann",
            ],
            decimals=2,
        )
        disp["Tail_to_Capital_Ratio"] = attr_df["Tail_to_Capital_Ratio"].map(lambda v: f"{v:.2f}x")
        st.dataframe(disp, width="stretch")


def _render_tab3_backtest(res: TerminalResults) -> None:
    """Tab 3: Walk-Forward Out-of-Sample Backtest & Crash Stress Tests."""
    bt = res.backtest
    st.plotly_chart(plot_walkforward_backtest(bt), width="stretch")

    c1, c2 = st.columns([1.15, 1.0])
    with c1:
        st.markdown("#### Out-of-Sample Performance Summary (Net of Costs)")
        sum_disp = _format_pct_frame(
            bt.summary_table,
            ["CAGR", "Ann_Return", "Ann_Vol", "Daily_VaR", "Daily_CVaR", "Max_Drawdown", "Txn_Cost_Drag"],
            decimals=2,
        )
        for ratio_col in ("Sharpe", "Sortino", "STARR", "Calmar", "Total_Turnover"):
            if ratio_col in sum_disp.columns:
                sum_disp[ratio_col] = bt.summary_table[ratio_col].map(lambda v: f"{v:.2f}")
        st.dataframe(sum_disp, width="stretch")

    with c2:
        st.markdown("#### Crash Regime Stress Tests (COVID-2020, 2022 & Worst 30D)")
        if not bt.crash_stress_table.empty:
            stress_disp = _format_pct_frame(
                bt.crash_stress_table,
                ["Cumulative_Return", "Max_Drawdown", "Ann_Volatility", "Daily_CVaR"],
                decimals=2,
            )
            st.dataframe(stress_disp, width="stretch", hide_index=True)
        else:
            st.info("Selected date window does not overlap historical 2020/2022 crash windows.")

    strat_pick = st.selectbox(
        "Historical Allocation Trajectory Strategy",
        list(STRATEGIES),
        index=1,
        key="hist_weight_strat",
    )
    strat_obj = bt.strategies[strat_pick]
    st.plotly_chart(
        plot_historical_weights(strat_obj.weights_history, strategy_name=strat_pick),
        width="stretch",
    )


def _render_tab4_diagnostics(res: TerminalResults) -> None:
    """Tab 4: Scenario Stress & Convexity Diagnostics."""
    sens = res.scenario_sensitivity
    c1, c2 = st.columns([1.15, 1.0])
    with c1:
        st.plotly_chart(plot_scenario_sensitivity(sens.weights_table), width="stretch")
    with c2:
        st.markdown("#### Scenario Engine Tail Sensitivity")
        m_disp = _format_pct_frame(
            sens.metrics_table,
            ["Expected_Return", "Ann_Volatility", "Daily_VaR", "Daily_CVaR"],
            decimals=2,
        )
        m_disp["Mean_Excess_Kurtosis"] = sens.metrics_table["Mean_Excess_Kurtosis"].map(
            lambda v: f"{v:.2f}"
        )
        m_disp["STARR_Ratio"] = sens.metrics_table["STARR_Ratio"].map(lambda v: f"{v:.3f}")
        m_disp["Solve_Time_ms"] = sens.metrics_table["Solve_Time_ms"].map(lambda v: f"{v:.2f} ms")
        st.dataframe(m_disp, width="stretch")

    st.markdown("---")
    st.markdown("#### CVXPY Solver Telemetry & Convexity Verification")
    cvar_r = res.cvar_result
    mv_r = res.mv_result
    t1, t2, t3, t4, t5 = st.columns(5)
    t1.metric("CVaR LP Solver", f"{cvar_r.solver_name}", delta=cvar_r.solver_status)
    t2.metric("LP Vars / Constraints", f"{cvar_r.n_variables} / {cvar_r.n_constraints}")
    t3.metric("LP Solve Time", f"{cvar_r.solve_time_ms:.2f} ms", delta=f"MV: {mv_r.solve_time_ms:.2f} ms")
    t4.metric(
        "Weight / Box Residuals",
        f"{cvar_r.sum_weights_error:.1e}",
        delta=f"Box viol: {cvar_r.bound_violation:.1e}",
    )
    t5.metric("LP vs Empirical CVaR Gap", f"{cvar_r.cvar_consistency_error:.2e}")

    st.markdown("#### Coherent Risk Subadditivity Demo: VaR Failure vs. CVaR Convexity")
    sub_rows = []
    for chk in (res.counterexample_subadditivity, res.universe_subadditivity):
        sub_rows.append(
            {
                "Test Case": chk.label,
                "VaR(A)": f"{chk.var_a * 100:.2f}%",
                "VaR(B)": f"{chk.var_b * 100:.2f}%",
                "0.5·[VaR(A)+VaR(B)]": f"{chk.var_avg_bound * 100:.2f}%",
                "VaR(0.5A+0.5B)": f"{chk.var_merged * 100:.2f}%",
                "VaR Subadditive?": "NO (Violated)" if chk.var_violates_subadditivity else "Yes",
                "0.5·[CVaR(A)+CVaR(B)]": f"{chk.cvar_avg_bound * 100:.2f}%",
                "CVaR(0.5A+0.5B)": f"{chk.cvar_merged * 100:.2f}%",
                "CVaR Subadditive?": "YES (Coherent)" if chk.cvar_obeys_subadditivity else "No",
            }
        )
    st.dataframe(pd.DataFrame(sub_rows).set_index("Test Case"), width="stretch")


def main() -> None:
    """Main Streamlit terminal rendering flow."""
    cfg, submitted = _render_sidebar_form()

    if "terminal_results" not in st.session_state or submitted:
        try:
            with st.spinner("Solving Rockafellar-Uryasev LP, Markowitz QP & Walk-Forward Backtest..."):
                st.session_state["terminal_results"] = run_terminal_pipeline(cfg)
        except Exception as exc:
            st.error(f"Optimization pipeline error: {exc}")
            return

    res: TerminalResults = st.session_state["terminal_results"]
    md = res.market_data

    st.markdown(
        f"""
        <div class="terminal-banner">
            <strong>CVaR Portfolio Optimisation &amp; Tail-Risk Engine (CVXPY)</strong> &nbsp;|&nbsp;
            Universe: <code>{md.universe_label}</code> ({len(md.tickers)} assets,
            {md.returns.index.min().strftime('%Y-%m-%d')} → {md.returns.index.max().strftime('%Y-%m-%d')})
            &nbsp;|&nbsp; Source: <code>{md.source_used}</code>
            &nbsp;|&nbsp; Scenario: <code>{res.config.scenario_method}</code> (N={res.scenario_set.n_scenarios})
        </div>
        """,
        unsafe_allow_html=True,
    )
    if md.warning_message:
        st.warning(md.warning_message)

    tab1, tab2, tab3, tab4 = st.tabs(
        [
            "1. Mean-Variance vs. CVaR Frontier",
            "2. Tail Loss & Euler Risk Attribution",
            "3. Walk-Forward OOS Backtest & Crash Stress",
            "4. Scenario Stress & Convexity Diagnostics",
        ]
    )
    with tab1:
        _render_tab1_frontier(res)
    with tab2:
        _render_tab2_attribution(res)
    with tab3:
        _render_tab3_backtest(res)
    with tab4:
        _render_tab4_diagnostics(res)


if __name__ == "__main__":
    main()
