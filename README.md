# CVaR Portfolio Optimisation & Tail-Risk Engine (CVXPY)

[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue.svg)](https://www.python.org/downloads/)
[![CVXPY](https://img.shields.io/badge/solver-CVXPY%20%7C%20CLARABEL%20%7C%20HiGHS-00D4FF.svg)](https://www.cvxpy.org/)
[![Code style: ruff](https://img.shields.io/badge/lint-ruff-261230.svg)](https://docs.astral.sh/ruff/)
[![Streamlit](https://img.shields.io/badge/UI-Streamlit%20Terminal-FF4B4B.svg)](https://streamlit.io/)

An institutional quantitative portfolio management and convex optimisation engine built in Python and **CVXPY**. The engine implements exact **Rockafellar–Uryasev Conditional Value at Risk (CVaR / Expected Shortfall)** Linear Programming—with $\ell_1$ turnover regularisation, 130/30 bounded shorting, group caps, and Charnes–Cooper **Max-STARR** optimisation—benchmarked head-to-head against **Ledoit-Wolf Shrinkage Mean-Variance** Quadratic Programming and **Equal Weight ($1/N$)** across synthetic fat-tail scenarios, **Euler Component CVaR** attribution, and a strictly causal **rolling walk-forward out-of-sample backtester**.

---

## Architecture Overview

```mermaid
flowchart LR
    A["Market Data Layer<br/>(Parquet Snapshots + yfinance)"] --> B["Scenario Engines<br/>(Empirical / Block Bootstrap / Student-t)"]
    B --> C["CVXPY Convex Solvers<br/>(Rockafellar-Uryasev LP & Ledoit-Wolf QP)"]
    C --> D["Dual Efficient Frontier<br/>(25 Matched Vol vs. CVaR Points)"]
    C --> E["Euler Risk Attribution<br/>(CCVaR / MCVaR & Variance PCR)"]
    A --> F["Walk-Forward Backtester<br/>(Zero Look-Ahead, Drift & bps Costs)"]
    D & E & F --> G["Thin Streamlit Terminal<br/>(4 Interactive Plotly Tabs)"]
```

```text
├── .github/workflows/ci.yml               # Automated ruff & pytest CI (Python 3.11 / 3.12)
├── data/snapshots/                        # Bundled 2018-2026 Parquet data (US & Indian NSE)
├── src/cvar_opt/
│   ├── config.py                          # Trading constants, US & India ETF presets, bounds
│   ├── pipeline.py                        # Decoupled end-to-end orchestration pipeline
│   ├── data/
│   │   ├── loader.py                      # Snapshot loader & live yfinance fetcher w/ fallback
│   │   └── scenarios.py                   # Empirical, Stationary Block Bootstrap, Student-t
│   ├── optimization/
│   │   ├── cvar.py                        # Rockafellar-Uryasev LP & Charnes-Cooper Max-STARR
│   │   ├── mean_variance.py               # Ledoit-Wolf QP & Charnes-Cooper Max-Sharpe
│   │   └── frontier.py                    # 25-point matched Dual Efficient Frontier
│   ├── analytics/
│   │   ├── risk_metrics.py                # CAGR, Vol, Sharpe, Sortino, VaR, CVaR, STARR, MDD
│   │   ├── attribution.py                 # Exact tie-invariant Euler CCVaR & Variance PCR
│   │   ├── backtest.py                    # Causal rolling walk-forward OOS backtester
│   │   └── diagnostics.py                 # Scenario sensitivity & subadditivity verifier
│   └── visualization/plots.py             # Dark-theme Plotly terminal charts
├── scripts/fetch_data.py                  # Snapshot CLI with regime-calibrated fallback
├── app/dashboard.py                       # Thin 4-tab Streamlit UI (zero CVXPY / math logic)
├── notebooks/cvar_vs_markowitz_study.ipynb# Executed COVID-2020 & 2022 crisis research study
└── tests/                                 # Zero-network deterministic unit & integration suite
```

---

## Core Mathematical Formulations

### 1. Why CVaR Beats Variance and VaR

Symmetric variance penalises upside rallies identically to downside crashes, while $\text{VaR}_{1-\alpha}$ ignores loss severity beyond the quantile threshold and violates **subadditivity** (making direct VaR portfolio optimisation non-convex). $\text{CVaR}_{1-\alpha}$ (Expected Shortfall) is a **coherent risk measure** (Artzner et al., 1999)—satisfying monotonicity, translation equivariance, positive homogeneity, and subadditivity:

$$\rho(0.5 w_1 + 0.5 w_2) \le 0.5\,\rho(w_1) + 0.5\,\rho(w_2)$$

For portfolio loss $L(w, r) = -w^T r$ and tail probability $\alpha \in (0, 1)$ (e.g., $\alpha = 5\%$ for 95% confidence):

$$\text{VaR}_{1-\alpha}(L) = \inf\{l \in \mathbb{R} : \mathbb{P}(L \le l) \ge 1 - \alpha\}, \qquad \text{CVaR}_{1-\alpha}(L) = \frac{1}{\alpha}\int_{1-\alpha}^{1} \text{VaR}_u(L)\,du$$

### 2. Rockafellar–Uryasev Linear Programming Reformulation

Given $N$ return scenarios $r_1, \dots, r_N \in \mathbb{R}^n$, auxiliary threshold $\eta \in \mathbb{R}$, and non-negative tail-excess variables $u \in \mathbb{R}^N_{\ge 0}$, the non-smooth hinge $[L_i(w) - \eta]_+$ reduces to an exact convex LP solved globally via `CLARABEL` / `HIGHS`:

$$\min_{w, \eta, u} \; \eta + \frac{1}{\alpha N}\sum_{i=1}^{N} u_i + \lambda_{\text{tc}}\Vert w - w_{\text{prev}}\Vert_1 + \lambda_2 \Vert w \Vert_2^2$$

$$\text{subject to} \quad u_i \ge -w^T r_i - \eta, \quad u_i \ge 0, \quad \mathbf{1}^T w = 1, \quad w_{\min} \le w \le w_{\max}, \quad \mu^T w \ge \mu_{\text{target}}$$

Optional institutional constraints include gross leverage caps ($\Vert w \Vert_1 \le 1.60$ for 130/30 bounded shorting) and asset-class group caps. At unregularised optimality, $\eta^*$ recovers $\text{VaR}_{1-\alpha}(w^*)$ and the objective equals $\text{CVaR}_{1-\alpha}(w^*)$ exactly.

### 3. Charnes–Cooper Max-STARR Ratio Transformation

Maximising the **STARR Ratio** $\frac{\mu^T w - r_f}{\text{CVaR}_\alpha(w)}$ is linearised cleanly via $y = \kappa w$, $\tilde{\eta} = \kappa \eta$, $\tilde{u} = \kappa u$ ($\kappa > 0$):

$$\max_{y, \kappa, \tilde{\eta}, \tilde{u}} \; \mu^T y - r_f \kappa \quad \text{s.t.} \quad \tilde{\eta} + \frac{1}{\alpha N}\sum_{i=1}^N \tilde{u}_i \le 1, \quad \tilde{u}_i \ge -r_i^T y - \tilde{\eta}, \quad \mathbf{1}^T y = \kappa, \quad \kappa w_{\min} \le y \le \kappa w_{\max}$$

### 4. Euler Tail-Risk Attribution (Component CVaR)

Because $\text{CVaR}_{1-\alpha}(w)$ is positively homogeneous of degree 1, Euler's theorem yields exact additive tail-risk attribution (with subgradient tie-averaging at the boundary $\eta^*$):

$$\text{MCVaR}_j = \mathbb{E}\!\left[-r_j \;\middle\vert\; -w^T r \ge \text{VaR}_{1-\alpha}(w)\right], \qquad \text{CCVaR}_j = w_j \cdot \text{MCVaR}_j, \qquad \sum_{j=1}^{n} \text{CCVaR}_j = \text{CVaR}_{1-\alpha}(w)$$

---

## Out-of-Sample Walk-Forward Benchmark Results

Measured over bundled 2018–2026 snapshots using a **252-day trailing estimation window**, **quarterly rebalancing**, **long-only max 40% cap**, **$\alpha = 5\%$ (95% confidence)**, and **15 bps transaction costs**:

### US / Global Multi-Asset (`SPY, QQQ, EEM, HYG, VNQ, TLT, GLD, SHY` | Target Return = 8%)

| Strategy | CAGR | Ann. Vol | Sharpe | Daily VaR (95%) | Daily CVaR (95%) | STARR | Max Drawdown | COVID-19 MDD (Feb–Apr '20) | 2022 Rate-Hike MDD |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Min-CVaR (95%)** | **4.38%** | **5.04%** | **0.08** | **0.50%** | **0.70%** | **0.038** | **-10.24%** | **-4.57%** | **-7.81%** |
| **Mean-CVaR (Target 8%)** | 3.45% | 7.84% | -0.04 | 0.71% | 1.15% | -0.017 | -16.31% | -9.69% | **-7.83%** |
| **Mean-Variance (LW QP)** | 3.31% | 7.74% | -0.06 | 0.71% | 1.13% | -0.024 | -15.75% | -9.69% | -8.93% |
| **Equal Weight ($1/N$)** | 6.35% | 9.61% | 0.27 | 0.99% | 1.33% | 0.125 | -24.46% | -15.72% | -15.19% |

### Indian NSE Multi-Asset (`NIFTYBEES.NS, JUNIORBEES.NS, BANKBEES.NS, ITBEES.NS, GOLDBEES.NS, LIQUIDBEES.NS, MON100.NS` | Target Return = 11%)

| Strategy | CAGR | Ann. Vol | Sharpe | Daily VaR (95%) | Daily CVaR (95%) | STARR | Max Drawdown | COVID-19 MDD (Feb–Apr '20) | 2022 Rate-Hike MDD |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Min-CVaR (95%)** | **12.88%** | 7.14% | **0.82** | **0.69%** | **0.96%** | **0.387** | -17.81% | **-6.26%** | -5.94% |
| **Mean-CVaR (Target 11%)** | 10.80% | 7.78% | 0.52 | 0.75% | 1.03% | 0.247 | -16.86% | -10.82% | -5.55% |
| **Mean-Variance (LW QP)** | 10.21% | 7.63% | 0.46 | 0.75% | 1.02% | 0.217 | **-14.86%** | -11.26% | **-5.08%** |
| **Equal Weight ($1/N$)** | 13.83% | 11.72% | 0.61 | 1.12% | 1.58% | 0.285 | -25.70% | -21.78% | -8.65% |

> **Solver Telemetry:** On the full 2,334-day US matrix, `CLARABEL` solves the 2,343-variable / 2,353-constraint Rockafellar–Uryasev LP in **42.3 ms** with an LP-vs-empirical CVaR residual of **$2.20 \times 10^{-12}$**.

---

## Quickstart

### 1. Install Locally (Python 3.11+)

```bash
git clone https://github.com/<your-handle>/cvar-portfolio-optimization.git
cd cvar-portfolio-optimization
python -m pip install -e ".[dev]"
```

### 2. Refresh Parquet Snapshots (Optional)

Bundled 2018–2026 snapshots are committed in `data/snapshots/` so tests and the dashboard work instantaneously offline. To refresh via Yahoo Finance (with regime-calibrated fallback if offline):

```bash
python scripts/fetch_data.py --universe all
```

### 3. Run Linting & Deterministic Unit Tests

```bash
ruff check .
pytest -v
```

### 4. Launch the Tail-Risk Optimisation Terminal

```bash
streamlit run app/dashboard.py
```

---

## Deploying to Streamlit Community Cloud

1. Push this repository (including `data/snapshots/*.parquet` and `requirements.txt`) to GitHub.
2. Open [share.streamlit.io](https://share.streamlit.io/) and click **New app**.
3. Set **Main file path** to `app/dashboard.py` and select Python **3.11** or **3.12**.
4. Deploy! The app defaults to **Bundled Snapshot (Instant)** mode for 24/7 uptime with zero Yahoo Finance rate-limit risk, while offering an optional **Live Yahoo Finance** toggle in the sidebar.
