"""Configuration constants, universe presets, and constraint definitions."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

TRADING_DAYS_PER_YEAR: int = 252
DEFAULT_RISK_FREE_RATE: float = 0.04
DEFAULT_ALPHA: float = 0.05
DEFAULT_LOOKBACK_DAYS: int = 252
DEFAULT_TXN_COST_BPS: float = 15.0
DEFAULT_START_DATE: str = "2018-01-01"
DEFAULT_END_DATE: str = "2026-12-11"

PACKAGE_ROOT: Path = Path(__file__).resolve().parents[2]
SNAPSHOT_DIR: Path = PACKAGE_ROOT / "data" / "snapshots"


@dataclass(frozen=True)
class UniversePreset:
    """Definition of a multi-asset ETF universe."""

    key: str
    label: str
    tickers: tuple[str, ...]
    asset_names: dict[str, str]
    asset_classes: dict[str, str]
    risk_free_rate: float
    snapshot_filename: str
    currency_symbol: str


@dataclass(frozen=True)
class ConstraintPreset:
    """Portfolio weight and leverage constraint preset."""

    key: str
    label: str
    w_min: float
    w_max: float
    gross_leverage: float | None = None


US_MULTI_ASSET = UniversePreset(
    key="us_multi_asset",
    label="US / Global Multi-Asset",
    tickers=("SPY", "QQQ", "EEM", "HYG", "VNQ", "TLT", "GLD", "SHY"),
    asset_names={
        "SPY": "US Large Cap (SPY)",
        "QQQ": "Nasdaq Growth (QQQ)",
        "EEM": "Emerging Markets (EEM)",
        "HYG": "High Yield Credit (HYG)",
        "VNQ": "US REITs (VNQ)",
        "TLT": "20Y US Treasuries (TLT)",
        "GLD": "Gold (GLD)",
        "SHY": "Short Treasuries (SHY)",
    },
    asset_classes={
        "SPY": "Equities",
        "QQQ": "Equities",
        "EEM": "Equities",
        "HYG": "Credit",
        "VNQ": "Real Assets",
        "TLT": "Duration / Rates",
        "GLD": "Safe Haven",
        "SHY": "Cash / Short Rates",
    },
    risk_free_rate=0.04,
    snapshot_filename="us_multi_asset.parquet",
    currency_symbol="$",
)

INDIA_MULTI_ASSET = UniversePreset(
    key="india_multi_asset",
    label="Indian NSE Multi-Asset",
    tickers=(
        "NIFTYBEES.NS",
        "JUNIORBEES.NS",
        "BANKBEES.NS",
        "ITBEES.NS",
        "GOLDBEES.NS",
        "LIQUIDBEES.NS",
        "MON100.NS",
    ),
    asset_names={
        "NIFTYBEES.NS": "Nifty 50 (NIFTYBEES)",
        "JUNIORBEES.NS": "Nifty Next 50 (JUNIORBEES)",
        "BANKBEES.NS": "Nifty Bank (BANKBEES)",
        "ITBEES.NS": "Nifty IT (ITBEES)",
        "GOLDBEES.NS": "Gold ETF (GOLDBEES)",
        "LIQUIDBEES.NS": "Liquid Cash (LIQUIDBEES)",
        "MON100.NS": "Nasdaq 100 India (MON100)",
    },
    asset_classes={
        "NIFTYBEES.NS": "Equities",
        "JUNIORBEES.NS": "Equities",
        "BANKBEES.NS": "Equities",
        "ITBEES.NS": "Equities",
        "GOLDBEES.NS": "Safe Haven",
        "LIQUIDBEES.NS": "Cash / Short Rates",
        "MON100.NS": "Global Equities",
    },
    risk_free_rate=0.065,
    snapshot_filename="india_multi_asset.parquet",
    currency_symbol="₹",
)

UNIVERSE_PRESETS: dict[str, UniversePreset] = {
    US_MULTI_ASSET.key: US_MULTI_ASSET,
    INDIA_MULTI_ASSET.key: INDIA_MULTI_ASSET,
}

CONSTRAINT_PRESETS: dict[str, ConstraintPreset] = {
    "long_only_capped": ConstraintPreset(
        key="long_only_capped",
        label="Long-Only (Max 40%)",
        w_min=0.0,
        w_max=0.40,
        gross_leverage=1.0,
    ),
    "long_only_unconstrained": ConstraintPreset(
        key="long_only_unconstrained",
        label="Long-Only (Unconstrained)",
        w_min=0.0,
        w_max=1.0,
        gross_leverage=1.0,
    ),
    "long_short_130_30": ConstraintPreset(
        key="long_short_130_30",
        label="130/30 Bounded Short",
        w_min=-0.30,
        w_max=0.50,
        gross_leverage=1.60,
    ),
}

CRASH_WINDOWS: dict[str, tuple[str, str]] = {
    "COVID-19 Crash (Feb–Apr 2020)": ("2020-02-01", "2020-04-30"),
    "2022 Rate-Hike Drawdown (Jan–Oct 2022)": ("2022-01-01", "2022-10-31"),
}
