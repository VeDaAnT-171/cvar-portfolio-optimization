"""Market data loader supporting bundled Parquet snapshots and live yfinance."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np
import pandas as pd
import yfinance as yf

from cvar_opt.config import (
    DEFAULT_END_DATE,
    DEFAULT_RISK_FREE_RATE,
    DEFAULT_START_DATE,
    SNAPSHOT_DIR,
    UNIVERSE_PRESETS,
    UniversePreset,
)


@dataclass
class MarketData:
    """Container for aligned market prices, simple returns, and universe metadata."""

    prices: pd.DataFrame
    returns: pd.DataFrame
    tickers: list[str]
    asset_names: dict[str, str]
    asset_classes: dict[str, str]
    risk_free_rate: float
    universe_label: str
    source_used: Literal["snapshot", "live_yfinance", "snapshot_fallback"]
    currency_symbol: str = "$"
    warning_message: str | None = None


def compute_returns(
    prices: pd.DataFrame,
    method: Literal["simple", "log"] = "simple",
) -> pd.DataFrame:
    """Compute aligned asset return series from adjusted close prices.

    Simple arithmetic returns are used by default because portfolio returns
    ``w^T r`` are strictly linear in simple returns across assets.

    Parameters
    ----------
    prices : pd.DataFrame
        Aligned adjusted close price matrix indexed by date.
    method : {"simple", "log"}, default="simple"
        Return calculation convention.

    Returns
    -------
    pd.DataFrame
        Clean return matrix with missing rows dropped.
    """
    if prices.empty:
        raise ValueError("Price DataFrame is empty; cannot compute returns.")
    if (prices <= 0).any().any():
        raise ValueError("Prices must be strictly positive to compute returns.")

    clean_prices = prices.sort_index().astype(float)
    if method == "simple":
        rets = clean_prices.pct_change()
    elif method == "log":
        rets = np.log(clean_prices / clean_prices.shift(1))
    else:
        raise ValueError(f"Unsupported return method '{method}'. Expected 'simple' or 'log'.")

    rets = rets.replace([np.inf, -np.inf], np.nan).dropna(how="any")
    if rets.empty:
        raise ValueError("Computed return series is empty after dropping NaNs.")
    return rets


def _normalize_price_frame(prices: pd.DataFrame, expected_tickers: Sequence[str]) -> pd.DataFrame:
    """Normalize index, column order, and minor holiday gaps without look-ahead."""
    df = prices.copy()
    df.index = pd.to_datetime(df.index)
    if getattr(df.index, "tz", None) is not None:
        df.index = df.index.tz_localize(None)
    df = df.sort_index()
    df = df[~df.index.duplicated(keep="last")]

    ordered_cols = [t for t in expected_tickers if t in df.columns]
    if len(ordered_cols) != len(expected_tickers):
        missing = sorted(set(expected_tickers) - set(df.columns))
        raise ValueError(f"Missing price columns for tickers: {missing}")

    df = df[ordered_cols].astype(float)
    # Forward-fill short international market holiday gaps (max 5 days), then align intersection.
    df = df.ffill(limit=5).dropna(how="any")
    return df


def save_snapshot(prices: pd.DataFrame, output_path: Path) -> Path:
    """Persist aligned price snapshot to Parquet."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    clean = prices.copy()
    clean.index = pd.to_datetime(clean.index)
    if getattr(clean.index, "tz", None) is not None:
        clean.index = clean.index.tz_localize(None)
    clean.index.name = "Date"
    clean.sort_index().to_parquet(output_path, engine="pyarrow")
    return output_path


def load_snapshot(
    universe_key: str,
    snapshot_dir: Path | None = None,
) -> pd.DataFrame:
    """Load a bundled multi-asset Adjusted Close snapshot from Parquet.

    Parameters
    ----------
    universe_key : str
        Preset key (`"us_multi_asset"` or `"india_multi_asset"`).
    snapshot_dir : Path, optional
        Override directory containing `.parquet` snapshots.

    Returns
    -------
    pd.DataFrame
        Aligned adjusted close price matrix.
    """
    if universe_key not in UNIVERSE_PRESETS:
        raise ValueError(
            f"Unknown universe preset '{universe_key}'. "
            f"Valid options: {list(UNIVERSE_PRESETS.keys())}"
        )

    preset = UNIVERSE_PRESETS[universe_key]
    base_dir = snapshot_dir or SNAPSHOT_DIR
    path = base_dir / preset.snapshot_filename
    if not path.exists():
        raise FileNotFoundError(
            f"Snapshot file not found at '{path}'. Run 'python scripts/fetch_data.py' first."
        )

    df = pd.read_parquet(path, engine="pyarrow")
    return _normalize_price_frame(df, preset.tickers)


def fetch_live_prices(
    tickers: Sequence[str],
    start: str = DEFAULT_START_DATE,
    end: str | None = DEFAULT_END_DATE,
) -> pd.DataFrame:
    """Fetch dividend/split-adjusted Close prices from Yahoo Finance.

    Parameters
    ----------
    tickers : Sequence[str]
        List of Yahoo Finance ticker symbols.
    start : str, default="2018-01-01"
        Inclusive start date (`YYYY-MM-DD`).
    end : str, optional
        Exclusive/upper bound end date (`YYYY-MM-DD`).

    Returns
    -------
    pd.DataFrame
        Aligned adjusted close prices for all requested tickers.
    """
    cleaned = [t.strip().upper() for t in tickers if t.strip()]
    if len(cleaned) < 2:
        raise ValueError("At least 2 distinct tickers are required for portfolio optimization.")
    # Deduplicate preserving order
    unique_tickers = list(dict.fromkeys(cleaned))

    raw = yf.download(
        tickers=unique_tickers,
        start=start,
        end=end,
        auto_adjust=True,
        progress=False,
        threads=True,
    )
    if raw is None or raw.empty:
        raise RuntimeError(f"yfinance returned empty data for tickers: {unique_tickers}")

    if isinstance(raw.columns, pd.MultiIndex):
        level0 = raw.columns.get_level_values(0)
        price_field = "Close" if "Close" in level0 else "Adj Close"
        if price_field not in level0:
            raise RuntimeError(
                f"Expected 'Close' or 'Adj Close' in yfinance columns, got {list(level0.unique())}"
            )
        prices = raw[price_field].copy()
    else:
        col_name = "Close" if "Close" in raw.columns else "Adj Close"
        if col_name not in raw.columns:
            raise RuntimeError(f"Expected price column in yfinance output, got {list(raw.columns)}")
        prices = raw[[col_name]].copy()
        prices.columns = unique_tickers[:1]

    # Check if any ticker failed completely (all NaN)
    all_nan_cols = [c for c in unique_tickers if c not in prices.columns or prices[c].isna().all()]
    if all_nan_cols:
        raise RuntimeError(f"Failed to download price series for tickers: {all_nan_cols}")

    normalized = _normalize_price_frame(prices, unique_tickers)
    if len(normalized) < 30:
        raise RuntimeError(
            f"Insufficient aligned trading days ({len(normalized)}) downloaded for {unique_tickers}."
        )
    return normalized


def parse_custom_tickers(tickers_input: str | Sequence[str]) -> list[str]:
    """Parse comma-separated ticker input into a normalized deduplicated list."""
    if isinstance(tickers_input, str):
        parts = [p.strip().upper() for p in tickers_input.split(",") if p.strip()]
    else:
        parts = [str(p).strip().upper() for p in tickers_input if str(p).strip()]
    return list(dict.fromkeys(parts))


def load_market_data(
    universe_key: str = "us_multi_asset",
    source: Literal["snapshot", "live"] = "snapshot",
    custom_tickers: str | Sequence[str] | None = None,
    start: str = DEFAULT_START_DATE,
    end: str | None = DEFAULT_END_DATE,
    snapshot_dir: Path | None = None,
    strict_live: bool = False,
) -> MarketData:
    """Load price and return data from bundled snapshots or live Yahoo Finance.

    When ``source="live"`` is selected for a preset universe and Yahoo Finance is
    unreachable or rate-limited, gracefully falls back to the committed Parquet
    snapshot unless ``strict_live=True``.
    """
    if universe_key == "custom" or custom_tickers is not None:
        tickers = parse_custom_tickers(custom_tickers or "")
        if len(tickers) < 2:
            raise ValueError("Provide at least 2 valid comma-separated tickers for custom mode.")
        prices = fetch_live_prices(tickers, start=start, end=end)
        returns = compute_returns(prices, method="simple")
        return MarketData(
            prices=prices,
            returns=returns,
            tickers=tickers,
            asset_names={t: t for t in tickers},
            asset_classes={t: "Custom" for t in tickers},
            risk_free_rate=DEFAULT_RISK_FREE_RATE,
            universe_label="Custom Yahoo Finance Universe",
            source_used="live_yfinance",
            currency_symbol="$",
        )

    if universe_key not in UNIVERSE_PRESETS:
        raise ValueError(f"Unknown universe preset '{universe_key}'.")

    preset: UniversePreset = UNIVERSE_PRESETS[universe_key]
    warning_msg: str | None = None
    source_used: Literal["snapshot", "live_yfinance", "snapshot_fallback"]

    if source == "live":
        try:
            prices = fetch_live_prices(preset.tickers, start=start, end=end)
            source_used = "live_yfinance"
        except Exception as exc:
            if strict_live:
                raise
            prices = load_snapshot(universe_key, snapshot_dir=snapshot_dir)
            source_used = "snapshot_fallback"
            warning_msg = (
                f"Live Yahoo Finance fetch failed ({exc}); fell back to bundled Parquet snapshot."
            )
    elif source == "snapshot":
        prices = load_snapshot(universe_key, snapshot_dir=snapshot_dir)
        source_used = "snapshot"
    else:
        raise ValueError(f"Unknown data source '{source}'. Expected 'snapshot' or 'live'.")

    returns = compute_returns(prices, method="simple")
    return MarketData(
        prices=prices,
        returns=returns,
        tickers=list(preset.tickers),
        asset_names=dict(preset.asset_names),
        asset_classes=dict(preset.asset_classes),
        risk_free_rate=preset.risk_free_rate,
        universe_label=preset.label,
        source_used=source_used,
        currency_symbol=preset.currency_symbol,
        warning_message=warning_msg,
    )
