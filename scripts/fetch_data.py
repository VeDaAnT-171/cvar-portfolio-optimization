"""CLI utility to fetch and save 2018-2026 Parquet snapshots for US and Indian NSE presets."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from cvar_opt.config import (
    DEFAULT_END_DATE,
    DEFAULT_START_DATE,
    SNAPSHOT_DIR,
    UNIVERSE_PRESETS,
    UniversePreset,
)
from cvar_opt.data.loader import fetch_live_prices, save_snapshot


def _build_regime_calibrated_fallback(
    preset: UniversePreset,
    start: str,
    end: str,
    seed: int = 2026,
) -> pd.DataFrame:
    """Generate realistic multi-regime daily price paths when Yahoo Finance is unreachable.

    Models normal bull regimes, the Feb-Apr 2020 COVID liquidity shock (negative skew on
    equities and high-yield credit, flight-to-safety rally in long duration & gold), and
    the 2022 rate-hike inflation shock (simultaneous equity/bond drawdown, gold/cash ballast).
    """
    dates = pd.bdate_range(start=start, end=end)
    n_days = len(dates)
    tickers = list(preset.tickers)
    n_assets = len(tickers)
    rng = np.random.default_rng(seed if preset.key == "us_multi_asset" else seed + 101)

    # Asset calibration: (ann_drift, ann_vol, neg_tail_intensity, covid_beta, rates22_beta)
    if preset.key == "us_multi_asset":
        specs = {
            "SPY": (0.125, 0.165, 0.35, -1.00, -0.75),
            "QQQ": (0.175, 0.225, 0.30, -0.85, -1.15),
            "EEM": (0.055, 0.200, 0.40, -1.05, -0.85),
            "HYG": (0.050, 0.085, 0.95, -0.70, -0.45),
            "VNQ": (0.065, 0.195, 0.45, -1.10, -0.95),
            "TLT": (0.015, 0.155, 0.05, 0.55, -1.05),
            "GLD": (0.105, 0.145, 0.00, 0.22, 0.05),
            "SHY": (0.028, 0.016, 0.00, 0.05, -0.06),
        }
    else:
        specs = {
            "NIFTYBEES.NS": (0.135, 0.165, 0.35, -1.00, -0.20),
            "JUNIORBEES.NS": (0.150, 0.205, 0.45, -1.10, -0.30),
            "BANKBEES.NS": (0.120, 0.235, 0.55, -1.30, -0.15),
            "ITBEES.NS": (0.155, 0.215, 0.25, -0.70, -0.80),
            "GOLDBEES.NS": (0.115, 0.140, 0.00, 0.30, 0.15),
            "LIQUIDBEES.NS": (0.062, 0.006, 0.00, 0.01, 0.01),
            "MON100.NS": (0.180, 0.225, 0.30, -0.80, -1.00),
        }

    # Construct baseline factor + idiosyncratic fat-tail Student-t returns
    market_factor = rng.standard_t(df=5.0, size=n_days)
    market_factor = market_factor / np.std(market_factor) * 0.0085
    safe_factor = rng.standard_t(df=6.0, size=n_days)
    safe_factor = safe_factor / np.std(safe_factor) * 0.0045
    returns = np.zeros((n_days, n_assets), dtype=float)

    covid_mask = (dates >= "2020-02-19") & (dates <= "2020-03-23")
    rebound_mask = (dates >= "2020-03-24") & (dates <= "2020-08-31")
    hike_mask = (dates >= "2022-01-03") & (dates <= "2022-10-14")

    for j, ticker in enumerate(tickers):
        ann_mu, ann_vol, skew_fac, covid_b, hike_b = specs[ticker]
        daily_mu = ann_mu / 252.0
        daily_vol = ann_vol / np.sqrt(252.0)

        idio = rng.standard_t(df=5.0, size=n_days)
        idio = idio / np.std(idio) * daily_vol * 0.60

        # Zero-mean negative jump component so skew & left tail intensify without destroying drift
        if skew_fac > 0.0:
            jump_prob = 0.032
            jump_scale = skew_fac * daily_vol * 2.1
            raw_jump = (rng.random(n_days) < jump_prob) * rng.exponential(
                scale=jump_scale, size=n_days
            )
            neg_jump = raw_jump - np.mean(raw_jump)
        else:
            neg_jump = np.zeros(n_days)

        sys_beta = 0.85 if "SHY" not in ticker and "LIQUID" not in ticker else 0.04
        if ticker in {"TLT", "GLD", "GOLDBEES.NS"}:
            sys_part = 0.12 * market_factor + 0.88 * safe_factor
        else:
            sys_part = sys_beta * market_factor
        sys_part = sys_part - np.mean(sys_part)

        # Zero-mean and scale noise to match target volatility cleanly
        noise = sys_part + idio - neg_jump
        noise = noise - np.mean(noise)
        if np.std(noise) > 1e-12:
            noise = noise / np.std(noise) * daily_vol

        r_col = daily_mu + noise
        r_col[covid_mask] += covid_b * 0.0125
        r_col[rebound_mask] += (-covid_b) * 0.0032 if covid_b < 0 else 0.0003
        r_col[hike_mask] += hike_b * 0.0014
        returns[:, j] = np.clip(r_col, -0.35, 0.35)

    prices = 100.0 * np.cumprod(1.0 + returns, axis=0)
    return pd.DataFrame(prices, index=dates, columns=tickers)


def update_snapshots(
    universe: str = "all",
    start: str = DEFAULT_START_DATE,
    end: str = DEFAULT_END_DATE,
    output_dir: Path = SNAPSHOT_DIR,
    allow_synthetic_fallback: bool = True,
) -> dict[str, Path]:
    """Download or generate snapshots and persist to Parquet."""
    targets = list(UNIVERSE_PRESETS.keys()) if universe == "all" else [universe]
    written: dict[str, Path] = {}

    for key in targets:
        preset = UNIVERSE_PRESETS[key]
        out_path = output_dir / preset.snapshot_filename
        try:
            print(f"[{key}] Fetching live Adjusted Close prices ({start} to {end})...")
            prices = fetch_live_prices(preset.tickers, start=start, end=end)
            source_tag = "Yahoo Finance (live)"
        except Exception as exc:
            if not allow_synthetic_fallback:
                raise
            print(f"[{key}] Live fetch failed ({exc}); using regime-calibrated fallback.")
            prices = _build_regime_calibrated_fallback(preset, start=start, end=end)
            source_tag = "Regime-Calibrated Fallback"

        save_snapshot(prices, out_path)
        written[key] = out_path
        print(
            f"[{key}] Saved {len(prices)} rows x {prices.shape[1]} assets "
            f"({prices.index.min().date()} -> {prices.index.max().date()}) "
            f"via {source_tag} -> {out_path}"
        )
    return written


def main() -> None:
    """CLI entry point for refreshing Parquet market snapshots."""
    parser = argparse.ArgumentParser(
        description="Fetch and store 2018-2026 multi-asset Parquet snapshots."
    )
    parser.add_argument(
        "--universe",
        choices=["all", *UNIVERSE_PRESETS.keys()],
        default="all",
        help="Target universe preset to refresh.",
    )
    parser.add_argument("--start", default=DEFAULT_START_DATE, help="Start date YYYY-MM-DD.")
    parser.add_argument("--end", default=DEFAULT_END_DATE, help="End date YYYY-MM-DD.")
    parser.add_argument(
        "--no-fallback",
        action="store_true",
        help="Fail immediately if Yahoo Finance is unreachable instead of using fallback.",
    )
    args = parser.parse_args()
    update_snapshots(
        universe=args.universe,
        start=args.start,
        end=args.end,
        allow_synthetic_fallback=not args.no_fallback,
    )


if __name__ == "__main__":
    main()
