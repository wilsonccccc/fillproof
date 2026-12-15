"""
Example 04: Omniscient Oracle Upper Bound, Compounding Liquidity Wall & OHLCV Corruption
-----------------------------------------------------------------------------------------
Demonstrates the 3 v0.2.0 pre-research mathematical kill-switches:
  1. Omniscient DP Upper Bound: On a choppy month, even a clairvoyant oracle knowing
     every future hourly bar at 15bp/side caps out below +60% — AND flags a backtest
     claiming +75% as mathematically impossible!
  2. Compounding Liquidity Wall: Extrapolating +60%/mo from $100 on a thin-volume coin
     crashes straight into a 0.1% dollar-volume participation wall inside 14 months.
  3. OHLCV Data Sanity Guard: Catches a corrupted archive where `buy_volume > volume`,
     missing timestamp gaps, and an isolated flash-glitch bad tick BEFORE backtesting.

Run:
    python3 examples/04_oracle_bound_and_capacity_wall.py
"""
import numpy as np
import pandas as pd

from fillproof import (
    audit_oracle_upper_bound,
    audit_capacity_wall,
    audit_ohlcv_sanity,
    build_autopsy_report,
)
from fillproof.report import format_terminal_report


def main():
    rng = np.random.default_rng(404)

    # 1. Calm choppy 30-day hourly asset (720 bars) with 0.22% hourly vol
    idx_1h = pd.date_range("2025-08-01", periods=720, freq="h")
    px_1h = 100.0 * np.cumprod(1.0 + rng.normal(0.0, 0.0022, size=720))
    oracle_chk = audit_oracle_upper_bound(
        px_1h,
        one_way_bps=15.0,
        target_return_pct=60.0,
        claimed_return_pct=75.0,
    )

    # 2. 18-month daily small-cap coin (~$1.5M median daily volume -> $1,500 cap at 0.1% participation)
    idx_1d = pd.date_range("2024-01-01", periods=540, freq="D")
    close_1d = 10.0 * np.cumprod(1.0 + rng.normal(0.0005, 0.035, size=540))
    vol_1d = rng.uniform(1.0e5, 2.5e5, size=540)  # ~$1M-$2.5M daily dollar volume
    open_1d = np.concatenate([[10.0], close_1d[:-1]])
    high_1d = np.maximum(open_1d, close_1d) * 1.02
    low_1d = np.minimum(open_1d, close_1d) * 0.98
    bars_1d = pd.DataFrame(
        {"open": open_1d, "high": high_1d, "low": low_1d, "close": close_1d, "volume": vol_1d},
        index=idx_1d,
    )
    cap_chk = audit_capacity_wall(
        bars_1d,
        start_capital=100.0,
        target_monthly_return_pct=60.0,
        max_participation_rate=0.001,
    )

    # 3. Corrupted OHLCV archive: buy_volume > volume, missing gap, and 1 bad glitch tick
    corrupt = bars_1d.iloc[:120].copy()
    corrupt["buy_volume"] = corrupt["volume"] * 0.5
    corrupt.iloc[10:25, corrupt.columns.get_loc("buy_volume")] = corrupt["volume"].iloc[10:25] * 1.4  # impossible!
    corrupt.iloc[50, corrupt.columns.get_loc("close")] = corrupt["close"].iloc[49] * 6.0  # +500% isolated glitch!
    corrupt = corrupt.drop(corrupt.index[80:84])  # 4-day missing gap!
    sanity_chk = audit_ohlcv_sanity(corrupt)

    report = build_autopsy_report("Example04_Oracle_Capacity_DataSanity", [oracle_chk, cap_chk, sanity_chk])
    print(format_terminal_report(report))


if __name__ == "__main__":
    main()
