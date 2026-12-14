"""
Example 03: Crypto Perp 5x Momentum — Hidden Wick Liquidations, Survivorship & N=40 DSR
----------------------------------------------------------------------------------------
Exposes 3 real-world traps common in crypto perpetual backtests:
  1. Close-only backtest misses intrabar -24% crash wicks that liquidate 5x cross-margin.
  2. Multi-coin universe includes 100% still-alive coins plus a delisted coin padded with
     flat zero-volume phantom bars.
  3. After sweeping 40 parameter variants, a mild Sharpe ~1.0 fails Deflated Sharpe Ratio.

Run:
    python3 examples/03_altcoin_survivorship_and_wick_liq.py
"""
import numpy as np
import pandas as pd

from fillproof import (
    audit_perp_liquidation_and_funding,
    audit_panel_survivorship,
    compute_deflated_sharpe,
    build_autopsy_report,
)
from fillproof.report import format_terminal_report


def main():
    rng = np.random.default_rng(303)
    n = 260
    idx = pd.date_range("2025-01-01", periods=n, freq="D")
    rets = rng.normal(0.0010, 0.025, size=n)
    close = 100.0 * np.cumprod(1.0 + rets)
    open_px = np.concatenate([[100.0], close[:-1]])
    high = np.maximum(open_px, close) * 1.02
    low = np.minimum(open_px, close) * 0.98
    vol = rng.uniform(5e6, 2e7, size=n)

    # Inject 2 flash-crash wicks (-24% intrabar, closes nearly flat!)
    for crash_bar in (75, 190):
        low[crash_bar] = close[crash_bar - 1] * 0.76

    bars = pd.DataFrame({"open": open_px, "high": high, "low": low, "close": close, "volume": vol}, index=idx)
    positions = np.ones(n)
    funding = np.full(n, 0.0003)  # +3bp/day paid by crowded longs

    # Build a 12-coin survivor-only panel with 1 phantom zero-volume tail
    panel = {f"ALT{i}USDT": bars.copy() for i in range(11)}
    phantom = bars.copy()
    phantom.iloc[-8:, phantom.columns.get_loc("volume")] = 0.0
    phantom.iloc[-8:, phantom.columns.get_loc("close")] = phantom["close"].iloc[-9]
    panel["DELISTED_PHANTOM"] = phantom

    checks = [
        audit_perp_liquidation_and_funding(bars, positions=positions, leverage=5.0, mmr=0.005, funding_rates=funding),
        audit_panel_survivorship(panel),
        compute_deflated_sharpe(rets, n_trials=40, periods_per_year=365.0),
    ]
    report = build_autopsy_report("Example03_Perp5x_Momentum", checks)
    print(format_terminal_report(report))


if __name__ == "__main__":
    main()
