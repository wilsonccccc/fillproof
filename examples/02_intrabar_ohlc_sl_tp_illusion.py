"""
Example 02: How a "+100%" Breakout Backtest Flips Negative Under OHLC Same-Bar Ambiguity
----------------------------------------------------------------------------------------
When tight stop-losses (e.g. -1.5%) and targets (+2.5%) are tested on wide 4H/1D candles,
many bars touch BOTH SL and TP inside the same [low, high] range. Naive engines assume
favorable TP-first execution, inventing massive phantom equity curves.

Run:
    python3 examples/02_intrabar_ohlc_sl_tp_illusion.py
"""
import numpy as np
import pandas as pd

from fillproof import audit_ohlc_ambiguity, build_autopsy_report
from fillproof.report import format_terminal_report


def main():
    rng = np.random.default_rng(202)
    n = 180
    idx = pd.date_range("2025-01-01", periods=n, freq="D")
    close = 100.0 * np.cumprod(1.0 + rng.normal(0.0, 0.012, size=n))
    open_px = np.concatenate([[100.0], close[:-1]])
    # Volatile intraday swings (+/- 3.5% wicks)
    high = np.maximum(open_px, close) * (1.0 + rng.uniform(0.020, 0.045, size=n))
    low = np.minimum(open_px, close) * (1.0 - rng.uniform(0.020, 0.045, size=n))
    bars = pd.DataFrame({"open": open_px, "high": high, "low": low, "close": close}, index=idx)

    # 30 breakout trades with tight -1.5% SL and +2.2% TP tested on daily OHLC bars
    trades = []
    for k in range(30):
        i = 5 + k * 5
        ep = float(bars["open"].iloc[i])
        trades.append({
            "entry_time": idx[i],
            "exit_time": idx[min(i + 2, n - 1)],
            "side": "long",
            "entry_price": ep,
            "stop_loss": ep * 0.985,
            "take_profit": ep * 1.022,
        })
    trades_df = pd.DataFrame(trades)

    amb = audit_ohlc_ambiguity(bars, trades_df, fee_bps_roundtrip=10.0)
    report = build_autopsy_report("Example02_TightSLTP_DailyOHLC", [amb])
    print(format_terminal_report(report))


if __name__ == "__main__":
    main()
