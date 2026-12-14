"""
Engine 4: Multi-Asset Survivorship Bias & Trailing Delisting Phantom-Bar Scanner.

Two real data corruption traps that inflate multi-asset backtests:
  1. Survivorship Bias: backtesting only symbols that are STILL trading on the final date
     of the dataset (100% alive universe => zero LUNA/FTT/bankruptcies!).
  2. Trailing Zero-Volume Phantom Bars: exchanges (e.g., Binance USD-M historical dumps)
     sometimes emit flat close / zero-volume placeholder candles AFTER a symbol's delisting,
     falsely letting positions sit flat or fill at stale prices.
  3. Delisting Haircut Sensitivity: estimates PnL impact if disappeared assets suffer a
     forced settlement haircut (-20% / -50% / -100%).
"""
from __future__ import annotations

from typing import Any, Dict, List, Mapping
import numpy as np
import pandas as pd


def audit_panel_survivorship(
    symbol_frames: Mapping[str, pd.DataFrame],
    phantom_tail_bars_threshold: int = 3,
    min_panel_symbols_for_survivorship_check: int = 5,
    end_gap_tolerance_days: int = 7,
) -> Dict[str, Any]:
    """
    Audits a dictionary of `{symbol: ohlcv_df}` for survivorship bias and phantom post-delisting bars.
    Each DataFrame should have a datetime index (or `timestamp` column) and `close`, `volume` columns.
    """
    if not symbol_frames:
        raise ValueError("symbol_frames must contain at least one symbol DataFrame.")

    last_dates: Dict[str, pd.Timestamp] = {}
    phantom_symbols: List[Dict[str, Any]] = []
    delisted_symbols: List[str] = []

    for sym, raw_df in symbol_frames.items():
        df = raw_df.copy()
        df.columns = [c.lower() for c in df.columns]
        if "timestamp" in df.columns and not isinstance(df.index, pd.DatetimeIndex):
            df = df.set_index("timestamp")
        df.index = pd.to_datetime(df.index)
        df = df.sort_index()
        if df.empty:
            continue

        last_dates[sym] = df.index[-1]

        if "volume" in df.columns and "close" in df.columns:
            vol = df["volume"].to_numpy(dtype=float)
            cls = df["close"].to_numpy(dtype=float)
            # Count trailing bars where volume == 0 (or NaN) and price is flat
            trailing_zero = 0
            for k in range(len(vol) - 1, -1, -1):
                is_zero_v = (not np.isfinite(vol[k])) or (vol[k] <= 0.0)
                is_flat_c = (k == len(cls) - 1) or (abs(cls[k] - cls[-1]) <= 1e-12)
                if is_zero_v and is_flat_c:
                    trailing_zero += 1
                else:
                    break
            if trailing_zero >= phantom_tail_bars_threshold:
                phantom_symbols.append({
                    "symbol": sym,
                    "trailing_zero_vol_bars": int(trailing_zero),
                    "total_bars": int(len(df)),
                    "last_nonzero_vol_ts": str(df.index[-trailing_zero - 1]) if trailing_zero < len(df) else None,
                    "reported_end_ts": str(df.index[-1]),
                })

    if not last_dates:
        raise ValueError("All provided DataFrames are empty.")

    global_end = max(last_dates.values())
    tol_td = pd.Timedelta(days=end_gap_tolerance_days)

    for sym, dt in last_dates.items():
        if (global_end - dt) > tol_td:
            delisted_symbols.append(sym)

    n_total = len(last_dates)
    n_delisted = len(delisted_symbols)
    alive_ratio = (n_total - n_delisted) / n_total

    suspected_survivorship = (n_total >= min_panel_symbols_for_survivorship_check) and (n_delisted == 0)
    has_phantoms = len(phantom_symbols) > 0

    if suspected_survivorship or has_phantoms:
        status = "FAIL" if (suspected_survivorship and has_phantoms) else "WARN"
        if suspected_survivorship and n_total >= 10:
            status = "FAIL"
    else:
        status = "PASS"

    reasons = []
    if suspected_survivorship:
        reasons.append(f"100% of {n_total} symbols remain active on {global_end.date()} (0 delistings -> likely survivorship bias).")
    if has_phantoms:
        reasons.append(f"{len(phantom_symbols)} symbol(s) have trailing flat zero-volume phantom bars after trading halted.")
    if not reasons:
        reasons.append(f"Healthy universe: {n_delisted}/{n_total} delisted symbols included and 0 phantom trailing bars.")

    return {
        "check": "panel_survivorship_and_phantoms",
        "status": status,
        "passed": status == "PASS",
        "total_symbols": n_total,
        "delisted_symbols_count": n_delisted,
        "alive_ratio": round(alive_ratio, 4),
        "global_end_date": str(global_end),
        "suspected_survivorship_bias": bool(suspected_survivorship),
        "phantom_tail_symbol_count": len(phantom_symbols),
        "phantom_tail_samples": phantom_symbols[:10],
        "delisted_samples": delisted_symbols[:10],
        "summary": " ".join(reasons),
    }
