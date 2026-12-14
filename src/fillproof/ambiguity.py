"""
Engine 2: OHLC Same-Bar Stop-Loss / Take-Profit Ambiguity Quantifier.

When backtesting on OHLC bars (1H, 4H, 1D), a single candle can contain BOTH the
stop-loss price AND the take-profit price (or entry price AND initial stop) inside
its [low, high] range. Without sub-bar tick/1m data, the chronological ordering is
fundamentally UNKNOWABLE.

Many naive backtesters silently assume favorable ordering (TP-first or entry-then-pump),
creating phantom profits. This auditor quantifies:
  - Exact count & share of trades with intrabar SL/TP or Entry/SL collision
  - Optimistic (TP-first) vs Pessimistic (SL-first) cumulative PnL
  - Ambiguity PnL Dependency: fraction of claimed net profit dependent on unverifiable bar ordering
"""
from __future__ import annotations

from typing import Any, Dict, List
import numpy as np
import pandas as pd


def audit_ohlc_ambiguity(
    bars: pd.DataFrame,
    trades: pd.DataFrame,
    fee_bps_roundtrip: float = 0.0,
    max_ambiguity_pnl_share: float = 0.25,
) -> Dict[str, Any]:
    """
    Audits trade logs against OHLC bars for same-bar Stop-Loss / Take-Profit collisions.

    Required `bars` columns (case-insensitive): `open`, `high`, `low`, `close` indexed by timestamp
    (or containing a `timestamp` column).

    Required `trades` columns:
      - `entry_time`, `exit_time` (matching `bars` index/timestamp)
      - `side` ('long'/'short' or 1/-1)
      - `entry_price`, `stop_loss`, `take_profit`
      - optional `claimed_pnl_pct` (if omitted, uses optimistic TP-first baseline for comparison)
    """
    b = bars.copy()
    b.columns = [c.lower() for c in b.columns]
    if "timestamp" in b.columns and not isinstance(b.index, pd.DatetimeIndex):
        b = b.set_index("timestamp")
    b.index = pd.to_datetime(b.index)
    b = b.sort_index()

    t = trades.copy()
    t.columns = [c.lower() for c in t.columns]
    req_cols = {"entry_time", "exit_time", "side", "entry_price", "stop_loss", "take_profit"}
    missing = req_cols - set(t.columns)
    if missing:
        raise ValueError(f"trades DataFrame missing required columns: {sorted(missing)}")

    fee_frac = fee_bps_roundtrip / 10000.0
    ambiguous_trades: List[Dict[str, Any]] = []
    entry_bar_collisions = 0
    opt_rets: List[float] = []
    pes_rets: List[float] = []
    claimed_rets: List[float] = []

    for idx, row in t.iterrows():
        t0 = pd.to_datetime(row["entry_time"])
        t1 = pd.to_datetime(row["exit_time"])
        raw_side = row["side"]
        is_long = (str(raw_side).lower() in ("long", "buy", "1", "+1")) or (raw_side == 1)
        ep = float(row["entry_price"])
        sl = float(row["stop_loss"])
        tp = float(row["take_profit"])

        window = b.loc[(b.index >= t0) & (b.index <= t1)]
        if window.empty:
            continue

        tp_ret = ((tp - ep) / ep if is_long else (ep - tp) / ep) - fee_frac
        sl_ret = ((sl - ep) / ep if is_long else (ep - sl) / ep) - fee_frac

        # Walk bars chronologically to find first bar touching SL or TP
        opt_outcome = None
        pes_outcome = None
        collision_bar = None

        for bar_ts, bar in window.iterrows():
            hi = float(bar["high"])
            lo = float(bar["low"])
            hit_sl = (lo <= sl) if is_long else (hi >= sl)
            hit_tp = (hi >= tp) if is_long else (lo <= tp)

            if bar_ts == window.index[0] and hit_sl:
                entry_bar_collisions += 1

            if hit_sl and hit_tp:
                if opt_outcome is None:
                    opt_outcome = tp_ret
                if pes_outcome is None:
                    pes_outcome = sl_ret
                if collision_bar is None:
                    collision_bar = str(bar_ts)
                break
            elif hit_tp:
                if opt_outcome is None:
                    opt_outcome = tp_ret
                if pes_outcome is None:
                    pes_outcome = tp_ret
                break
            elif hit_sl:
                if opt_outcome is None:
                    opt_outcome = sl_ret
                if pes_outcome is None:
                    pes_outcome = sl_ret
                break

        # If neither SL nor TP hit in window, close at final bar close
        if opt_outcome is None or pes_outcome is None:
            last_c = float(window["close"].iloc[-1])
            mkt_ret = ((last_c - ep) / ep if is_long else (ep - last_c) / ep) - fee_frac
            if opt_outcome is None:
                opt_outcome = mkt_ret
            if pes_outcome is None:
                pes_outcome = mkt_ret

        opt_rets.append(opt_outcome)
        pes_rets.append(pes_outcome)
        claimed = float(row["claimed_pnl_pct"]) if "claimed_pnl_pct" in t.columns and pd.notna(row["claimed_pnl_pct"]) else opt_outcome
        claimed_rets.append(claimed)

        if collision_bar is not None:
            ambiguous_trades.append({
                "trade_idx": int(idx) if isinstance(idx, (int, np.integer)) else str(idx),
                "collision_bar": collision_bar,
                "side": "LONG" if is_long else "SHORT",
                "entry": round(ep, 6),
                "stop_loss": round(sl, 6),
                "take_profit": round(tp, 6),
                "optimistic_ret_pct": round(opt_outcome * 100.0, 3),
                "pessimistic_ret_pct": round(pes_outcome * 100.0, 3),
                "spread_pct": round((opt_outcome - pes_outcome) * 100.0, 3),
            })

    n_trades = len(opt_rets)
    if n_trades == 0:
        return {
            "check": "ohlc_same_bar_ambiguity",
            "status": "WARN",
            "passed": False,
            "n_trades": 0,
            "summary": "No overlapping bars found for supplied trade timestamps.",
        }

    opt_arr = np.asarray(opt_rets, dtype=float)
    pes_arr = np.asarray(pes_rets, dtype=float)
    clm_arr = np.asarray(claimed_rets, dtype=float)

    opt_cum = float(np.prod(1.0 + opt_arr) - 1.0)
    pes_cum = float(np.prod(1.0 + pes_arr) - 1.0)
    clm_cum = float(np.prod(1.0 + clm_arr) - 1.0)

    opt_sum = float(np.sum(opt_arr))
    pes_sum = float(np.sum(pes_arr))
    pnl_gap = opt_sum - pes_sum
    ambiguity_pnl_share = (pnl_gap / max(abs(opt_sum), 1e-9)) if opt_sum > 0 else (1.0 if pnl_gap > 0 else 0.0)
    ambiguous_rate = len(ambiguous_trades) / n_trades
    sign_flips = (opt_cum > 0.0) and (pes_cum <= 0.0)

    if sign_flips or ambiguity_pnl_share > max_ambiguity_pnl_share:
        status = "FAIL"
    elif len(ambiguous_trades) > 0:
        status = "WARN"
    else:
        status = "PASS"

    return {
        "check": "ohlc_same_bar_ambiguity",
        "status": status,
        "passed": status == "PASS",
        "n_trades": n_trades,
        "ambiguous_trade_count": len(ambiguous_trades),
        "ambiguous_trade_rate": round(ambiguous_rate, 4),
        "entry_bar_stop_collisions": int(entry_bar_collisions),
        "optimistic_cum_return_pct": round(opt_cum * 100.0, 2),
        "pessimistic_cum_return_pct": round(pes_cum * 100.0, 2),
        "claimed_cum_return_pct": round(clm_cum * 100.0, 2),
        "ambiguity_pnl_dependency": round(ambiguity_pnl_share, 4),
        "profit_sign_flips_under_worst_case": bool(sign_flips),
        "sample_collisions": ambiguous_trades[:10],
        "summary": (
            f"Zero same-bar SL/TP collisions across {n_trades} trades."
            if status == "PASS"
            else (
                f"CRITICAL INTRABAR AMBIGUITY: {len(ambiguous_trades)}/{n_trades} trades hit BOTH SL & TP in one candle "
                f"(Optimistic {opt_cum*100:+.1f}% vs Pessimistic {pes_cum*100:+.1f}%; "
                f"PnL dependency = {ambiguity_pnl_share*100:.1f}%)."
            )
        ),
    }
