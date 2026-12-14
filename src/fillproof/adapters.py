"""
Framework & Broker Export Adapters for FillProof.

Zero-friction loaders for popular retail & pro quantitative workflows:
  1. TradingView Strategy Tester ("List of Trades" CSV export)
  2. Freqtrade Backtest JSON export (`backtest-result-*.json`)
  3. VectorBT / Backtrader style boolean `entries` / `exits` signal audit
"""
from __future__ import annotations

import json
import re
from typing import Any, Dict, List, Optional, Sequence
import numpy as np
import pandas as pd

from .execution import audit_cost_ladder, audit_execution_delay
from .statistics import compute_deflated_sharpe, audit_luck_concentration


def _clean_float(val: Any) -> float:
    if isinstance(val, (int, float, np.number)):
        return float(val)
    s = str(val).strip().replace(",", "").replace("%", "").replace("$", "")
    m = re.search(r"[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?", s)
    if not m:
        return float("nan")
    return float(m.group(0))


def load_tradingview_trades_csv(csv_path: str) -> pd.DataFrame:
    """
    Parses a TradingView Strategy Tester 'List of Trades' CSV export into a paired
    one-row-per-trade DataFrame compatible with `audit_ohlc_ambiguity` and `audit_luck_concentration`.

    TradingView exports two rows per completed trade sharing the same `Trade #`:
      - Entry row: `Type` starts with 'Entry Long' / 'Entry Short'
      - Exit row:  `Type` starts with 'Exit Long' / 'Exit Short'
    """
    raw = pd.read_csv(csv_path)
    cols = {c.lower().strip(): c for c in raw.columns}

    def _find_col(candidates: Sequence[str]) -> Optional[str]:
        for cand in candidates:
            for lc, orig in cols.items():
                if cand in lc:
                    return orig
        return None

    c_id = _find_col(["trade #", "trade_id", "trade"])
    c_type = _find_col(["type"])
    c_dt = _find_col(["date/time", "date", "time"])
    c_px = _find_col(["price"])
    c_pnl_pct = _find_col(["profit %", "p&l %", "return %", "pnl %"])

    if not all([c_id, c_type, c_dt, c_px]):
        raise ValueError(
            f"Unrecognized TradingView CSV columns: {list(raw.columns)}. "
            "Expected at least Trade #, Type, Date/Time, and Price columns."
        )

    paired: List[Dict[str, Any]] = []
    for tid, grp in raw.groupby(c_id, sort=False):
        entry_rows = grp[grp[c_type].astype(str).str.lower().str.contains("entry")]
        exit_rows = grp[grp[c_type].astype(str).str.lower().str.contains("exit")]
        if entry_rows.empty or exit_rows.empty:
            continue
        er = entry_rows.iloc[0]
        xr = exit_rows.iloc[-1]
        is_short = "short" in str(er[c_type]).lower()
        ep = _clean_float(er[c_px])
        xp = _clean_float(xr[c_px])
        if c_pnl_pct is not None and pd.notna(xr[c_pnl_pct]):
            ret = _clean_float(xr[c_pnl_pct]) / 100.0
        else:
            ret = ((ep - xp) / ep) if is_short else ((xp - ep) / ep)

        paired.append({
            "trade_id": tid,
            "side": "short" if is_short else "long",
            "entry_time": pd.to_datetime(er[c_dt]),
            "exit_time": pd.to_datetime(xr[c_dt]),
            "entry_price": ep,
            "exit_price": xp,
            "claimed_pnl_pct": ret,
        })

    if not paired:
        raise ValueError("No complete Entry+Exit trade pairs found in TradingView CSV.")
    return pd.DataFrame(paired)


def load_freqtrade_backtest_json(json_path: str, strategy_name: Optional[str] = None) -> pd.DataFrame:
    """
    Parses a Freqtrade backtest JSON output (`strategy -> <name> -> trades`) into a
    standardized trades DataFrame with `entry_time`, `exit_time`, `side`, `entry_price`,
    `exit_price`, `stop_loss`, and `claimed_pnl_pct`.
    """
    with open(json_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    strat_map = data.get("strategy", data)
    if not isinstance(strat_map, dict) or not strat_map:
        raise ValueError("Invalid Freqtrade backtest JSON: missing 'strategy' mapping.")

    if strategy_name is None:
        strategy_name = next(iter(strat_map.keys()))
    if strategy_name not in strat_map:
        raise ValueError(f"Strategy '{strategy_name}' not found. Available: {list(strat_map.keys())}")

    trades_raw = strat_map[strategy_name].get("trades", [])
    if not trades_raw:
        raise ValueError(f"Strategy '{strategy_name}' contains 0 trades.")

    rows: List[Dict[str, Any]] = []
    for i, tr in enumerate(trades_raw):
        is_short = bool(tr.get("is_short", False))
        ep = float(tr["open_rate"])
        xp = float(tr["close_rate"])
        sl = tr.get("stop_loss_abs")
        if sl is None:
            sl_ratio = float(tr.get("stop_loss_ratio", -0.05))
            sl = ep * (1.0 - sl_ratio) if is_short else ep * (1.0 + sl_ratio)
        # Approximate implied target from exit when positive
        tp = xp if ((xp > ep and not is_short) or (xp < ep and is_short)) else (ep * 0.90 if is_short else ep * 1.10)
        rows.append({
            "trade_id": i + 1,
            "pair": tr.get("pair", ""),
            "side": "short" if is_short else "long",
            "entry_time": pd.to_datetime(tr["open_date"]),
            "exit_time": pd.to_datetime(tr["close_date"]),
            "entry_price": ep,
            "exit_price": xp,
            "stop_loss": float(sl),
            "take_profit": float(tp),
            "claimed_pnl_pct": float(tr.get("profit_ratio", (ep - xp) / ep if is_short else (xp - ep) / ep)),
            "exit_reason": tr.get("exit_reason", ""),
        })
    return pd.DataFrame(rows)


def audit_vectorbt_signals(
    close: Sequence[float],
    entries: Sequence[bool],
    exits: Sequence[bool],
    open_prices: Optional[Sequence[float]] = None,
    n_trials: int = 1,
    one_way_bps: float = 10.0,
    periods_per_year: float = 252.0,
) -> List[Dict[str, Any]]:
    """
    Converts VectorBT / Backtrader boolean `entries` & `exits` arrays into a causal
    position series and runs FillProof's Execution Delay + Cost Ladder + DSR + Luck checks.
    """
    c = np.asarray(close, dtype=float)
    ent = np.asarray(entries, dtype=bool)
    ext = np.asarray(exits, dtype=bool)
    if not (len(c) == len(ent) == len(ext)):
        raise ValueError("close, entries, and exits must have the same length.")

    pos = np.zeros(len(c), dtype=float)
    in_pos = False
    for i in range(len(c)):
        if in_pos and ext[i]:
            in_pos = False
        elif (not in_pos) and ent[i]:
            in_pos = True
        pos[i] = 1.0 if in_pos else 0.0

    # Causal T+1 return series
    ret_cc = np.zeros_like(c)
    ret_cc[1:] = c[1:] / c[:-1] - 1.0
    pos_t1 = np.roll(pos, 1)
    pos_t1[0] = 0.0
    gross_r = pos_t1 * ret_cc
    turnover = np.abs(np.diff(pos_t1, prepend=0.0))
    net_r = gross_r - turnover * (one_way_bps / 10000.0)

    return [
        audit_execution_delay(c, pos, open_prices=open_prices, one_way_bps=one_way_bps, periods_per_year=periods_per_year),
        audit_cost_ladder(gross_r, turnover, periods_per_year=periods_per_year),
        compute_deflated_sharpe(net_r, n_trials=n_trials, periods_per_year=periods_per_year),
        audit_luck_concentration(net_r, remove_top_k=3, periods_per_year=periods_per_year),
    ]
