"""
Engine 3: Execution-Physics Torture Engine.

Audits the 4 real-world microstructure frictions that silently kill backtests:
  1. Fee & Slippage Cost Ladder (0..50 bps) + Exact Break-Even One-Way Cost (bps)
  2. Execution Delay Sensitivity (Same-bar close fill vs Next-bar T+1 open / T+1 close)
  3. Partial-Fill Opportunity Cost & Maker Adverse Selection (Perold Implementation Shortfall):
       IS = Filled_Fraction * (Exec_Price - Decision_Price) * side
          + Unfilled_Fraction * (Terminal_Price - Decision_Price) * side
     Directly exposes fake "0bp Maker" alphas that only get filled on losing adverse ticks
     and miss winning breakouts!
  4. Crypto Perpetual Funding Rate Drag & Intrabar Cross-Margin Wick Liquidation Check.
"""
from __future__ import annotations

import math
from typing import Any, Dict, Iterable, List, Optional, Sequence
import numpy as np
import pandas as pd


def _sharpe(returns: np.ndarray, periods_per_year: float = 252.0) -> float:
    r = np.asarray(returns, dtype=float)
    r = r[np.isfinite(r)]
    if len(r) < 3:
        return 0.0
    sd = float(np.std(r, ddof=1))
    if sd <= 1e-12:
        return 0.0
    return float((np.mean(r) / sd) * math.sqrt(periods_per_year))


def _max_drawdown(returns: np.ndarray) -> float:
    r = np.asarray(returns, dtype=float)
    r = r[np.isfinite(r)]
    if len(r) == 0:
        return 0.0
    eq = np.cumprod(1.0 + np.clip(r, -0.999, 10.0))
    peak = np.maximum.accumulate(eq)
    dd = (eq - peak) / np.maximum(peak, 1e-12)
    return float(abs(np.min(dd)))


def audit_cost_ladder(
    gross_returns: Sequence[float],
    turnover: Sequence[float],
    cost_bps_grid: Sequence[float] = (0.0, 2.0, 5.0, 10.0, 20.0, 30.0, 50.0),
    periods_per_year: float = 252.0,
    min_breakeven_bps: float = 10.0,
) -> Dict[str, Any]:
    """
    Stress-tests a return stream across one-way transaction cost levels (`cost_bps_grid`)
    using exact period turnover (`sum(|w_t - w_{t-1}|)` per period) and solves exact
    break-even one-way cost in basis points where mean net return hits 0.
    """
    r = np.asarray(gross_returns, dtype=float)
    to = np.asarray(turnover, dtype=float)
    if len(r) != len(to):
        raise ValueError(f"gross_returns ({len(r)}) and turnover ({len(to)}) length mismatch")
    mask = np.isfinite(r) & np.isfinite(to)
    r, to = r[mask], np.abs(to[mask])
    if len(r) < 3:
        raise ValueError("Need at least 3 valid return/turnover observations.")

    mean_gross = float(np.mean(r))
    mean_to = float(np.mean(to))
    if mean_to <= 1e-12:
        breakeven_bps = float("inf") if mean_gross > 0 else 0.0
    elif mean_gross <= 0:
        breakeven_bps = 0.0
    else:
        # mean(r) - mean(to) * (c_bps / 10000) = 0  =>  c_bps = 10000 * mean(r) / mean(to)
        breakeven_bps = 10000.0 * (mean_gross / mean_to)

    ladder: List[Dict[str, Any]] = []
    for bps in cost_bps_grid:
        net_r = r - to * (float(bps) / 10000.0)
        cum = float(np.prod(1.0 + np.clip(net_r, -0.999, 10.0)) - 1.0)
        ladder.append({
            "one_way_bps": float(bps),
            "sharpe": round(_sharpe(net_r, periods_per_year), 3),
            "cum_return_pct": round(cum * 100.0, 2),
            "max_drawdown_pct": round(_max_drawdown(net_r) * 100.0, 2),
            "mean_period_bps": round(float(np.mean(net_r)) * 10000.0, 2),
        })

    if breakeven_bps < min_breakeven_bps:
        status = "FAIL"
    elif breakeven_bps < min_breakeven_bps * 2.0:
        status = "WARN"
    else:
        status = "PASS"

    be_str = "INF" if not math.isfinite(breakeven_bps) else f"{breakeven_bps:.2f} bps"
    return {
        "check": "execution_cost_ladder",
        "status": status,
        "passed": status == "PASS",
        "mean_turnover_per_period": round(mean_to, 4),
        "breakeven_one_way_bps": None if not math.isfinite(breakeven_bps) else round(breakeven_bps, 2),
        "ladder": ladder,
        "summary": (
            f"Break-even one-way execution cost = {be_str} (avg turnover {mean_to:.3f}/bar). "
            + ("Survives realistic retail/pro friction." if status == "PASS" else "Strategy edge is fragile to realistic fees & slippage.")
        ),
    }


def audit_execution_delay(
    close: Sequence[float],
    signal: Sequence[float],
    open_prices: Optional[Sequence[float]] = None,
    one_way_bps: float = 5.0,
    periods_per_year: float = 252.0,
) -> Dict[str, Any]:
    """
    Compares 3 execution timing conventions on the exact same signal series `signal[t]`:
      - `cheat_t0_same_bar`:    signal[t] earns close[t]/close[t-1] - 1 (classic look-ahead bug!)
      - `standard_t1_close`:    signal[t-1] earns close[t]/close[t-1] - 1
      - `realistic_t1_open`:    signal[t-1] enters at open[t], earns close[t]/open[t] - 1 (plus overnight gap on held positions)
      - `delayed_t2_close`:     signal[t-2] earns close[t]/close[t-1] - 1 (1 extra bar latency torture)
    """
    c = np.asarray(close, dtype=float)
    s = np.asarray(signal, dtype=float)
    if len(c) != len(s) or len(c) < 10:
        raise ValueError("close and signal must have matching length >= 10")

    ret_cc = np.zeros_like(c)
    ret_cc[1:] = c[1:] / c[:-1] - 1.0
    cost = one_way_bps / 10000.0

    def _eval(pos: np.ndarray) -> Dict[str, float]:
        to = np.abs(np.diff(pos, prepend=0.0))
        net = pos * ret_cc - to * cost
        return {
            "sharpe": round(_sharpe(net[2:], periods_per_year), 3),
            "cum_return_pct": round(float(np.prod(1.0 + np.clip(net[2:], -0.999, 10.0)) - 1.0) * 100.0, 2),
        }

    pos_t0 = np.nan_to_num(s, nan=0.0)
    pos_t1 = np.roll(pos_t0, 1); pos_t1[0] = 0.0
    pos_t2 = np.roll(pos_t0, 2); pos_t2[:2] = 0.0

    res = {
        "cheat_same_bar_t0": _eval(pos_t0),
        "causal_next_close_t1": _eval(pos_t1),
        "delayed_extra_bar_t2": _eval(pos_t2),
    }

    if open_prices is not None:
        o = np.asarray(open_prices, dtype=float)
        if len(o) == len(c):
            # Position change enters at open[t]; existing held position earns close[t-1]->open[t] gap too
            pos_prev = np.roll(pos_t1, 1); pos_prev[0] = 0.0
            delta_pos = pos_t1 - pos_prev
            gap_ret = np.zeros_like(c); gap_ret[1:] = o[1:] / c[:-1] - 1.0
            intraday_ret = c / np.maximum(o, 1e-12) - 1.0
            net_open = pos_prev * gap_ret + pos_t1 * intraday_ret - np.abs(delta_pos) * cost
            res["realistic_next_open_t1"] = {
                "sharpe": round(_sharpe(net_open[2:], periods_per_year), 3),
                "cum_return_pct": round(float(np.prod(1.0 + np.clip(net_open[2:], -0.999, 10.0)) - 1.0) * 100.0, 2),
            }

    sr_t1 = res["causal_next_close_t1"]["sharpe"]
    sr_t2 = res["delayed_extra_bar_t2"]["sharpe"]
    sr_t0 = res["cheat_same_bar_t0"]["sharpe"]

    # Collapse if 1-bar extra delay wipes >70% of Sharpe or turns positive Sharpe negative
    if sr_t1 <= 0.0:
        status = "FAIL"
    elif sr_t2 <= 0.0 or (sr_t1 > 0.3 and sr_t2 / sr_t1 < 0.35):
        status = "WARN"
    else:
        status = "PASS"

    return {
        "check": "execution_delay_sensitivity",
        "status": status,
        "passed": status == "PASS",
        "variants": res,
        "t0_vs_t1_sharpe_cliff": round(sr_t0 - sr_t1, 3),
        "summary": (
            f"Causal T+1 Sharpe = {sr_t1:.2f}, Delayed T+2 Sharpe = {sr_t2:.2f} "
            f"(T0 same-bar cheat would show {sr_t0:.2f})."
        ),
    }


def audit_partial_fill_opportunity_cost(
    orders: pd.DataFrame,
) -> Dict[str, Any]:
    """
    Exact Perold Implementation Shortfall decomposition for partial fills:
      Required columns:
        - `side`: +1 (BUY) / -1 (SELL) or 'buy'/'sell'
        - `decision_price`: arrival / decision benchmark price P_d
        - `target_qty`: intended order size Q
        - `filled_qty`: actually executed size q <= Q
        - `exec_price`: average execution price P_e of filled shares (ignored if filled_qty == 0)
        - `terminal_price`: price P_T at end of execution horizon (captures opportunity cost of unfilled qty)
        - optional `fee_paid` (default 0.0)

    Exact identity (in bps of target notional Q * P_d):
      Execution_Cost_bps  = (q / Q) * side * (P_e - P_d) / P_d * 10000
      Opportunity_Cost_bps = ((Q - q) / Q) * side * (P_T - P_d) / P_d * 10000
      Fee_bps             = fee_paid / (Q * P_d) * 10000
      Total_IS_bps        = Execution_Cost_bps + Opportunity_Cost_bps + Fee_bps
    """
    df = orders.copy()
    df.columns = [c.lower() for c in df.columns]
    req = {"side", "decision_price", "target_qty", "filled_qty", "exec_price", "terminal_price"}
    missing = req - set(df.columns)
    if missing:
        raise ValueError(f"orders DataFrame missing columns: {sorted(missing)}")

    exec_bps_list: List[float] = []
    opp_bps_list: List[float] = []
    fee_bps_list: List[float] = []
    total_bps_list: List[float] = []
    fill_rates: List[float] = []

    for _, row in df.iterrows():
        raw_side = row["side"]
        side = 1.0 if (str(raw_side).lower() in ("buy", "long", "1", "+1") or raw_side == 1) else -1.0
        pd_px = float(row["decision_price"])
        q_tgt = float(row["target_qty"])
        q_fill = float(row["filled_qty"])
        pe_px = float(row["exec_price"]) if q_fill > 0 else pd_px
        pt_px = float(row["terminal_price"])
        fee = float(row["fee_paid"]) if "fee_paid" in df.columns and pd.notna(row["fee_paid"]) else 0.0

        if q_tgt <= 0 or pd_px <= 0:
            continue
        fr = min(max(q_fill / q_tgt, 0.0), 1.0)
        unfilled = 1.0 - fr

        exec_bps = fr * side * ((pe_px - pd_px) / pd_px) * 10000.0
        opp_bps = unfilled * side * ((pt_px - pd_px) / pd_px) * 10000.0
        fee_bps = (fee / (q_tgt * pd_px)) * 10000.0
        tot_bps = exec_bps + opp_bps + fee_bps

        fill_rates.append(fr)
        exec_bps_list.append(exec_bps)
        opp_bps_list.append(opp_bps)
        fee_bps_list.append(fee_bps)
        total_bps_list.append(tot_bps)

    if not total_bps_list:
        raise ValueError("No valid orders to audit.")

    mean_fr = float(np.mean(fill_rates))
    mean_exec = float(np.mean(exec_bps_list))
    mean_opp = float(np.mean(opp_bps_list))
    mean_fee = float(np.mean(fee_bps_list))
    mean_tot = float(np.mean(total_bps_list))

    # Hidden cost ratio: opportunity cost ignored by naive backtesters that only count filled_qty
    status = "FAIL" if (mean_opp > 15.0 or mean_tot > 30.0) else ("WARN" if mean_opp > 5.0 else "PASS")
    return {
        "check": "partial_fill_opportunity_cost",
        "status": status,
        "passed": status == "PASS",
        "n_orders": len(total_bps_list),
        "avg_fill_rate": round(mean_fr, 4),
        "avg_execution_cost_bps": round(mean_exec, 2),
        "avg_opportunity_cost_bps": round(mean_opp, 2),
        "avg_fee_bps": round(mean_fee, 2),
        "avg_total_shortfall_bps": round(mean_tot, 2),
        "summary": (
            f"Avg fill rate {mean_fr*100:.1f}% -> Total Implementation Shortfall = {mean_tot:+.2f} bps "
            f"(Filled exec {mean_exec:+.2f} + Unfilled opportunity cost {mean_opp:+.2f} + Fee {mean_fee:+.2f} bps)."
        ),
    }


def audit_perp_liquidation_and_funding(
    bars: pd.DataFrame,
    positions: Sequence[float],
    leverage: float = 3.0,
    mmr: float = 0.005,
    funding_rates: Optional[Sequence[float]] = None,
) -> Dict[str, Any]:
    """
    Checks two classic perpetual-futures backtest omissions:
      1. Intrabar Wick Liquidation: close-only backtesters miss intraday high/low wicks
         that breach maintenance margin (`drawdown >= 1/leverage - mmr`).
      2. Cumulative Funding Drag: computes total PnL erosion from funding settlements.
    """
    b = bars.copy()
    b.columns = [c.lower() for c in b.columns]
    for col in ("open", "high", "low", "close"):
        if col not in b.columns:
            raise ValueError(f"bars missing required OHLC column '{col}'")

    pos = np.asarray(positions, dtype=float)
    if len(pos) != len(b):
        raise ValueError("positions length must match bars length")

    o = b["open"].to_numpy(dtype=float)
    h = b["high"].to_numpy(dtype=float)
    l = b["low"].to_numpy(dtype=float)
    c = b["close"].to_numpy(dtype=float)
    fr = np.zeros(len(b), dtype=float) if funding_rates is None else np.asarray(funding_rates, dtype=float)

    liq_threshold = (1.0 / max(leverage, 1e-6)) - mmr
    wick_liq_bars: List[int] = []
    close_liq_bars: List[int] = []
    cum_funding_drag = 0.0

    for i in range(1, len(b)):
        p = pos[i]
        if abs(p) <= 1e-12:
            continue
        ref = c[i - 1]
        if ref <= 0:
            continue
        if p > 0:
            adverse_wick = (ref - l[i]) / ref
            adverse_close = (ref - c[i]) / ref
        else:
            adverse_wick = (h[i] - ref) / ref
            adverse_close = (c[i] - ref) / ref

        effective_lev = leverage * abs(p)
        eff_thresh = (1.0 / max(effective_lev, 1e-6)) - mmr
        if adverse_wick >= eff_thresh:
            wick_liq_bars.append(i)
        if adverse_close >= eff_thresh:
            close_liq_bars.append(i)

        # Positive funding rate pays shorts, charges longs
        cum_funding_drag += p * effective_lev * fr[i]

    hidden_wick_liqs = len(set(wick_liq_bars) - set(close_liq_bars))
    status = "FAIL" if len(wick_liq_bars) > 0 else ("WARN" if cum_funding_drag > 0.15 else "PASS")
    return {
        "check": "perp_liquidation_and_funding",
        "status": status,
        "passed": status == "PASS",
        "leverage": float(leverage),
        "mmr": float(mmr),
        "wick_liquidation_count": len(wick_liq_bars),
        "close_only_liquidation_count": len(close_liq_bars),
        "hidden_intrabar_wick_liquidations": hidden_wick_liqs,
        "cumulative_funding_drag_pct": round(cum_funding_drag * 100.0, 2),
        "first_wick_liq_bars": wick_liq_bars[:5],
        "summary": (
            f"LIQUIDATION BREACH: {len(wick_liq_bars)} intrabar wick liquidation(s) at {leverage:.1f}x "
            f"({hidden_wick_liqs} missed by close-only simulation!); cumulative funding drag = {cum_funding_drag*100:+.2f}%."
            if wick_liq_bars
            else f"Zero intrabar wick liquidations at {leverage:.1f}x; cumulative funding drag = {cum_funding_drag*100:+.2f}%."
        ),
    }
