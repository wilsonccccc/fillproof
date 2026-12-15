"""
Engine 8: Compounding Liquidity Capacity Wall Auditor.

Many small-capital backtests look spectacular on $100-$1,000 by trading thin altcoins or
microcaps, then extrapolate exponential compounding over 12-36 months. In reality, as
capital compounds as W_k = W_0 * (1 + g)^k, required order size rapidly collides with real
market dollar volume participation caps (e.g., 0.1% of trailing 14-bar median dollar volume).

Computes:
  - Per-period deployable capital ceiling across the supplied asset universe
  - Exact month of first liquidity saturation (required capital > deployable capacity)
  - Exact month of hard dollar-profit wall (even catching the best positive moves at max
    deployable size cannot yield the required dollar profit W_k * g)
  - Realistic capacity-capped cumulative wealth vs naive uncapped extrapolation.
"""
from __future__ import annotations

import math
from typing import Any, Dict, List, Mapping, Optional, Union
import numpy as np
import pandas as pd


def _build_dollar_volume_and_gain_panels(
    data: Union[pd.DataFrame, Mapping[str, pd.DataFrame]],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Accepts either:
      - A single OHLCV DataFrame (with `close` and `volume` columns), OR
      - A mapping `{symbol: ohlcv_df}` of multiple assets.
    Returns `(dollar_vol_df, pos_return_df)` aligned on timestamp index.
    """
    frames = {"ASSET": data} if isinstance(data, pd.DataFrame) else dict(data)
    if not frames:
        raise ValueError("Input data must contain at least one OHLCV DataFrame.")

    dv_cols = {}
    ret_cols = {}
    for sym, raw in frames.items():
        df = raw.copy()
        df.columns = [c.lower() for c in df.columns]
        if "timestamp" in df.columns and not isinstance(df.index, pd.DatetimeIndex):
            df = df.set_index("timestamp")
        df.index = pd.to_datetime(df.index)
        df = df.sort_index()
        if "close" not in df.columns or "volume" not in df.columns:
            raise ValueError(f"DataFrame for '{sym}' requires 'close' and 'volume' columns.")
        c = df["close"].astype(float)
        v = df["volume"].astype(float)
        dv_cols[sym] = (c * v).clip(lower=0.0)
        ret_cols[sym] = c.pct_change().fillna(0.0).clip(lower=0.0)

    dv_df = pd.DataFrame(dv_cols).sort_index()
    ret_df = pd.DataFrame(ret_cols).sort_index()
    return dv_df, ret_df


def audit_capacity_wall(
    data: Union[pd.DataFrame, Mapping[str, pd.DataFrame]],
    start_capital: float = 100.0,
    target_monthly_return_pct: float = 60.0,
    max_participation_rate: float = 0.001,
    max_concurrent_positions: int = 1,
    volume_lookback_bars: int = 14,
) -> Dict[str, Any]:
    """
    Audits whether an asset universe's historical dollar volume can physically absorb
    continuous exponential compounding at `target_monthly_return_pct` from `start_capital`.

    Capacity constraint per slot on bar t:
        deployable_slot_usd(t, sym) = max_participation_rate * rolling_median(dollar_vol[sym], lookback)
    """
    if start_capital <= 0:
        raise ValueError("start_capital must be strictly positive.")
    if target_monthly_return_pct <= 0:
        raise ValueError("target_monthly_return_pct must be strictly positive.")
    if not (0.0 < max_participation_rate <= 0.25):
        raise ValueError("max_participation_rate must be in (0, 0.25].")

    dv_df, pos_ret_df = _build_dollar_volume_and_gain_panels(data)
    roll_med_dv = dv_df.rolling(window=max(1, int(volume_lookback_bars)), min_periods=1).median().shift(1)
    roll_med_dv = roll_med_dv.fillna(dv_df)
    slot_cap = roll_med_dv * float(max_participation_rate)

    # Group into UTC calendar months (YYYY-MM) safely for both tz-naive and tz-aware indices
    idx_naive = dv_df.index.tz_localize(None) if getattr(dv_df.index, "tz", None) is not None else dv_df.index
    months = idx_naive.to_period("M")
    unique_months = list(dict.fromkeys(months))
    g = float(target_monthly_return_pct) / 100.0
    k_slots = max(1, int(max_concurrent_positions))

    first_saturation_month: Optional[str] = None
    first_saturation_idx: Optional[int] = None
    first_hard_wall_month: Optional[str] = None
    first_hard_wall_idx: Optional[int] = None
    hard_wall_months_count = 0
    monthly_trace: List[Dict[str, Any]] = []

    for m_idx, period in enumerate(unique_months):
        mask = months == period
        cap_sub = slot_cap.loc[mask].to_numpy(dtype=float)
        ret_sub = pos_ret_df.loc[mask].to_numpy(dtype=float)

        # Max deployable USD across top-k_slots liquid assets on median bar of the month
        sorted_caps = np.sort(np.nan_to_num(cap_sub, nan=0.0), axis=1)[:, ::-1]
        per_bar_deployable = np.sum(sorted_caps[:, : min(k_slots, sorted_caps.shape[1])], axis=1)
        med_deployable = float(np.median(per_bar_deployable)) if len(per_bar_deployable) else 0.0

        # Loose upper bound on monthly dollar profit achievable at max participation:
        # sum over bars of top-k_slots (slot_cap * positive_bar_return)
        bar_max_dollar_gains = np.nan_to_num(cap_sub, nan=0.0) * np.nan_to_num(ret_sub, nan=0.0)
        sorted_gains = np.sort(bar_max_dollar_gains, axis=1)[:, ::-1]
        loose_oracle_profit_usd = float(
            np.sum(sorted_gains[:, : min(k_slots, sorted_gains.shape[1])])
        )

        req_start_cap = start_capital * ((1.0 + g) ** m_idx)
        req_profit_usd = req_start_cap * g
        saturated = req_start_cap > med_deployable
        hard_wall = req_profit_usd > loose_oracle_profit_usd

        if saturated and first_saturation_month is None:
            first_saturation_month = str(period)
            first_saturation_idx = m_idx + 1
        if hard_wall:
            hard_wall_months_count += 1
            if first_hard_wall_month is None:
                first_hard_wall_month = str(period)
                first_hard_wall_idx = m_idx + 1

        monthly_trace.append({
            "month_num": m_idx + 1,
            "month": str(period),
            "required_start_capital_usd": round(req_start_cap, 2),
            "required_profit_usd": round(req_profit_usd, 2),
            "median_deployable_usd": round(med_deployable, 2),
            "loose_oracle_max_profit_usd": round(loose_oracle_profit_usd, 2),
            "saturated": bool(saturated),
            "hard_wall_breached": bool(hard_wall),
        })

    n_months = len(unique_months)
    if first_hard_wall_month is not None:
        status = "FAIL"
    elif first_saturation_month is not None:
        status = "WARN"
    else:
        status = "PASS"

    if first_hard_wall_month is not None:
        hw = monthly_trace[first_hard_wall_idx - 1]
        summary = (
            f"LIQUIDITY WALL HIT in Month {first_hard_wall_idx} ({first_hard_wall_month}): "
            f"compounding +{target_monthly_return_pct:.1f}%/mo from ${start_capital:,.0f} requires "
            f"${hw['required_profit_usd']:,.2f} profit vs loose max capacity ${hw['loose_oracle_max_profit_usd']:,.2f} "
            f"({hard_wall_months_count}/{n_months} months physically unscalable at {max_participation_rate*100:.2f}% vol cap)."
        )
    elif first_saturation_month is not None:
        summary = (
            f"Capital saturates {max_participation_rate*100:.2f}% volume cap in Month {first_saturation_idx} "
            f"({first_saturation_month}); compounding rate must decay thereafter."
        )
    else:
        summary = (
            f"Universe liquidity absorbs +{target_monthly_return_pct:.1f}%/mo compounding from ${start_capital:,.0f} "
            f"across all {n_months} month(s) at {max_participation_rate*100:.2f}% participation."
        )

    return {
        "check": "compounding_capacity_wall",
        "status": status,
        "passed": status == "PASS",
        "n_months": n_months,
        "n_assets": int(dv_df.shape[1]),
        "start_capital_usd": float(start_capital),
        "target_monthly_return_pct": float(target_monthly_return_pct),
        "max_participation_rate": float(max_participation_rate),
        "max_concurrent_positions": k_slots,
        "first_saturation_month_num": first_saturation_idx,
        "first_saturation_month": first_saturation_month,
        "first_hard_wall_month_num": first_hard_wall_idx,
        "first_hard_wall_month": first_hard_wall_month,
        "hard_wall_months_count": hard_wall_months_count,
        "sample_trace": monthly_trace[:12] if len(monthly_trace) <= 12 else (monthly_trace[:4] + monthly_trace[max(4, (first_hard_wall_idx or 5) - 2) : (first_hard_wall_idx or 5) + 3]),
        "summary": summary,
    }
