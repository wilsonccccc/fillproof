"""
Engine 9: OHLCV Data Integrity & Corruption Guard.

Catches silent archive corruptions BEFORE a strategy ever runs on them:
  1. Non-monotonic or duplicate timestamps
  2. Missing bars / timestamp gaps relative to inferred median bar interval
  3. OHLC geometric violations (high < max(open, close), low > min(open, close), <= 0 prices)
  4. Volume & taker-buy-volume impossibilities (`volume < 0`, or `buy_volume > volume`,
     such as corrupted archive columns where buy_volume exceeds total volume)
  5. NaN / Inf values in price or volume columns
  6. Isolated extreme glitch spikes (`|ret| > glitch_return_threshold` reverting next bar)
  7. Mid-series zero-volume frozen flat bars.
"""
from __future__ import annotations

from typing import Any, Dict, List
import numpy as np
import pandas as pd


def audit_ohlcv_sanity(
    bars: pd.DataFrame,
    glitch_return_threshold: float = 3.0,
    max_gap_ratio_warn: float = 0.005,
) -> Dict[str, Any]:
    """
    Audits a single OHLCV DataFrame for structural data corruptions.
    Expected columns (case-insensitive): `open`, `high`, `low`, `close` (optional: `volume`,
    `buy_volume` / `taker_buy_volume` / `taker_buy_base_volume`, `timestamp`).
    """
    df = bars.copy()
    df.columns = [c.lower().strip() for c in df.columns]
    for col in ("open", "high", "low", "close"):
        if col not in df.columns:
            raise ValueError(f"bars DataFrame missing required column '{col}'")

    if "timestamp" in df.columns and not isinstance(df.index, pd.DatetimeIndex):
        ts = pd.to_datetime(df["timestamp"])
    elif isinstance(df.index, pd.DatetimeIndex):
        ts = df.index
    else:
        ts = None

    n = len(df)
    if n < 2:
        raise ValueError("Need at least 2 bars for OHLCV sanity audit.")

    issues: List[Dict[str, Any]] = []

    # 1. Timestamp monotonicity, duplicates & gap detection
    dup_ts = 0
    non_mono_ts = 0
    gap_count = 0
    missing_bars_est = 0
    inferred_freq_sec = None
    if ts is not None:
        ts_ns = np.asarray(ts, dtype="datetime64[ns]").astype("int64")
        diffs = np.diff(ts_ns)
        dup_ts = int(np.sum(diffs == 0))
        non_mono_ts = int(np.sum(diffs < 0))
        pos_diffs = diffs[diffs > 0]
        if len(pos_diffs) > 0:
            med_diff = int(np.median(pos_diffs))
            inferred_freq_sec = round(med_diff / 1e9, 2)
            # Flag gaps strictly larger than 1.5x median bar spacing
            gap_mask = pos_diffs > int(med_diff * 1.5)
            gap_count = int(np.sum(gap_mask))
            if gap_count > 0:
                missing_bars_est = int(np.sum(np.round(pos_diffs[gap_mask] / med_diff) - 1))

        if non_mono_ts > 0:
            issues.append({"rule": "NON_MONOTONIC_TIMESTAMP", "severity": "HIGH", "count": non_mono_ts})
        if dup_ts > 0:
            issues.append({"rule": "DUPLICATE_TIMESTAMP", "severity": "HIGH", "count": dup_ts})
        if gap_count > 0:
            gap_ratio = missing_bars_est / max(n + missing_bars_est, 1)
            sev = "HIGH" if gap_ratio > 0.02 else ("MEDIUM" if gap_ratio >= max_gap_ratio_warn else "LOW")
            issues.append({
                "rule": "TIMESTAMP_GAPS",
                "severity": sev,
                "count": gap_count,
                "estimated_missing_bars": missing_bars_est,
                "inferred_interval_sec": inferred_freq_sec,
            })

    # 2. NaN / Inf & non-positive prices
    o = df["open"].to_numpy(dtype=float)
    h = df["high"].to_numpy(dtype=float)
    l = df["low"].to_numpy(dtype=float)
    c = df["close"].to_numpy(dtype=float)

    non_finite_px = int(np.sum(~(np.isfinite(o) & np.isfinite(h) & np.isfinite(l) & np.isfinite(c))))
    non_pos_px = int(np.sum((o <= 0) | (h <= 0) | (l <= 0) | (c <= 0)))
    if non_finite_px > 0:
        issues.append({"rule": "NON_FINITE_PRICE", "severity": "HIGH", "count": non_finite_px})
    if non_pos_px > 0:
        issues.append({"rule": "NON_POSITIVE_PRICE", "severity": "HIGH", "count": non_pos_px})

    # 3. OHLC geometry: low <= min(o, c) <= max(o, c) <= high
    finite_mask = np.isfinite(o) & np.isfinite(h) & np.isfinite(l) & np.isfinite(c)
    hi_bad = int(np.sum(finite_mask & (h + 1e-12 < np.maximum(o, c))))
    lo_bad = int(np.sum(finite_mask & (l - 1e-12 > np.minimum(o, c))))
    hl_bad = int(np.sum(finite_mask & (h + 1e-12 < l)))
    ohlc_violations = hi_bad + lo_bad + hl_bad
    if ohlc_violations > 0:
        issues.append({
            "rule": "OHLC_GEOMETRY_VIOLATION",
            "severity": "HIGH",
            "count": ohlc_violations,
            "high_below_oc": hi_bad,
            "low_above_oc": lo_bad,
            "high_below_low": hl_bad,
        })

    # 4. Volume & Buy-Volume sanity (catches corrupted buy_volume > volume columns!)
    neg_vol = 0
    buy_vol_exceeds = 0
    zero_vol_flat = 0
    if "volume" in df.columns:
        v = df["volume"].to_numpy(dtype=float)
        neg_vol = int(np.sum(np.isfinite(v) & (v < 0.0)))
        if neg_vol > 0:
            issues.append({"rule": "NEGATIVE_VOLUME", "severity": "HIGH", "count": neg_vol})

        # Mid-series zero-volume completely flat candles
        zero_vol_flat = int(np.sum((v <= 0.0) & (np.abs(h - l) <= 1e-12)))
        if zero_vol_flat >= 3:
            issues.append({"rule": "ZERO_VOLUME_FLAT_BARS", "severity": "MEDIUM", "count": zero_vol_flat})

        for bv_col in ("buy_volume", "taker_buy_volume", "taker_buy_base_volume", "taker_buy_base"):
            if bv_col in df.columns:
                bv = df[bv_col].to_numpy(dtype=float)
                bad_bv = int(np.sum(np.isfinite(bv) & np.isfinite(v) & ((bv < -1e-12) | (bv > v + 1e-9))))
                buy_vol_exceeds += bad_bv
                if bad_bv > 0:
                    issues.append({
                        "rule": "BUY_VOLUME_EXCEEDS_TOTAL_VOLUME",
                        "severity": "HIGH",
                        "column": bv_col,
                        "count": bad_bv,
                    })

    # 5. Isolated extreme glitch ticks (huge single-bar jump that immediately reverses)
    glitch_ticks = 0
    if n >= 3:
        prev_c = np.where(c[:-2] > 0, c[:-2], np.nan)
        mid_c = c[1:-1]
        next_c = c[2:]
        jump = np.abs(mid_c / prev_c - 1.0)
        revert = np.abs(next_c / prev_c - 1.0)
        glitch_ticks = int(np.sum(np.isfinite(jump) & (jump > glitch_return_threshold) & (revert < 0.25)))
        if glitch_ticks > 0:
            issues.append({"rule": "ISOLATED_GLITCH_SPIKE", "severity": "HIGH", "count": glitch_ticks})

    high_issues = [x for x in issues if x["severity"] == "HIGH"]
    med_issues = [x for x in issues if x["severity"] == "MEDIUM"]
    status = "FAIL" if high_issues else ("WARN" if med_issues else "PASS")

    return {
        "check": "ohlcv_data_sanity",
        "status": status,
        "passed": status == "PASS",
        "n_bars": n,
        "inferred_interval_sec": inferred_freq_sec,
        "high_severity_count": len(high_issues),
        "issue_count": len(issues),
        "issues": issues,
        "summary": (
            f"Clean OHLCV archive ({n} bars, interval={inferred_freq_sec}s, 0 structural corruptions)."
            if not issues
            else f"DATA CORRUPTION DETECTED: {len(issues)} issue(s) ({len(high_issues)} high severity) across {n} bars: "
            + ", ".join(f"{x['rule']}({x['count']})" for x in issues[:4])
            + "."
        ),
    }
