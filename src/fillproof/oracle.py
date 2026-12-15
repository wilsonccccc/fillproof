"""
Engine 7: Dynamic-Programming Omniscient Oracle Upper Bound.

Before spending months searching for a signal or tuning parameters, answer a simpler
mathematical question first:
    "Even if I were an OMNISCIENT ORACLE who knew EVERY future price in advance,
     what is the maximum return achievable on this asset universe under realistic
     transaction fees and a finite trade-segment budget?"

Implements exact O(T * A * K) dynamic programming (starting from 1.0 cash, linear
one-way fee c = one_way_bps / 10000, switching A -> B via cash paying (1-c)^2):
  1. Unlimited-segment omniscient maximum return (`oracle_max_return_pct`)
  2. Segment-constrained maximum return for K in `segment_budgets` (e.g., 1, 3, 6, 10)
     and exact minimum segments needed to reach `target_return_pct`
  3. Critical one-way fee threshold (`critical_one_way_bps`) where even an omniscient
     oracle drops below `target_return_pct`
  4. Optional impossible-claim check: flags any backtest whose `claimed_return_pct`
     exceeds the omniscient oracle bound (proves price/fee/accounting corruption!).
"""
from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union
import numpy as np
import pandas as pd


def _normalize_price_matrix(prices: Union[pd.DataFrame, pd.Series, np.ndarray, Sequence[float]]) -> np.ndarray:
    if isinstance(prices, pd.DataFrame):
        mat = prices.select_dtypes(include=[np.number]).to_numpy(dtype=float)
    elif isinstance(prices, pd.Series):
        mat = prices.to_numpy(dtype=float).reshape(-1, 1)
    else:
        arr = np.asarray(prices, dtype=float)
        mat = arr.reshape(-1, 1) if arr.ndim == 1 else arr
    if mat.ndim != 2 or mat.shape[0] < 2 or mat.shape[1] < 1:
        raise ValueError(f"Expected price matrix (T>=2, A>=1), got shape {mat.shape}")
    if not np.all(np.isfinite(mat)) or np.any(mat <= 0.0):
        raise ValueError("All prices must be finite and strictly positive.")
    return mat


def _dp_unlimited_oracle(mat: np.ndarray, fee_frac: float, force_exit_end: bool = True) -> float:
    """Exact O(T * A) DP for max terminal wealth from 1.0 cash with unlimited segments."""
    t_len, n_assets = mat.shape
    keep = 1.0 - fee_frac
    cash = 1.0
    hold = np.full(n_assets, keep, dtype=float)  # enter asset a at t=0 from cash

    for t in range(1, t_len):
        rel = mat[t] / mat[t - 1]
        mtm = hold * rel
        best_sell = float(np.max(mtm)) * keep
        cash = max(cash, best_sell)
        hold = np.maximum(mtm, cash * keep)

    if force_exit_end:
        return max(cash, float(np.max(hold)) * keep)
    return max(cash, float(np.max(hold)))


def _dp_segment_oracle(
    mat: np.ndarray,
    fee_frac: float,
    max_segments: int,
    force_exit_end: bool = True,
) -> List[float]:
    """
    Exact O(T * A * K) DP returning list `best_wealth[k]` for k = 0..max_segments,
    where a segment is a continuous holding of a single non-cash asset (switching A -> B
    via cash ends segment k-1 and starts segment k).
    """
    t_len, n_assets = mat.shape
    keep = 1.0 - fee_frac
    k_max = max(0, int(max_segments))

    cash = np.ones(k_max + 1, dtype=float)  # cash[k]: max cash after <= k segments
    hold = np.full((k_max + 1, n_assets), -1.0, dtype=float)  # hold[k, a]: active in k-th segment
    if k_max >= 1:
        hold[1, :] = keep  # entering any asset at t=0 begins segment 1

    for t in range(1, t_len):
        rel = mat[t] / mat[t - 1]
        new_cash = cash.copy()
        new_hold = np.full_like(hold, -1.0)

        # Mark existing active holdings to market and compute liquidation into same segment count k
        mtm = np.where(hold > 0.0, hold * rel[None, :], -1.0)
        for k in range(1, k_max + 1):
            best_sell_k = float(np.max(mtm[k])) * keep if np.any(mtm[k] > 0.0) else -1.0
            new_cash[k] = max(cash[k], new_cash[k - 1], best_sell_k)

        # Continue holding in segment k OR open new segment k from cash[k-1]
        for k in range(1, k_max + 1):
            enter_val = new_cash[k - 1] * keep
            new_hold[k] = np.maximum(mtm[k], enter_val)

        cash = new_cash
        hold = new_hold

    out = [1.0]
    for k in range(1, k_max + 1):
        best_hold = float(np.max(hold[k])) if np.any(hold[k] > 0.0) else 0.0
        end_val = max(cash[k], best_hold * keep) if force_exit_end else max(cash[k], best_hold)
        out.append(max(out[-1], end_val))
    return out


def audit_oracle_upper_bound(
    prices: Union[pd.DataFrame, pd.Series, np.ndarray, Sequence[float]],
    one_way_bps: float = 15.0,
    target_return_pct: Optional[float] = None,
    claimed_return_pct: Optional[float] = None,
    segment_budgets: Sequence[int] = (1, 3, 6, 10, 20),
    force_exit_end: bool = True,
) -> Dict[str, Any]:
    """
    Computes the omniscient Dynamic-Programming upper bound on a single-asset or multi-asset
    price panel under linear one-way transaction costs.

    Status rules:
      - FAIL if `claimed_return_pct` exceeds the omniscient bound (mathematically impossible!).
      - FAIL if `target_return_pct` exceeds the unlimited-segment omniscient bound (no causal
        strategy in this universe/fee regime can EVER reach `target_return_pct`!).
      - WARN if `target_return_pct` is only reachable with >10 omniscient trades or critical
        fee margin is tight.
      - PASS otherwise (note: PASS only means the universe has enough volatility; it does NOT
        prove a causal signal exists).
    """
    mat = _normalize_price_matrix(prices)
    fee_frac = float(one_way_bps) / 10000.0
    if fee_frac < 0.0 or fee_frac >= 0.5:
        raise ValueError("one_way_bps must be in [0, 5000).")

    max_wealth = _dp_unlimited_oracle(mat, fee_frac, force_exit_end=force_exit_end)
    zero_fee_wealth = _dp_unlimited_oracle(mat, 0.0, force_exit_end=force_exit_end)
    oracle_max_pct = (max_wealth - 1.0) * 100.0
    zero_fee_pct = (zero_fee_wealth - 1.0) * 100.0

    max_k = max(segment_budgets) if segment_budgets else 10
    # Cap DP segment search cleanly at T//2 + 1 to stay fast
    eff_max_k = min(max(int(max_k), 25), max(1, mat.shape[0] // 2 + 1))
    seg_wealths = _dp_segment_oracle(mat, fee_frac, eff_max_k, force_exit_end=force_exit_end)

    by_segments = {
        str(k): round((seg_wealths[min(k, eff_max_k)] - 1.0) * 100.0, 2)
        for k in segment_budgets
    }

    min_segments_for_target: Optional[int] = None
    critical_bps: Optional[float] = None
    target_impossible = False
    claimed_impossible = False

    if target_return_pct is not None:
        tgt_w = 1.0 + float(target_return_pct) / 100.0
        target_impossible = max_wealth + 1e-12 < tgt_w
        if not target_impossible:
            for k in range(1, len(seg_wealths)):
                if seg_wealths[k] + 1e-12 >= tgt_w:
                    min_segments_for_target = k
                    break
        # Binary-search critical one-way bps where unlimited oracle hits target
        if zero_fee_wealth + 1e-12 < tgt_w:
            critical_bps = 0.0
        else:
            lo, hi = 0.0, 0.25  # 0 to 2500 bps
            for _ in range(40):
                mid = 0.5 * (lo + hi)
                if _dp_unlimited_oracle(mat, mid, force_exit_end=force_exit_end) >= tgt_w:
                    lo = mid
                else:
                    hi = mid
            critical_bps = round(0.5 * (lo + hi) * 10000.0, 2)

    if claimed_return_pct is not None:
        claimed_impossible = float(claimed_return_pct) > (oracle_max_pct + 1e-6)

    if claimed_impossible or target_impossible:
        status = "FAIL"
    elif target_return_pct is not None and (min_segments_for_target is None or min_segments_for_target > 10):
        status = "WARN"
    else:
        status = "PASS"

    reasons: List[str] = []
    if claimed_impossible:
        reasons.append(
            f"IMPOSSIBLE CLAIM: Strategy claimed {claimed_return_pct:+.2f}%, exceeding omniscient oracle upper bound {oracle_max_pct:+.2f}%!"
        )
    if target_impossible:
        reasons.append(
            f"MATHEMATICALLY UNREACHABLE: Target {target_return_pct:+.1f}% exceeds omniscient oracle max {oracle_max_pct:+.2f}% at {one_way_bps:.1f}bp "
            f"(critical fee ceiling = {critical_bps:.2f}bp; zero-fee max = {zero_fee_pct:+.2f}%)."
        )
    if not reasons:
        seg_txt = (
            f" Target {target_return_pct:+.1f}% requires >= {min_segments_for_target} omniscient segment(s) (critical fee <= {critical_bps:.2f}bp)."
            if (target_return_pct is not None and min_segments_for_target is not None)
            else ""
        )
        reasons.append(
            f"Omniscient upper bound = {oracle_max_pct:+.2f}% at {one_way_bps:.1f}bp (0bp max {zero_fee_pct:+.2f}%).{seg_txt}"
        )

    return {
        "check": "oracle_dp_upper_bound",
        "status": status,
        "passed": status == "PASS",
        "n_bars": int(mat.shape[0]),
        "n_assets": int(mat.shape[1]),
        "one_way_bps": float(one_way_bps),
        "oracle_max_return_pct": round(oracle_max_pct, 2),
        "oracle_zero_fee_max_return_pct": round(zero_fee_pct, 2),
        "oracle_by_max_segments_pct": by_segments,
        "target_return_pct": target_return_pct,
        "target_impossible_even_for_oracle": bool(target_impossible),
        "min_omniscient_segments_for_target": min_segments_for_target,
        "critical_one_way_bps_for_target": critical_bps,
        "claimed_return_pct": claimed_return_pct,
        "claimed_exceeds_oracle": bool(claimed_impossible),
        "summary": " ".join(reasons),
    }
