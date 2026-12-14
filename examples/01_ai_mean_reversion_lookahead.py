"""
Example 01: How an LLM-Written "Sharpe 3+" Mean-Reversion Strategy Dies in 0.1 Seconds
--------------------------------------------------------------------------------------
Demonstrates why static AST linters alone are NOT enough:
  1. The strategy contains ZERO `.shift(-1)`, ZERO `center=True`, ZERO `.bfill()`.
     Static AST linting returns PASS (0 findings)!
  2. Yet `normalize_regime(series)` quietly normalizes over the entire sample mean/std
     — a classic hidden look-ahead leak inside a helper function.
  3. On top of that, its "0bp Maker limit fill" assumption ignores Perold partial-fill
     opportunity cost on unfilled winning moves.

Run:
    python3 examples/01_ai_mean_reversion_lookahead.py
"""
import inspect
import numpy as np
import pandas as pd

from fillproof import (
    check_prefix_invariance,
    scan_ast_leak_hints,
    audit_partial_fill_opportunity_cost,
    build_autopsy_report,
)
from fillproof.report import format_terminal_report


def normalize_regime(series: pd.Series) -> pd.Series:
    # Subtle leak: full-sample HP-like detrend / bidirectional EMA + full-sample z-score
    # inside an innocent helper function (ZERO .shift(-1), ZERO center=True, ZERO .bfill()!)
    fwd = series.ewm(span=8).mean()
    bwd = series.iloc[::-1].ewm(span=8).mean().iloc[::-1]
    smooth = 0.5 * (fwd + bwd)
    return (series - smooth) / series.std()


def llm_mean_reversion_strategy(df: pd.DataFrame) -> pd.Series:
    z = normalize_regime(df["close"])
    return (z < -0.15).astype(float) - (z > 0.15).astype(float)


def main():
    rng = np.random.default_rng(101)
    n = 400
    idx = pd.date_range("2024-01-01", periods=n, freq="D")
    rets = rng.normal(0.0002, 0.022, size=n)
    close = 100.0 * np.cumprod(1.0 + rets)
    open_px = np.concatenate([[100.0], close[:-1]])
    high = np.maximum(open_px, close) * 1.015
    low = np.minimum(open_px, close) * 0.985
    bars = pd.DataFrame({"open": open_px, "high": high, "low": low, "close": close, "volume": 1e6}, index=idx)

    # Naive backtest print
    sig = llm_mean_reversion_strategy(bars)
    strat_r = sig.shift(1).fillna(0.0) * bars["close"].pct_change().fillna(0.0)
    naive_sr = (strat_r.mean() / strat_r.std()) * np.sqrt(365)
    print(f"Naive claimed annualized Sharpe (before FillProof): {naive_sr:.2f}\n")

    # 1. Static AST check (misses helper leak!)
    ast_chk = scan_ast_leak_hints(inspect.getsource(llm_mean_reversion_strategy))
    # 2. Black-box Prefix-Mutation Oracle (PROVES causal leak immediately!)
    oracle_chk = check_prefix_invariance(llm_mean_reversion_strategy, bars, probe_points=8, warmup=30)
    # 3. Maker partial-fill opportunity cost (limit orders fill on losers, half-fill on runners)
    orders = pd.DataFrame([
        {"side": "buy",  "decision_price": 100.0, "target_qty": 10.0, "filled_qty": 4.0, "exec_price": 100.02, "terminal_price": 101.40, "fee_paid": 0.0},
        {"side": "sell", "decision_price": 105.0, "target_qty": 10.0, "filled_qty": 5.0, "exec_price": 104.98, "terminal_price": 103.60, "fee_paid": 0.0},
        {"side": "buy",  "decision_price":  98.0, "target_qty": 10.0, "filled_qty": 10.0, "exec_price": 98.05, "terminal_price":  96.80, "fee_paid": 0.0},
    ])
    pf_chk = audit_partial_fill_opportunity_cost(orders)

    report = build_autopsy_report("Example01_LLM_MeanReversion", [ast_chk, oracle_chk, pf_chk])
    print(format_terminal_report(report))


if __name__ == "__main__":
    main()
