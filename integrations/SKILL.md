---
name: fillproof-backtest-audit
description: Automatically run FillProof forensic checks (look-ahead bias, OHLC same-bar ambiguity, cost ladder, partial-fill opportunity cost, Deflated Sharpe Ratio) before presenting any trading backtest result to the user.
---

# FillProof Forensic Audit Skill

Whenever you write, modify, or evaluate a quantitative trading strategy or backtest:

1. **Static & Runtime Causality**:
   - Call `fillproof_scan_script` on the strategy file, AND in Python call `fillproof.check_prefix_invariance(strategy_fn, df)` to prove zero look-ahead leakage via truncation + future-shock mutation.
2. **Execution Realism**:
   - Call `fillproof_audit_returns` with realistic `n_trials` (the honest count of variants/prompts attempted) and per-bar `turnover` to verify break-even one-way cost (bps), DSR, and Top-K luck concentration.
   - If the strategy uses bar-level Stop-Loss and Take-Profit, call `fillproof_audit_trades_csv` (or `audit_ohlc_ambiguity`) to report Optimistic vs Pessimistic PnL.
   - If the strategy relies on limit/maker fills, call `fillproof_audit_partial_fill` to quantify unfilled opportunity cost.
3. **Hard Gate**:
   - Never present a Grade `F` or failed causality check as a viable trading edge. Report the exact failure reason and fix the root cause first.
