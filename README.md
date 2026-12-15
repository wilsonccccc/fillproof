# FillProof

**Black-box look-ahead oracle & execution-physics forensic auditor for quantitative backtests.**

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.9+](https://img.shields.io/badge/python-3.9+-blue.svg)](pyproject.toml)
[![Zero Heavy Deps](https://img.shields.io/badge/deps-numpy%20%2B%20pandas-green.svg)](pyproject.toml)

> *Static AST linters check your syntax. Tearsheets polish your illusion. FillProof proves whether your backtest survives causality, intrabar execution physics, and multiple-testing torture.*

---

## Why FillProof?

With LLM-assisted quant coding (Claude, GPT, Gemini, Cursor), anyone can generate a `Sharpe 4.0` Python backtest in 60 seconds. Almost all of them fail live trading for **8 concrete causality, execution, and feasibility defects** that standard tearsheets and static regex linters miss:

| Forensic Engine | What Ordinary Tools Miss | How FillProof Catches It |
|---|---|---|
| **1. Black-Box Prefix-Mutation Oracle** | Static AST linters miss full-sample scaling inside helper functions, bidirectional filters (`iloc[::-1]`), `.resample()` bugs, or compiled logic. | Treats ANY `strategy_fn(df)` as a black box: runs **prefix truncation (`df[:t]`)** + **extreme future-shock mutation (`t+1..N`)**. Any change in `signal[:t+1]` is **zero-false-positive proof** of look-ahead leakage. |
| **2. Omniscient DP Upper Bound (`v0.2`)** | Quants spend months tuning signals on markets/fee regimes where even knowing every future price cannot hit the target! | Exact `O(T·A·K)` dynamic programming solves the **maximum return of an omniscient clairvoyant** under your fees & segment budget, critical fee ceiling (bps), and flags impossible claimed returns that beat God. |
| **3. Compounding Liquidity Wall (`v0.2`)** | Backtests extrapolate `$100 -> $10M` on thin altcoins without checking real dollar-volume limits. | Projects monthly compounding against rolling dollar-volume participation caps (e.g. `0.1%`), pinpointing the exact month capital hits liquidity saturation and hard profit walls. |
| **4. OHLCV Data Sanity Guard (`v0.2`)** | Raw third-party archives silently contain `buy_volume > volume`, timestamp gaps, broken OHLC bounds, or isolated glitch ticks. | Pre-flight scanner checks 7 structural corruptions before line 1 of strategy code ever executes. |
| **5. OHLC Same-Bar SL/TP Ambiguity** | Naive bar backtesters silently assume TP hits before SL inside wide candles. | Scans every trade against OHLC bars to detect dual-hit candles, quantifying **Optimistic vs Pessimistic PnL** and profit sign flips. |
| **6. Execution Physics Torture** | Zero-fee backtests & fake "0bp Maker" fills ignore unfilled opportunity cost, T+1 delay, and intrabar wicks. | Computes **exact Break-Even one-way cost (bps)**, **T0 / T+1 Open / T+2 delay cliffs**, **Perold Partial-Fill Implementation Shortfall**, and **Crypto Perp Intrabar Wick Liquidations + Funding Drag**. |
| **7. Survivorship & Delisting Phantoms** | Historical dumps omit bankrupt coins (`LUNA/FTT`) or emit trailing flat zero-volume candles after delisting. | Scans multi-symbol panels for 100%-alive survivorship bias and trailing flat zero-volume phantom bars. |
| **8. Statistical Honesty & Sealed OOS** | Cherry-picking 1 of 50 LLM attempts or 3 lucky outlier trades. | Exact **Deflated Sharpe Ratio (DSR)**, **Lo (2002) autocorrelation adjustment**, **CSCV PBO**, **Top-K outlier collapse test**, and **SHA-256 Sealed OOS Manifest** (`fillproof seal` / `verify-seal`). |

---

## 30-Second Quickstart

```bash
pip install fillproof
# Or from source:
# pip install -e .

fillproof demo --html autopsy_demo.html
```

Example terminal autopsy output:

```text
============================================================================
 FILLPROOF FORENSIC AUTOPSY | Demo_Leaky_AI_Strategy_v1
 GRADE: [F] (0.0/100)  |  REJECTED — FATAL EXECUTION OR LOOK-AHEAD DEFECT
 Checks: 1 PASS, 0 WARN, 5 FAIL
============================================================================
  [FAIL] prefix_invariance_oracle           :: LOOK-AHEAD LEAK PROVEN: 11 probe violation(s) detected; future data altered historical signals.
  [FAIL] ohlc_same_bar_ambiguity            :: CRITICAL INTRABAR AMBIGUITY: 8/20 trades hit BOTH SL & TP in one candle (Optimistic +28.5% vs Pessimistic -8.5%; PnL dependency = 126.3%).
  [PASS] execution_cost_ladder              :: Break-even one-way execution cost = 107.73 bps (avg turnover 0.083/bar). Survives realistic retail/pro friction.
  [FAIL] partial_fill_opportunity_cost      :: Avg fill rate 40.0% -> Total Implementation Shortfall = +88.50 bps (Filled exec +4.00 + Unfilled opportunity cost +82.50 + Fee +2.00 bps).
  [FAIL] panel_survivorship_and_phantoms    :: 100% of 11 symbols remain active on 2025-10-27 (0 delistings -> likely survivorship bias). 1 symbol(s) have trailing flat zero-volume phantom bars after trading halted.
  [FAIL] deflated_sharpe_ratio              :: Ann. Sharpe = 0.97 (Lo-adj 0.88) across N=50 trial(s) -> DSR = 8.1% (null hurdle SR = 2.51).
============================================================================
```

---

## Reproducible Case Studies (`examples/`)

Run three 1-second reproducible demonstrations of real-world fake-alpha traps:

```bash
# 1. Hidden helper look-ahead (passes AST with 0 warnings!) + Maker partial-fill illusion
python3 examples/01_ai_mean_reversion_lookahead.py

# 2. Tight SL/TP breakout that flips from deep profit to loss under OHLC ambiguity
python3 examples/02_intrabar_ohlc_sl_tp_illusion.py

# 3. 5x Crypto Perp hiding intrabar wick liquidations, phantom delisting bars & N=40 DSR
python3 examples/03_altcoin_survivorship_and_wick_liq.py

# 4. Omniscient DP upper bound, compounding liquidity wall & corrupted buy_volume > volume data
python3 examples/04_oracle_bound_and_capacity_wall.py
```

---

## Framework Adapters & CLI

```bash
# Pre-flight: Omniscient DP upper bound, compounding liquidity wall & OHLCV data sanity
fillproof audit-oracle --csv prices.csv --fee-bps 15 --target-pct 60 --claimed-pct 75
fillproof audit-capacity --csv ohlcv.csv --start-capital 100 --target-monthly-pct 60 --participation 0.001
fillproof audit-data --csv ohlcv.csv

# TradingView Strategy Tester ("List of Trades" CSV export)
fillproof audit-tv --csv tv_trades.csv --n-trials 20 --html tv_audit.html

# Freqtrade Backtest JSON export (+ optional OHLC bars for SL/TP ambiguity)
fillproof audit-freqtrade --json-file backtest-result.json --n-trials 30 --html ft_audit.html

# Generic return + turnover CSV
fillproof audit-returns --csv returns.csv --ret-col return --to-col turnover --n-trials 40

# Generic OHLC bars + trades CSV
fillproof audit-trades --bars bars.csv --trades trades.csv --fee-bps 10 --html trades_audit.html

# Static AST quick-hint scan on any Python strategy file
fillproof audit-script path/to/strategy.py

# Cryptographically seal holdout OOS files BEFORE model fitting
fillproof seal --manifest oos_seal.json --oos-start 2025-07-01 data/btc_oos.csv data/eth_oos.csv
fillproof verify-seal --manifest oos_seal.json --data-dir data/
```

### Python API (Black-Box Oracle + VectorBT Helper)

```python
from fillproof import check_prefix_invariance, audit_vectorbt_signals, build_autopsy_report

# 1. Prove any callable strategy is strictly causal
oracle = check_prefix_invariance(my_strategy_fn, ohlcv_df, probe_points=8, warmup=25)
assert oracle["passed"], oracle["summary"]

# 2. Audit VectorBT / Backtrader boolean entries & exits in 1 call
checks = audit_vectorbt_signals(close, entries, exits, open_prices=open_px, n_trials=25, one_way_bps=10.0)
report = build_autopsy_report("MyBreakout", checks)
```

---

## AI Coding Agent Integration (Built-in Local Read-Only MCP Server)

`fillproof` ships with a **zero-extra-dependency stdio JSON-RPC 2.0 MCP server** (`fillproof mcp`) so Claude Code, Cursor, Antigravity, or Codex can automatically torture-test strategies before showing you a backtest.

Add [integrations/claude_cursor_mcp.json](integrations/claude_cursor_mcp.json) to your agent MCP config:

```json
{
  "mcpServers": {
    "fillproof": {
      "command": "fillproof",
      "args": ["mcp"]
    }
  }
}
```

Optionally pair it with [integrations/SKILL.md](integrations/SKILL.md) to enforce automatic forensic checks on every strategy your agent writes.

---

## Running Tests

```bash
python3 -m unittest discover -s tests -p "test_*.py" -v
```

## License

MIT — see [LICENSE](LICENSE). Found a new backtest failure mode? Open an Issue!
