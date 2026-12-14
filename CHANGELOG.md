# Changelog

All notable changes to `fillproof` are documented here.

## [0.1.0] - 2026-12-14

### Added
- **Engine 1 (`lookahead`)**: Black-box Prefix-Mutation Look-Ahead Oracle (truncation + extreme future-shock mutation) + lightweight AST static leak hints.
- **Engine 2 (`ambiguity`)**: OHLC same-bar Stop-Loss / Take-Profit collision detector with Optimistic vs Pessimistic PnL and ambiguity dependency share.
- **Engine 3 (`execution`)**: Transaction cost ladder & exact break-even bps solver, `T0 / T+1 Open / T+2` execution delay cliff audit, Perold partial-fill implementation shortfall (filled exec + unfilled opportunity cost + fees), and crypto perpetual intrabar wick liquidation + cumulative funding drag audit.
- **Engine 4 (`survivorship`)**: Multi-asset survivorship bias & trailing flat zero-volume phantom delisting bar scanner.
- **Engine 5 (`statistics`)**: Deflated Sharpe Ratio (DSR), Lo (2002) lag-1 autocorrelation adjustment, CSCV Probability of Backtest Overfitting (PBO), Top-K outlier collapse test, and SHA-256 sealed holdout OOS manifest (`seal` / `verify-seal`).
- **Engine 6 (`report` & `cli`)**: Unified `A..F` forensic autopsy grader, terminal scorecard, offline dark-mode HTML Forensic Certificate, and full CLI.
- **Adapters (`adapters`)**: TradingView Strategy Tester CSV loader (`audit-tv`), Freqtrade backtest JSON loader (`audit-freqtrade`), and VectorBT / Backtrader boolean `entries/exits` audit helper.
- **MCP Integration (`mcp_server`)**: Pure-stdlib read-only JSON-RPC 2.0 MCP server (`fillproof mcp`) + ready-to-use `integrations/claude_cursor_mcp.json` and `integrations/SKILL.md`.
- **Reproducible Examples (`examples/`)**: 3 runnable autopsy case studies showing how leaky LLM mean reversion, wide-bar OHLC TP/SL illusions, and 5x perp wick liquidations fail under forensic testing.
