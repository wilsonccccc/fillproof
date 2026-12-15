"""
FillProof Command-Line Interface.

Commands:
  fillproof demo [--html out.html] [--json out.json]
      Runs an instant side-by-side forensic autopsy on a leaky AI-style backtest vs an
      honest causal strategy, showing every detector catching real flaws live.

  fillproof audit-script <strategy.py> [--html out.html]
      Runs static AST look-ahead leak hints on a Python strategy file.

  fillproof audit-trades --bars bars.csv --trades trades.csv [--fee-bps 10] [--html out.html]
      Audits OHLC same-bar SL/TP ambiguity + luck concentration on a trade log CSV.

  fillproof audit-returns --csv returns.csv [--ret-col return] [--to-col turnover]
                          [--n-trials 20] [--periods-per-year 252] [--html out.html]
      Audits cost ladder + Deflated Sharpe Ratio + Top-K luck concentration.

  fillproof seal --manifest seal.json --oos-start 2025-07-01 file1.csv file2.csv ...
  fillproof verify-seal --manifest seal.json --data-dir ./data
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from typing import List, Optional
import numpy as np
import pandas as pd

from .lookahead import check_prefix_invariance, scan_ast_leak_hints
from .ambiguity import audit_ohlc_ambiguity
from .execution import (
    audit_cost_ladder,
    audit_execution_delay,
    audit_partial_fill_opportunity_cost,
    audit_perp_liquidation_and_funding,
)
from .survivorship import audit_panel_survivorship
from .statistics import (
    compute_deflated_sharpe,
    audit_luck_concentration,
    seal_dataset_manifest,
    verify_dataset_manifest,
)
from .report import build_autopsy_report, format_terminal_report, render_html_report
from .adapters import load_tradingview_trades_csv, load_freqtrade_backtest_json
from .oracle import audit_oracle_upper_bound
from .capacity import audit_capacity_wall
from .sanity import audit_ohlcv_sanity
from .mcp_server import serve_stdio


def _write_outputs(report: dict, json_out: Optional[str], html_out: Optional[str]) -> None:
    print(format_terminal_report(report))
    if json_out:
        with open(json_out, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2, ensure_ascii=False)
        print(f"Saved JSON report -> {json_out}")
    if html_out:
        with open(html_out, "w", encoding="utf-8") as f:
            f.write(render_html_report(report))
        print(f"Saved HTML certificate -> {html_out}")


def _cmd_demo(args: argparse.Namespace) -> int:
    rng = np.random.default_rng(2026)
    n = 300
    idx = pd.date_range("2025-01-01", periods=n, freq="D")
    rets = rng.normal(0.0004, 0.02, size=n)
    close = 100.0 * np.cumprod(1.0 + rets)
    open_px = np.concatenate([[100.0], close[:-1]]) * (1.0 + rng.normal(0.0, 0.003, size=n))
    high = np.maximum(open_px, close) * (1.0 + np.abs(rng.normal(0.015, 0.01, size=n)))
    low = np.minimum(open_px, close) * (1.0 - np.abs(rng.normal(0.015, 0.01, size=n)))
    vol = rng.uniform(1e6, 5e6, size=n)
    bars = pd.DataFrame({"open": open_px, "high": high, "low": low, "close": close, "volume": vol}, index=idx)

    # Leaky strategy: full-sample z-score (subtle look-ahead leak AST often misses!)
    def leaky_ai_strategy(df: pd.DataFrame) -> pd.Series:
        z = (df["close"] - df["close"].mean()) / df["close"].std()
        return (z < -0.5).astype(float) - (z > 0.5).astype(float)

    # Craft 20 synthetic trades where 8 collide SL+TP inside one wide candle
    t_rows = []
    for k in range(20):
        b_i = 20 + k * 12
        ep = float(bars["open"].iloc[b_i])
        if k < 8:
            # Wide candle collision: both SL and TP inside [low, high]
            sl = float(bars["low"].iloc[b_i]) * 1.001
            tp = float(bars["high"].iloc[b_i]) * 0.999
        else:
            sl = ep * 0.95
            tp = ep * 1.06
        t_rows.append({
            "entry_time": idx[b_i],
            "exit_time": idx[min(b_i + 5, n - 1)],
            "side": "long",
            "entry_price": ep,
            "stop_loss": sl,
            "take_profit": tp,
        })
    trades_df = pd.DataFrame(t_rows)

    # Partial-fill adverse selection example
    orders_df = pd.DataFrame([
        {"side": "buy", "decision_price": 100.0, "target_qty": 10.0, "filled_qty": 5.0, "exec_price": 100.1, "terminal_price": 101.2, "fee_paid": 0.25},
        {"side": "buy", "decision_price": 200.0, "target_qty": 10.0, "filled_qty": 3.0, "exec_price": 200.2, "terminal_price": 203.0, "fee_paid": 0.30},
    ])

    sig = leaky_ai_strategy(bars)
    gross_r = sig.shift(1).fillna(0.0).to_numpy() * pd.Series(close).pct_change().fillna(0.0).to_numpy()
    turnover = np.abs(np.diff(sig.shift(1).fillna(0.0).to_numpy(), prepend=0.0))

    # Survivorship panel with 10 alive symbols & 1 phantom tail
    panel = {f"COIN{i}": bars.copy() for i in range(10)}
    phantom = bars.copy()
    phantom.iloc[-6:, phantom.columns.get_loc("volume")] = 0.0
    phantom.iloc[-6:, phantom.columns.get_loc("close")] = phantom["close"].iloc[-7]
    panel["DEAD_PHANTOM"] = phantom

    checks = [
        check_prefix_invariance(leaky_ai_strategy, bars, probe_points=6, warmup=25),
        audit_ohlc_ambiguity(bars, trades_df, fee_bps_roundtrip=10.0),
        audit_cost_ladder(gross_r, turnover, periods_per_year=365.0),
        audit_partial_fill_opportunity_cost(orders_df),
        audit_panel_survivorship(panel),
        compute_deflated_sharpe(gross_r, n_trials=50, periods_per_year=365.0),
    ]
    report = build_autopsy_report("Demo_Leaky_AI_Strategy_v1", checks)
    _write_outputs(report, args.json, args.html)
    return 0


def _cmd_audit_script(args: argparse.Namespace) -> int:
    with open(args.script, "r", encoding="utf-8") as f:
        src = f.read()
    chk = scan_ast_leak_hints(src, filename=args.script)
    report = build_autopsy_report(os.path.basename(args.script), [chk])
    _write_outputs(report, args.json, args.html)
    return 0 if chk["status"] != "FAIL" else 1


def _cmd_audit_trades(args: argparse.Namespace) -> int:
    bars = pd.read_csv(args.bars)
    trades = pd.read_csv(args.trades)
    checks = [audit_ohlc_ambiguity(bars, trades, fee_bps_roundtrip=args.fee_bps)]
    if "claimed_pnl_pct" in [c.lower() for c in trades.columns]:
        col = [c for c in trades.columns if c.lower() == "claimed_pnl_pct"][0]
        if len(trades) > 8:
            checks.append(audit_luck_concentration(trades[col].to_numpy(dtype=float), remove_top_k=3))
    report = build_autopsy_report(os.path.basename(args.trades), checks)
    _write_outputs(report, args.json, args.html)
    return 0 if report["grade"] not in ("F",) else 1


def _cmd_audit_returns(args: argparse.Namespace) -> int:
    df = pd.read_csv(args.csv)
    r = df[args.ret_col].to_numpy(dtype=float)
    checks = [
        compute_deflated_sharpe(r, n_trials=args.n_trials, periods_per_year=args.periods_per_year),
        audit_luck_concentration(r, remove_top_k=3, periods_per_year=args.periods_per_year),
    ]
    if args.to_col and args.to_col in df.columns:
        to = df[args.to_col].to_numpy(dtype=float)
        checks.insert(0, audit_cost_ladder(r, to, periods_per_year=args.periods_per_year))
    report = build_autopsy_report(os.path.basename(args.csv), checks)
    _write_outputs(report, args.json, args.html)
    return 0 if report["grade"] not in ("F",) else 1


def _cmd_seal(args: argparse.Namespace) -> int:
    res = seal_dataset_manifest(args.files, args.manifest, oos_start_date=args.oos_start or "")
    print(f"SEALED {len(res['files'])} file(s) -> {args.manifest}")
    print(f"manifest_sha256: {res['manifest_sha256']}")
    return 0


def _cmd_verify_seal(args: argparse.Namespace) -> int:
    res = verify_dataset_manifest(args.manifest, args.data_dir)
    print(f"[{res['status']}] {res['summary']} (manifest={res['manifest_sha256']})")
    return 0 if res["passed"] else 1


def _cmd_audit_tv(args: argparse.Namespace) -> int:
    trades = load_tradingview_trades_csv(args.csv)
    rets = trades["claimed_pnl_pct"].to_numpy(dtype=float)
    checks = []
    if len(rets) >= 10:
        checks.append(compute_deflated_sharpe(rets, n_trials=args.n_trials, periods_per_year=args.trades_per_year))
    if len(rets) > 6:
        checks.append(audit_luck_concentration(rets, remove_top_k=3, periods_per_year=args.trades_per_year))
    report = build_autopsy_report(f"TradingView:{os.path.basename(args.csv)}", checks)
    _write_outputs(report, args.json, args.html)
    return 0 if report["grade"] != "F" else 1


def _cmd_audit_freqtrade(args: argparse.Namespace) -> int:
    trades = load_freqtrade_backtest_json(args.json_file, strategy_name=args.strategy)
    rets = trades["claimed_pnl_pct"].to_numpy(dtype=float)
    checks = []
    if args.bars:
        bars = pd.read_csv(args.bars)
        checks.append(audit_ohlc_ambiguity(bars, trades, fee_bps_roundtrip=args.fee_bps))
    if len(rets) >= 10:
        checks.append(compute_deflated_sharpe(rets, n_trials=args.n_trials, periods_per_year=args.trades_per_year))
    if len(rets) > 6:
        checks.append(audit_luck_concentration(rets, remove_top_k=3, periods_per_year=args.trades_per_year))
    report = build_autopsy_report(f"Freqtrade:{args.strategy or os.path.basename(args.json_file)}", checks)
    _write_outputs(report, args.json_out, args.html)
    return 0 if report["grade"] != "F" else 1


def _cmd_mcp(args: argparse.Namespace) -> int:
    return serve_stdio()


def _cmd_audit_oracle(args: argparse.Namespace) -> int:
    df = pd.read_csv(args.csv)
    if args.price_col:
        prices = df[[args.price_col]]
    else:
        num_df = df.select_dtypes(include=[np.number])
        if "close" in [c.lower() for c in num_df.columns]:
            c_col = [c for c in num_df.columns if c.lower() == "close"][0]
            prices = num_df[[c_col]]
        else:
            prices = num_df
    chk = audit_oracle_upper_bound(
        prices,
        one_way_bps=args.fee_bps,
        target_return_pct=args.target_pct,
        claimed_return_pct=args.claimed_pct,
    )
    report = build_autopsy_report(f"OracleBound:{os.path.basename(args.csv)}", [chk])
    _write_outputs(report, args.json, args.html)
    return 0 if chk["status"] != "FAIL" else 1


def _cmd_audit_capacity(args: argparse.Namespace) -> int:
    df = pd.read_csv(args.csv)
    chk = audit_capacity_wall(
        df,
        start_capital=args.start_capital,
        target_monthly_return_pct=args.target_monthly_pct,
        max_participation_rate=args.participation,
        max_concurrent_positions=args.slots,
    )
    report = build_autopsy_report(f"CapacityWall:{os.path.basename(args.csv)}", [chk])
    _write_outputs(report, args.json, args.html)
    return 0 if chk["status"] != "FAIL" else 1


def _cmd_audit_data(args: argparse.Namespace) -> int:
    df = pd.read_csv(args.csv)
    chk = audit_ohlcv_sanity(df)
    report = build_autopsy_report(f"DataSanity:{os.path.basename(args.csv)}", [chk])
    _write_outputs(report, args.json, args.html)
    return 0 if chk["status"] != "FAIL" else 1


def main(argv: Optional[List[str]] = None) -> int:
    p = argparse.ArgumentParser(prog="fillproof", description="FillProof Forensic Backtest Auditor")
    sub = p.add_subparsers(dest="cmd", required=True)

    p_demo = sub.add_parser("demo", help="Run built-in forensic autopsy demo on a leaky strategy")
    p_demo.add_argument("--json", help="Optional output JSON report path")
    p_demo.add_argument("--html", help="Optional output HTML certificate path")
    p_demo.set_defaults(func=_cmd_demo)

    p_scr = sub.add_parser("audit-script", help="Run static AST leak scan on a Python script")
    p_scr.add_argument("script", help="Path to Python strategy script")
    p_scr.add_argument("--json", help="Optional output JSON report path")
    p_scr.add_argument("--html", help="Optional output HTML certificate path")
    p_scr.set_defaults(func=_cmd_audit_script)

    p_tr = sub.add_parser("audit-trades", help="Audit OHLC same-bar SL/TP ambiguity on trade log")
    p_tr.add_argument("--bars", required=True, help="CSV with timestamp, open, high, low, close")
    p_tr.add_argument("--trades", required=True, help="CSV with entry_time, exit_time, side, entry_price, stop_loss, take_profit")
    p_tr.add_argument("--fee-bps", type=float, default=10.0)
    p_tr.add_argument("--json", help="Optional output JSON report path")
    p_tr.add_argument("--html", help="Optional output HTML certificate path")
    p_tr.set_defaults(func=_cmd_audit_trades)

    p_ret = sub.add_parser("audit-returns", help="Audit cost ladder, DSR, and luck concentration")
    p_ret.add_argument("--csv", required=True, help="CSV with return column (and optional turnover column)")
    p_ret.add_argument("--ret-col", default="return")
    p_ret.add_argument("--to-col", default=None)
    p_ret.add_argument("--n-trials", type=int, default=1)
    p_ret.add_argument("--periods-per-year", type=float, default=252.0)
    p_ret.add_argument("--json", help="Optional output JSON report path")
    p_ret.add_argument("--html", help="Optional output HTML certificate path")
    p_ret.set_defaults(func=_cmd_audit_returns)

    p_seal = sub.add_parser("seal", help="Create cryptographic SHA-256 manifest over holdout OOS files")
    p_seal.add_argument("--manifest", required=True)
    p_seal.add_argument("--oos-start", default="")
    p_seal.add_argument("files", nargs="+")
    p_seal.set_defaults(func=_cmd_seal)

    p_vseal = sub.add_parser("verify-seal", help="Verify holdout OOS files match sealed manifest")
    p_vseal.add_argument("--manifest", required=True)
    p_vseal.add_argument("--data-dir", required=True)
    p_vseal.set_defaults(func=_cmd_verify_seal)

    p_tv = sub.add_parser("audit-tv", help="Audit a TradingView Strategy Tester exported CSV")
    p_tv.add_argument("--csv", required=True, help="TradingView List of Trades CSV path")
    p_tv.add_argument("--n-trials", type=int, default=1)
    p_tv.add_argument("--trades-per-year", type=float, default=50.0)
    p_tv.add_argument("--json", help="Optional output JSON report path")
    p_tv.add_argument("--html", help="Optional output HTML certificate path")
    p_tv.set_defaults(func=_cmd_audit_tv)

    p_ft = sub.add_parser("audit-freqtrade", help="Audit a Freqtrade backtest JSON export")
    p_ft.add_argument("--json-file", required=True, help="Freqtrade backtest result JSON path")
    p_ft.add_argument("--strategy", default=None, help="Strategy key inside JSON (defaults to first)")
    p_ft.add_argument("--bars", default=None, help="Optional OHLC bars CSV for intrabar SL/TP ambiguity check")
    p_ft.add_argument("--fee-bps", type=float, default=10.0)
    p_ft.add_argument("--n-trials", type=int, default=1)
    p_ft.add_argument("--trades-per-year", type=float, default=100.0)
    p_ft.add_argument("--json-out", help="Optional output JSON report path")
    p_ft.add_argument("--html", help="Optional output HTML certificate path")
    p_ft.set_defaults(func=_cmd_audit_freqtrade)

    p_mcp = sub.add_parser("mcp", help="Run local read-only JSON-RPC 2.0 MCP server over stdio")
    p_mcp.set_defaults(func=_cmd_mcp)

    p_or = sub.add_parser("audit-oracle", help="Compute omniscient DP upper bound on a price CSV")
    p_or.add_argument("--csv", required=True, help="CSV with price column(s) or OHLCV close column")
    p_or.add_argument("--price-col", default=None, help="Specific price column (defaults to close or all numeric cols)")
    p_or.add_argument("--fee-bps", type=float, default=15.0)
    p_or.add_argument("--target-pct", type=float, default=None, help="Optional target return % (e.g. 60)")
    p_or.add_argument("--claimed-pct", type=float, default=None, help="Optional strategy claimed return % to sanity-check")
    p_or.add_argument("--json", help="Optional output JSON report path")
    p_or.add_argument("--html", help="Optional output HTML certificate path")
    p_or.set_defaults(func=_cmd_audit_oracle)

    p_cap = sub.add_parser("audit-capacity", help="Audit compounding liquidity capacity wall on OHLCV CSV")
    p_cap.add_argument("--csv", required=True, help="OHLCV CSV with timestamp, close, volume")
    p_cap.add_argument("--start-capital", type=float, default=100.0)
    p_cap.add_argument("--target-monthly-pct", type=float, default=60.0)
    p_cap.add_argument("--participation", type=float, default=0.001, help="Max fraction of rolling median dollar volume")
    p_cap.add_argument("--slots", type=int, default=1, help="Max concurrent positions")
    p_cap.add_argument("--json", help="Optional output JSON report path")
    p_cap.add_argument("--html", help="Optional output HTML certificate path")
    p_cap.set_defaults(func=_cmd_audit_capacity)

    p_dat = sub.add_parser("audit-data", help="Audit OHLCV CSV for gaps, OHLC violations, glitch spikes, and buy_volume > volume")
    p_dat.add_argument("--csv", required=True, help="OHLCV CSV path")
    p_dat.add_argument("--json", help="Optional output JSON report path")
    p_dat.add_argument("--html", help="Optional output HTML certificate path")
    p_dat.set_defaults(func=_cmd_audit_data)

    args = p.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    sys.exit(main())
