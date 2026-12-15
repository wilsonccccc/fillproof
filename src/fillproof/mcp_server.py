"""
Pure-Stdlib Read-Only MCP Server (JSON-RPC 2.0 over stdio) for AI Coding Agents.

Allows Claude Code, Cursor, Antigravity, Codex, and Windsurf agents to invoke
FillProof forensic checks automatically before presenting any backtest to a user.

Zero extra dependencies (no external mcp SDK required). Launch with:
    fillproof mcp
"""
from __future__ import annotations

import json
import os
import sys
from typing import Any, Dict, List, Optional
import pandas as pd

from .lookahead import scan_ast_leak_hints
from .ambiguity import audit_ohlc_ambiguity
from .execution import audit_cost_ladder, audit_partial_fill_opportunity_cost
from .statistics import compute_deflated_sharpe, audit_luck_concentration
from .oracle import audit_oracle_upper_bound
from .sanity import audit_ohlcv_sanity
from .report import build_autopsy_report

MCP_PROTOCOL_VERSION = "2024-11-05"

TOOLS: List[Dict[str, Any]] = [
    {
        "name": "fillproof_scan_script",
        "description": "Scan Python strategy source code or file path for static look-ahead leakage hints (.shift(-k), center=True, .bfill(), full-sample fit_transform).",
        "inputSchema": {
            "type": "object",
            "properties": {
                "source_code": {"type": "string", "description": "Inline Python code to scan (provide either source_code or file_path)."},
                "file_path": {"type": "string", "description": "Local path to a Python strategy file to scan."},
            },
        },
    },
    {
        "name": "fillproof_audit_returns",
        "description": "Audit a strategy return stream (plus optional turnover) for fee break-even bps, Deflated Sharpe Ratio across N trials, and Top-K outlier luck collapse.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "returns": {"type": "array", "items": {"type": "number"}, "description": "List of periodic returns (e.g. 0.012 for +1.2%)."},
                "turnover": {"type": "array", "items": {"type": "number"}, "description": "Optional list of periodic turnover fractions matching returns length."},
                "n_trials": {"type": "integer", "default": 1, "description": "Total strategies / parameter sets / LLM prompts tried."},
                "periods_per_year": {"type": "number", "default": 252.0},
                "strategy_name": {"type": "string", "default": "AgentStrategy"},
            },
            "required": ["returns"],
        },
    },
    {
        "name": "fillproof_audit_partial_fill",
        "description": "Compute exact Perold Implementation Shortfall (filled execution slippage + unfilled opportunity cost + fees) for partial-fill limit/maker order logs.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "orders": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "side": {"type": "string"},
                            "decision_price": {"type": "number"},
                            "target_qty": {"type": "number"},
                            "filled_qty": {"type": "number"},
                            "exec_price": {"type": "number"},
                            "terminal_price": {"type": "number"},
                            "fee_paid": {"type": "number"},
                        },
                        "required": ["side", "decision_price", "target_qty", "filled_qty", "exec_price", "terminal_price"],
                    },
                }
            },
            "required": ["orders"],
        },
    },
    {
        "name": "fillproof_audit_trades_csv",
        "description": "Audit OHLC same-bar Stop-Loss/Take-Profit ambiguity and PnL sign flips from local bars CSV and trades CSV paths.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "bars_csv": {"type": "string"},
                "trades_csv": {"type": "string"},
                "fee_bps_roundtrip": {"type": "number", "default": 10.0},
            },
            "required": ["bars_csv", "trades_csv"],
        },
    },
    {
        "name": "fillproof_audit_oracle",
        "description": "Compute exact Dynamic-Programming omniscient oracle upper bound for a price series under one-way fee bps, proving whether a target or claimed return is mathematically possible.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "prices": {"type": "array", "items": {"type": "number"}, "description": "Chronological price sequence (or 2D matrix)."},
                "one_way_bps": {"type": "number", "default": 15.0},
                "target_return_pct": {"type": "number", "description": "Optional target return % (e.g. 60.0)."},
                "claimed_return_pct": {"type": "number", "description": "Optional backtest claimed return % to sanity-check against oracle."},
            },
            "required": ["prices"],
        },
    },
    {
        "name": "fillproof_audit_data_csv",
        "description": "Audit a local OHLCV CSV file for timestamp gaps, non-monotonic timestamps, OHLC geometry errors, glitch ticks, and corrupted buy_volume > volume columns.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "csv_path": {"type": "string"},
            },
            "required": ["csv_path"],
        },
    },
]


def _dispatch_tool(name: str, args: Dict[str, Any]) -> Dict[str, Any]:
    if name == "fillproof_scan_script":
        src = args.get("source_code")
        fp = args.get("file_path")
        if not src and fp:
            if not os.path.isfile(fp):
                raise FileNotFoundError(f"File not found: {fp}")
            with open(fp, "r", encoding="utf-8") as f:
                src = f.read()
        if not src:
            raise ValueError("Provide either 'source_code' or 'file_path'.")
        chk = scan_ast_leak_hints(src, filename=fp or "<agent>")
        return build_autopsy_report(os.path.basename(fp) if fp else "InlineScript", [chk])

    if name == "fillproof_audit_returns":
        r = args["returns"]
        to = args.get("turnover")
        n_trials = int(args.get("n_trials", 1))
        ppy = float(args.get("periods_per_year", 252.0))
        checks = []
        if to is not None:
            checks.append(audit_cost_ladder(r, to, periods_per_year=ppy))
        checks.append(compute_deflated_sharpe(r, n_trials=n_trials, periods_per_year=ppy))
        if len(r) > 6:
            checks.append(audit_luck_concentration(r, remove_top_k=3, periods_per_year=ppy))
        return build_autopsy_report(str(args.get("strategy_name", "AgentStrategy")), checks)

    if name == "fillproof_audit_partial_fill":
        df = pd.DataFrame(args["orders"])
        chk = audit_partial_fill_opportunity_cost(df)
        return build_autopsy_report("PartialFillAudit", [chk])

    if name == "fillproof_audit_trades_csv":
        bars = pd.read_csv(args["bars_csv"])
        trades = pd.read_csv(args["trades_csv"])
        chk = audit_ohlc_ambiguity(bars, trades, fee_bps_roundtrip=float(args.get("fee_bps_roundtrip", 10.0)))
        return build_autopsy_report(os.path.basename(args["trades_csv"]), [chk])

    if name == "fillproof_audit_oracle":
        chk = audit_oracle_upper_bound(
            args["prices"],
            one_way_bps=float(args.get("one_way_bps", 15.0)),
            target_return_pct=args.get("target_return_pct"),
            claimed_return_pct=args.get("claimed_return_pct"),
        )
        return build_autopsy_report("OracleUpperBound", [chk])

    if name == "fillproof_audit_data_csv":
        df = pd.read_csv(args["csv_path"])
        chk = audit_ohlcv_sanity(df)
        return build_autopsy_report(os.path.basename(args["csv_path"]), [chk])

    raise ValueError(f"Unknown tool: {name}")


def handle_jsonrpc_message(msg: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """Handles a single JSON-RPC 2.0 MCP message; returns response dict or None for notifications."""
    req_id = msg.get("id")
    method = msg.get("method", "")
    params = msg.get("params") or {}

    if method == "notifications/initialized" or req_id is None and method.startswith("notifications/"):
        return None

    try:
        if method == "initialize":
            result = {
                "protocolVersion": MCP_PROTOCOL_VERSION,
                "capabilities": {"tools": {}},
                "serverInfo": {"name": "fillproof-mcp", "version": "0.2.0"},
            }
        elif method == "ping":
            result = {}
        elif method == "tools/list":
            result = {"tools": TOOLS}
        elif method == "tools/call":
            tool_name = params.get("name", "")
            tool_args = params.get("arguments") or {}
            out = _dispatch_tool(tool_name, tool_args)
            result = {
                "content": [{"type": "text", "text": json.dumps(out, indent=2, ensure_ascii=False)}],
                "isError": False,
            }
        else:
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "error": {"code": -32601, "message": f"Method not found: {method}"},
            }
        return {"jsonrpc": "2.0", "id": req_id, "result": result}
    except Exception as exc:
        if method == "tools/call":
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "content": [{"type": "text", "text": f"FillProof error: {exc}"}],
                    "isError": True,
                },
            }
        return {
            "jsonrpc": "2.0",
            "id": req_id,
            "error": {"code": -32603, "message": str(exc)},
        }


def serve_stdio() -> int:
    """Runs blocking newline-delimited JSON-RPC 2.0 MCP loop on stdin/stdout."""
    for raw_line in sys.stdin:
        line = raw_line.strip()
        if not line:
            continue
        try:
            msg = json.loads(line)
        except json.JSONDecodeError as exc:
            err = {"jsonrpc": "2.0", "id": None, "error": {"code": -32700, "message": str(exc)}}
            sys.stdout.write(json.dumps(err) + "\n")
            sys.stdout.flush()
            continue

        resp = handle_jsonrpc_message(msg)
        if resp is not None:
            sys.stdout.write(json.dumps(resp, ensure_ascii=False) + "\n")
            sys.stdout.flush()
    return 0
