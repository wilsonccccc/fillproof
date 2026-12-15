"""
Engine 6: Unified Forensic Autopsy Scorer, Terminal Renderer, & Single-File Dark HTML Report.
Zero external web dependencies — works offline everywhere.
"""
from __future__ import annotations

import html
import json
from datetime import datetime, timezone
from typing import Any, Dict, List, Sequence


def build_autopsy_report(
    strategy_name: str,
    checks: Sequence[Dict[str, Any]],
) -> Dict[str, Any]:
    """
    Aggregates individual forensic check dicts into a unified Grade (A..F) & Verdict.
    Hard-fail rules:
      - Any causal look-ahead leak (`prefix_invariance_oracle` FAIL) or intrabar wick
        liquidation caps maximum grade at 'F' (DO NOT DEPLOY).
    """
    n_pass = sum(1 for c in checks if c.get("status") == "PASS")
    n_warn = sum(1 for c in checks if c.get("status") == "WARN")
    n_fail = sum(1 for c in checks if c.get("status") == "FAIL")

    hard_fatal = any(
        (
            (c.get("check") in ("prefix_invariance_oracle", "perp_liquidation_and_funding") and c.get("status") == "FAIL")
            or (c.get("check") == "ohlc_same_bar_ambiguity" and bool(c.get("profit_sign_flips_under_worst_case")))
            or (c.get("check") == "oracle_dp_upper_bound" and bool(c.get("claimed_exceeds_oracle")))
        )
        for c in checks
    )

    score = 100.0
    for c in checks:
        st = c.get("status")
        if st == "FAIL":
            score -= 30.0
        elif st == "WARN":
            score -= 12.0
    if len(checks) > 0 and n_fail == len(checks):
        score = min(score, 35.0)
    if hard_fatal:
        score = min(score, 25.0)
    score = max(0.0, round(score, 1))

    if hard_fatal or score < 40.0:
        grade, verdict = "F", "REJECTED — FATAL EXECUTION OR LOOK-AHEAD DEFECT"
    elif score < 60.0:
        grade, verdict = "D", "HIGH RISK — SIGNIFICANT BACKTEST ILLUSION DETECTED"
    elif score < 75.0:
        grade, verdict = "C", "CAUTION — PASSES CAUSALITY BUT FRAGILE UNDER FRICTION"
    elif score < 90.0:
        grade, verdict = "B", "SOLID — MINOR WARNINGS TO MONITOR IN FORWARD PAPER"
    else:
        grade, verdict = "A", "FORENSIC PASS — SURVIVED ALL EXECUTION & CAUSALITY PROBES"

    return {
        "tool": "fillproof",
        "version": "0.2.0",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "strategy_name": strategy_name,
        "grade": grade,
        "score": score,
        "verdict": verdict,
        "counts": {"pass": n_pass, "warn": n_warn, "fail": n_fail, "total": len(checks)},
        "checks": list(checks),
    }


def format_terminal_report(report: Dict[str, Any]) -> str:
    lines = [
        "=" * 76,
        f" FILLPROOF FORENSIC AUTOPSY | {report['strategy_name']}",
        f" GRADE: [{report['grade']}] ({report['score']}/100)  |  {report['verdict']}",
        f" Checks: {report['counts']['pass']} PASS, {report['counts']['warn']} WARN, {report['counts']['fail']} FAIL",
        "=" * 76,
    ]
    for c in report["checks"]:
        badge = f"[{c.get('status', 'INFO'):4s}]"
        lines.append(f"  {badge} {c.get('check', 'unknown'):<34} :: {c.get('summary', '')}")
    lines.append("=" * 76)
    return "\n".join(lines)


def render_html_report(report: Dict[str, Any]) -> str:
    """Renders a clean, standalone dark-mode forensic HTML autopsy certificate."""
    grade = html.escape(str(report["grade"]))
    verdict = html.escape(str(report["verdict"]))
    name = html.escape(str(report["strategy_name"]))
    score = report["score"]
    gen_at = html.escape(str(report["generated_at_utc"]))

    grade_color = {"A": "#10b981", "B": "#3b82f6", "C": "#f59e0b", "D": "#f97316", "F": "#ef4444"}.get(grade, "#9ca3af")

    cards_html: List[str] = []
    for c in report["checks"]:
        st = str(c.get("status", "INFO"))
        st_color = {"PASS": "#10b981", "WARN": "#f59e0b", "FAIL": "#ef4444"}.get(st, "#9ca3af")
        chk_name = html.escape(str(c.get("check", "")))
        summary = html.escape(str(c.get("summary", "")))
        detail_json = html.escape(json.dumps(c, indent=2, ensure_ascii=False))
        cards_html.append(f"""
        <div class="card">
          <div class="card-head">
            <span class="badge" style="background:{st_color}22;color:{st_color};border:1px solid {st_color}55">{html.escape(st)}</span>
            <span class="chk-title">{chk_name}</span>
          </div>
          <p class="summary">{summary}</p>
          <details>
            <summary>Inspect forensic metrics (JSON)</summary>
            <pre>{detail_json}</pre>
          </details>
        </div>
        """)

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>FillProof Autopsy — {name}</title>
  <style>
    :root {{ --bg:#0b0f17; --card:#111827; --border:#1f2937; --fg:#f3f4f6; --muted:#9ca3af; }}
    * {{ box-sizing:border-box; }}
    body {{ margin:0; padding:24px; background:var(--bg); color:var(--fg); font-family:ui-sans-serif,system-ui,-apple-system,sans-serif; }}
    .wrap {{ max-width:920px; margin:0 auto; }}
    .hero {{ background:var(--card); border:1px solid var(--border); border-radius:12px; padding:20px 24px; display:flex; justify-content:space-between; align-items:center; gap:16px; flex-wrap:wrap; }}
    .grade {{ font-size:44px; font-weight:800; font-family:ui-monospace,monospace; color:{grade_color}; border:2px solid {grade_color}; border-radius:12px; width:74px; height:74px; display:flex; align-items:center; justify-content:center; }}
    .meta {{ font-size:12px; color:var(--muted); margin-top:4px; font-family:ui-monospace,monospace; }}
    .verdict {{ font-size:14px; font-weight:600; color:{grade_color}; margin-top:6px; }}
    .grid {{ display:grid; gap:12px; margin-top:16px; }}
    .card {{ background:var(--card); border:1px solid var(--border); border-radius:10px; padding:16px 18px; }}
    .card-head {{ display:flex; align-items:center; gap:10px; }}
    .badge {{ font-size:11px; font-weight:700; padding:2px 8px; border-radius:999px; font-family:ui-monospace,monospace; }}
    .chk-title {{ font-family:ui-monospace,monospace; font-size:14px; font-weight:600; }}
    .summary {{ margin:10px 0 8px; font-size:13.5px; line-height:1.5; color:#d1d5db; }}
    details summary {{ cursor:pointer; font-size:12px; color:var(--muted); }}
    pre {{ background:#06090f; border:1px solid var(--border); border-radius:8px; padding:12px; font-size:11.5px; overflow-x:auto; color:#cbd5e1; }}
  </style>
</head>
<body>
  <div class="wrap">
    <div class="hero">
      <div>
        <div style="font-size:12px;letter-spacing:.08em;text-transform:uppercase;color:var(--muted);">FillProof Forensic Autopsy Certificate</div>
        <h1 style="margin:4px 0 0;font-size:22px;">{name}</h1>
        <div class="verdict">{verdict}</div>
        <div class="meta">Score: {score}/100 · PASS {report['counts']['pass']} / WARN {report['counts']['warn']} / FAIL {report['counts']['fail']} · {gen_at}</div>
      </div>
      <div class="grade">{grade}</div>
    </div>
    <div class="grid">
      {"".join(cards_html)}
    </div>
  </div>
</body>
</html>
"""
