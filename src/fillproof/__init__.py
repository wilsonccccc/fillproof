"""FillProof: Black-box look-ahead oracle & execution-physics forensic auditor."""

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
    compute_cscv_pbo,
    audit_luck_concentration,
    seal_dataset_manifest,
    verify_dataset_manifest,
)
from .report import build_autopsy_report, render_html_report
from .adapters import (
    load_tradingview_trades_csv,
    load_freqtrade_backtest_json,
    audit_vectorbt_signals,
)

__version__ = "0.1.0"

__all__ = [
    "__version__",
    "check_prefix_invariance",
    "scan_ast_leak_hints",
    "audit_ohlc_ambiguity",
    "audit_cost_ladder",
    "audit_execution_delay",
    "audit_partial_fill_opportunity_cost",
    "audit_perp_liquidation_and_funding",
    "audit_panel_survivorship",
    "compute_deflated_sharpe",
    "compute_cscv_pbo",
    "audit_luck_concentration",
    "seal_dataset_manifest",
    "verify_dataset_manifest",
    "build_autopsy_report",
    "render_html_report",
    "load_tradingview_trades_csv",
    "load_freqtrade_backtest_json",
    "audit_vectorbt_signals",
]
