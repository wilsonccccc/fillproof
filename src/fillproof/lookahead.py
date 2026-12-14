"""
Engine 1: Black-Box Prefix-Mutation Look-Ahead Oracle & AST Static Leak Hints.

Unlike static-only linters that miss hidden future leakage inside helper functions,
full-sample normalization, resampling, or compiled code, the Prefix-Mutation Oracle
treats ANY strategy function `strategy_fn(df) -> signals` as a black box:

  1. Compute baseline signals S_base = strategy_fn(df) on full data [0..N-1].
  2. For a set of probe indices t in [warmup .. N-2]:
       (a) Truncation check: run strategy_fn(df.iloc[:t+1]) and check S_trunc[t] == S_base[t].
       (b) Future-shock mutation check: mutate ALL rows > t in a copy of df with extreme
           multipliers (e.g., 3x / 0.25x price chaos and shuffled volumes), re-run
           strategy_fn(df_mut), and verify S_mut[:t+1] == S_base[:t+1].
  3. Any deviation > tol proves causal violation (look-ahead bias) with zero false positives
     for deterministic causal strategies.
"""
from __future__ import annotations

import ast
from typing import Any, Callable, Dict, List, Optional, Sequence
import numpy as np
import pandas as pd


def _to_1d_float_array(sig: Any, expected_len: int) -> np.ndarray:
    if isinstance(sig, pd.DataFrame):
        if sig.shape[1] != 1:
            raise ValueError(f"Expected 1D signal output, got DataFrame with shape {sig.shape}")
        arr = sig.iloc[:, 0].to_numpy(dtype=float)
    elif isinstance(sig, pd.Series):
        arr = sig.to_numpy(dtype=float)
    else:
        arr = np.asarray(sig, dtype=float).reshape(-1)
    if len(arr) != expected_len:
        raise ValueError(f"Signal length {len(arr)} != input length {expected_len}")
    return arr


def _arrays_equal(a: np.ndarray, b: np.ndarray, tol: float) -> np.ndarray:
    """Elementwise closeness where NaN == NaN counts as equal."""
    both_nan = np.isnan(a) & np.isnan(b)
    close = np.abs(a - b) <= tol
    return both_nan | close


def _mutate_future_rows(df: pd.DataFrame, cutoff_idx: int, rng: np.random.Generator) -> pd.DataFrame:
    """Aggressively perturb all numeric columns strictly AFTER `cutoff_idx`."""
    mut = df.copy(deep=True)
    n_future = len(mut) - (cutoff_idx + 1)
    if n_future <= 0:
        return mut

    numeric_cols = mut.select_dtypes(include=[np.number]).columns.tolist()
    for col in numeric_cols:
        col_vals = mut[col].iloc[cutoff_idx + 1 :].to_numpy(dtype=float)
        # Apply strong multiplicative + additive chaos to expose any full-series stats / shift(-k)
        factors = rng.choice([0.2, 0.4, 2.5, 5.0], size=n_future)
        scale = float(np.nanstd(mut[col].iloc[: cutoff_idx + 1].to_numpy(dtype=float)))
        if not np.isfinite(scale) or scale <= 0.0:
            scale = 1.0
        jitter = rng.normal(0.0, scale * 3.0, size=n_future)
        perturbed = col_vals * factors + jitter
        # Keep strictly positive columns (like OHLCV) positive while remaining extreme
        if np.nanmin(mut[col].to_numpy(dtype=float)) >= 0.0:
            perturbed = np.abs(perturbed) + 1e-4
        mut.iloc[cutoff_idx + 1 :, mut.columns.get_loc(col)] = perturbed

    # Maintain basic OHLC ordering if standard columns exist so strict strategy parsers don't crash
    cols_lower = {c.lower(): c for c in mut.columns}
    if all(k in cols_lower for k in ("open", "high", "low", "close")):
        o = mut[cols_lower["open"]].iloc[cutoff_idx + 1 :].to_numpy(dtype=float)
        h = mut[cols_lower["high"]].iloc[cutoff_idx + 1 :].to_numpy(dtype=float)
        l = mut[cols_lower["low"]].iloc[cutoff_idx + 1 :].to_numpy(dtype=float)
        c = mut[cols_lower["close"]].iloc[cutoff_idx + 1 :].to_numpy(dtype=float)
        hi = np.maximum.reduce([o, h, l, c])
        lo = np.minimum.reduce([o, h, l, c])
        mut.iloc[cutoff_idx + 1 :, mut.columns.get_loc(cols_lower["high"])] = hi
        mut.iloc[cutoff_idx + 1 :, mut.columns.get_loc(cols_lower["low"])] = lo

    return mut


def check_prefix_invariance(
    strategy_fn: Callable[[pd.DataFrame], Any],
    df: pd.DataFrame,
    probe_points: int = 8,
    warmup: int = 20,
    tol: float = 1e-10,
    seed: int = 42,
) -> Dict[str, Any]:
    """
    Black-box runtime look-ahead detector.

    Runs both:
      - Prefix truncation check (`df.iloc[:t+1]`)
      - Future-shock mutation check (mutating rows `t+1..N-1`)
    across `probe_points` timestamps after `warmup`.

    Returns a structured diagnostic dict with `passed`, `status`, `leaks`, and `summary`.
    """
    n = len(df)
    if n < warmup + 5:
        raise ValueError(f"DataFrame length ({n}) must be at least warmup + 5 ({warmup + 5})")

    base_sig = _to_1d_float_array(strategy_fn(df.copy(deep=True)), n)

    # First verify determinism: running twice on identical input must match!
    base_sig_2 = _to_1d_float_array(strategy_fn(df.copy(deep=True)), n)
    if not np.all(_arrays_equal(base_sig, base_sig_2, tol)):
        return {
            "check": "prefix_invariance_oracle",
            "status": "WARN",
            "passed": False,
            "deterministic": False,
            "reason": "Strategy function is non-deterministic across identical inputs; fix random seed before auditing causality.",
            "leaks": [],
            "probes_tested": 0,
        }

    probe_indices = np.unique(
        np.linspace(warmup, n - 2, num=min(probe_points, max(1, n - warmup - 1)), dtype=int)
    )
    rng = np.random.default_rng(seed)
    leaks: List[Dict[str, Any]] = []

    for t in probe_indices:
        t_int = int(t)
        ts_label = str(df.index[t_int])

        # Test A: Prefix truncation (catches full-series fit/z-score/rank/quantile & backward fill)
        trunc_df = df.iloc[: t_int + 1].copy(deep=True)
        trunc_sig = _to_1d_float_array(strategy_fn(trunc_df), t_int + 1)
        eq_trunc = _arrays_equal(base_sig[: t_int + 1], trunc_sig, tol)
        if not np.all(eq_trunc):
            bad_idx = np.where(~eq_trunc)[0]
            first_bad = int(bad_idx[0])
            max_diff = float(np.nanmax(np.abs(base_sig[bad_idx] - trunc_sig[bad_idx]))) if len(bad_idx) else float("nan")
            leaks.append({
                "mode": "prefix_truncation",
                "probe_idx": t_int,
                "probe_label": ts_label,
                "affected_past_bars": int(len(bad_idx)),
                "first_changed_bar": first_bad,
                "base_val_at_probe": None if np.isnan(base_sig[t_int]) else round(float(base_sig[t_int]), 8),
                "trunc_val_at_probe": None if np.isnan(trunc_sig[t_int]) else round(float(trunc_sig[t_int]), 8),
                "max_abs_diff": None if np.isnan(max_diff) else round(max_diff, 8),
            })

        # Test B: Future-shock mutation (catches shift(-k), centered windows, peeking future bar t+1)
        mut_df = _mutate_future_rows(df, t_int, rng)
        mut_sig = _to_1d_float_array(strategy_fn(mut_df), n)
        eq_mut = _arrays_equal(base_sig[: t_int + 1], mut_sig[: t_int + 1], tol)
        if not np.all(eq_mut):
            bad_idx = np.where(~eq_mut)[0]
            first_bad = int(bad_idx[0])
            max_diff = float(np.nanmax(np.abs(base_sig[bad_idx] - mut_sig[bad_idx]))) if len(bad_idx) else float("nan")
            leaks.append({
                "mode": "future_mutation",
                "probe_idx": t_int,
                "probe_label": ts_label,
                "affected_past_bars": int(len(bad_idx)),
                "first_changed_bar": first_bad,
                "base_val_at_probe": None if np.isnan(base_sig[t_int]) else round(float(base_sig[t_int]), 8),
                "mut_val_at_probe": None if np.isnan(mut_sig[t_int]) else round(float(mut_sig[t_int]), 8),
                "max_abs_diff": None if np.isnan(max_diff) else round(max_diff, 8),
            })

    passed = len(leaks) == 0
    return {
        "check": "prefix_invariance_oracle",
        "status": "PASS" if passed else "FAIL",
        "passed": passed,
        "deterministic": True,
        "probes_tested": int(len(probe_indices)),
        "leak_count": int(len(leaks)),
        "leaks": leaks[:10],
        "summary": (
            f"Causal invariance verified across {len(probe_indices)} truncation + future-mutation probes."
            if passed
            else f"LOOK-AHEAD LEAK PROVEN: {len(leaks)} probe violation(s) detected; future data altered historical signals."
        ),
    }


def scan_ast_leak_hints(source_code: str, filename: str = "<memory>") -> Dict[str, Any]:
    """
    Lightweight static AST supplement catching common vectorized look-ahead smells:
      - .shift(-k) negative shift
      - .rolling(..., center=True)
      - .bfill() / .fillna(method='bfill'/'backfill')
      - .fit_transform(...) on full series without explicit pipeline split
    """
    tree = ast.parse(source_code, filename=filename)
    findings: List[Dict[str, Any]] = []

    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
            attr = node.func.attr
            lineno = getattr(node, "lineno", 0)

            # 1. Negative shift: .shift(-1)
            if attr == "shift" and node.args:
                arg0 = node.args[0]
                if isinstance(arg0, ast.UnaryOp) and isinstance(arg0.op, ast.USub):
                    if isinstance(arg0.operand, ast.Constant) and isinstance(arg0.operand.value, (int, float)):
                        if arg0.operand.value > 0:
                            findings.append({
                                "rule": "NEGATIVE_SHIFT",
                                "severity": "HIGH",
                                "line": lineno,
                                "message": f".shift(-{arg0.operand.value}) pulls future rows backward into the present.",
                            })
                elif isinstance(arg0, ast.Constant) and isinstance(arg0.value, (int, float)) and arg0.value < 0:
                    findings.append({
                        "rule": "NEGATIVE_SHIFT",
                        "severity": "HIGH",
                        "line": lineno,
                        "message": f".shift({arg0.value}) pulls future rows backward into the present.",
                    })

            # 2. Centered rolling window: .rolling(..., center=True)
            if attr == "rolling":
                for kw in node.keywords:
                    if kw.arg == "center" and isinstance(kw.value, ast.Constant) and kw.value.value is True:
                        findings.append({
                            "rule": "CENTERED_ROLLING",
                            "severity": "HIGH",
                            "line": lineno,
                            "message": ".rolling(..., center=True) uses future bars to compute the current window.",
                        })

            # 3. Backfill leakage: .bfill() or .fillna(method="bfill"/"backfill")
            if attr == "bfill":
                findings.append({
                    "rule": "BACKWARD_FILL",
                    "severity": "HIGH",
                    "line": lineno,
                    "message": ".bfill() propagates future observations backward into missing past rows.",
                })
            if attr == "fillna":
                for kw in node.keywords:
                    if kw.arg == "method" and isinstance(kw.value, ast.Constant) and kw.value.value in ("bfill", "backfill"):
                        findings.append({
                            "rule": "BACKWARD_FILL",
                            "severity": "HIGH",
                            "line": lineno,
                            "message": f".fillna(method='{kw.value.value}') leaks future values into the past.",
                        })

            # 4. Full-sample fit_transform warning
            if attr == "fit_transform":
                findings.append({
                    "rule": "FULL_SAMPLE_FIT_TRANSFORM",
                    "severity": "MEDIUM",
                    "line": lineno,
                    "message": ".fit_transform() may leak future mean/std unless strictly confined to training folds.",
                })

    high_count = sum(1 for f in findings if f["severity"] == "HIGH")
    status = "FAIL" if high_count > 0 else ("WARN" if findings else "PASS")
    return {
        "check": "ast_static_leak_hints",
        "status": status,
        "passed": status == "PASS",
        "finding_count": len(findings),
        "high_severity_count": high_count,
        "findings": findings,
        "summary": (
            "No common static AST look-ahead patterns detected."
            if not findings
            else f"Detected {len(findings)} static leak hint(s) ({high_count} high severity)."
        ),
    }
