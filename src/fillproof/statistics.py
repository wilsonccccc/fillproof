"""
Engine 5: Statistical Honesty, Multiple-Testing & Sealed Holdout Verification.

Implements:
  1. Bailey & Lopez de Prado (2014) Deflated Sharpe Ratio (DSR) adjusted for:
       - True number of strategies / LLM prompts / grid trials `n_trials`
       - Skewness & Excess Kurtosis of returns
       - Lo (2002) autocorrelation-adjusted effective Sharpe standard error
  2. Combinatorial Symmetric Cross-Validation (CSCV) Probability of Backtest Overfitting (PBO)
     for a matrix of strategy trial returns `(T, M)`.
  3. Luck-Concentration Collapse Test: removes the Top-K best trades/bars (or best month)
     to detect lottery-ticket strategies whose entire Sharpe came from 2-3 lucky outliers.
  4. SHA-256 Sealed Out-of-Sample Dataset Manifest (`seal_dataset_manifest` / `verify_dataset_manifest`).
"""
from __future__ import annotations

import hashlib
import itertools
import json
import math
import os
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Sequence
import numpy as np


def _norm_cdf(x: float) -> float:
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def _norm_ppf(p: float) -> float:
    """Acklam's rational approximation to the standard normal inverse CDF (max err < 1.15e-9)."""
    if p <= 0.0:
        return -10.0
    if p >= 1.0:
        return 10.0
    a = [-3.969683028665376e01, 2.209460984245205e02, -2.759285104469687e02,
          1.383577518672690e02, -3.066479806614716e01, 2.506628277459239e00]
    b = [-5.447609879822406e01, 1.615858368580409e02, -1.556989798598866e02,
          6.680131188771972e01, -1.328068155288572e01]
    c = [-7.784894002430293e-03, -3.223964580411365e-01, -2.400758277161838e00,
         -2.549732539343734e00,  4.374664141464968e00,  2.938163982698783e00]
    d = [ 7.784695709041462e-03,  3.224671290700398e-01,  2.445134137142996e00,
          3.754408661907416e00]
    plow, phigh = 0.02425, 1.0 - 0.02425
    if p < plow:
        q = math.sqrt(-2.0 * math.log(p))
        return (((((c[0]*q+c[1])*q+c[2])*q+c[3])*q+c[4])*q+c[5]) / ((((d[0]*q+d[1])*q+d[2])*q+d[3])*q+1.0)
    if p <= phigh:
        q = p - 0.5
        r = q * q
        return (((((a[0]*r+a[1])*r+a[2])*r+a[3])*r+a[4])*r+a[5])*q / (((((b[0]*r+b[1])*r+b[2])*r+b[3])*r+b[4])*r+1.0)
    q = math.sqrt(-2.0 * math.log(1.0 - p))
    return -(((((c[0]*q+c[1])*q+c[2])*q+c[3])*q+c[4])*q+c[5]) / ((((d[0]*q+d[1])*q+d[2])*q+d[3])*q+1.0)


def compute_deflated_sharpe(
    returns: Sequence[float],
    n_trials: int = 1,
    periods_per_year: float = 252.0,
    sr_variance_across_trials: Optional[float] = None,
) -> Dict[str, Any]:
    """
    Computes Bailey & Lopez de Prado (2014) Deflated Sharpe Ratio (DSR) + Lo (2002) lag-1
    autocorrelation-adjusted Sharpe ratio.
    """
    r = np.asarray(returns, dtype=float)
    r = r[np.isfinite(r)]
    t = len(r)
    if t < 10:
        raise ValueError("Need at least 10 return observations to compute Deflated Sharpe Ratio.")

    mu = float(np.mean(r))
    sd = float(np.std(r, ddof=1))
    if sd <= 1e-12:
        return {
            "check": "deflated_sharpe_ratio",
            "status": "FAIL",
            "passed": False,
            "n_obs": t,
            "n_trials": int(n_trials),
            "annualized_sharpe": 0.0,
            "dsr": 0.0,
            "summary": "Zero return variance; strategy is flat or constant.",
        }

    sr_non_ann = mu / sd
    sr_ann = sr_non_ann * math.sqrt(periods_per_year)

    z = (r - mu) / sd
    skew = float(np.mean(z ** 3))
    kurt = float(np.mean(z ** 4))  # Pearson kurtosis (normal = 3.0)

    # Lag-1 autocorrelation (Lo 2002 correction for serial correlation)
    rho1 = float(np.corrcoef(r[:-1], r[1:])[0, 1]) if t > 3 else 0.0
    if not np.isfinite(rho1):
        rho1 = 0.0
    lo_factor = math.sqrt(max(0.1, (1.0 + rho1) / max(1.0 - rho1, 0.05)))
    sr_ann_lo_adj = sr_ann / lo_factor

    # Expected maximum non-annualized Sharpe across `n_trials` independent null trials
    # Reference cross-trial non-ann Sharpe std (default 1/sqrt(T) under null, or supplied variance)
    if n_trials <= 1:
        sr_star_non_ann = 0.0
    else:
        euler_gamma = 0.5772156649015329
        sr_std = math.sqrt(sr_variance_across_trials) if sr_variance_across_trials is not None else (1.0 / math.sqrt(t))
        z1 = _norm_ppf(1.0 - 1.0 / float(n_trials))
        z2 = _norm_ppf(1.0 - 1.0 / (float(n_trials) * math.e))
        sr_star_non_ann = sr_std * ((1.0 - euler_gamma) * z1 + euler_gamma * z2)

    # Standard error of Sharpe accounting for skew & kurtosis (Mertens 2002 / B&LdP 2014)
    denom_sq = 1.0 - skew * sr_non_ann + ((kurt - 1.0) / 4.0) * (sr_non_ann ** 2)
    denom = math.sqrt(max(denom_sq, 1e-6))
    z_dsr = ((sr_non_ann - sr_star_non_ann) * math.sqrt(t - 1.0)) / denom
    dsr_prob = _norm_cdf(z_dsr)

    if dsr_prob >= 0.95:
        status = "PASS"
    elif dsr_prob >= 0.70:
        status = "WARN"
    else:
        status = "FAIL"

    return {
        "check": "deflated_sharpe_ratio",
        "status": status,
        "passed": status == "PASS",
        "n_obs": t,
        "n_trials": int(n_trials),
        "annualized_sharpe": round(sr_ann, 3),
        "lo_autocorr_adj_sharpe": round(sr_ann_lo_adj, 3),
        "lag1_autocorr": round(rho1, 4),
        "skewness": round(skew, 3),
        "kurtosis": round(kurt, 3),
        "expected_max_null_sharpe_ann": round(sr_star_non_ann * math.sqrt(periods_per_year), 3),
        "dsr": round(dsr_prob, 4),
        "summary": (
            f"Ann. Sharpe = {sr_ann:.2f} (Lo-adj {sr_ann_lo_adj:.2f}) across N={n_trials} trial(s) -> "
            f"DSR = {dsr_prob*100:.1f}% (null hurdle SR = {sr_star_non_ann*math.sqrt(periods_per_year):.2f})."
        ),
    }


def compute_cscv_pbo(
    trial_returns_matrix: np.ndarray,
    n_blocks: int = 8,
    max_combinations: int = 128,
) -> Dict[str, Any]:
    """
    Bailey et al. (2017) Combinatorial Symmetric Cross-Validation (CSCV) Probability of
    Backtest Overfitting (PBO) given a `(T, M)` matrix of `M` strategy variants over `T` bars.
    """
    mat = np.asarray(trial_returns_matrix, dtype=float)
    if mat.ndim != 2 or mat.shape[1] < 2:
        raise ValueError("trial_returns_matrix must be 2D with shape (T, M>=2).")
    if n_blocks % 2 != 0 or n_blocks < 4:
        raise ValueError("n_blocks must be an even integer >= 4.")

    t_len, m_trials = mat.shape
    block_size = t_len // n_blocks
    if block_size < 5:
        raise ValueError(f"Not enough rows ({t_len}) for {n_blocks} CSCV blocks.")

    trimmed = mat[: block_size * n_blocks]
    blocks = [trimmed[i * block_size : (i + 1) * block_size] for i in range(n_blocks)]
    combos = list(itertools.combinations(range(n_blocks), n_blocks // 2))
    if len(combos) > max_combinations:
        step = max(1, len(combos) // max_combinations)
        combos = combos[::step][:max_combinations]

    def _col_sharpe(arr: np.ndarray) -> np.ndarray:
        mu = np.mean(arr, axis=0)
        sd = np.std(arr, axis=0, ddof=1)
        return np.where(sd > 1e-12, mu / sd, -1e9)

    logits: List[float] = []
    underperform_median = 0
    for is_idx in combos:
        is_set = set(is_idx)
        oos_idx = [i for i in range(n_blocks) if i not in is_set]
        is_mat = np.vstack([blocks[i] for i in is_idx])
        oos_mat = np.vstack([blocks[i] for i in oos_idx])

        sr_is = _col_sharpe(is_mat)
        sr_oos = _col_sharpe(oos_mat)
        best_is = int(np.argmax(sr_is))

        # Relative rank of IS-winner inside OOS distribution in (0, 1)
        rank = float(np.sum(sr_oos <= sr_oos[best_is])) / float(m_trials + 1)
        rank = min(max(rank, 1e-4), 1.0 - 1e-4)
        logit = math.log(rank / (1.0 - rank))
        logits.append(logit)
        if logit <= 0.0:
            underperform_median += 1

    pbo = underperform_median / len(logits)
    status = "PASS" if pbo <= 0.25 else ("WARN" if pbo <= 0.50 else "FAIL")
    return {
        "check": "cscv_pbo",
        "status": status,
        "passed": status == "PASS",
        "n_trials": int(m_trials),
        "n_combinations": len(logits),
        "pbo": round(pbo, 4),
        "median_logit": round(float(np.median(logits)), 3),
        "summary": f"CSCV PBO = {pbo*100:.1f}% across {m_trials} variants ({len(logits)} splits).",
    }


def audit_luck_concentration(
    trade_or_bar_returns: Sequence[float],
    remove_top_k: int = 3,
    periods_per_year: float = 252.0,
) -> Dict[str, Any]:
    """
    Removes the top `remove_top_k` largest positive returns/trades and checks whether the
    strategy still has positive edge. Catches "lottery ticket" backtests.
    """
    r = np.asarray(trade_or_bar_returns, dtype=float)
    r = r[np.isfinite(r)]
    if len(r) <= remove_top_k + 3:
        raise ValueError("Not enough observations for Top-K removal test.")

    full_sum = float(np.sum(r))
    full_cum = float(np.prod(1.0 + np.clip(r, -0.999, 10.0)) - 1.0)
    full_sr = (float(np.mean(r)) / max(float(np.std(r, ddof=1)), 1e-12)) * math.sqrt(periods_per_year)

    top_idx = np.argsort(r)[-remove_top_k:]
    trimmed = np.delete(r, top_idx)
    trim_sum = float(np.sum(trimmed))
    trim_cum = float(np.prod(1.0 + np.clip(trimmed, -0.999, 10.0)) - 1.0)
    trim_sr = (float(np.mean(trimmed)) / max(float(np.std(trimmed, ddof=1)), 1e-12)) * math.sqrt(periods_per_year)

    top_k_share = (float(np.sum(r[top_idx])) / max(full_sum, 1e-9)) if full_sum > 0 else 1.0
    collapses = (full_cum > 0.0) and (trim_cum <= 0.0)

    if collapses or top_k_share > 0.65:
        status = "FAIL"
    elif top_k_share > 0.40:
        status = "WARN"
    else:
        status = "PASS"

    return {
        "check": "luck_concentration_top_k",
        "status": status,
        "passed": status == "PASS",
        "remove_top_k": int(remove_top_k),
        "full_cum_return_pct": round(full_cum * 100.0, 2),
        "ex_top_k_cum_return_pct": round(trim_cum * 100.0, 2),
        "full_sharpe": round(full_sr, 3),
        "ex_top_k_sharpe": round(trim_sr, 3),
        "top_k_profit_share": round(top_k_share, 4),
        "collapses_without_top_k": bool(collapses),
        "summary": (
            f"Top-{remove_top_k} outliers account for {top_k_share*100:.1f}% of gross sum "
            f"(Cum return {full_cum*100:+.1f}% -> {trim_cum*100:+.1f}% ex-top-{remove_top_k})."
        ),
    }


def _sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def seal_dataset_manifest(file_paths: Sequence[str], manifest_path: str, oos_start_date: str = "") -> Dict[str, Any]:
    """
    Creates a cryptographic SHA-256 seal over holdout OOS files + timestamps BEFORE model fitting,
    enabling verifiable non-tampering audits later.
    """
    entries = []
    for p in sorted(file_paths):
        abs_p = os.path.abspath(p)
        entries.append({
            "path": os.path.basename(abs_p),
            "bytes": os.path.getsize(abs_p),
            "sha256": _sha256_file(abs_p),
        })
    payload = {
        "sealed_at_utc": datetime.now(timezone.utc).isoformat(),
        "oos_start_date": oos_start_date,
        "files": entries,
    }
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    payload["manifest_sha256"] = hashlib.sha256(canonical).hexdigest()

    os.makedirs(os.path.dirname(os.path.abspath(manifest_path)), exist_ok=True)
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    return payload


def verify_dataset_manifest(manifest_path: str, data_dir: str) -> Dict[str, Any]:
    """Verifies that sealed holdout files match their recorded SHA-256 hashes bit-for-bit."""
    with open(manifest_path, "r", encoding="utf-8") as f:
        manifest = json.load(f)

    mismatches: List[str] = []
    verified = 0
    for entry in manifest.get("files", []):
        fp = os.path.join(data_dir, entry["path"])
        if not os.path.exists(fp):
            mismatches.append(f"MISSING: {entry['path']}")
            continue
        actual = _sha256_file(fp)
        if actual != entry["sha256"]:
            mismatches.append(f"HASH_MISMATCH: {entry['path']}")
        else:
            verified += 1

    passed = len(mismatches) == 0
    return {
        "check": "sealed_oos_manifest",
        "status": "PASS" if passed else "FAIL",
        "passed": passed,
        "verified_files": verified,
        "mismatches": mismatches,
        "manifest_sha256": manifest.get("manifest_sha256"),
        "summary": (
            f"All {verified} sealed OOS file(s) verified bit-exact."
            if passed
            else f"SEAL BROKEN: {len(mismatches)} mismatch(es): {mismatches[:5]}"
        ),
    }
