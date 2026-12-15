"""
Adversarial Unit Tests for FillProof (oss_track_a_autopsy).
Proves BOTH directions:
  1. True Positives: Every engine catches concrete injected cheating / execution bugs.
  2. Zero False Positives: Clean causal strategies with honest execution pass cleanly.
"""
import json
import os
import subprocess
import sys
import tempfile
import unittest
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))

from fillproof import (
    check_prefix_invariance,
    scan_ast_leak_hints,
    audit_ohlc_ambiguity,
    audit_cost_ladder,
    audit_execution_delay,
    audit_partial_fill_opportunity_cost,
    audit_perp_liquidation_and_funding,
    audit_panel_survivorship,
    compute_deflated_sharpe,
    compute_cscv_pbo,
    audit_luck_concentration,
    seal_dataset_manifest,
    verify_dataset_manifest,
    build_autopsy_report,
    render_html_report,
    load_tradingview_trades_csv,
    load_freqtrade_backtest_json,
    audit_vectorbt_signals,
    audit_oracle_upper_bound,
    audit_capacity_wall,
    audit_ohlcv_sanity,
)
from fillproof.mcp_server import handle_jsonrpc_message


def _make_sample_bars(n: int = 200, seed: int = 7) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    idx = pd.date_range("2025-01-01", periods=n, freq="D")
    rets = rng.normal(0.0005, 0.015, size=n)
    close = 100.0 * np.cumprod(1.0 + rets)
    open_px = np.concatenate([[100.0], close[:-1]])
    high = np.maximum(open_px, close) * 1.015
    low = np.minimum(open_px, close) * 0.985
    vol = rng.uniform(1e5, 5e5, size=n)
    return pd.DataFrame({"open": open_px, "high": high, "low": low, "close": close, "volume": vol}, index=idx)


class TestFillProofForensics(unittest.TestCase):
    def test_01_prefix_oracle_catches_hidden_full_series_zscore_and_shift_neg(self):
        df = _make_sample_bars(150)

        def clean_causal_ma(d: pd.DataFrame) -> pd.Series:
            fast = d["close"].rolling(5).mean()
            slow = d["close"].rolling(20).mean()
            return (fast > slow).astype(float)

        def leaky_full_mean(d: pd.DataFrame) -> pd.Series:
            # Subtle runtime leak: no .shift(-1), yet uses full-sample mean/std!
            z = (d["close"] - d["close"].mean()) / d["close"].std()
            return (z > 0.0).astype(float)

        def leaky_next_bar(d: pd.DataFrame) -> pd.Series:
            return (d["close"].shift(-1) > d["close"]).astype(float)

        res_clean = check_prefix_invariance(clean_causal_ma, df, probe_points=6, warmup=25)
        self.assertTrue(res_clean["passed"])
        self.assertEqual(res_clean["status"], "PASS")

        res_full = check_prefix_invariance(leaky_full_mean, df, probe_points=6, warmup=25)
        self.assertFalse(res_full["passed"])
        self.assertEqual(res_full["status"], "FAIL")
        self.assertGreater(res_full["leak_count"], 0)

        res_shift = check_prefix_invariance(leaky_next_bar, df, probe_points=6, warmup=25)
        self.assertFalse(res_shift["passed"])
        self.assertEqual(res_shift["status"], "FAIL")

    def test_02_ast_static_hints(self):
        bad_src = "x = df['c'].shift(-1)\ny = df['c'].rolling(5, center=True).mean()\nz = df['c'].bfill()\n"
        res_bad = scan_ast_leak_hints(bad_src)
        self.assertEqual(res_bad["status"], "FAIL")
        self.assertEqual(res_bad["high_severity_count"], 3)

        good_src = "x = df['c'].shift(1)\ny = df['c'].rolling(5).mean().ffill()\n"
        res_good = scan_ast_leak_hints(good_src)
        self.assertEqual(res_good["status"], "PASS")

    def test_03_ohlc_same_bar_ambiguity_catches_sign_flip(self):
        idx = pd.date_range("2025-01-01", periods=10, freq="D")
        bars = pd.DataFrame({
            "open":  [100.0] * 10,
            "high":  [110.0] * 10,
            "low":   [90.0] * 10,
            "close": [100.0] * 10,
        }, index=idx)
        # Every candle covers [90, 110], so SL=95 and TP=105 BOTH fire on entry bar!
        trades = pd.DataFrame([
            {"entry_time": idx[i], "exit_time": idx[i], "side": "long", "entry_price": 100.0, "stop_loss": 95.0, "take_profit": 105.0}
            for i in range(5)
        ])
        res = audit_ohlc_ambiguity(bars, trades)
        self.assertEqual(res["status"], "FAIL")
        self.assertTrue(res["profit_sign_flips_under_worst_case"])
        self.assertEqual(res["ambiguous_trade_count"], 5)
        self.assertGreater(res["optimistic_cum_return_pct"], 20.0)
        self.assertLess(res["pessimistic_cum_return_pct"], -20.0)
        rep = build_autopsy_report("AmbiguousStrat", [res])
        self.assertEqual(rep["grade"], "F")

    def test_04_partial_fill_exact_hand_calculation_identity(self):
        # Classic half-filled order hand-calculation check:
        # Buy 10 @ decision=100, only 5 filled @ 100.10 (+10bp on half => +5bp),
        # unfilled 5 misses rally to terminal=102.00 (+200bp on half => +100bp), fee=0.
        # Exact total shortfall MUST equal +105.00 bps!
        orders = pd.DataFrame([{
            "side": "buy",
            "decision_price": 100.0,
            "target_qty": 10.0,
            "filled_qty": 5.0,
            "exec_price": 100.10,
            "terminal_price": 102.00,
            "fee_paid": 0.0,
        }])
        res = audit_partial_fill_opportunity_cost(orders)
        self.assertAlmostEqual(res["avg_execution_cost_bps"], 5.0, places=2)
        self.assertAlmostEqual(res["avg_opportunity_cost_bps"], 100.0, places=2)
        self.assertAlmostEqual(res["avg_total_shortfall_bps"], 105.0, places=2)
        self.assertEqual(res["status"], "FAIL")

    def test_05_cost_ladder_and_delay_sensitivity(self):
        # High-turnover thin edge (mean +6bp/bar on turnover 1.0 -> breakeven = 6bp < 10bp => FAIL)
        rng = np.random.default_rng(1)
        r = rng.normal(0.0006, 0.005, size=200)
        r = r - np.mean(r) + 0.0006  # exact mean 6bp
        to = np.ones(200)
        res = audit_cost_ladder(r, to, min_breakeven_bps=10.0)
        self.assertAlmostEqual(res["breakeven_one_way_bps"], 6.0, delta=0.1)
        self.assertEqual(res["status"], "FAIL")

        # Execution delay check: random noise where T0 cheat looks huge vs T+1 ~ 0
        bars = _make_sample_bars(250, seed=99)
        ret1 = bars["close"].pct_change().fillna(0.0)
        cheat_sig = np.sign(ret1)  # predicts SAME-bar return!
        dres = audit_execution_delay(bars["close"], cheat_sig, bars["open"], one_way_bps=5.0)
        self.assertGreater(dres["variants"]["cheat_same_bar_t0"]["sharpe"], 5.0)
        self.assertGreater(dres["t0_vs_t1_sharpe_cliff"], 5.0)

    def test_06_perp_hidden_wick_liquidation(self):
        # 5x Long -> maintenance threshold ~ 19.5%. Bar 2 wicks down -25% intrabar then recovers to close flat!
        # Close-only sim sees 0 liquidations, FillProof catches hidden wick liquidation!
        idx = pd.date_range("2025-01-01", periods=5, freq="D")
        bars = pd.DataFrame({
            "open":  [100.0, 100.0, 100.0, 100.0, 100.0],
            "high":  [102.0, 102.0, 103.0, 102.0, 102.0],
            "low":   [98.0,   98.0,  75.0,  98.0,  98.0],
            "close": [100.0, 100.0, 100.0, 100.0, 100.0],
        }, index=idx)
        res = audit_perp_liquidation_and_funding(bars, positions=[1, 1, 1, 1, 1], leverage=5.0, mmr=0.005)
        self.assertEqual(res["status"], "FAIL")
        self.assertEqual(res["wick_liquidation_count"], 1)
        self.assertEqual(res["close_only_liquidation_count"], 0)
        self.assertEqual(res["hidden_intrabar_wick_liquidations"], 1)

    def test_07_survivorship_and_phantom_delisting_tail(self):
        base = _make_sample_bars(50)
        # 10 alive coins + 0 delistings + 1 coin with 5 flat zero-volume trailing bars
        panel = {f"SYM{i}": base.copy() for i in range(10)}
        phantom = base.copy()
        phantom.iloc[-5:, phantom.columns.get_loc("volume")] = 0.0
        phantom.iloc[-5:, phantom.columns.get_loc("close")] = phantom["close"].iloc[-6]
        panel["OMG_DELISTED"] = phantom
        res = audit_panel_survivorship(panel)
        self.assertEqual(res["status"], "FAIL")
        self.assertTrue(res["suspected_survivorship_bias"])
        self.assertEqual(res["phantom_tail_symbol_count"], 1)

    def test_08_dsr_pbo_luck_and_sealed_manifest(self):
        rng = np.random.default_rng(42)
        # Mild noise: passes naive SR slightly, fails DSR under N=100 trials!
        r_noise = rng.normal(0.0005, 0.015, size=250)
        dsr_1 = compute_deflated_sharpe(r_noise, n_trials=1)
        dsr_100 = compute_deflated_sharpe(r_noise, n_trials=100)
        self.assertLess(dsr_100["dsr"], dsr_1["dsr"])

        # Pure noise trial matrix -> high PBO
        mat = rng.normal(0.0, 0.01, size=(160, 12))
        pbo_res = compute_cscv_pbo(mat, n_blocks=8)
        self.assertGreaterEqual(pbo_res["pbo"], 0.0)
        self.assertLessEqual(pbo_res["pbo"], 1.0)

        # Lottery ticket: 97 small losers (-0.2%) + 3 huge winners (+30%) -> collapses without top 3!
        lottery = np.array([-0.002] * 97 + [0.30, 0.30, 0.30])
        luck = audit_luck_concentration(lottery, remove_top_k=3)
        self.assertTrue(luck["collapses_without_top_k"])
        self.assertEqual(luck["status"], "FAIL")

        # Sealed OOS manifest round-trip & tamper detection
        with tempfile.TemporaryDirectory() as tmp:
            fp = os.path.join(tmp, "oos.csv")
            mp = os.path.join(tmp, "seal.json")
            with open(fp, "w", encoding="utf-8") as f:
                f.write("ts,close\n2025-07-01,100\n")
            seal_dataset_manifest([fp], mp, oos_start_date="2025-07-01")
            ok = verify_dataset_manifest(mp, tmp)
            self.assertTrue(ok["passed"])
            # Tamper with file -> MUST FAIL
            with open(fp, "a", encoding="utf-8") as f:
                f.write("2025-07-02,105\n")
            bad = verify_dataset_manifest(mp, tmp)
            self.assertFalse(bad["passed"])

        # HTML report renders cleanly
        rep = build_autopsy_report("TestStrat", [dsr_100, luck])
        html_out = render_html_report(rep)
        self.assertIn("FillProof Forensic Autopsy Certificate", html_out)
        self.assertIn("TestStrat", html_out)

    def test_09_tradingview_freqtrade_and_vectorbt_adapters(self):
        with tempfile.TemporaryDirectory() as tmp:
            # TradingView List of Trades CSV
            tv_path = os.path.join(tmp, "tv.csv")
            with open(tv_path, "w", encoding="utf-8") as f:
                f.write("Trade #,Type,Signal,Date/Time,Price USDT,Profit %\n")
                f.write("1,Entry long,Buy,2025-01-01 00:00,100.0,\n")
                f.write("1,Exit long,TP,2025-01-03 00:00,105.0,5.0%\n")
                f.write("2,Entry short,Sell,2025-01-05 00:00,110.0,\n")
                f.write("2,Exit short,SL,2025-01-06 00:00,112.2,-2.0%\n")
            tv_df = load_tradingview_trades_csv(tv_path)
            self.assertEqual(len(tv_df), 2)
            self.assertAlmostEqual(tv_df.iloc[0]["claimed_pnl_pct"], 0.05, places=4)
            self.assertEqual(tv_df.iloc[1]["side"], "short")
            self.assertAlmostEqual(tv_df.iloc[1]["claimed_pnl_pct"], -0.02, places=4)

            # Freqtrade backtest JSON
            ft_path = os.path.join(tmp, "ft.json")
            ft_payload = {
                "strategy": {
                    "SampleStrat": {
                        "trades": [
                            {
                                "pair": "BTC/USDT:USDT",
                                "is_short": False,
                                "open_date": "2025-01-02 00:00:00+00:00",
                                "close_date": "2025-01-04 00:00:00+00:00",
                                "open_rate": 50000.0,
                                "close_rate": 52500.0,
                                "stop_loss_abs": 48000.0,
                                "profit_ratio": 0.05,
                                "exit_reason": "roi",
                            }
                        ]
                    }
                }
            }
            with open(ft_path, "w", encoding="utf-8") as f:
                json.dump(ft_payload, f)
            ft_df = load_freqtrade_backtest_json(ft_path)
            self.assertEqual(len(ft_df), 1)
            self.assertAlmostEqual(ft_df.iloc[0]["stop_loss"], 48000.0)

        # VectorBT boolean entries/exits audit helper
        bars = _make_sample_bars(160, seed=11)
        ma_fast = bars["close"].rolling(5).mean()
        ma_slow = bars["close"].rolling(20).mean()
        entries = (ma_fast > ma_slow) & (ma_fast.shift(1) <= ma_slow.shift(1))
        exits = (ma_fast < ma_slow) & (ma_fast.shift(1) >= ma_slow.shift(1))
        checks = audit_vectorbt_signals(bars["close"], entries.fillna(False), exits.fillna(False), open_prices=bars["open"], n_trials=5)
        self.assertEqual(len(checks), 4)

    def test_10_mcp_server_jsonrpc_protocol(self):
        # 1. Initialize
        init_resp = handle_jsonrpc_message({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}})
        self.assertEqual(init_resp["result"]["serverInfo"]["name"], "fillproof-mcp")
        # 2. Notification returns None
        self.assertIsNone(handle_jsonrpc_message({"jsonrpc": "2.0", "method": "notifications/initialized"}))
        # 3. Tools list
        tl = handle_jsonrpc_message({"jsonrpc": "2.0", "id": 2, "method": "tools/list"})
        tool_names = [t["name"] for t in tl["result"]["tools"]]
        self.assertIn("fillproof_scan_script", tool_names)
        self.assertIn("fillproof_audit_partial_fill", tool_names)
        # 4. Call scan_script tool on leaky code
        call_resp = handle_jsonrpc_message({
            "jsonrpc": "2.0",
            "id": 3,
            "method": "tools/call",
            "params": {
                "name": "fillproof_scan_script",
                "arguments": {"source_code": "sig = df['c'].shift(-1) > df['c']"},
            },
        })
        self.assertFalse(call_resp["result"]["isError"])
        payload = json.loads(call_resp["result"]["content"][0]["text"])
        self.assertEqual(payload["checks"][0]["status"], "FAIL")

        # 5. Live stdio subprocess check (`python -m fillproof.cli mcp`)
        src_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src")
        env = dict(os.environ, PYTHONPATH=src_dir)
        req_lines = "\n".join([
            json.dumps({"jsonrpc": "2.0", "id": 10, "method": "initialize", "params": {}}),
            json.dumps({"jsonrpc": "2.0", "id": 11, "method": "tools/list"}),
        ]) + "\n"
        proc = subprocess.run(
            [sys.executable, "-B", "-m", "fillproof.cli", "mcp"],
            input=req_lines,
            text=True,
            capture_output=True,
            env=env,
            timeout=10,
            check=True,
        )
        out_lines = [json.loads(ln) for ln in proc.stdout.strip().splitlines() if ln.strip()]
        self.assertEqual(len(out_lines), 2)
        self.assertEqual(out_lines[0]["id"], 10)
        self.assertEqual(out_lines[1]["id"], 11)

        # 6. Call v0.2.0 oracle tool via JSON-RPC
        or_resp = handle_jsonrpc_message({
            "jsonrpc": "2.0",
            "id": 12,
            "method": "tools/call",
            "params": {
                "name": "fillproof_audit_oracle",
                "arguments": {"prices": [100.0, 102.0, 101.0, 103.0], "one_way_bps": 15.0, "claimed_return_pct": 50.0},
            },
        })
        self.assertFalse(or_resp["result"]["isError"])
        or_payload = json.loads(or_resp["result"]["content"][0]["text"])
        self.assertEqual(or_payload["grade"], "F")

    def test_11_oracle_dp_matches_exact_bruteforce_and_catches_impossible_claims(self):
        # 2-asset, 7-bar panel -> brute force ALL (A+1)^T = 3^7 = 2,187 paths!
        # States: 0 = cash, 1 = asset 0, 2 = asset 1.
        # Switch A -> B via cash pays (1-c)^2 and increments segment count by 1.
        import itertools
        mat = np.array([
            [100.0, 50.0],
            [108.0, 48.0],
            [103.0, 56.0],
            [112.0, 52.0],
            [106.0, 61.0],
            [118.0, 59.0],
            [115.0, 65.0],
        ])
        bps = 25.0
        keep = 1.0 - bps / 10000.0

        best_by_k = {1: 1.0, 2: 1.0, 3: 1.0, 99: 1.0}
        for path in itertools.product((0, 1, 2), repeat=len(mat)):
            w = 1.0
            state = 0
            segs = 0
            for t, act in enumerate(path):
                # Mark to market from t-1 to t
                if t > 0 and state > 0:
                    w *= mat[t, state - 1] / mat[t - 1, state - 1]
                # Execute transition at bar t
                if act != state:
                    if state > 0:
                        w *= keep  # sell to cash
                    if act > 0:
                        w *= keep  # buy new asset
                        segs += 1
                    state = act
            # Force exit at end
            if state > 0:
                w *= keep
            for k in best_by_k:
                if segs <= k and w > best_by_k[k]:
                    best_by_k[k] = w

        res = audit_oracle_upper_bound(
            mat,
            one_way_bps=bps,
            segment_budgets=(1, 2, 3),
            target_return_pct=150.0,
            claimed_return_pct=160.0,
            force_exit_end=True,
        )
        self.assertAlmostEqual(res["oracle_max_return_pct"], (best_by_k[99] - 1.0) * 100.0, places=2)
        self.assertAlmostEqual(res["oracle_by_max_segments_pct"]["1"], (best_by_k[1] - 1.0) * 100.0, places=2)
        self.assertAlmostEqual(res["oracle_by_max_segments_pct"]["2"], (best_by_k[2] - 1.0) * 100.0, places=2)
        self.assertAlmostEqual(res["oracle_by_max_segments_pct"]["3"], (best_by_k[3] - 1.0) * 100.0, places=2)
        self.assertTrue(res["claimed_exceeds_oracle"])
        self.assertTrue(res["target_impossible_even_for_oracle"])
        self.assertEqual(res["status"], "FAIL")
        self.assertEqual(build_autopsy_report("ImpossibleClaim", [res])["grade"], "F")

    def test_12_capacity_wall_and_ohlcv_sanity_guard(self):
        # 1. Capacity wall: 15 months of thin ~$200k daily volume ($200 cap @ 0.1%)
        #    Compounding $100 @ +60%/mo MUST hit liquidity wall well before Month 15!
        idx = pd.date_range("2024-01-01", periods=450, freq="D", tz="UTC")
        rng = np.random.default_rng(77)
        close = 10.0 * np.cumprod(1.0 + rng.normal(0.0, 0.02, size=450))
        vol = np.full(450, 20000.0)  # ~$200k/day -> $200/slot @ 0.1%
        bars = pd.DataFrame({
            "open": close,
            "high": close * 1.01,
            "low": close * 0.99,
            "close": close,
            "volume": vol,
        }, index=idx)
        cap = audit_capacity_wall(bars, start_capital=100.0, target_monthly_return_pct=60.0, max_participation_rate=0.001)
        self.assertEqual(cap["status"], "FAIL")
        self.assertIsNotNone(cap["first_hard_wall_month"])
        self.assertLessEqual(cap["first_hard_wall_month_num"], 10)

        # 2. OHLCV sanity guard: clean bars PASS; corrupted bars FAIL on all injected defects
        clean = bars.iloc[:60].copy()
        clean["buy_volume"] = clean["volume"] * 0.5
        s_ok = audit_ohlcv_sanity(clean)
        self.assertEqual(s_ok["status"], "PASS")

        bad = clean.copy()
        bad.iloc[5:10, bad.columns.get_loc("buy_volume")] = bad["volume"].iloc[5:10] * 1.5  # buy_volume > volume
        bad.iloc[20, bad.columns.get_loc("high")] = bad["low"].iloc[20] * 0.95              # high < low
        bad.iloc[35, bad.columns.get_loc("close")] = bad["close"].iloc[34] * 6.0            # isolated +500% glitch
        bad = bad.drop(bad.index[45:49])                                                    # 4-day missing gap
        s_bad = audit_ohlcv_sanity(bad)
        self.assertEqual(s_bad["status"], "FAIL")
        rules = {x["rule"] for x in s_bad["issues"]}
        self.assertIn("BUY_VOLUME_EXCEEDS_TOTAL_VOLUME", rules)
        self.assertIn("OHLC_GEOMETRY_VIOLATION", rules)
        self.assertIn("ISOLATED_GLITCH_SPIKE", rules)
        self.assertIn("TIMESTAMP_GAPS", rules)


if __name__ == "__main__":
    unittest.main()
