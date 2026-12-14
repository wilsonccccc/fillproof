# Contributing to FillProof

Thank you for helping make quantitative backtesting more honest!

## What Makes a Great Contribution?

1. **New Backtest Failure Modes & Traps**: Have you seen a subtle look-ahead leak, broker fill quirk, or data corruption bug that Fooled a backtest? Open an Issue with a minimal reproducible snippet!
2. **Framework & Broker Export Adapters**: Clean, zero-heavy-dependency parsers for additional platforms (e.g., QuantConnect JSON, Backtrader observers, NinjaTrader CSV, MetaTrader HTML/CSV).
3. **Adversarial Tests**: Every new detector must include BOTH:
   - A **true-positive** test proving it catches the exact injected defect, and
   - A **zero-false-positive** test proving a clean causal baseline passes.

## Local Development Setup

```bash
git clone https://github.com/withinwork/fillproof.git
cd fillproof
pip install -e .
python -m unittest discover -s tests -p "test_*.py" -v
```

## Guidelines

- Keep runtime dependencies minimal (`numpy` and `pandas` only for core).
- Keep all reports self-contained and offline-capable.
- All contributions are licensed under the [MIT License](LICENSE).
