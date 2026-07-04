# Hypothesis Ledger

Every strategy in this repository starts here — as a falsifiable hypothesis —
before a single line of strategy code is written. The template is mandatory.
No ML models until the baseline non-ML version is statistically validated;
a fancy model must beat the linear benchmark by >0.2 Sharpe **with lower
fold-Sharpe variance**, or it is rejected (`research/backtest.py::ml_gate`).

---

## Template

```
### H-<number>: <name>
- **I believe** <X anomaly> exists
- **because** <Y market inefficiency / structural reason>.
- **If tested, it should manifest as** <Z — a measurable, falsifiable effect>.
- **Falsification criteria:** what result kills this idea outright.
- **Status:** PROPOSED | TESTING | VALIDATED | RETIRED (link post-mortem)
```

---

### H-001: Sector-scoped statistical arbitrage (Pairs Trading) — ACTIVE

- **I believe** short-horizon mean reversion exists in the price *spread*
  between cointegrated pairs of stocks within the same sector,
- **because** pairs sharing sector-level cash-flow drivers are priced by
  partially segmented investor flows (index rebalancing, single-name news,
  ETF creation/redemption) that temporarily push one leg away from the
  shared fair-value relationship faster than arbitrage capital corrects it.
- **If tested, it should manifest as** spreads of Engle-Granger cointegrated
  sector pairs (p < 0.05) exhibiting a mean-reversion half-life under 5
  trading days, such that entering at |z| ≥ 2.0 and exiting at |z| ≤ 1.5 (or
  after 10 days) produces positive out-of-sample returns after 3bps+impact
  slippage, borrow drag, and latency penalties, across ≥ 3 walk-forward folds.
- **Falsification criteria:**
  - OOS Sharpe ≤ 0 in aggregate, or negative in a majority of folds; or
  - the effect only survives with half-lives > 5 days (capacity/regime story
    changes and the hypothesis as stated is dead); or
  - paper-trade Sharpe < 50% of backtest Sharpe after 90 days (edge decay
    auto-retirement).
- **Status:** TESTING — baseline (non-ML, Kalman hedge ratio) only.
  No ML variant may be proposed until this baseline is validated.

---

### H-002: Momentum with fundamental quality filter — DORMANT (module disabled)

- **I believe** 90-day price momentum persists among the top 500 liquid US
  names when confirmed by fundamental quality (Piotroski F-Score),
- **because** institutional capital under-reacts to gradual fundamental
  improvement, and quality filtering removes the junk-rally names where
  momentum crashes concentrate.
- **If tested, it should manifest as** risk-adjusted momentum (momentum /
  realized vol) rankings, long F-Score > 6 with sector confirmation and short
  F-Score < 3 with sector breadth < 40%, holding 5–10 names, producing
  positive OOS returns after full friction across ≥ 3 walk-forward folds.
- **Falsification criteria:** OOS Sharpe ≤ 0 after costs; or the F-Score
  filter adds no Sharpe vs. unfiltered momentum (then the hypothesis is
  really just "momentum" and must be restated).
- **Status:** PROPOSED — `enabled: false` in config.yaml until Phase 1 gate
  passes (90-day paper, Sharpe > 1.0, on the active strategy).
