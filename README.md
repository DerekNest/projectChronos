# projectChronos

[![ci](https://github.com/DerekNest/projectChronos/actions/workflows/ci.yml/badge.svg)](https://github.com/DerekNest/projectChronos/actions/workflows/ci.yml)

a paper-trading research prototype for polymarket prediction markets. it combines order
book feature engineering, a temporal convolutional network (TCN), and an LLM ensemble for
probability estimation, with a strict split between deterministic and fuzzy code.

**current status:** the TCN checkpoint does not beat the market price. on 142 markets that
resolved after it was trained, its brier score is 0.224 and the price scores 0.065. see
[evaluation](#evaluation-against-the-market-price). it should not be used for trading.

---

## architecture principle

every component belongs to exactly one of two layers. **never mix them.**

| layer | format | responsibility |
|---|---|---|
| deterministic | `.py` | math, risk constraints, api routing, kelly sizing |
| fuzzy reasoning | `SKILL.md` | sentiment analysis, probability estimation, post-mortem classification |

the files in `skills/` describe the reasoning steps. they are documentation: the prompts
that actually run are in `orchestrator.py` and nothing loads the skill files. the `.py`
files enforce hard constraints the LLM cannot override.

---

## pipeline

```
polymarket CLOB / gamma API
        │
        ▼
  scan_agent.py          ← discovers markets, filters by volume/liquidity
        │
        ▼
  data_pipeline.py       ← engineers 12 microstructure features per 64-tick window
        │
        ▼
  tcn_model.py           ← TCN inference → p_tcn (single float, YES probability)
        │
        ▼
  research_agent.py      ← scrapes news; an LLM turns it into sentiment + narrative
        │
        ▼
  orchestrator.py        ← LLM ensemble → p_ensemble weighted average
        │
        ▼
  validate_risk.py       ← edge gate → kelly sizing → hard position limits (SYNC)
        │
        ▼
  execution_agent.py     ← paper or live CLOB order submission
        │
        ▼
  compound_agent.py      ← trade log and metrics (not yet called, see limitations)
```

---

## feature engineering (12 features per tick)

`MarketDataPipeline` in `data_pipeline.py` turns ticks into `(batch, 12, 64)` float32
tensors. each feature is z-scored per market with running statistics and clipped to
`[-5, 5]`. features in order:

| idx | feature | description |
|-----|---------|-------------|
| 0 | `implied_probability` | midpoint of best bid and best ask |
| 1 | `spread_width` | bid-ask spread divided by the midpoint |
| 2 | `order_book_imbalance` | (bid depth - ask depth) / total depth |
| 3 | `volume_1h` | log of rolling 1-hour volume |
| 4 | `time_to_expiry` | exp(-0.1 * days remaining) |
| 5 | `prob_volatility` | rolling std of the midpoint |
| 6 | `trade_intensity` | trades per minute over 15 minutes |
| 7 | `price_momentum` | midpoint change over 10 ticks, per tick |
| 8 | `depth_at_best` | log of bid depth + ask depth |
| 9 | `vwap_deviation` | midpoint relative to the vwap of recent ticks |
| 10 | `mean_reversion_signal` | z-score of the midpoint against its 60-tick mean |
| 11 | `resolution_proximity` | 2 * abs(midpoint - 0.5) |

> training rebuilds these from past trades, so the spread and depth features are
> approximations. the live scanner has no trade feed, so features [6] and [9] are 0 in live
> use although they were real in training.

---

## TCN model

- architecture: temporal convolutional network (`models/tcn_model.py`)
- input contract: `(batch, 12, 64)` float32
- output: YES probability `p_tcn ∈ [0, 1]`, plus an uncertainty head that no loss term trains
- training: focal loss with `alpha=0.80` plus a brier term. YES was 21.5% of the training labels
- validation: market-level 80/20 split, so no market appears in both sets
- checkpoint: `best_val_brier = 0.1132` at epoch 5, stored in `models/tcn_weights.pt`
- the model is loaded once at startup

the 0.113 is not evidence of skill, for the reasons in the next section.

---

## evaluation against the market price

the market price is already a probability forecast, so it is the baseline that matters.
the sample and metrics were written down in
[docs/baseline_protocol.md](docs/baseline_protocol.md) before the data was downloaded.

750 markets that closed after 2026-04-19 were drawn at random from 30 days between
2026-05-01 and 2026-12-11, at most one per event and with $10k to $1M of volume. 142 had
enough trading history for the training code to build windows. the table shows the mean brier
score per market, where lower is better, with 95% intervals from resampling markets.

| forecast | brier | minus market price |
|---|---|---|
| market price at the same tick | 0.065 [0.049, 0.083] | |
| TCN checkpoint, features as it was trained | 0.224 [0.192, 0.257] | +0.159 [+0.127, +0.192] |
| TCN checkpoint, correct price feature | 0.330 [0.291, 0.370] | +0.265 [+0.221, +0.310] |
| constant 0.215 (training YES rate) | 0.251 [0.207, 0.295] | +0.186 [+0.141, +0.232] |
| constant 0.359 (this sample's YES rate) | 0.230 [0.202, 0.246] | +0.165 [+0.134, +0.188] |

averaged over all 2,404 windows, which is how 0.113 was computed, the price scores 0.062
and the checkpoint 0.205. the checkpoint loses clearly to the price and does about as well
as a constant.

**why it learned so little.** the ingest script used for training computed price as tokens
per dollar. that is always at least 1, so every price was clipped to 0.99 and the price
features were constant. the timestamps also appear to have been 1000 times too small, which
would have disabled time to expiry. `scripts/check_training_features.py` tests this against
the batch-norm statistics saved in the checkpoint: features rebuilt with both faults match
the stored variances with a correlation of 0.994, compared with 0.29 for correct features.
both faults are fixed in `historical_ingest.py`. the checkpoint has not been retrained.

**caveats**

- most of these windows are close to resolution (median 8 hours), because the pipeline keeps
  only the last 512 ticks of each market. 47% of them have a price at or beyond 0.05 or
  0.95, which makes the price look very accurate.
- only 17 markets had windows that pass the live scanner's filters (at least 24 hours left,
  price between 0.15 and 0.85). there the price scores 0.176 and the checkpoint 0.311, a
  difference of +0.135 [+0.020, +0.253]. that sample is small.
- training windows are normalized with statistics from the whole market, including later
  ticks. this look-ahead also affects the 0.113. with past-only normalization the checkpoint
  scores 0.233.
- the training markets were mostly from late 2024 and early 2025 and resolved YES less
  often than this sample, so part of the drop from 0.113 to 0.224 comes from different markets.
- the training trades came from a goldsky subgraph that has been shut down. the evaluation
  uses the same kind of fills from polymarket's data API. 74 of the 750 markets were skipped
  because they had more than 60,000 fills.

to reproduce it (no keys needed, about 45 minutes, mostly downloading):

```bash
python scripts/evaluate_baseline.py
```

full results are in [docs/baseline_results.json](docs/baseline_results.json), with
per-market scores in [docs/baseline_markets.csv](docs/baseline_markets.csv).

---

## LLM ensemble

configured in `settings.py` (`PREDICT.ENSEMBLE_WEIGHTS`). weights must sum to 1.0
(validated at import — will raise `AssertionError` otherwise).

current weights, which were set by hand:
```python
ENSEMBLE_WEIGHTS = {"grok": 0.30, "claude": 0.20, "gpt": 0.20, "gemini": 0.15, "deepseek": 0.15}
```

all five providers are queried on every call. a provider that fails or has no key falls
back to the market price, which pulls the ensemble toward "no edge". the TCN estimate is
given to the models as context and is not part of the weighted average.

ensemble signal logic (in `orchestrator.py`):
- `p_ensemble` = weighted average of individual model estimates
- if `std(estimates) > 0.12`: effective edge reduced by 20% (high disagreement penalty)
- each model estimate is clipped to `[0.05, 0.95]`

---

## risk management

all position sizing is deterministic in `scripts/validate_risk.py` (runs synchronously via
`ThreadPoolExecutor` to avoid blocking the async event loop).

| parameter | value | notes |
|-----------|-------|-------|
| kelly fraction | 0.5 | half-kelly |
| max position | 5% bankroll / $500 USD | whichever is smaller |
| min position | $5 USD | dust floor |
| max concurrent | 5 | open positions simultaneously |
| drawdown halt | 10% | blocks new orders; measured from the start of the session |
| bankroll survival floor | $500 | no trading below this |
| min edge to trade | 4% | `p_model - p_market >= 0.04` |
| slippage tolerance | 2% | position is not opened if exceeded |

---

## directory structure

```
projectChronos/
├── orchestrator.py              # main async event loop, LLM prompts, TCN inference
├── data_pipeline.py             # feature engineering → TCN-ready tensors
├── historical_ingest.py         # resolved markets and trades → parquet
├── train_tcn.py                 # training script (market-level split, focal loss)
├── agents/
│   ├── scan_agent.py            # market discovery (gamma API + CLOB book snapshots)
│   ├── research_agent.py        # parallel news scraping
│   ├── execution_agent.py       # paper engine + live CLOB order stub
│   └── compound_agent.py        # trade log and metrics
├── config/settings.py           # tunable constants (frozen dataclasses)
├── models/
│   ├── tcn_model.py             # pytorch TCN
│   └── tcn_weights.pt           # trained checkpoint
├── scripts/
│   ├── validate_risk.py         # deterministic risk gatekeeper (synchronous)
│   ├── evaluate_baseline.py     # TCN vs market price on later markets
│   └── check_training_features.py
├── skills/                      # written notes for the research, predict and compound steps
├── docs/                        # evaluation protocol and results
├── tests/
├── requirements.txt
└── requirements-dev.txt
```

`data/` is created at runtime and is not in the repo. it holds the ingested parquet files
and the logs.

---

## quickstart

**1. install dependencies** (python 3.12 or later)
```bash
pip install -r requirements.txt
```

**2. run the tests** (no network or keys needed)
```bash
pip install -r requirements-dev.txt
python -m pytest
```

**3. ingest historical data**
```bash
python historical_ingest.py
```

**4. train the TCN**
```bash
python train_tcn.py      # overwrites models/tcn_weights.pt
```
the ingest fixes change the features, so a new run will not reproduce 0.113.

**5. run the bot on paper**
```bash
cp .env.example .env     # add ANTHROPIC_API_KEY, keep LIVE_MODE=false
set -a; source .env; set +a
python orchestrator.py
```
this makes paid LLM calls.

**6. emergency stop**
```bash
# powershell
New-Item STOP
# bash
touch STOP
```
the orchestrator checks for the `STOP` file at the top of each scan cycle and halts
immediately if it exists.

---

## known limitations / stubs

| component | status | notes |
|-----------|--------|-------|
| TCN checkpoint | no skill shown | trained on constant prices; needs retraining and a new comparison with the price |
| settlement | not wired up | `handle_settlement()` is never called, so paper positions never close and no trades are logged. the bot stops opening positions after five |
| short side | not traded | the risk gate requires a positive YES edge, so `SHORT_YES` signals are always rejected |
| warmup | about 74 scans | a market needs 74 ticks, at most one per minute, before the TCN gives an estimate. until then it returns 0.5 |
| `_sign_order()` | stub | requires `py-clob-client` EIP-712 wiring for live trading |
| features 6 and 9 | 0 in live use | the live scanner has no trade feed |
| kalshi scanner | stub | returns no markets |

---

## bugs found

**split leakage:** the first version of the training script split windows at random, so
windows from one market landed in both sets and `val_brier` came out near 0.007. the split
is now by market.

**inverted price and shrunken timestamps:** described under
[evaluation](#evaluation-against-the-market-price). fixed in the ingest script, and still
baked into the checkpoint.

**order book order:** the CLOB lists the worst prices first. the scanner read them as the
best, which made the live midpoint about 0.50 for most markets. fixed.

---

## data sources

| source | used for | status (december 2026) |
|--------|----------|--------|
| gamma API | market metadata, tags, volume | working |
| polymarket CLOB | live order book snapshots | working |
| polymarket data API v2 | historical trades | working, no key needed |
| goldsky orderbook subgraph | trades for the original training set | shut down |

---

## concurrency model

```
asyncio event loop
├── scan cycle (non-blocking poll)
├── asyncio.gather() → concurrent LLM queries (latency = slowest model, not sum)
└── ThreadPoolExecutor → validate_risk.py (kept synchronous, offloaded to thread)
```

---

## environment — windows / powershell notes

- line continuation: backtick `` ` `` (not `\`)
- hardware: intel core ultra 7 155u, integrated arc xe — cpu training only (no cuda)
- pytorch 2.4+: `ReduceLROnPlateau` does not accept `verbose=True`; remove it
- avoid unicode in log strings — cp1252 encoding will error; use ascii equivalents
