# Baseline evaluation protocol

Written on 2026-12-22, before any market in the evaluation sample was downloaded.
The code is `scripts/evaluate_baseline.py`.

## Question

The README reports a validation Brier score of 0.113 for the TCN checkpoint. The market
price is itself a probability forecast, and it is one of the model's inputs. Does the
checkpoint forecast better than the price at the same tick?

## What was known before writing this

- The Goldsky subgraph that supplied the training data has been shut down. Trades now
  come from Polymarket's public Data API v2, which serves the same fills.
- The ingest code used for training divided the two fill amounts the wrong way round. It
  computed 1/price, which is at least 1, and then clipped it to 0.99. Two on-chain
  `OrderFilled` events, one buy and one sell, confirm the direction.
- With pandas 3 the same code also stored timestamps 1000 times too small, which pins
  the time-to-expiry feature at 0.
- The checkpoint stores batch-norm statistics from training. On 71 markets drawn from the
  training period, features rebuilt with both faults reproduce the first layer's stored
  log-variances with a correlation of 0.994. With correct prices the correlation is 0.30.
  The checkpoint was therefore trained without a usable price feature.

## Sample

- 30 days drawn at random (seed 20261222) from 2026-04-20 to 2026-12-14.
- For each day, every closed Gamma market with that end date and a lifetime volume
  between $10,000 and $1,000,000. Markets that closed on or before 2026-04-19 are dropped,
  and so are markets the ingest script would not label (not binary, or not settled).
- At most one market per event, then 25 markets per day at random.
- A market is scored if it has at least 80 one-minute buckets with trades in the 30 days
  before its end date, which is the ingest script's rule. Markets with more than 60,000
  fills are skipped to bound the download.

## Windows

- `training_windows`: exactly what `train_tcn.py` would build, which is 64-tick windows at
  stride 4 over the last 512 ticks. The normalizer uses statistics from the whole market,
  including ticks after the window, so these windows contain look-ahead. This is how
  0.113 was measured.
- `live_filter`: windows built with only past data, at least 24 hours before the earlier
  of the end date and the close, and with the price between 0.15 and 0.85. These are the
  live scanner's own filters.

## Forecasts

- The checkpoint on features as it was trained (`tcn_as_trained`).
- The checkpoint on correct prices and times (`tcn_real_price`), which is closer to what
  the live bot feeds it.
- Both of the above with past-only normalization (`_causal`).
- The last trade price at the window's final tick.
- A constant 0.215, the YES share of the training set.
- A constant equal to the sample's own YES rate, which is a hindsight baseline.

## Metric

Brier score, averaged within each market and then across markets. The window-weighted
average, which is what the training script reports, is given as well. Intervals are 95%
percentile intervals from 10,000 bootstrap resamples of whole markets.

**Primary comparison:** `tcn_as_trained` minus price on `training_windows`, per market.
This is the most favourable setting for the checkpoint. Everything else is secondary.
