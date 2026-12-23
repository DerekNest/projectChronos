from datetime import datetime, timezone

import numpy as np
import pandas as pd
import pytest

import historical_ingest as ingest
from scripts import evaluate_baseline as ev

EXPIRY = 1_776_000_000 + 5 * 86400


def test_training_windows_end_on_the_reported_row(make_trades, tmp_path):
    for n in (150, 700):   # below and above the 512-tick history cap
        snaps = ingest.reconstruct_snapshots(make_trades(n), 1, EXPIRY)
        windows, ends = ev.training_windows(snaps, tmp_path / "x.parquet")
        assert len(windows) == len(ends) and 0 <= n - 1 - ends[-1] < ev.STRIDE
        # channel 0 is an affine transform of price, so it must line up with the price tail
        price = snaps["last_trade_price"].to_numpy(float)
        for w, end in zip(windows[::20], ends[::20]):
            assert np.corrcoef(w[0], price[end - 63:end + 1])[0, 1] > 0.999


def test_causal_windows_ignore_the_future(make_trades):
    snaps = ingest.reconstruct_snapshots(make_trades(300), 1, EXPIRY)
    full  = ev.causal_windows(snaps, {150})[150]
    short = ev.causal_windows(snaps.iloc[:151], {150})[150]
    np.testing.assert_array_equal(full, short)


def test_as_trained_price_is_always_099(make_trades):
    assert (ev.as_trained(make_trades())["price"] == 0.99).all()


def test_summary_weights_markets_and_windows_differently():
    frame = pd.DataFrame({
        "market": ["a"] * 9 + ["b"], "outcome": [1] * 9 + [0],
        "price": [1.0] * 9 + [1.0], "tcn_x": [0.5] * 10,
    })
    r = ev.summarize(frame, n_boot=50)
    assert r["per_market"]["price"]["brier"] == pytest.approx(0.5)
    assert r["per_window"]["price"]["brier"] == pytest.approx(0.1)
    assert r["per_market"]["tcn_x"]["vs_price"] == pytest.approx(-0.25)
    assert r["per_market"]["constant_sample_rate"]["brier"] == pytest.approx(0.25)


def test_sample_takes_one_market_per_event_and_only_after_the_checkpoint():
    def market(i, event, closed):
        return {
            "conditionId": f"0x{i}", "outcomePrices": '["1", "0"]', "outcomes": '["Yes", "No"]',
            "clobTokenIds": '["1", "2"]', "endDate": "2026-05-01T00:00:00Z", "closedTime": closed,
            "events": [{"id": event}],
        }
    raw = [market(i, i // 2, "2026-05-01 01:00:00+00") for i in range(100)]
    raw += [market(1000 + i, 1000 + i, "2026-04-19 12:00:00+00") for i in range(100)]
    day = datetime(2026, 5, 1, tzinfo=timezone.utc)
    chosen = ev.choose_markets(raw, day)
    assert len(chosen) == ev.MARKETS_PER_DAY == len({m["event_id"] for m in chosen})
    assert all(int(m["condition_id"], 16) < 0x1000 for m in chosen)
    assert chosen == ev.choose_markets(raw[::-1], day)
