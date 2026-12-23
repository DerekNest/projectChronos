from pathlib import Path

import numpy as np

import pytest

import historical_ingest as ingest
from train_tcn import HistoricalMarketDataset, split_indices, split_markets


def row(ts, price, size=100.0, side="BUY", token="yes"):
    return {"timestamp": ts, "price": price, "size": size, "side": side, "token_id": token}


def test_trade_price_is_usdc_per_token():
    trades = ingest.parse_trade_rows([row(10, 0.25), row(11, 0.999, side="SELL")], "yes", 0, 100)
    assert [t["price"] for t in trades] == [0.25, 0.99]
    assert trades[0]["size"] == pytest.approx(25.0)


def test_other_token_and_out_of_window_fills_are_dropped():
    rows = [row(5, 0.3), row(50, 0.3, token="no"), row(50, 0.4), row(101, 0.9)]
    assert [t["price"] for t in ingest.parse_trade_rows(rows, "yes", 10, 100)] == [0.4]


def test_snapshots_keep_unix_seconds_and_never_go_past_expiry(make_trades):
    trades = make_trades(120)
    snaps = ingest.reconstruct_snapshots(trades, 1, 1_776_000_000 + 86400)
    assert snaps["timestamp"].iloc[0] == 1_776_000_000
    assert np.diff(snaps["timestamp"]).tolist() == [60.0] * 119
    np.testing.assert_allclose(snaps["last_trade_price"], trades["price"], rtol=1e-6)


def test_short_histories_are_rejected(make_trades):
    assert ingest.reconstruct_snapshots(make_trades(79), 1, 2e9) is None
    assert ingest.reconstruct_snapshots(make_trades(80), 1, 2e9) is not None


@pytest.mark.parametrize("prices, outcome", [
    ('["1", "0"]', 1), ('["0", "1"]', 0), ('["0.5", "0.5"]', None), ('["0", "0"]', None), (None, None),
])
def test_market_labels(prices, outcome):
    market = ingest.parse_resolved_market({
        "conditionId": "0x1", "outcomePrices": prices, "outcomes": '["Yes", "No"]',
        "endDate": "2026-05-01T00:00:00Z", "clobTokenIds": '["11", "22"]',
    })
    assert (market and market.outcome) == outcome
    if market:
        assert market.yes_token_id == "11"


def test_split_never_puts_a_market_in_both_sets(tmp_path, make_trades):
    for k in range(10):
        snaps = ingest.reconstruct_snapshots(make_trades(100 + 20 * k, seed=k), k % 2, 1_776_100_000)
        snaps.to_parquet(tmp_path / f"market{k}.parquet")
    files = sorted(tmp_path.glob("*.parquet"))
    data = HistoricalMarketDataset(tmp_path, parquet_files=files)
    for seed in range(5):
        val_markets = split_markets(files, 0.2, seed)
        train, val = split_indices(data._market_ids, val_markets)
        assert len(val_markets) == 2
        assert sorted(train + val) == list(range(len(data)))
        assert not {data._market_ids[i] for i in train} & {data._market_ids[i] for i in val}


def test_split_is_reproducible_and_leaves_the_file_list_alone():
    files = [Path(f"{i}.parquet") for i in range(50)]
    before = list(files)
    assert split_markets(files, 0.2, 42) == split_markets(files, 0.2, 42)
    assert files == before
