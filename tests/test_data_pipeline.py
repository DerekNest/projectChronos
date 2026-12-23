import numpy as np
import torch

from data_pipeline import BatchPipeline, MarketDataPipeline, OrderBookSnapshot, build_windows


def feed(pipe, n, seed=0, spike_at=None):
    rng = np.random.default_rng(seed)
    price = 0.5
    for i in range(n):
        price = float(np.clip(price + rng.normal(0, 0.01), 0.02, 0.98))
        volume = 1e12 if i == spike_at else rng.uniform(10, 1000)
        pipe.ingest(OrderBookSnapshot(
            1_776_000_000 + 60 * i, price - 0.01, price + 0.01, rng.uniform(1, 500),
            rng.uniform(1, 500), volume, rng.integers(0, 30), price, rng.uniform(0, 50),
            1_776_000_000 + 10 * 86400,
        ))


def test_needs_64_feature_rows_after_a_10_tick_warmup():
    pipe = MarketDataPipeline("m")
    feed(pipe, 73)
    assert pipe.get_tensor() is None and pipe.get_batch_tensor() is None
    pipe = MarketDataPipeline("m")
    feed(pipe, 74)
    assert pipe.get_tensor().shape == (1, 12, 64)


def test_tensor_is_float32_finite_and_clipped():
    pipe = MarketDataPipeline("m")
    feed(pipe, 300, spike_at=299)
    for x in (pipe.get_tensor(), pipe.get_batch_tensor(stride=4)):
        assert x.dtype == torch.float32
        assert torch.isfinite(x).all()
        assert x.abs().max() <= 5.0
    assert pipe.get_tensor()[0, 3, -1] == 5.0   # the volume spike hits the clip


def test_batch_tensor_counts_windows_and_caps_history():
    pipe = MarketDataPipeline("m")
    feed(pipe, 700)
    assert pipe.tick_count == 512
    assert pipe.get_batch_tensor(stride=4).shape == ((512 - 64) // 4 + 1, 12, 64)


def test_windows_are_consecutive_slices():
    matrix = np.arange(100 * 12, dtype=float).reshape(100, 12)
    windows = build_windows(matrix, 64, stride=4)
    for i, w in enumerate(windows):
        np.testing.assert_array_equal(w, matrix[4 * i:4 * i + 64])


def test_live_and_training_paths_agree_on_the_last_window():
    # with exactly 64 rows both paths clip and normalize the same data
    pipe = MarketDataPipeline("m")
    feed(pipe, 74)
    torch.testing.assert_close(pipe.get_tensor(), pipe.get_batch_tensor())


def test_markets_do_not_share_state():
    alone, batch = BatchPipeline(), BatchPipeline()
    feed(alone._pipelines.setdefault("a", MarketDataPipeline("a")), 80, seed=1)
    feed(batch._pipelines.setdefault("a", MarketDataPipeline("a")), 80, seed=1)
    feed(batch._pipelines.setdefault("b", MarketDataPipeline("b")), 80, seed=2)
    ids, x = batch.get_ready_batch()
    assert ids == ["a", "b"] and x.shape == (2, 12, 64)
    torch.testing.assert_close(x[:1], alone.get_tensor("a"))
