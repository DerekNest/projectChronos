import socket

import numpy as np
import pandas as pd
import pytest


@pytest.fixture(autouse=True)
def no_network(monkeypatch):
    def refuse(*args, **kwargs):
        raise AssertionError("tests must not use the network")
    monkeypatch.setattr(socket.socket, "connect", refuse)
    monkeypatch.setattr(socket, "getaddrinfo", refuse)


@pytest.fixture
def make_trades():
    """one trade a minute on a random walk, in the shape fetch_clob_trades returns."""
    def build(n=200, seed=0, start=1_776_000_000):
        rng = np.random.default_rng(seed)
        return pd.DataFrame({
            "timestamp": pd.to_datetime(start + 60 * np.arange(n), unit="s", utc=True),
            "price": np.clip(0.4 + np.cumsum(rng.normal(0, 0.01, n)), 0.05, 0.95),
            "size": rng.uniform(1, 500, n),
            "side": rng.choice(["BUY", "SELL"], n),
        })
    return build
