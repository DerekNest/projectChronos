"""
scripts/check_training_features.py - what data was the checkpoint trained on?

batch norm keeps a running mean and variance of its inputs from training. this script
rebuilds training features for a sample of training-era markets under four
assumptions (price inverted or correct, timestamps 1000x too small or correct) and
reports which one reproduces the variances stored after the first convolution.

usage (from the repo root, no api keys needed):
    python scripts/check_training_features.py
"""

import asyncio
import sys
from pathlib import Path

import aiohttp
import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import historical_ingest as ingest
from scripts.evaluate_baseline import (
    MAX_TRADE_PAGES, as_trained, load_model, predict, training_windows,
)

SAMPLE_EVERY = 12   # of the markets historical_ingest.py would download


async def fetch() -> list:
    async with aiohttp.ClientSession() as session:
        markets = (await ingest.fetch_resolved_markets(session))[::SAMPLE_EVERY]
        semaphore = asyncio.Semaphore(4)

        async def one(m):
            async with semaphore:
                return m, await ingest.fetch_clob_trades(
                    session, m.condition_id, m.expiry_ts, m.yes_token_id, max_pages=MAX_TRADE_PAGES,
                )
        return await asyncio.gather(*(one(m) for m in markets))


def main() -> None:
    ingest.REQUEST_DELAY_S = 0.25
    data  = [(m, t) for m, t in asyncio.run(fetch()) if t is not None]
    model = load_model("models/tcn_weights.pt")
    layer = model.block1[0]
    stored = np.log(layer.bn1.running_var.numpy())
    tmp = Path("data/check_tmp.parquet")

    print("price     timestamps  markets  windows  corr(log var)  mean |diff|  brier")
    for inverted in (True, False):
        for shrunk in (True, False):
            windows, market, outcome = [], [], []
            for i, (m, trades) in enumerate(data):
                snaps = ingest.reconstruct_snapshots(
                    as_trained(trades) if inverted else trades, m.outcome, m.expiry_ts)
                if snaps is None:
                    continue
                if shrunk:
                    snaps["timestamp"] /= 1000.0
                w, _ = training_windows(snaps, tmp)
                windows.append(w)
                market  += [i] * len(w)
                outcome += [m.outcome] * len(w)
            x = np.concatenate(windows)
            with torch.no_grad():
                rebuilt = np.log(layer.conv1(torch.from_numpy(x)).var((0, 2)).numpy())
            error = (predict(model, x) - np.array(outcome)) ** 2
            brier = pd.Series(error).groupby(market).mean().mean()
            print(f"{'inverted' if inverted else 'correct':<9} {'/1000' if shrunk else 'correct':<11} "
                  f"{len(set(market)):<8} {len(x):<8} {np.corrcoef(rebuilt, stored)[0, 1]:<14.3f} "
                  f"{np.abs(rebuilt - stored).mean():<12.3f} {brier:.4f}")


if __name__ == "__main__":
    main()
