"""
scripts/evaluate_baseline.py - does the TCN checkpoint beat the market price?

pulls a random sample of polymarket markets that resolved after the checkpoint was
committed, rebuilds the training features with the repo's own code, and compares
brier scores for the checkpoint, the market price at the same tick, and a constant.

the sample, the metrics and the primary comparison were fixed in
docs/baseline_protocol.md before this was run.

usage (from the repo root, no api keys needed):
    python scripts/evaluate_baseline.py             # fetch (cached), then evaluate
    python scripts/evaluate_baseline.py --offline   # evaluate the cached sample only
"""

import argparse
import asyncio
import json
import random
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import aiohttp
import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import historical_ingest as ingest
from data_pipeline import MarketDataPipeline, OrderBookSnapshot
from models.tcn_model import TCNProbabilityModel
from train_tcn import HistoricalMarketDataset

# ── protocol constants (docs/baseline_protocol.md) ─────────────────────────────

SEED             = 20261222
CHECKPOINT_DATE  = pd.Timestamp("2026-04-19T23:59:59Z")
FIRST_DAY        = datetime(2026, 4, 20, tzinfo=timezone.utc)
LAST_DAY         = datetime(2026, 12, 14, tzinfo=timezone.utc)
N_DAYS           = 30
MARKETS_PER_DAY  = 25
VOLUME_RANGE     = (10_000, 1_000_000)
MAX_TRADE_PAGES  = 60
STRIDE           = HistoricalMarketDataset.STRIDE
TRAIN_BASE_RATE  = 0.215          # YES share of the training set, from the README
LIVE_PRICE_RANGE = (0.15, 0.85)   # agents/scan_agent.py price filter
LIVE_MIN_HOURS   = 24             # agents/scan_agent.py expiry filter
N_BOOTSTRAP      = 10_000

SNAPSHOT_FIELDS = [
    "timestamp", "best_bid", "best_ask", "bid_depth", "ask_depth", "volume_1h",
    "trade_count", "last_trade_price", "last_trade_size", "expiry_ts",
]


# ── sampling ───────────────────────────────────────────────────────────────────

def sample_days() -> list[datetime]:
    n = (LAST_DAY - FIRST_DAY).days + 1
    picks = random.Random(SEED).sample(range(n), N_DAYS)
    return [FIRST_DAY + timedelta(days=d) for d in sorted(picks)]


def choose_markets(raw_markets: list[dict], day: datetime) -> list[dict]:
    """at most one market per event, then a random MARKETS_PER_DAY of those."""
    rng = random.Random(f"{SEED}-{day:%Y-%m-%d}")
    candidates = {}
    for m in raw_markets:
        parsed = ingest.parse_resolved_market(m)
        closed = m.get("closedTime")
        if parsed is None or not parsed.yes_token_id or not closed:
            continue
        closed_ts = pd.Timestamp(closed)
        if closed_ts <= CHECKPOINT_DATE:
            continue
        events = m.get("events") or []
        candidates[parsed.condition_id] = {
            "condition_id": parsed.condition_id,
            "question":     parsed.question,
            "event_id":     str(events[0]["id"]) if events else parsed.condition_id,
            "outcome":      parsed.outcome,
            "expiry_ts":    parsed.expiry_ts,
            "closed_ts":    closed_ts.timestamp(),
            "volume":       float(m.get("volumeNum") or 0),
            "yes_token_id": parsed.yes_token_id,
        }
    ordered = [candidates[k] for k in sorted(candidates)]
    rng.shuffle(ordered)
    chosen, seen_events = [], set()
    for c in ordered:
        if c["event_id"] in seen_events:
            continue
        seen_events.add(c["event_id"])
        chosen.append(c)
        if len(chosen) == MARKETS_PER_DAY:
            break
    return chosen


async def list_day(session: aiohttp.ClientSession, day: datetime) -> list[dict]:
    """every closed market in the volume range whose end date falls on `day`."""
    found = []
    for hour in range(0, 24, 6):   # gamma caps the offset, so split the day
        start = day + timedelta(hours=hour)
        end   = start + timedelta(hours=6, seconds=-1)
        offset = 0
        while True:
            page = await ingest._get_json(
                session, f"{ingest.GAMMA_BASE}/markets",
                params={
                    "closed": "true", "limit": 100, "offset": offset,
                    "end_date_min": start.strftime("%Y-%m-%dT%H:%M:%SZ"),
                    "end_date_max": end.strftime("%Y-%m-%dT%H:%M:%SZ"),
                    "volume_num_min": VOLUME_RANGE[0], "volume_num_max": VOLUME_RANGE[1],
                },
            )
            if page is None:
                raise RuntimeError(f"gamma listing failed for {start} offset {offset}")
            found.extend(page)
            if len(page) < 100:
                break
            offset += 100
    return found


async def fetch_sample(cache: Path) -> None:
    trades_dir = cache / "trades"
    trades_dir.mkdir(parents=True, exist_ok=True)
    async with aiohttp.ClientSession() as session:
        sample_path = cache / "sample.json"
        if not sample_path.exists():
            sample = []
            for day in sample_days():
                raw = await list_day(session, day)
                chosen = choose_markets(raw, day)
                sample.extend(chosen)
                print(f"{day:%Y-%m-%d}: {len(raw)} markets listed, {len(chosen)} drawn", flush=True)
            sample_path.write_text(json.dumps(sample, indent=1))
        sample = json.loads(sample_path.read_text())

        semaphore = asyncio.Semaphore(4)

        async def one(m: dict) -> None:
            path  = trades_dir / f"{m['condition_id']}.parquet"
            empty = path.with_suffix(".none")
            if path.exists() or empty.exists():
                return
            async with semaphore:
                trades = await ingest.fetch_clob_trades(
                    session, m["condition_id"], m["expiry_ts"], m["yes_token_id"],
                    max_pages=MAX_TRADE_PAGES,
                )
            if trades is None:
                empty.touch()
            else:
                trades.to_parquet(path)

        await asyncio.gather(*(one(m) for m in sample))


# ── features ───────────────────────────────────────────────────────────────────

def as_trained(trades: pd.DataFrame) -> pd.DataFrame:
    """reproduces the inverted price the checkpoint was trained on (always 0.99)."""
    out = trades.copy()
    out["price"] = np.clip(1.0 / out["price"], 0.01, 0.99)
    return out


def snapshot_rows(snapshots: pd.DataFrame):
    for row in snapshots[SNAPSHOT_FIELDS].itertuples(index=False):
        yield OrderBookSnapshot(*(float(v) for v in row))


def training_windows(snapshots: pd.DataFrame, path: Path) -> tuple[np.ndarray, np.ndarray]:
    """
    windows from train_tcn's own dataset code, plus the row of `snapshots` that each
    window ends on.
    """
    snapshots.to_parquet(path)
    try:
        windows, _ = HistoricalMarketDataset._process_market(_dataset_shell(), path)
    finally:
        path.unlink()
    if windows is None:
        return np.empty((0, 12, 64), np.float32), np.empty(0, int)
    retained  = min(len(snapshots) - 10, MarketDataPipeline.HISTORY_LIMIT)
    first_row = len(snapshots) - retained
    ends = first_row + MarketDataPipeline.WINDOW_SIZE - 1 + STRIDE * np.arange(len(windows))
    return windows, ends


def _dataset_shell() -> HistoricalMarketDataset:
    """a dataset shell: _process_market only reads class constants."""
    return HistoricalMarketDataset.__new__(HistoricalMarketDataset)


def causal_windows(snapshots: pd.DataFrame, wanted: set[int]) -> dict[int, np.ndarray]:
    """get_tensor() at each wanted row, as the live bot would have seen it."""
    pipe, out = MarketDataPipeline("eval"), {}
    for i, snap in enumerate(snapshot_rows(snapshots)):
        pipe.ingest(snap)
        if i in wanted and pipe.is_ready:
            out[i] = pipe.get_tensor().numpy()[0]
    return out


def load_model(path: str) -> TCNProbabilityModel:
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    model = TCNProbabilityModel()
    model.load_state_dict(checkpoint["model_state_dict"])
    return model.eval()


@torch.no_grad()
def predict(model: TCNProbabilityModel, windows: np.ndarray) -> np.ndarray:
    if len(windows) == 0:
        return np.empty(0)
    x = torch.from_numpy(np.ascontiguousarray(windows))
    return np.concatenate([model(b)[0].squeeze(1).numpy() for b in x.split(512)])


def evaluate_market(model, market: dict, trades: pd.DataFrame, tmp: Path) -> list[dict]:
    """one row per window: outcome, price, and each TCN variant's forecast."""
    real = ingest.reconstruct_snapshots(trades, market["outcome"], market["expiry_ts"])
    if real is None:
        return []
    legacy = ingest.reconstruct_snapshots(as_trained(trades), market["outcome"], market["expiry_ts"])
    # pandas 3 also mis-scaled the timestamps by 1000, which pinned time_to_expiry at 0
    legacy["timestamp"] /= 1000.0

    price = real["last_trade_price"].to_numpy(float)
    hours_left = (
        min(market["expiry_ts"], market["closed_ts"]) - real["timestamp"].to_numpy(float)
    ) / 3600.0

    w_legacy, ends = training_windows(legacy, tmp)
    w_real, _      = training_windows(real, tmp)
    end_set = set(ends.tolist())
    # live-like windows: every STRIDE ticks over the whole stream, live scanner filters
    first = MarketDataPipeline.WINDOW_SIZE + 9
    live = {
        i for i in range(first, len(real), STRIDE)
        if hours_left[i] >= LIVE_MIN_HOURS
        and LIVE_PRICE_RANGE[0] <= price[i] <= LIVE_PRICE_RANGE[1]
    }
    c_legacy = causal_windows(legacy, end_set | live)
    c_real   = causal_windows(real, end_set | live)

    def rows(window_set: str, idx: np.ndarray, forecasts: dict[str, np.ndarray]) -> list[dict]:
        return [
            {
                "set": window_set, "market": market["condition_id"], "outcome": market["outcome"],
                "price": price[i], "hours_left": hours_left[i],
                **{k: float(v[j]) for k, v in forecasts.items()},
            }
            for j, i in enumerate(idx)
        ]

    def stack(windows: dict[int, np.ndarray], idx) -> np.ndarray:
        return np.stack([windows[i] for i in idx]) if len(idx) else np.empty((0, 12, 64), np.float32)

    live_idx = np.array(sorted(live), int)
    return rows("training_windows", ends, {
        "tcn_as_trained":        predict(model, w_legacy),
        "tcn_as_trained_causal": predict(model, stack(c_legacy, ends)),
        "tcn_real_price":        predict(model, w_real),
        "tcn_real_price_causal": predict(model, stack(c_real, ends)),
    }) + rows("live_filter", live_idx, {
        "tcn_as_trained_causal": predict(model, stack(c_legacy, live_idx)),
        "tcn_real_price_causal": predict(model, stack(c_real, live_idx)),
    })


# ── scoring ────────────────────────────────────────────────────────────────────

def summarize(frame: pd.DataFrame, n_boot: int = N_BOOTSTRAP) -> dict:
    """
    brier per forecast, averaged per market and per window, with percentile intervals
    from resampling whole markets. differences are forecast minus market price.
    """
    frame = frame.dropna(axis=1, how="all")
    y = frame["outcome"].to_numpy(float)
    forecasts = ["price"] + [c for c in frame.columns if c.startswith("tcn_")]
    errors = pd.DataFrame({f: (frame[f].to_numpy(float) - y) ** 2 for f in forecasts})
    errors["constant_train_rate"] = (TRAIN_BASE_RATE - y) ** 2
    names = list(errors.columns)

    grouped = errors.groupby(frame["market"].to_numpy())
    sums, counts = grouped.sum().to_numpy(), grouped.size().to_numpy(float)
    outcome = frame.groupby("market")["outcome"].first().to_numpy(float)
    n = len(counts)

    def scores(idx: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        per_market = (sums[idx] / counts[idx, None]).mean(0)
        per_window = sums[idx].sum(0) / counts[idx].sum()
        rate_m = outcome[idx].mean()
        rate_w = (outcome[idx] * counts[idx]).sum() / counts[idx].sum()
        return (np.append(per_market, rate_m * (1 - rate_m)),
                np.append(per_window, rate_w * (1 - rate_w)))

    names.append("constant_sample_rate")
    rng = np.random.default_rng(SEED)
    boots = [scores(rng.integers(0, n, n)) for _ in range(n_boot)]
    point = scores(np.arange(n))
    result = {"markets": n, "windows": len(frame), "yes_rate_markets": float(outcome.mean()),
              "yes_rate_windows": float(y.mean())}
    price_col = names.index("price")
    for k, unit in enumerate(("per_market", "per_window")):
        b = np.array([x[k] for x in boots])
        result[unit] = {
            name: {
                "brier":    float(point[k][j]),
                "ci95":     np.percentile(b[:, j], [2.5, 97.5]).tolist(),
                "vs_price": float(point[k][j] - point[k][price_col]),
                "vs_price_ci95": np.percentile(b[:, j] - b[:, price_col], [2.5, 97.5]).tolist(),
            }
            for j, name in enumerate(names)
        }
    return result


def write_market_table(frame: pd.DataFrame, path: Path) -> None:
    """mean brier per market, so the averages can be checked without downloading anything."""
    forecasts = ["price"] + [c for c in frame.columns if c.startswith("tcn_")]
    scores = frame[["set", "market", "outcome"]].copy()
    for f in forecasts:
        scores[f"brier_{f}"] = (frame[f] - frame["outcome"]) ** 2
    grouped = scores.groupby(["set", "market", "outcome"])
    table = grouped.mean()
    table.insert(0, "windows", grouped.size())
    path.parent.mkdir(parents=True, exist_ok=True)
    table.round(6).to_csv(path)


def print_summary(title: str, r: dict) -> None:
    print(f"\n{title}: {r['markets']} markets, {r['windows']} windows, "
          f"YES rate {r['yes_rate_markets']:.3f} by market, {r['yes_rate_windows']:.3f} by window")
    for unit in ("per_market", "per_window"):
        print(f"  {unit}")
        for name, s in r[unit].items():
            print(f"    {name:<24} {s['brier']:.4f} [{s['ci95'][0]:.4f}, {s['ci95'][1]:.4f}]   "
                  f"minus price {s['vs_price']:+.4f} "
                  f"[{s['vs_price_ci95'][0]:+.4f}, {s['vs_price_ci95'][1]:+.4f}]")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--cache-dir", type=Path, default=Path("data/eval"))
    parser.add_argument("--weights", default="models/tcn_weights.pt")
    parser.add_argument("--output", type=Path, default=Path("docs/baseline_results.json"))
    parser.add_argument("--offline", action="store_true", help="use only cached data")
    args = parser.parse_args()

    ingest.REQUEST_DELAY_S = 0.25   # 4 workers: about 16 req/s, under the published limits
    if not args.offline:
        asyncio.run(fetch_sample(args.cache_dir))

    sample = json.loads((args.cache_dir / "sample.json").read_text())
    model, rows = load_model(args.weights), []
    funnel = {"sampled": len(sample), "no_trades_or_too_many": 0, "too_few_ticks": 0, "scored": 0}
    for m in sample:
        path = args.cache_dir / "trades" / f"{m['condition_id']}.parquet"
        if not path.exists():
            funnel["no_trades_or_too_many"] += 1
            continue
        market_rows = evaluate_market(model, m, pd.read_parquet(path), args.cache_dir / "tmp.parquet")
        funnel["scored" if market_rows else "too_few_ticks"] += 1
        rows.extend(market_rows)

    frame = pd.DataFrame(rows)
    write_market_table(frame, args.output.with_name("baseline_markets.csv"))
    results = {"funnel": funnel}
    print(funnel)
    for name, part in frame.groupby("set", sort=False):
        results[name] = summarize(part.drop(columns=["set", "hours_left"]))
        results[name]["median_hours_left"] = float(part["hours_left"].median())
        results[name]["share_price_outside_0.05_0.95"] = float(((part["price"] <= 0.05) | (part["price"] >= 0.95)).mean())
        print_summary(name, results[name])
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(results, indent=2) + "\n")
    print(f"\nwrote {args.output}")


if __name__ == "__main__":
    main()
