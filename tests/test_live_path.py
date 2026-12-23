import asyncio

import pytest

import orchestrator as orch
from agents import scan_agent
from agents.scan_agent import MarketSnapshot, PolymarketScanner
from scripts.validate_risk import RiskState


def snapshot(market_id="m"):
    return MarketSnapshot(market_id, "polymarket", "q?", 0.45, 2e9, "token")


def test_best_prices_come_from_the_top_of_the_book(monkeypatch):
    # the clob returns both sides worst price first
    async def book(*args, **kwargs):
        return {
            "bids": [{"price": p, "size": s} for p, s in (("0.01", "9000"), ("0.43", "20"), ("0.44", "5000"))],
            "asks": [{"price": p, "size": s} for p, s in (("0.99", "9000"), ("0.47", "30"), ("0.46", "5000"))],
        }
    monkeypatch.setattr(scan_agent, "_get_json", book)
    got = asyncio.run(PolymarketScanner(None)._fetch_book_one(snapshot(), 24_000, asyncio.Semaphore(1)))
    assert (got.best_bid, got.best_ask) == (0.44, 0.46)


def test_position_cap_holds_across_concurrent_tasks(monkeypatch):
    monkeypatch.setattr(orch, "_order_lock", asyncio.Lock())

    async def allow(**kwargs):
        return None

    async def research(payload):
        return {"latency_opportunity": True, "confidence": 1.0}

    async def predict(*args):
        return {"p_model": 0.6, "signal": "LONG_YES", "edge": 0.15, "ev": 1.0}

    monkeypatch.setattr(orch, "gather_research", allow)
    monkeypatch.setattr(orch, "_call_research_skill", research)
    monkeypatch.setattr(orch, "_call_predict_skill", predict)
    risk, positions = RiskState(1e4, 1e4, 1e4, 0.0, 0), {}

    async def run():
        from concurrent.futures import ThreadPoolExecutor
        with ThreadPoolExecutor(4) as pool:
            ids = ["a", "a"] + [f"m{i}" for i in range(12)]
            await asyncio.gather(*(
                orch.process_market(snapshot(i), risk, positions, None, pool, orch.BatchPipeline())
                for i in ids
            ))

    asyncio.run(run())
    assert risk.concurrent_positions == len(positions) == 5


@pytest.mark.parametrize("answer, expected", [("0.6", 0.6), ("0.999", 0.95), ("NaN", 0.45)])
def test_model_answers_are_clipped_and_nan_falls_back_to_the_price(monkeypatch, answer, expected):
    async def completion(**kwargs):
        message = type("M", (), {"content": f'{{"probability": {answer}, "reasoning": ""}}'})
        return type("R", (), {"choices": [type("C", (), {"message": message})]})
    monkeypatch.setattr(orch, "acompletion", completion)
    _, p = asyncio.run(orch._query_single_model("claude", "q", 0.45, {}, 0.5, 0.1))
    assert p == expected
