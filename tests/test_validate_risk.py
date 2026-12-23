import math

import pytest

from config.settings import PREDICT, RISK
from scripts import validate_risk as vr


def proposal(p_model=0.60, p_market=0.45, **kw):
    fields = dict(
        market_id="m", platform="polymarket", p_model=p_model, p_market=p_market,
        decimal_odds=1 / p_market, fill_price=p_market, signal_price=p_market,
    )
    return vr.TradeProposal(**{**fields, **kw})


def state(bankroll=10_000.0, start=None, positions=0):
    return vr.RiskState(bankroll, bankroll, bankroll if start is None else start, 0.0, positions)


def test_half_kelly_size_when_no_cap_binds():
    # f* = (p - m) / (1 - m) for a binary contract bought at m
    d = vr.validate_and_size(proposal(0.50, 0.45), state(1_000))
    assert d.kelly_fraction == pytest.approx(0.05 / 0.55)
    assert d.approved
    assert d.position_size_usd == pytest.approx(0.5 * 0.05 / 0.55 * 1_000, abs=0.01)


@pytest.mark.parametrize("bankroll, expected", [
    (1_000, 50.0),      # 5% of bankroll binds
    (10_000, 500.0),    # both caps meet
    (100_000, 500.0),   # USD cap binds
])
def test_position_caps(bankroll, expected):
    assert vr.validate_and_size(proposal(0.90, 0.45), state(bankroll)).position_size_usd == expected


def test_concurrent_cap():
    assert vr.validate_and_size(proposal(), state(positions=4)).approved
    d = vr.validate_and_size(proposal(), state(positions=5))
    assert not d.approved and "concurrent" in d.rejection_reason


def test_daily_drawdown_halt():
    assert vr.validate_and_size(proposal(), state(9_001, start=10_000)).approved
    d = vr.validate_and_size(proposal(), state(9_000, start=10_000))
    assert not d.approved and "drawdown" in d.rejection_reason


def test_bankroll_floor():
    assert vr.validate_and_size(proposal(), state(500)).approved
    d = vr.validate_and_size(proposal(), state(499.99))
    assert not d.approved and "floor" in d.rejection_reason


def test_min_edge():
    assert vr.validate_and_size(proposal(0.491, 0.45), state()).approved
    d = vr.validate_and_size(proposal(0.489, 0.45), state())
    assert not d.approved and "edge" in d.rejection_reason


@pytest.mark.parametrize("fill, ok", [(0.458, True), (0.442, True), (0.460, False), (0.440, False)])
def test_slippage_both_directions(fill, ok):
    d = vr.validate_and_size(proposal(fill_price=fill), state())
    assert d.approved is ok
    assert ok or "slippage" in d.rejection_reason


def test_dust_orders_are_rejected(monkeypatch):
    # unreachable at the current limits (a 4% edge on $500 is already $10), so lower the floor
    monkeypatch.setattr(vr, "BANKROLL_FLOOR_USD", 0.0)
    d = vr.validate_and_size(proposal(), state(50))
    assert not d.approved and "dust" in d.rejection_reason


def test_short_side_is_never_approved():
    assert not vr.validate_and_size(proposal(0.30, 0.45), state()).approved


@pytest.mark.parametrize("bad", [
    proposal(p_model=math.nan),
    proposal(p_model=1.2),
    proposal(p_market=0.45, decimal_odds=math.nan),
    proposal(fill_price=math.nan),
    proposal(p_market=1.0),
])
def test_invalid_inputs_are_rejected(bad):
    assert not vr.validate_and_size(bad, state()).approved


def test_nan_bankroll_is_rejected():
    assert not vr.validate_and_size(proposal(), state(math.nan)).approved


def test_no_approved_trade_ever_exceeds_a_limit():
    for bankroll in (500, 777, 5_000, 250_000):
        for p_market in (0.05, 0.3, 0.6, 0.9):
            for p_model in (0.1, 0.35, 0.7, 0.99):
                d = vr.validate_and_size(proposal(p_model, p_market), state(bankroll))
                if d.approved:
                    assert p_model - p_market >= vr.MIN_EDGE
                    assert vr.MIN_POSITION_USD <= d.position_size_usd <= 500
                    assert d.position_size_usd <= 0.05 * bankroll + 0.005   # rounded to cents


def test_settings_mirror_the_enforced_limits():
    for name in ("KELLY_FRACTION", "MAX_POSITION_PCT", "MAX_POSITION_USD", "MIN_POSITION_USD",
                 "MAX_CONCURRENT", "MAX_DAILY_DRAWDOWN", "BANKROLL_FLOOR_USD"):
        assert getattr(RISK, name) == getattr(vr, name)
    assert RISK.MAX_SLIPPAGE_PCT == vr.MAX_SLIPPAGE_PRE
    assert PREDICT.MIN_EDGE == vr.MIN_EDGE
