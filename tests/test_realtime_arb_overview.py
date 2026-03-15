import importlib.util
from pathlib import Path


MODULE_PATH = Path(__file__).resolve().parents[1] / "examples" / "realtime_arb_overview.py"
spec = importlib.util.spec_from_file_location("realtime_arb_overview", MODULE_PATH)
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)


TokenSnapshot = mod.TokenSnapshot
RealtimeArbOverview = mod.RealtimeArbOverview
MonitorState = mod.MonitorState


def make_snapshot(token_id: str, condition_id: str, outcome: str, ask: float) -> TokenSnapshot:
    return TokenSnapshot(
        token_id=token_id,
        condition_id=condition_id,
        outcome=outcome,
        midpoint=0.5,
        spread=0.01,
        last_trade=0.5,
        best_bid=0.49,
        best_ask=ask,
        bid_depth=100,
        ask_depth=90,
        orderbook_imbalance=0.05,
        liquidity_hint=1000,
        volume_24h_hint=2000,
    )


def test_detect_binary_mispricing_filters_by_sum_and_fee():
    snapshots = [
        make_snapshot("yes", "c1", "YES", 0.47),
        make_snapshot("no", "c1", "NO", 0.48),
    ]

    opps = RealtimeArbOverview.detect_binary_mispricing(
        snapshots, fee_buffer=0.02, price_sum_threshold=0.98
    )
    assert len(opps) == 1
    assert opps[0].combined_cost == 0.95


def test_monitor_state_tracks_open_and_close_events():
    state = MonitorState(lookback=10)
    opp = mod.Opportunity(
        condition_id="c1",
        yes_token="yes",
        no_token="no",
        yes_ask=0.47,
        no_ask=0.48,
        combined_cost=0.95,
        gross_edge=0.05,
    )

    open_events = state.update_opportunity_durations([opp])
    assert state.opportunity_hits == 1
    assert any(e["type"] == "open" for e in open_events)

    close_events = state.update_opportunity_durations([])
    assert state.opportunity_closed == 1
    assert any(e["type"] == "closed" for e in close_events)


def test_orderbook_imbalance_computation():
    assert mod.compute_orderbook_imbalance(200, 100) == 0.333333
    assert mod.compute_orderbook_imbalance(0, 0) is None
