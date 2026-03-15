import argparse
import json
import os
import sys
import time
from collections import defaultdict, deque
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from statistics import mean
from typing import Any

# Allow running as a standalone script from repository root without installing package.
REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from py_clob_client.client import ClobClient
from py_clob_client.clob_types import BookParams


@dataclass
class TokenSnapshot:
    token_id: str
    condition_id: str
    outcome: str
    midpoint: float | None
    spread: float | None
    last_trade: float | None
    best_bid: float | None
    best_ask: float | None
    bid_depth: float
    ask_depth: float
    orderbook_imbalance: float | None
    liquidity_hint: float | None
    volume_24h_hint: float | None


@dataclass
class Opportunity:
    condition_id: str
    yes_token: str
    no_token: str
    yes_ask: float
    no_ask: float
    combined_cost: float
    gross_edge: float


class OracleFeed:
    """Optional external feed for Oracle vs Market gap monitoring."""

    def __init__(self, path: str = "", reload_seconds: float = 30.0):
        self.path = Path(path) if path else None
        self.reload_seconds = reload_seconds
        self._last_load = 0.0
        self._token_map: dict[str, float] = {}
        self._condition_map: dict[str, float] = {}

    def maybe_reload(self):
        if not self.path:
            return
        now = time.time()
        if now - self._last_load < self.reload_seconds:
            return
        self._last_load = now

        if not self.path.exists():
            print(f"[warning] oracle file not found: {self.path}")
            return

        try:
            payload = json.loads(self.path.read_text(encoding="utf-8"))
        except Exception as exc:
            print(f"[warning] cannot parse oracle file: {exc}")
            return

        token_map: dict[str, float] = {}
        condition_map: dict[str, float] = {}

        if isinstance(payload, dict):
            token_payload = payload.get("token_prices") or {}
            condition_payload = payload.get("condition_prices") or {}
            for key, val in token_payload.items():
                fv = to_float(val)
                if fv is not None:
                    token_map[str(key)] = fv
            for key, val in condition_payload.items():
                fv = to_float(val)
                if fv is not None:
                    condition_map[str(key)] = fv

        self._token_map = token_map
        self._condition_map = condition_map

    def get_price(self, token_id: str, condition_id: str) -> float | None:
        if token_id in self._token_map:
            return self._token_map[token_id]
        if condition_id in self._condition_map:
            return self._condition_map[condition_id]
        return None


class RealtimeArbOverview:
    def __init__(
        self,
        client: ClobClient,
        page_limit: int = 3,
        batch_size: int = 80,
        max_markets: int = 0,
        depth_levels: int = 5,
    ):
        self.client = client
        self.page_limit = page_limit
        self.batch_size = batch_size
        self.max_markets = max_markets
        self.depth_levels = max(depth_levels, 1)

    def fetch_markets(self) -> list[dict[str, Any]]:
        """Pull simplified markets with pagination and optional top-market cap."""
        markets: list[dict[str, Any]] = []
        cursor = "MA=="

        for _ in range(self.page_limit):
            resp = self.client.get_simplified_markets(next_cursor=cursor)
            data = resp.get("data") or []
            markets.extend(data)
            cursor = resp.get("next_cursor", "LTE=")
            if cursor == "LTE=":
                break

        markets.sort(
            key=lambda m: (
                to_float(m.get("volume_24hr") or m.get("volume24hr") or m.get("volume"))
                or 0.0,
                to_float(m.get("liquidity")) or 0.0,
            ),
            reverse=True,
        )

        if self.max_markets > 0:
            markets = markets[: self.max_markets]

        return markets

    @staticmethod
    def extract_tokens(
        markets: list[dict[str, Any]],
    ) -> list[tuple[str, str, str, float | None, float | None]]:
        token_rows: list[tuple[str, str, str, float | None, float | None]] = []
        for market in markets:
            condition_id = str(
                market.get("condition_id")
                or market.get("conditionId")
                or market.get("id")
                or ""
            )
            liquidity_hint = to_float(market.get("liquidity"))
            volume_24h_hint = to_float(
                market.get("volume_24hr") or market.get("volume24hr") or market.get("volume")
            )
            tokens = market.get("tokens") or market.get("outcomes") or []
            for token in tokens:
                token_id = str(token.get("token_id") or token.get("tokenId") or "")
                if not token_id:
                    continue
                outcome = str(
                    token.get("outcome")
                    or token.get("name")
                    or token.get("label")
                    or "UNKNOWN"
                ).upper()
                token_rows.append(
                    (token_id, condition_id, outcome, liquidity_hint, volume_24h_hint)
                )
        return token_rows

    def fetch_token_snapshots(
        self, token_rows: list[tuple[str, str, str, float | None, float | None]]
    ) -> list[TokenSnapshot]:
        if not token_rows:
            return []

        snapshots: list[TokenSnapshot] = []
        for chunk in chunked(token_rows, self.batch_size):
            token_ids = [token_id for token_id, _, _, _, _ in chunk]
            book_params = [BookParams(token_id=t) for t in token_ids]

            mid_raw = safe_call(lambda: self.client.get_midpoints(book_params), default=[])
            spread_raw = safe_call(lambda: self.client.get_spreads(book_params), default=[])
            last_raw = safe_call(lambda: self.client.get_last_trades_prices(book_params), default=[])
            books = safe_call(lambda: self.client.get_order_books(book_params), default=[])

            mid_map = {item.get("token_id"): to_float(item.get("mid")) for item in mid_raw}
            spread_map = {
                item.get("token_id"): to_float(item.get("spread")) for item in spread_raw
            }
            last_map = {
                item.get("token_id"): to_float(item.get("price")) for item in last_raw
            }
            book_map = {book.asset_id: book for book in books}

            for token_id, condition_id, outcome, liquidity_hint, volume_24h_hint in chunk:
                book = book_map.get(token_id)
                best_bid = to_float(book.bids[0].price) if book and book.bids else None
                best_ask = to_float(book.asks[0].price) if book and book.asks else None
                bid_depth = sum_depth(book.bids if book else None, self.depth_levels)
                ask_depth = sum_depth(book.asks if book else None, self.depth_levels)
                imbalance = compute_orderbook_imbalance(bid_depth, ask_depth)
                snapshots.append(
                    TokenSnapshot(
                        token_id=token_id,
                        condition_id=condition_id,
                        outcome=outcome,
                        midpoint=mid_map.get(token_id),
                        spread=spread_map.get(token_id),
                        last_trade=last_map.get(token_id),
                        best_bid=best_bid,
                        best_ask=best_ask,
                        bid_depth=bid_depth,
                        ask_depth=ask_depth,
                        orderbook_imbalance=imbalance,
                        liquidity_hint=liquidity_hint,
                        volume_24h_hint=volume_24h_hint,
                    )
                )

        return snapshots

    @staticmethod
    def summarize_market_health(
        snapshots: list[TokenSnapshot],
        volatility_windows: dict[str, deque[float]],
    ) -> dict[str, Any]:
        spreads = [s.spread for s in snapshots if s.spread is not None]
        mids = [s.midpoint for s in snapshots if s.midpoint is not None]
        imbalances = [
            s.orderbook_imbalance
            for s in snapshots
            if s.orderbook_imbalance is not None
        ]
        with_bid_ask = [
            s for s in snapshots if s.best_bid is not None and s.best_ask is not None
        ]

        vols = []
        for window in volatility_windows.values():
            if len(window) < 2:
                continue
            lo = min(window)
            hi = max(window)
            mid = (lo + hi) / 2 if (lo + hi) > 0 else 0
            if mid > 0:
                vols.append((hi - lo) / mid)

        return {
            "token_count": len(snapshots),
            "condition_count": len({s.condition_id for s in snapshots if s.condition_id}),
            "avg_mid": round(mean(mids), 6) if mids else None,
            "avg_spread": round(mean(spreads), 6) if spreads else None,
            "spread_p50": percentile(spreads, 0.5) if spreads else None,
            "spread_p90": percentile(spreads, 0.9) if spreads else None,
            "book_coverage": round(len(with_bid_ask) / len(snapshots), 4) if snapshots else 0.0,
            "imbalance_p50": percentile(imbalances, 0.5) if imbalances else None,
            "imbalance_p90": percentile(imbalances, 0.9) if imbalances else None,
            "volatility_proxy_p50": percentile(vols, 0.5) if vols else None,
            "volatility_proxy_p90": percentile(vols, 0.9) if vols else None,
        }

    @staticmethod
    def detect_binary_mispricing(
        snapshots: list[TokenSnapshot],
        fee_buffer: float = 0.02,
        price_sum_threshold: float = 0.98,
    ) -> list[Opportunity]:
        grouped: dict[str, list[TokenSnapshot]] = defaultdict(list)
        for snap in snapshots:
            grouped[snap.condition_id].append(snap)

        opportunities: list[Opportunity] = []
        for condition_id, rows in grouped.items():
            if len(rows) < 2:
                continue

            yes = next((r for r in rows if "YES" in r.outcome), None)
            no = next((r for r in rows if "NO" in r.outcome), None)
            if not yes or not no:
                continue
            if yes.best_ask is None or no.best_ask is None:
                continue

            combined_cost = yes.best_ask + no.best_ask
            edge = 1.0 - combined_cost
            if edge > fee_buffer and combined_cost < price_sum_threshold:
                opportunities.append(
                    Opportunity(
                        condition_id=condition_id,
                        yes_token=yes.token_id,
                        no_token=no.token_id,
                        yes_ask=yes.best_ask,
                        no_ask=no.best_ask,
                        combined_cost=round(combined_cost, 6),
                        gross_edge=round(edge, 6),
                    )
                )

        opportunities.sort(key=lambda x: x.gross_edge, reverse=True)
        return opportunities


def safe_call(func, default):
    try:
        return func()
    except Exception as exc:
        print(f"[warning] batch request failed: {exc}")
        return default


def to_float(v: Any) -> float | None:
    try:
        if v is None:
            return None
        return float(v)
    except (TypeError, ValueError):
        return None


def percentile(values: list[float], p: float) -> float:
    if not values:
        raise ValueError("values cannot be empty")
    ordered = sorted(values)
    idx = int((len(ordered) - 1) * p)
    return round(ordered[idx], 6)


def chunked(items, size: int):
    for i in range(0, len(items), size):
        yield items[i : i + size]


def sum_depth(levels, depth_levels: int) -> float:
    if not levels:
        return 0.0
    sizes = [to_float(level.size) or 0.0 for level in levels[:depth_levels]]
    return round(sum(sizes), 6)


def compute_orderbook_imbalance(bid_depth: float, ask_depth: float) -> float | None:
    total = bid_depth + ask_depth
    if total <= 0:
        return None
    return round((bid_depth - ask_depth) / total, 6)


def compute_oracle_gap_signals(
    snapshots: list[TokenSnapshot],
    oracle_feed: OracleFeed,
    basis_threshold: float,
) -> dict[str, Any]:
    rows = []
    for snap in snapshots:
        if snap.midpoint is None:
            continue
        oracle_px = oracle_feed.get_price(snap.token_id, snap.condition_id)
        if oracle_px is None or oracle_px <= 0:
            continue
        basis = abs(snap.midpoint - oracle_px) / oracle_px
        if basis >= basis_threshold:
            rows.append(
                {
                    "condition_id": snap.condition_id,
                    "token_id": snap.token_id,
                    "market_mid": round(snap.midpoint, 6),
                    "oracle_price": round(oracle_px, 6),
                    "basis": round(basis, 6),
                }
            )

    rows.sort(key=lambda x: x["basis"], reverse=True)
    return {
        "gap_count": len(rows),
        "top_gaps": rows[:5],
    }


def estimate_lp_apy(
    markets: list[dict[str, Any]],
    reward_pool_daily_usd: float,
    lp_capital_usd: float,
    participation_rate: float,
    lp_fee_bps: float,
    slippage_bps: float,
) -> dict[str, Any]:
    if reward_pool_daily_usd <= 0 or lp_capital_usd <= 0:
        return {"est_daily_pnl": 0.0, "est_apy": 0.0}

    vols = [
        to_float(m.get("volume_24hr") or m.get("volume24hr") or m.get("volume")) or 0.0
        for m in markets
    ]
    total_vol = sum(vols)
    if total_vol <= 0:
        return {"est_daily_pnl": 0.0, "est_apy": 0.0}

    est_daily_reward = reward_pool_daily_usd * participation_rate
    est_daily_fee = total_vol * participation_rate * (lp_fee_bps / 10_000)
    est_daily_slippage = lp_capital_usd * (slippage_bps / 10_000)
    est_daily_pnl = est_daily_reward + est_daily_fee - est_daily_slippage
    est_apy = est_daily_pnl * 365 / lp_capital_usd

    return {
        "est_daily_pnl": round(est_daily_pnl, 4),
        "est_apy": round(est_apy, 4),
    }


def utc_now_iso() -> str:
    return datetime.now(tz=timezone.utc).isoformat()


class MonitorState:
    def __init__(self, lookback: int = 120):
        self.active_opportunities: dict[str, float] = {}
        self.volatility_windows: dict[str, deque[float]] = defaultdict(
            lambda: deque(maxlen=lookback)
        )
        self.condition_volume_history: dict[str, deque[tuple[float, float, float]]] = defaultdict(
            lambda: deque(maxlen=600)
        )
        self.opportunity_hits = 0
        self.opportunity_closed = 0

    def update_volatility_windows(self, snapshots: list[TokenSnapshot]):
        for snap in snapshots:
            if snap.last_trade is not None:
                self.volatility_windows[snap.token_id].append(snap.last_trade)

    def update_opportunity_durations(self, opps: list[Opportunity]) -> list[dict[str, Any]]:
        now = time.time()
        current_keys = set()
        events: list[dict[str, Any]] = []

        for opp in opps:
            key = f"{opp.condition_id}:{opp.yes_token}:{opp.no_token}"
            current_keys.add(key)
            if key not in self.active_opportunities:
                self.active_opportunities[key] = now
                self.opportunity_hits += 1

            open_seconds = round(now - self.active_opportunities[key], 2)
            events.append(
                {
                    "type": "open",
                    "key": key,
                    "condition_id": opp.condition_id,
                    "open_seconds": open_seconds,
                    "gross_edge": opp.gross_edge,
                }
            )

        closed_keys = [k for k in self.active_opportunities.keys() if k not in current_keys]
        for key in closed_keys:
            started = self.active_opportunities.pop(key)
            self.opportunity_closed += 1
            events.append(
                {
                    "type": "closed",
                    "key": key,
                    "duration_seconds": round(now - started, 2),
                }
            )

        return events

    def update_sleeping_giant_alerts(
        self,
        markets: list[dict[str, Any]],
        now_ts: float,
        spike_threshold: float,
    ) -> dict[str, Any]:
        alerts = []
        for market in markets:
            condition_id = str(
                market.get("condition_id")
                or market.get("conditionId")
                or market.get("id")
                or ""
            )
            if not condition_id:
                continue
            cumulative_vol = to_float(market.get("volume"))
            vol_24h = to_float(market.get("volume_24hr") or market.get("volume24hr"))
            if cumulative_vol is None or vol_24h is None or vol_24h <= 0:
                continue

            hist = self.condition_volume_history[condition_id]
            hist.append((now_ts, cumulative_vol, vol_24h))

            old_point = None
            for ts, vol, v24 in hist:
                if now_ts - ts >= 300:
                    old_point = (ts, vol, v24)
                    break
            if old_point is None:
                continue

            prev_vol = old_point[1]
            delta_5m = cumulative_vol - prev_vol
            if delta_5m < 0:
                continue

            baseline_5m = vol_24h / 288
            if baseline_5m <= 0:
                continue

            spike_ratio = delta_5m / baseline_5m
            if spike_ratio >= spike_threshold:
                alerts.append(
                    {
                        "condition_id": condition_id,
                        "delta_5m": round(delta_5m, 4),
                        "baseline_5m": round(baseline_5m, 4),
                        "spike_ratio": round(spike_ratio, 4),
                    }
                )

        alerts.sort(key=lambda x: x["spike_ratio"], reverse=True)
        return {
            "sleeping_giant_count": len(alerts),
            "sleeping_giant_top": alerts[:5],
        }


def detect_wash_like_markets(snapshots: list[TokenSnapshot]) -> dict[str, Any]:
    """Heuristic only: high 24h volume/liquidity hints + low spread + low short-term movement."""
    condition_rows: dict[str, list[TokenSnapshot]] = defaultdict(list)
    for s in snapshots:
        condition_rows[s.condition_id].append(s)

    suspicious = 0
    for rows in condition_rows.values():
        vol = mean([r.volume_24h_hint for r in rows if r.volume_24h_hint is not None] or [0.0])
        liq = mean([r.liquidity_hint for r in rows if r.liquidity_hint is not None] or [0.0])
        avg_spread = mean([r.spread for r in rows if r.spread is not None] or [1.0])
        avg_gap = mean(
            [
                abs((r.last_trade or 0.0) - (r.midpoint or 0.0))
                for r in rows
                if r.last_trade is not None and r.midpoint is not None
            ]
            or [1.0]
        )

        if vol > 10_000 and liq > 10_000 and avg_spread < 0.01 and avg_gap < 0.003:
            suspicious += 1

    return {"suspicious_conditions": suspicious}


def write_jsonl(path: Path, payload: dict[str, Any]):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(payload, ensure_ascii=False) + "\n")


def print_dashboard(
    health: dict[str, Any],
    opps: list[Opportunity],
    opp_events: list[dict[str, Any]],
    wash_stats: dict[str, Any],
    oracle_stats: dict[str, Any],
    lp_stats: dict[str, Any],
    sleeping_stats: dict[str, Any],
    state: MonitorState,
    top_n: int = 8,
):
    print("\n" + "=" * 100)
    print("CLOB 48h Macro Dashboard (Research-only, No Trading)")
    print("=" * 100)
    print(
        "tokens={token_count} | conditions={condition_count} | book_coverage={book_coverage}".format(
            **health
        )
    )
    print(
        "avg_mid={avg_mid} | avg_spread={avg_spread} | spread_p50={spread_p50} | spread_p90={spread_p90}".format(
            **health
        )
    )
    print(
        "imbalance_p50={imbalance_p50} | imbalance_p90={imbalance_p90} | vol_p50={volatility_proxy_p50}".format(
            **health
        )
    )
    print(
        "oracle_gap_count={gap_count} | suspicious_conditions={suspicious_conditions} | sleeping_giant_count={sleeping_giant_count}".format(
            gap_count=oracle_stats["gap_count"],
            suspicious_conditions=wash_stats["suspicious_conditions"],
            sleeping_giant_count=sleeping_stats["sleeping_giant_count"],
        )
    )
    print(
        "lp_est_daily_pnl={est_daily_pnl} | lp_est_apy={est_apy}".format(
            **lp_stats,
        )
    )
    print(
        f"opportunities_active={len(opps)} | opportunities_seen_total={state.opportunity_hits} | opportunities_closed_total={state.opportunity_closed}"
    )

    long_lived = sorted(
        [e for e in opp_events if e.get("type") == "open"],
        key=lambda x: x.get("open_seconds", 0),
        reverse=True,
    )
    if long_lived:
        top = long_lived[0]
        print(
            f"longest_open_now={top['open_seconds']}s | condition={top['condition_id']} | edge={top['gross_edge']}"
        )

    print("\nTop binary mispricing candidates:")
    if not opps:
        print("  (none in this cycle)")
    else:
        for opp in opps[:top_n]:
            print(
                "  condition={condition} yes_ask={ya:.4f} no_ask={na:.4f} sum={s:.4f} edge={e:.4f}".format(
                    condition=opp.condition_id,
                    ya=opp.yes_ask,
                    na=opp.no_ask,
                    s=opp.combined_cost,
                    e=opp.gross_edge,
                )
            )

    if oracle_stats["top_gaps"]:
        print("\nTop oracle-vs-market gaps:")
        for row in oracle_stats["top_gaps"][:5]:
            print(
                "  condition={condition_id} token={token_id} market_mid={market_mid:.4f} oracle={oracle_price:.4f} basis={basis:.4f}".format(
                    **row
                )
            )


def main():
    parser = argparse.ArgumentParser(
        description="Realtime market macro dashboard and arbitrage monitor"
    )
    parser.add_argument(
        "--host", default=os.getenv("CLOB_API_URL", "https://clob.polymarket.com")
    )
    parser.add_argument("--interval", type=float, default=10.0)
    parser.add_argument("--pages", type=int, default=5)
    parser.add_argument("--max-markets", type=int, default=300)
    parser.add_argument("--batch-size", type=int, default=80)
    parser.add_argument("--depth-levels", type=int, default=5)
    parser.add_argument("--fee-buffer", type=float, default=0.02)
    parser.add_argument("--price-sum-threshold", type=float, default=0.98)
    parser.add_argument("--hours", type=float, default=48.0)
    parser.add_argument("--output-dir", default="data/realtime_monitor")
    parser.add_argument("--max-cycles", type=int, default=0)

    parser.add_argument(
        "--oracle-file",
        default="",
        help="Optional JSON file with token_prices/condition_prices for basis monitor",
    )
    parser.add_argument(
        "--oracle-basis-threshold",
        type=float,
        default=0.02,
        help="Flag if |market-oracle|/oracle >= threshold",
    )
    parser.add_argument(
        "--reward-pool-daily-usd",
        type=float,
        default=0.0,
        help="Optional LP reward pool estimate (USD/day)",
    )
    parser.add_argument("--lp-capital-usd", type=float, default=5000.0)
    parser.add_argument("--lp-participation-rate", type=float, default=0.001)
    parser.add_argument("--lp-fee-bps", type=float, default=0.0)
    parser.add_argument("--lp-slippage-bps", type=float, default=5.0)
    parser.add_argument(
        "--sleeping-giant-threshold",
        type=float,
        default=3.0,
        help="Alert if 5m volume spike ratio exceeds threshold",
    )
    args = parser.parse_args()

    print("[caution] Research monitor only. Heuristic metrics may be noisy; do not auto-trade on raw alerts.")

    client = ClobClient(args.host)
    engine = RealtimeArbOverview(
        client,
        page_limit=args.pages,
        batch_size=args.batch_size,
        max_markets=args.max_markets,
        depth_levels=args.depth_levels,
    )
    oracle_feed = OracleFeed(path=args.oracle_file)
    state = MonitorState(lookback=120)
    output_dir = Path(args.output_dir)
    started = time.time()
    cycle = 0

    print(
        "Starting monitor host={host} interval={interval}s pages={pages} max_markets={max_markets} hours={hours}".format(
            host=args.host,
            interval=args.interval,
            pages=args.pages,
            max_markets=args.max_markets,
            hours=args.hours,
        )
    )

    while True:
        elapsed_hours = (time.time() - started) / 3600
        if args.max_cycles > 0 and cycle >= args.max_cycles:
            print("Reached --max-cycles, exiting.")
            return
        if elapsed_hours >= args.hours:
            print("Reached --hours target, exiting.")
            return

        cycle += 1
        cycle_ts = utc_now_iso()
        now_ts = time.time()
        try:
            markets = engine.fetch_markets()
            token_rows = engine.extract_tokens(markets)
            snapshots = engine.fetch_token_snapshots(token_rows)
            state.update_volatility_windows(snapshots)
            oracle_feed.maybe_reload()

            health = engine.summarize_market_health(snapshots, state.volatility_windows)
            opps = engine.detect_binary_mispricing(
                snapshots,
                fee_buffer=args.fee_buffer,
                price_sum_threshold=args.price_sum_threshold,
            )
            opp_events = state.update_opportunity_durations(opps)
            wash_stats = detect_wash_like_markets(snapshots)
            oracle_stats = compute_oracle_gap_signals(
                snapshots,
                oracle_feed,
                basis_threshold=args.oracle_basis_threshold,
            )
            lp_stats = estimate_lp_apy(
                markets,
                reward_pool_daily_usd=args.reward_pool_daily_usd,
                lp_capital_usd=args.lp_capital_usd,
                participation_rate=args.lp_participation_rate,
                lp_fee_bps=args.lp_fee_bps,
                slippage_bps=args.lp_slippage_bps,
            )
            sleeping_stats = state.update_sleeping_giant_alerts(
                markets,
                now_ts=now_ts,
                spike_threshold=args.sleeping_giant_threshold,
            )

            cycle_summary = {
                "ts": cycle_ts,
                "cycle": cycle,
                "elapsed_hours": round(elapsed_hours, 4),
                "markets_count": len(markets),
                "token_rows": len(token_rows),
                "health": health,
                "opportunities_active": len(opps),
                "opportunities_seen_total": state.opportunity_hits,
                "opportunities_closed_total": state.opportunity_closed,
                "wash_like": wash_stats,
                "oracle_gap": oracle_stats,
                "lp_estimate": lp_stats,
                "sleeping_giant": sleeping_stats,
            }
            write_jsonl(output_dir / "cycle_summary.jsonl", cycle_summary)

            for event in opp_events:
                write_jsonl(
                    output_dir / "opportunity_events.jsonl",
                    {"ts": cycle_ts, "cycle": cycle, **event},
                )

            for opp in opps[:25]:
                write_jsonl(
                    output_dir / "opportunity_snapshot.jsonl",
                    {
                        "ts": cycle_ts,
                        "cycle": cycle,
                        "condition_id": opp.condition_id,
                        "yes_token": opp.yes_token,
                        "no_token": opp.no_token,
                        "yes_ask": opp.yes_ask,
                        "no_ask": opp.no_ask,
                        "combined_cost": opp.combined_cost,
                        "gross_edge": opp.gross_edge,
                    },
                )

            print_dashboard(
                health,
                opps,
                opp_events,
                wash_stats,
                oracle_stats,
                lp_stats,
                sleeping_stats,
                state,
            )
        except KeyboardInterrupt:
            print("\nStopped by user")
            return
        except Exception as exc:
            write_jsonl(
                output_dir / "errors.jsonl",
                {
                    "ts": cycle_ts,
                    "cycle": cycle,
                    "error": str(exc),
                },
            )
            print(f"[warning] cycle failed: {exc}")

        time.sleep(args.interval)


if __name__ == "__main__":
    main()
