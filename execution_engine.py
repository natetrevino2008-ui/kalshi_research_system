"""
execution_engine.py - Matching, gating, sizing, risk control, journaling, execution and settlement.

Two clearly separated stages:

 1. PROPOSE (ExecutionEngine) - per-game decision pipeline, cheap gates first, API calls last:

 HALT_DRAWDOWN -> SKIP_LIVE -> SKIP_STALE -> SKIP_NO_ODDS / SKIP_CONSENSUS
 -> SKIP_DUPLICATE -> [prescreen -> order book -> SKIP_NO_BOOK -> SKIP_SPREAD -> PASS
 -> SKIP_LIQUIDITY -> SKIP_RISK -> BUY]

 A BUY here is a *pick* (an OrderPlan). Nothing is sent anywhere. Every evaluated market is
 written to the journal (CSV + JSONL).

 2. EXECUTE (module functions) - a pick becomes a trade only through one of:
 execute_paper() simulated fill, recorded in trade_ledger.csv (paper / demo)
 place_live_order() REAL order on Kalshi; requires confirmed=True, re-prices against a fresh
 order book, re-runs every risk check on the live account, then signs and
 sends POST /portfolio/orders (resting post-only maker or fill-or-kill taker)

 settle_trades() later asks Kalshi which contracts settled and books the P&L.

Markets are only compared when the sportsbook quotes the EXACT same selection (same team / player,
same side, same point line - see math_engine.SelectionKey). Kalshi ladders (many spread / total /
prop thresholds per game) are matched to the lines books actually post; unmatched thresholds are
summarised in one journal row instead of hundreds.
"""
from __future__ import annotations

import csv
import json
import logging
import random
import shutil
import uuid
from collections import Counter, defaultdict
from dataclasses import dataclass, field, replace
from datetime import date, datetime, timezone
from decimal import Decimal
from enum import Enum
from pathlib import Path
from typing import Any, Callable, Iterable

import config
import math_engine as me
from kalshi_client import KalshiClient, MarketSpec, parse_market, settlement_result, summarize_order
from odds_client import OddsEvent, OddsSnapshot

log = logging.getLogger("execution_engine")


# =============================================================================
# Decisions
# =============================================================================
class Decision(str, Enum):
    BUY = "BUY"  # a qualifying pick (proposal)
    PASS = "PASS"  # priced, but net edge below threshold
    SKIP_SPREAD = "SKIP_SPREAD"
    SKIP_LIQUIDITY = "SKIP_LIQUIDITY"
    SKIP_STALE = "SKIP_STALE"
    SKIP_NO_ODDS = "SKIP_NO_ODDS"
    SKIP_CONSENSUS = "SKIP_CONSENSUS"  # too few books on this exact line / no sharp book
    SKIP_NO_BOOK = "SKIP_NO_BOOK"  # empty, one-sided, locked or crossed order book
    SKIP_NO_MATCH = "SKIP_NO_MATCH"  # no Kalshi<->Odds API pairing (game, line or player)
    SKIP_LIVE = "SKIP_LIVE"
    SKIP_DUPLICATE = "SKIP_DUPLICATE"
    SKIP_RISK = "SKIP_RISK"
    SKIP_BUDGET = "SKIP_BUDGET"  # order-book call budget for this scan exhausted
    HALT_DRAWDOWN = "HALT_DRAWDOWN"
    ERROR = "ERROR"


# =============================================================================
# Audit journal (CSV + JSONL)
# =============================================================================
JOURNAL_FIELDS = [
    "ts_utc", "run_id", "decision", "reason", "route", "mode",
    "market_type", "market_label", "pick_label", "line",
    "event_id", "kalshi_event_ticker", "kalshi_ticker", "team_yes", "side",
    "commence_time", "minutes_to_tipoff",
    "fair_prob_yes_team", "fair_prob_side", "books_used", "sharp_books",
    "sharp_weight_share", "consensus_dispersion", "odds_age_seconds",
    "yes_bid", "yes_ask", "no_bid", "no_ask", "spread", "ask_depth",
    "order_price", "contracts", "stake", "fee_total", "fee_per_contract", "net_edge",
    "kelly_full", "kelly_applied", "binding_cap", "bankroll", "cash",
    "order_id", "client_order_id", "api_status", "api_response", "details_json",
]
_CSV_RESPONSE_LIMIT = 1500


def _json_default(value: Any) -> Any:
    if isinstance(value, (Decimal, Enum)):
        return str(value.value if isinstance(value, Enum) else value)
    if isinstance(value, (datetime, date)):
        return value.isoformat()
    if isinstance(value, (set, frozenset, tuple)):
        return list(value)
    return str(value)


def _cell(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, (list, tuple, set, frozenset)):
        return "|".join(str(v) for v in value)
    if isinstance(value, Enum):
        return str(value.value)
    if isinstance(value, dict):
        return json.dumps(value, default=_json_default)
    if isinstance(value, datetime):
        return value.isoformat()
    return str(value)


def _ensure_csv_header(path: Path, fields: list[str]) -> None:
    """Create the CSV with its header. A file with an older/different header is archived, never overwritten."""
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists() and path.stat().st_size > 0:
        with path.open(encoding="utf-8", newline="") as handle:
            first = next(csv.reader(handle), [])
        if first == fields:
            return
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        path.rename(path.with_name(f"{path.stem}.old-{stamp}{path.suffix}"))
    with path.open("w", newline="", encoding="utf-8") as handle:
        csv.writer(handle).writerow(fields)


class TradeJournal:
    """Append-only audit log. CSV is for spreadsheets; JSONL keeps the full API responses."""

    def __init__(
        self,
        csv_path: Path | None = None,
        jsonl_path: Path | None = None,
        run_id: str | None = None,
        mode: str = "paper",
    ):
        self.csv_path = Path(csv_path or config.JOURNAL_CSV_PATH)
        self.jsonl_path = Path(jsonl_path or config.JOURNAL_JSONL_PATH)
        self.run_id = run_id or datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        self.mode = mode
        self.jsonl_path.parent.mkdir(parents=True, exist_ok=True)
        _ensure_csv_header(self.csv_path, JOURNAL_FIELDS)

    def log(self, decision: Decision, reason: str, rec: dict[str, Any]) -> None:
        record: dict[str, Any] = {
            "ts_utc": datetime.now(timezone.utc).isoformat(),
            "run_id": self.run_id,
            "decision": decision.value,
            "reason": reason,
            "mode": self.mode,
            **rec,
        }
        with self.jsonl_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record, default=_json_default) + "\n")

        extras = {k: v for k, v in record.items() if k not in JOURNAL_FIELDS}
        row = dict(record)
        row["details_json"] = json.dumps(extras, default=_json_default) if extras else ""
        if row.get("api_response") is not None and not isinstance(row["api_response"], str):
            row["api_response"] = json.dumps(row["api_response"], default=_json_default)
        row["api_response"] = (row.get("api_response") or "")[:_CSV_RESPONSE_LIMIT]
        with self.csv_path.open("a", newline="", encoding="utf-8") as handle:
            csv.writer(handle).writerow([_cell(row.get(name)) for name in JOURNAL_FIELDS])


# =============================================================================
# Kalshi <-> Odds API matching (game level; lines are matched per market in the engine)
# =============================================================================
GameKey = tuple[frozenset, date]


def event_from_ticker(market_ticker: str) -> str:
    return market_ticker.rsplit("-", 1)[0]


def game_code_of(ticker: str) -> str:
    parts = ticker.split("-")
    return parts[1] if len(parts) > 1 else ticker


def index_specs(specs: Iterable[MarketSpec | dict]) -> dict[GameKey, list[MarketSpec]]:
    """Group every Kalshi market (moneyline, spread, total, props) of one game under one key."""
    out: dict[GameKey, list[MarketSpec]] = defaultdict(list)
    for item in specs:
        spec = item if isinstance(item, MarketSpec) else parse_market(item)[0]
        if spec is not None:
            out[(frozenset({spec.team_a, spec.team_b}), spec.game_date)].append(spec)
    return out


def _best_group(event: OddsEvent, index: dict[GameKey, list[MarketSpec]], used: set[GameKey]) -> GameKey | None:
    home, away = event.home_code, event.away_code
    if not home or not away:
        return None
    pair = frozenset({home, away})
    et_date = event.commence_time.astimezone(config.GAME_TZ).date()
    best: tuple[int, GameKey] | None = None
    for key in index:
        if key in used or key[0] != pair:
            continue
        delta = abs((key[1] - et_date).days)
        if delta <= 1 and (best is None or delta < best[0]):
            best = (delta, key)
    return best[1] if best else None


def prop_event_filter(specs: Iterable[MarketSpec | dict]) -> Callable[[OddsEvent], bool]:
    """Predicate for the Odds API client: only games Kalshi lists player-prop markets for get the per-event call."""
    index = index_specs(
        s for s in specs
        if (s.category == "prop" if isinstance(s, MarketSpec) else config.series_category(str(s.get("event_ticker", "")).split("-")[0]) == "prop")
    )
    return lambda event: _best_group(event, index, set()) is not None


@dataclass
class MatchedGame:
    odds_event: OddsEvent
    game_code: str
    specs: list[MarketSpec]  # every Kalshi market for this game, all enabled categories

    @property
    def label(self) -> str:
        return f"{self.odds_event.away_team} @ {self.odds_event.home_team}"

    @property
    def markets(self) -> list[dict[str, Any]]:
        """Compatibility helper exposing market dicts annotated with '_yes_team'."""
        out: list[dict[str, Any]] = []
        for spec in self.specs:
            yes_team = ""
            if spec.category == "moneyline":
                if spec.yes_key.subject == self.odds_event.home_code:
                    yes_team = self.odds_event.home_team
                elif spec.yes_key.subject == self.odds_event.away_code:
                    yes_team = self.odds_event.away_team
            out.append({**spec.raw, "ticker": spec.ticker, "_yes_team": yes_team})
        return out


def match_games(
    odds_events: list[OddsEvent], specs: list[MarketSpec | dict]
) -> tuple[list[MatchedGame], list[OddsEvent], list[str]]:
    """Pair Odds API games with Kalshi games on (team pair, ET game date +-1 day)."""
    index = index_specs(specs)
    games: list[MatchedGame] = []
    unmatched_odds: list[OddsEvent] = []
    used: set[GameKey] = set()
    for event in odds_events:
        key = _best_group(event, index, used)
        if key is None:
            unmatched_odds.append(event)
            continue
        used.add(key)
        games.append(MatchedGame(event, index[key][0].game_code, index[key]))
    unmatched_kalshi = [f"{'/'.join(sorted(k[0]))} {k[1].isoformat()}" for k in index if k not in used]
    return games, unmatched_odds, unmatched_kalshi


# =============================================================================
# Account state, trade ledger, risk manager
# =============================================================================
@dataclass
class AccountState:
    equity: Decimal  # cash + position value (+ resting-order reserve) - the Kelly bankroll
    cash: Decimal  # available to trade
    exposure: Decimal  # cost of open positions + resting orders
    tickers: set[str]
    groups: set[str]  # exposure groups: ticker minus final segment (game for ML/spread/total, player for props)
    source: str  # "kalshi" or "paper"

    def has_exposure(self, ticker: str, group: str) -> bool:
        return ticker in self.tickers or group in self.groups

    def game_positions(self, game_code: str) -> int:
        return sum(1 for t in self.tickers if game_code_of(t) == game_code)

    def register(self, plan: "OrderPlan") -> None:
        self.cash -= plan.total_cost
        self.exposure += plan.total_cost
        self.tickers.add(plan.ticker)
        self.groups.add(plan.group)


def build_live_account(kalshi: KalshiClient) -> AccountState:
    balance = kalshi.get_balance()
    positions = kalshi.get_positions()
    resting = kalshi.get_resting_orders()
    position_exposure = sum((p["exposure"] for p in positions), me.ZERO)
    resting_notional = sum((o["notional"] for o in resting), me.ZERO)
    equity = balance["cash"] + balance["portfolio_value"]
    if config.COUNT_RESTING_ORDERS_IN_EQUITY:
        equity += resting_notional
    tickers = {p["ticker"] for p in positions} | {o["ticker"] for o in resting}
    return AccountState(
        equity=equity,
        cash=balance["cash"],
        exposure=position_exposure + resting_notional,
        tickers=tickers,
        groups={event_from_ticker(t) for t in tickers if t},
        source="kalshi",
    )


LEDGER_FIELDS = [
    "timestamp", "ticker", "market_type", "side", "price", "contracts",
    "devigged_prob", "edge_pct", "stake", "pnl", "filled", "mode", "status",
    "label", "route", "fee", "payout", "result", "settled_at",
    "order_id", "client_order_id", "group",
]


def _dec(val: Any, default: Decimal = me.ZERO) -> Decimal:
    if val is None or val == "":
        return default
    try:
        return Decimal(str(val))
    except Exception:
        return default


class TradeLedger:
    """Persistent CSV ledger storing paper, demo, and live trades."""

    def __init__(self, path: Path | None = None):
        self.path = Path(path or config.TRADE_LEDGER_PATH)
        _ensure_csv_header(self.path, LEDGER_FIELDS)

    def _read_all(self) -> list[dict[str, str]]:
        if not self.path.exists() or self.path.stat().st_size == 0:
            return []
        with self.path.open(encoding="utf-8", newline="") as handle:
            return list(csv.DictReader(handle))

    def _write_all(self, rows: list[dict[str, Any]]) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow(LEDGER_FIELDS)
            for row in rows:
                writer.writerow([_cell(row.get(col)) for col in LEDGER_FIELDS])

    def append(self, row: dict[str, Any]) -> None:
        _ensure_csv_header(self.path, LEDGER_FIELDS)
        with self.path.open("a", encoding="utf-8", newline="") as handle:
            csv.writer(handle).writerow([_cell(row.get(col)) for col in LEDGER_FIELDS])

    def rows(self, mode: str | None = None) -> list[dict[str, str]]:
        all_rows = self._read_all()
        if mode is None:
            return all_rows
        return [r for r in all_rows if r.get("mode") == mode]

    def reset_mode(self, mode: str) -> None:
        """Back up the ledger to data/backups, then drop rows belonging to `mode`."""
        if self.path.exists() and self.path.stat().st_size > 0:
            backup_dir = self.path.parent / "backups"
            backup_dir.mkdir(parents=True, exist_ok=True)
            stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
            shutil.copy2(self.path, backup_dir / f"{self.path.stem}.backup-{stamp}{self.path.suffix}")
        remaining = [r for r in self._read_all() if r.get("mode") != mode]
        self._write_all(remaining)

    def account(self, now: datetime | None = None, mode: str | None = "paper") -> AccountState:
        """Compute simulated AccountState from the ledger."""
        _ = now
        rows = self.rows(mode)
        realized_pnl = me.ZERO
        open_exposure = me.ZERO
        tickers: set[str] = set()
        groups: set[str] = set()

        for row in rows:
            status = (row.get("status") or "").lower()
            stake = _dec(row.get("stake"))
            ticker = row.get("ticker") or ""
            group = row.get("group") or (event_from_ticker(ticker) if ticker else "")
            if status in ("open", "resting"):
                open_exposure += stake
                if ticker:
                    tickers.add(ticker)
                if group:
                    groups.add(group)
            elif status in ("won", "lost", "settled"):
                realized_pnl += _dec(row.get("pnl"))

        equity = config.PAPER_BANKROLL + realized_pnl
        cash = max(equity - open_exposure, me.ZERO)
        source = "kalshi" if mode == "live" else "paper"
        return AccountState(
            equity=equity,
            cash=cash,
            exposure=open_exposure,
            tickers=tickers,
            groups=groups,
            source=source,
        )

    def stats(self, mode: str | None = None) -> dict[str, Any]:
        rows = self.rows(mode)
        wins = 0
        settled = 0
        open_count = 0
        pnl_total = me.ZERO
        staked_settled = me.ZERO
        open_stake = me.ZERO

        for row in rows:
            status = (row.get("status") or "").lower()
            stake = _dec(row.get("stake"))
            if status in ("open", "resting"):
                open_count += 1
                open_stake += stake
            elif status in ("won", "lost", "settled"):
                settled += 1
                staked_settled += stake
                row_pnl = _dec(row.get("pnl"))
                pnl_total += row_pnl
                if row_pnl > 0 or status == "won":
                    wins += 1

        win_rate = (Decimal(wins) / Decimal(settled)) if settled > 0 else None
        roi = (pnl_total / staked_settled) if staked_settled > 0 else None
        return {
            "wins": wins,
            "settled": settled,
            "open": open_count,
            "pnl": pnl_total,
            "staked": staked_settled,
            "open_stake": open_stake,
            "win_rate": win_rate,
            "roi": roi,
        }


# Backwards-compatible alias used in unit tests
PaperLedger = TradeLedger


@dataclass(frozen=True)
class OrderPlan:
    ticker: str
    event_ticker: str
    side: str
    price: Decimal
    contracts: int
    route: str
    fee_total: Decimal
    total_cost: Decimal
    net_edge: Decimal
    fair_side: Decimal
    market_type: str = "moneyline"
    label: str = ""
    client_order_id: str = ""
    created_at: datetime = field(default_factory=lambda: datetime.now(timezone.utc))
    series: str = ""
    _group: str = ""

    @property
    def group(self) -> str:
        if self._group:
            return self._group
        if self.event_ticker:
            return self.event_ticker
        return event_from_ticker(self.ticker) if "-" in self.ticker else self.ticker


@dataclass(frozen=True)
class Pick:
    plan: OrderPlan
    rec: dict[str, Any]
    run_id: str = ""
    spec: MarketSpec | None = None


@dataclass(frozen=True)
class LiveOrderOutcome:
    ok: bool
    message: str
    order_id: str = ""
    response: dict[str, Any] = field(default_factory=dict)


@dataclass
class SettleReport:
    checked: int = 0
    settled: int = 0
    updated: int = 0
    canceled: int = 0
    errors: list[str] = field(default_factory=list)


class RiskManager:
    """Enforces daily drawdown circuit breakers and pre-trade position/exposure caps."""

    def __init__(
        self,
        state_path: Path | None = None,
        now_fn: Callable[[], datetime] | None = None,
    ):
        self.path = Path(state_path or config.RISK_STATE_PATH)
        self._now_fn = now_fn or (lambda: datetime.now(timezone.utc))
        self.last_status: dict[str, Any] | None = None

    def _load(self) -> dict[str, Any]:
        if not self.path.exists() or self.path.stat().st_size == 0:
            return {}
        try:
            return json.loads(self.path.read_text(encoding="utf-8"))
        except Exception:
            return {}

    def _save(self, state: dict[str, Any]) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(json.dumps(state, indent=2, default=_json_default), encoding="utf-8")

    def reset_source(self, source: str) -> None:
        state = self._load()
        if source in state:
            del state[source]
            self._save(state)
        if self.last_status and self.last_status.get("source") == source:
            self.last_status = None

    def check_halt(self, account: AccountState) -> bool:
        """Sticky daily drawdown check; resets automatically on a new DAY_TZ calendar day."""
        now = self._now_fn()
        day_key = now.astimezone(config.DAY_TZ).date().isoformat()
        state = self._load()
        entry = state.get(account.source)

        if not isinstance(entry, dict) or entry.get("day") != day_key:
            start_equity = account.equity
            halted = False
        else:
            start_equity = _dec(entry.get("start_equity"), account.equity)
            halted = bool(entry.get("halted", False))

        dd = me.drawdown_fraction(start_equity, account.equity)
        breached = me.daily_drawdown_breached(start_equity, account.equity)
        halted = halted or breached

        state[account.source] = {
            "day": day_key,
            "start_equity": str(start_equity),
            "halted": halted,
            "updated_at": now.isoformat(),
        }
        self._save(state)

        self.last_status = {
            "day": day_key,
            "source": account.source,
            "start_equity": start_equity,
            "current_equity": account.equity,
            "drawdown": dd if dd is not None else me.ZERO,
            "halted": halted,
        }
        return halted

    def pre_trade_check(self, plan: OrderPlan, account: AccountState) -> tuple[Decision | None, str]:
        if account.has_exposure(plan.ticker, plan.group):
            return Decision.SKIP_DUPLICATE, f"Duplicate exposure on {plan.ticker} ({plan.group})."
        if account.game_positions(game_code_of(plan.ticker)) >= config.MAX_POSITIONS_PER_GAME:
            return Decision.SKIP_RISK, f"Max positions per game ({config.MAX_POSITIONS_PER_GAME}) reached."
        if plan.total_cost > config.MAX_BET_FRACTION * account.equity:
            return Decision.SKIP_RISK, f"Stake ${plan.total_cost:.2f} exceeds {config.MAX_BET_FRACTION:.0%} bankroll cap."
        if plan.total_cost > config.MAX_BET_DOLLARS:
            return Decision.SKIP_RISK, f"Stake ${plan.total_cost:.2f} exceeds ${config.MAX_BET_DOLLARS:.2f} single-bet cap."
        if plan.total_cost > account.cash:
            return Decision.SKIP_RISK, f"Insufficient cash (${account.cash:.2f} available vs ${plan.total_cost:.2f})."
        if account.exposure + plan.total_cost > config.MAX_TOTAL_EXPOSURE_FRACTION * account.equity:
            return Decision.SKIP_RISK, f"Total exposure cap ({config.MAX_TOTAL_EXPOSURE_FRACTION:.0%}) exceeded."
        return None, ""


# =============================================================================
# ExecutionEngine (proposal stage)
# =============================================================================
class ExecutionEngine:
    def __init__(
        self,
        kalshi,
        journal: TradeJournal,
        risk: RiskManager,
        ledger: TradeLedger | None = None,
    ):
        self.kalshi = kalshi
        self.journal = journal
        self.risk = risk
        self.ledger = ledger
        self.counts: Counter[str] = Counter()
        self.picks: list[Pick] = []
        self.book_calls: int = 0

    def _log(self, decision: Decision, reason: str, rec: dict[str, Any]) -> None:
        self.counts[decision.value] += 1
        self.journal.log(decision, reason, rec)

    def log_unresolved(self, unresolved: Iterable[tuple[dict, str]]) -> None:
        for raw, why in unresolved:
            self._log(
                Decision.SKIP_NO_MATCH,
                f"Unparsed Kalshi market: {why}",
                {
                    "kalshi_ticker": raw.get("ticker", ""),
                    "kalshi_event_ticker": raw.get("event_ticker", ""),
                    "market_label": raw.get("title", ""),
                },
            )

    def log_unmatched_odds(self, event: OddsEvent, snapshot: OddsSnapshot) -> None:
        now = datetime.now(timezone.utc)
        self._log(
            Decision.SKIP_NO_MATCH,
            "No matching Kalshi game found for Odds API event",
            {
                "event_id": event.event_id,
                "market_label": f"{event.away_team} @ {event.home_team}",
                "commence_time": event.commence_time,
                "odds_age_seconds": round(snapshot.age_seconds(now), 2),
            },
        )

    def log_unmatched_kalshi(self, game_label: str) -> None:
        self._log(
            Decision.SKIP_NO_MATCH,
            "No matching Odds API event found for Kalshi game",
            {"market_label": game_label},
        )

    @staticmethod
    def _match_quote_prices(spec: MarketSpec, quote) -> tuple[Decimal, Decimal] | None:
        sels = quote.selections
        if spec.yes_key in sels and spec.no_key in sels:
            return sels[spec.yes_key], sels[spec.no_key]
        if spec.category == "prop":
            yes_candidates = [
                k.subject for k in sels
                if k.market == spec.odds_market and k.side == spec.yes_key.side and k.line == spec.yes_key.line
            ]
            matched_player = me.resolve_player(spec.yes_key.subject, yes_candidates)
            if matched_player:
                yk = me.SelectionKey(spec.odds_market, matched_player, spec.yes_key.side, spec.yes_key.line)
                nk = me.SelectionKey(spec.odds_market, matched_player, spec.no_key.side, spec.no_key.line)
                if yk in sels and nk in sels:
                    return sels[yk], sels[nk]
        return None

    def _base_rec(self, game: MatchedGame, spec: MarketSpec, now: datetime, snapshot: OddsSnapshot, account: AccountState) -> dict[str, Any]:
        event = game.odds_event
        minutes_to_tip = round((event.commence_time - now).total_seconds() / 60.0, 2)
        team_yes = ""
        if spec.category == "moneyline":
            if spec.yes_key.subject == event.home_code:
                team_yes = event.home_team
            elif spec.yes_key.subject == event.away_code:
                team_yes = event.away_team
        return {
            "market_type": spec.category,
            "market_label": game.label,
            "pick_label": spec.yes_label,
            "line": spec.line,
            "event_id": event.event_id,
            "kalshi_event_ticker": spec.event_ticker,
            "kalshi_ticker": spec.ticker,
            "team_yes": team_yes,
            "commence_time": event.commence_time,
            "minutes_to_tipoff": minutes_to_tip,
            "odds_age_seconds": round(snapshot.age_seconds(now), 2),
            "bankroll": account.equity,
            "cash": account.cash,
        }

    def process_all(self, games: list[MatchedGame], snapshot: OddsSnapshot, account: AccountState) -> None:
        halted = self.risk.check_halt(account)
        now = datetime.now(timezone.utc)

        if halted:
            for game in games:
                for spec in game.specs:
                    self._log(
                        Decision.HALT_DRAWDOWN,
                        "Daily drawdown limit reached; trading halted for the day.",
                        self._base_rec(game, spec, now, snapshot, account),
                    )
            return

        for game in games:
            self._process_game(game, snapshot, account, now)

    def _process_game(self, game: MatchedGame, snapshot: OddsSnapshot, account: AccountState, now: datetime) -> None:
        event = game.odds_event
        minutes_to_tip = (event.commence_time - now).total_seconds() / 60.0

        if config.SKIP_LIVE_GAMES and minutes_to_tip < config.MIN_MINUTES_BEFORE_TIPOFF:
            for spec in game.specs:
                self._log(
                    Decision.SKIP_LIVE,
                    f"Game starts in {minutes_to_tip:.1f} min (< {config.MIN_MINUTES_BEFORE_TIPOFF} min cutoff).",
                    self._base_rec(game, spec, now, snapshot, account),
                )
            return

        if snapshot.age_seconds(now) > config.MAX_ODDS_AGE_SECONDS:
            for spec in game.specs:
                self._log(
                    Decision.SKIP_STALE,
                    f"Odds snapshot is {snapshot.age_seconds(now):.1f}s old (> {config.MAX_ODDS_AGE_SECONDS}s).",
                    self._base_rec(game, spec, now, snapshot, account),
                )
            return

        if not event.quotes:
            for spec in game.specs:
                self._log(
                    Decision.SKIP_NO_ODDS,
                    "No sportsbook quotes returned for event.",
                    self._base_rec(game, spec, now, snapshot, account),
                )
            return

        fresh_quotes, stale_quotes = event.fresh_quotes(now, config.MAX_BOOK_UPDATE_AGE_SECONDS)
        unmatched_ladder_specs: dict[str, list[MarketSpec]] = defaultdict(list)

        for spec in game.specs:
            rec = self._base_rec(game, spec, now, snapshot, account)
            fresh_pairs: list[tuple[str, dict[str, Decimal]]] = []
            for q in fresh_quotes:
                if q.market != spec.odds_market:
                    continue
                pair = self._match_quote_prices(spec, q)
                if pair is not None:
                    fresh_pairs.append((q.book_key, {"yes": pair[0], "no": pair[1]}))

            if not fresh_pairs:
                stale_has_line = any(
                    q.market == spec.odds_market and self._match_quote_prices(spec, q) is not None
                    for q in stale_quotes
                )
                if stale_has_line:
                    self._log(Decision.SKIP_CONSENSUS, "All sportsbook quotes on this line are stale.", rec)
                elif spec.category in ("spread", "total", "prop"):
                    unmatched_ladder_specs[spec.category].append(spec)
                else:
                    self._log(Decision.SKIP_NO_MATCH, "No sportsbook quote matching this exact line.", rec)
                continue

            cat_cfg = config.CATEGORIES[spec.category]
            consensus = me.build_consensus(fresh_pairs, ("yes", "no"))
            if consensus is None or len(consensus.books_used) < cat_cfg.min_books:
                got = len(consensus.books_used) if consensus is not None else 0
                self._log(
                    Decision.SKIP_CONSENSUS,
                    f"Need >= {cat_cfg.min_books} fresh books on exact line; got {got}.",
                    rec,
                )
                continue
            if cat_cfg.require_sharp and not consensus.sharp_books_used:
                self._log(
                    Decision.SKIP_CONSENSUS,
                    "No fresh sharp book quoting this exact line.",
                    {**rec, "books_used": consensus.books_used},
                )
                continue

            rec["fair_prob_yes_team"] = consensus.probs["yes"]
            rec["books_used"] = consensus.books_used
            rec["sharp_books"] = consensus.sharp_books_used
            rec["sharp_weight_share"] = consensus.sharp_weight_share
            rec["consensus_dispersion"] = consensus.dispersion

            if account.has_exposure(spec.ticker, spec.group):
                self._log(Decision.SKIP_DUPLICATE, "Already holding position or resting order on ticker/group.", rec)
                continue

            fee_schedule = self.kalshi.get_fee_schedule(spec.series)
            min_edge_req = config.MIN_NET_EDGE + cat_cfg.edge_buffer

            # Prescreen using listing top-of-book quotes before spending an orderbook API call
            if (
                spec.yes_bid is not None
                and spec.no_bid is not None
                and spec.yes_bid + spec.no_bid <= me.ONE
            ):
                pre_sides = me.price_sides(consensus.probs["yes"], spec.yes_bid, spec.no_bid, fee_schedule)
                best_pre = max(
                    max(
                        s["maker_edge"],
                        s["taker_edge"] if config.ALLOW_TAKER_ORDERS else Decimal("-1"),
                    )
                    for s in pre_sides
                )
                if best_pre < min_edge_req - config.PRESCREEN_SLACK:
                    self._log(Decision.PASS, f"Prescreen edge {best_pre:.4f} below threshold.", rec)
                    continue

            if self.book_calls >= config.MAX_ORDERBOOK_CALLS_PER_SCAN:
                self._log(Decision.SKIP_BUDGET, "Order-book call budget exhausted for this scan.", rec)
                continue

            self.book_calls += 1
            book = self.kalshi.get_orderbook(spec.ticker)
            if (
                book.best_yes_bid is None
                or book.best_no_bid is None
                or book.spread is None
                or book.spread < me.ZERO
            ):
                self._log(Decision.SKIP_NO_BOOK, "Empty, one-sided, locked, or crossed order book.", rec)
                continue

            yes_ask = book.best_ask("yes")
            no_ask = book.best_ask("no")
            rec.update({
                "yes_bid": book.best_yes_bid,
                "yes_ask": yes_ask,
                "no_bid": book.best_no_bid,
                "no_ask": no_ask,
                "spread": book.spread,
            })

            if book.spread > cat_cfg.max_spread:
                self._log(
                    Decision.SKIP_SPREAD,
                    f"Spread {book.spread:.2f} exceeds max {cat_cfg.max_spread:.2f}.",
                    rec,
                )
                continue

            sided = me.price_sides(consensus.probs["yes"], book.best_yes_bid, book.best_no_bid, fee_schedule)
            qualifying: list[tuple[Decimal, str, str, Decimal, Decimal]] = []
            best_any: tuple[Decimal, str, str, Decimal, Decimal] | None = None

            for info in sided:
                s = info["side"]
                fair_s = info["fair"]
                if info["maker_viable"]:
                    cand_m = (info["maker_edge"], s, "maker", info["maker_price"], fair_s)
                    if best_any is None or cand_m[0] > best_any[0]:
                        best_any = cand_m
                    if info["maker_edge"] >= min_edge_req:
                        qualifying.append(cand_m)
                if config.ALLOW_TAKER_ORDERS:
                    cand_t = (info["taker_edge"], s, "taker", info["ask"], fair_s)
                    if best_any is None or cand_t[0] > best_any[0]:
                        best_any = cand_t
                    if info["taker_edge"] >= max(min_edge_req, config.TAKER_OVERRIDE_MIN_EDGE):
                        qualifying.append(cand_t)

            if not qualifying:
                if best_any is not None:
                    b_edge, b_side, b_route, b_price, b_fair = best_any
                    rec.update({
                        "side": b_side,
                        "route": b_route,
                        "order_price": b_price,
                        "fair_prob_side": b_fair,
                        "net_edge": b_edge,
                        "pick_label": spec.yes_label if b_side == "yes" else spec.no_label,
                    })
                self._log(Decision.PASS, "Net edge below minimum threshold.", rec)
                continue

            qualifying.sort(key=lambda item: item[0], reverse=True)
            est_edge, side, route, order_price, fair_side = qualifying[0]
            pick_label = spec.yes_label if side == "yes" else spec.no_label
            ask_depth = book.ask_depth(side)
            rec.update({
                "side": side,
                "route": route,
                "order_price": order_price,
                "fair_prob_side": fair_side,
                "net_edge": est_edge,
                "pick_label": pick_label,
                "ask_depth": ask_depth,
            })

            if ask_depth < config.MIN_ASK_DEPTH_CONTRACTS:
                self._log(
                    Decision.SKIP_LIQUIDITY,
                    f"Ask depth {ask_depth} below minimum {config.MIN_ASK_DEPTH_CONTRACTS}.",
                    rec,
                )
                continue

            exposure_room = me.compute_exposure_room(account.equity, account.exposure)
            sizing = me.size_order(
                fair_prob=fair_side,
                price=order_price,
                role=route,
                schedule=fee_schedule,
                equity=account.equity,
                cash_available=account.cash,
                exposure_room=exposure_room,
            )
            if sizing.contracts <= 0:
                self._log(Decision.SKIP_RISK, f"Order sized to 0 contracts ({sizing.binding_cap}).", rec)
                continue

            if route == "taker" and ask_depth < Decimal(sizing.contracts) * config.DEPTH_COVERAGE_MULTIPLE:
                self._log(
                    Decision.SKIP_LIQUIDITY,
                    f"Ask depth {ask_depth} insufficient for {sizing.contracts} taker contracts.",
                    rec,
                )
                continue

            if sizing.net_edge_exact < min_edge_req:
                rec["net_edge"] = sizing.net_edge_exact
                self._log(
                    Decision.PASS,
                    f"Exact edge {sizing.net_edge_exact:.4f} below {min_edge_req:.4f} after fee rounding.",
                    rec,
                )
                continue

            client_order_id = uuid.uuid4().hex
            plan = OrderPlan(
                ticker=spec.ticker,
                event_ticker=spec.event_ticker,
                side=side,
                price=order_price,
                contracts=sizing.contracts,
                route=route,
                fee_total=sizing.fee,
                total_cost=sizing.total_cost,
                net_edge=sizing.net_edge_exact,
                fair_side=fair_side,
                market_type=spec.category,
                label=pick_label,
                client_order_id=client_order_id,
                created_at=now,
                series=spec.series,
                _group=spec.group,
            )

            rec.update({
                "contracts": sizing.contracts,
                "stake": sizing.total_cost,
                "fee_total": sizing.fee,
                "fee_per_contract": (sizing.fee / Decimal(sizing.contracts)),
                "net_edge": sizing.net_edge_exact,
                "kelly_full": sizing.kelly_full,
                "kelly_applied": sizing.kelly_applied,
                "binding_cap": sizing.binding_cap,
                "client_order_id": client_order_id,
            })

            skip_dec, skip_why = self.risk.pre_trade_check(plan, account)
            if skip_dec is not None:
                self._log(skip_dec, skip_why, rec)
                continue

            dry_run = getattr(config, "DRY_RUN", True)
            if account.source == "kalshi" and not dry_run:
                if not config.live_trading_armed():
                    self._log(
                        Decision.SKIP_RISK,
                        f"Live trading is not armed ({config.LIVE_ARM_ENV_VAR}).",
                        rec,
                    )
                    continue
                resp = self.kalshi.place_order(
                    ticker=plan.ticker,
                    side=plan.side,
                    count=plan.contracts,
                    price=plan.price,
                    client_order_id=plan.client_order_id,
                    post_only=(plan.route == "maker"),
                    fill_or_kill=(plan.route == "taker"),
                )
                order_id = (resp.get("order") or {}).get("order_id") or resp.get("order_id") or ""
                rec["order_id"] = order_id
                rec["api_status"] = "submitted"
                rec["api_response"] = resp
                account.register(plan)
                self._log(Decision.BUY, "Live order placed.", rec)
                self.picks.append(Pick(plan=plan, rec=dict(rec), run_id=self.journal.run_id, spec=spec))
            else:
                rec["api_status"] = "simulated" if account.source == "paper" else "proposed"
                account.register(plan)
                self._log(Decision.BUY, "Qualifying +EV pick identified.", rec)
                self.picks.append(Pick(plan=plan, rec=dict(rec), run_id=self.journal.run_id, spec=spec))

        for category, skipped_specs in unmatched_ladder_specs.items():
            self._log(
                Decision.SKIP_NO_MATCH,
                f"Skipped {len(skipped_specs)} {category} ladder line(s) not quoted by sportsbooks.",
                {
                    "market_type": category,
                    "market_label": game.label,
                    "event_id": event.event_id,
                    "kalshi_event_ticker": skipped_specs[0].event_ticker,
                    "commence_time": event.commence_time,
                },
            )


# =============================================================================
# Stage 2: Execution & Settlement
# =============================================================================
def execute_paper(
    pick: Pick,
    *,
    ledger: TradeLedger,
    risk: RiskManager,
    journal: TradeJournal | None = None,
    mode: str = "paper",
) -> tuple[bool, str]:
    """Record a simulated fill in the TradeLedger after re-checking risk limits."""
    now = datetime.now(timezone.utc)
    account = ledger.account(now, mode)
    if risk.check_halt(account):
        return False, "Daily drawdown limit reached; trading halted for the day."

    plan = pick.plan
    dec, why = risk.pre_trade_check(plan, account)
    if dec is not None:
        return False, why

    ledger.append({
        "timestamp": now.strftime("%Y-%m-%d %H:%M:%S"),
        "ticker": plan.ticker,
        "market_type": plan.market_type,
        "side": plan.side,
        "price": plan.price,
        "contracts": plan.contracts,
        "devigged_prob": plan.fair_side,
        "edge_pct": plan.net_edge * Decimal("100"),
        "stake": plan.total_cost,
        "pnl": "",
        "filled": plan.contracts,
        "mode": mode,
        "status": "open",
        "label": plan.label,
        "route": plan.route,
        "fee": plan.fee_total,
        "payout": "",
        "result": "",
        "settled_at": "",
        "order_id": "",
        "client_order_id": plan.client_order_id,
        "group": plan.group,
    })

    if journal is not None:
        journal.log(
            Decision.BUY,
            "Paper trade recorded in ledger.",
            {
                **pick.rec,
                "mode": mode,
                "api_status": "paper_filled",
                "bankroll": account.equity,
                "cash": account.cash - plan.total_cost,
            },
        )
    return True, "Paper trade recorded."


def place_live_order(
    pick: Pick,
    *,
    kalshi: KalshiClient,
    journal: TradeJournal,
    risk: RiskManager,
    ledger: TradeLedger,
    confirmed: bool = False,
) -> LiveOrderOutcome:
    """Re-price against a fresh order book, verify risk checks, and send a REAL Kalshi order."""
    if not confirmed:
        return LiveOrderOutcome(False, "Order was not confirmed.")

    now = datetime.now(timezone.utc)
    plan = pick.plan
    age = (now - plan.created_at).total_seconds()
    if age > config.LIVE_PLAN_MAX_AGE_SECONDS:
        return LiveOrderOutcome(
            False,
            f"Pick is {age:.0f}s old (limit {config.LIVE_PLAN_MAX_AGE_SECONDS}s). Please rescan first.",
        )

    try:
        account = build_live_account(kalshi)
    except Exception as exc:
        return LiveOrderOutcome(False, f"Could not load live Kalshi account: {exc}")

    if risk.check_halt(account):
        return LiveOrderOutcome(False, "Daily drawdown limit reached; live trading is halted.")

    series = plan.series or plan.ticker.split("-")[0]
    cat_cfg = config.CATEGORIES.get(plan.market_type, config.CATEGORIES["moneyline"])
    min_edge_req = config.MIN_NET_EDGE + cat_cfg.edge_buffer

    try:
        book = kalshi.get_orderbook(plan.ticker)
        schedule = kalshi.get_fee_schedule(series)
    except Exception as exc:
        return LiveOrderOutcome(False, f"Could not refresh Kalshi order book: {exc}")

    if (
        book.best_yes_bid is None
        or book.best_no_bid is None
        or book.spread is None
        or book.spread < me.ZERO
    ):
        return LiveOrderOutcome(False, "Fresh order book is empty, one-sided, or crossed.")
    if book.spread > cat_cfg.max_spread:
        return LiveOrderOutcome(False, f"Fresh spread (${book.spread:.2f}) is wider than ${cat_cfg.max_spread:.2f}.")

    fair_yes = plan.fair_side if plan.side == "yes" else (me.ONE - plan.fair_side)
    sided = me.price_sides(fair_yes, book.best_yes_bid, book.best_no_bid, schedule)
    side_info = next(s for s in sided if s["side"] == plan.side)

    if plan.route == "maker":
        if not side_info["maker_viable"]:
            return LiveOrderOutcome(False, "No non-crossing maker price available on the fresh book.")
        fresh_price = side_info["maker_price"]
        fresh_edge = side_info["maker_edge"]
    else:
        fresh_price = side_info["ask"]
        fresh_edge = side_info["taker_edge"]

    if fresh_edge < min_edge_req:
        return LiveOrderOutcome(False, f"Fresh net edge ({fresh_edge:.2%}) fell below minimum ({min_edge_req:.2%}).")

    ask_depth = book.ask_depth(plan.side)
    if ask_depth < config.MIN_ASK_DEPTH_CONTRACTS:
        return LiveOrderOutcome(False, f"Fresh ask depth ({ask_depth}) is below minimum ({config.MIN_ASK_DEPTH_CONTRACTS}).")

    exposure_room = me.compute_exposure_room(account.equity, account.exposure)
    sizing = me.size_order(
        fair_prob=plan.fair_side,
        price=fresh_price,
        role=plan.route,
        schedule=schedule,
        equity=account.equity,
        cash_available=account.cash,
        exposure_room=exposure_room,
    )
    if sizing.contracts <= 0:
        return LiveOrderOutcome(False, f"Fresh sizing returned 0 contracts ({sizing.binding_cap}).")
    if sizing.net_edge_exact < min_edge_req:
        return LiveOrderOutcome(False, f"Exact edge after fee rounding ({sizing.net_edge_exact:.2%}) is below threshold.")

    fresh_plan = replace(
        plan,
        price=fresh_price,
        contracts=sizing.contracts,
        fee_total=sizing.fee,
        total_cost=sizing.total_cost,
        net_edge=sizing.net_edge_exact,
    )
    dec, why = risk.pre_trade_check(fresh_plan, account)
    if dec is not None:
        return LiveOrderOutcome(False, why)

    try:
        resp = kalshi.place_order(
            ticker=fresh_plan.ticker,
            side=fresh_plan.side,
            count=fresh_plan.contracts,
            price=fresh_plan.price,
            client_order_id=fresh_plan.client_order_id,
            post_only=(fresh_plan.route == "maker"),
            fill_or_kill=(fresh_plan.route == "taker"),
        )
    except Exception as exc:
        journal.log(
            Decision.ERROR,
            f"Live order placement failed: {exc}",
            {**pick.rec, "client_order_id": fresh_plan.client_order_id, "api_status": "error"},
        )
        return LiveOrderOutcome(False, f"Kalshi rejected order: {exc}")

    order_obj = resp.get("order") or {}
    order_id = str(order_obj.get("order_id") or resp.get("order_id") or "")

    ledger.append({
        "timestamp": now.strftime("%Y-%m-%d %H:%M:%S"),
        "ticker": fresh_plan.ticker,
        "market_type": fresh_plan.market_type,
        "side": fresh_plan.side,
        "price": fresh_plan.price,
        "contracts": fresh_plan.contracts,
        "devigged_prob": fresh_plan.fair_side,
        "edge_pct": fresh_plan.net_edge * Decimal("100"),
        "stake": fresh_plan.total_cost,
        "pnl": "",
        "filled": fresh_plan.contracts,
        "mode": "live",
        "status": "open",
        "label": fresh_plan.label,
        "route": fresh_plan.route,
        "fee": fresh_plan.fee_total,
        "payout": "",
        "result": "",
        "settled_at": "",
        "order_id": order_id,
        "client_order_id": fresh_plan.client_order_id,
        "group": fresh_plan.group,
    })

    journal.log(
        Decision.BUY,
        "Live order placed on Kalshi.",
        {
            **pick.rec,
            "order_price": fresh_plan.price,
            "contracts": fresh_plan.contracts,
            "stake": fresh_plan.total_cost,
            "fee_total": fresh_plan.fee_total,
            "net_edge": fresh_plan.net_edge,
            "order_id": order_id,
            "client_order_id": fresh_plan.client_order_id,
            "api_status": "submitted",
            "api_response": resp,
        },
    )
    return LiveOrderOutcome(
        True,
        f"Live order placed ({fresh_plan.contracts} {fresh_plan.side.upper()} @ ${fresh_plan.price:.2f}).",
        order_id=order_id,
        response=resp,
    )


def settle_trades(
    ledger: TradeLedger,
    kalshi: KalshiClient | None,
    *,
    modes: Iterable[str] = ("paper",),
    simulate: bool = False,
) -> SettleReport:
    """Check open trades in `ledger` against Kalshi (or simulate in demo mode) and book P&L."""
    target_modes = set(modes)
    report = SettleReport()
    all_rows = ledger._read_all()
    if not all_rows:
        return report

    now_str = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S")
    changed = False

    for row in all_rows:
        if row.get("mode") not in target_modes:
            continue
        if (row.get("status") or "").lower() not in ("open", "resting"):
            continue

        report.checked += 1
        ticker = row.get("ticker") or ""
        side = (row.get("side") or "yes").lower()
        contracts = _dec(row.get("contracts"))
        filled = _dec(row.get("filled"), contracts)
        stake = _dec(row.get("stake"))

        if simulate or kalshi is None:
            prob = float(_dec(row.get("devigged_prob"), Decimal("0.5")))
            won = random.random() < prob
            res = side if won else ("no" if side == "yes" else "yes")
            payout = me.settle_payout(side, res, filled)
            pnl = me.settled_pnl(side, res, filled, stake)
            row["status"] = "won" if pnl > 0 else "lost"
            row["result"] = res
            row["payout"] = str(payout)
            row["pnl"] = str(pnl)
            row["settled_at"] = now_str
            report.settled += 1
            changed = True
            continue

        # Check live order fill status if order_id is present
        order_id = row.get("order_id") or ""
        if row.get("mode") == "live" and order_id and getattr(kalshi, "has_credentials", False):
            try:
                raw_order = kalshi.get_order(order_id)
                summary = summarize_order(raw_order)
                if summary.status == "canceled" and summary.filled <= 0:
                    row["status"] = "canceled"
                    row["filled"] = "0"
                    row["pnl"] = "0"
                    row["settled_at"] = now_str
                    report.canceled += 1
                    changed = True
                    continue
                if summary.filled != filled and summary.filled > 0:
                    filled = summary.filled
                    row["filled"] = str(filled)
                    stake = summary.cost + summary.fees
                    row["stake"] = str(stake)
                    report.updated += 1
                    changed = True
            except Exception as exc:
                report.errors.append(f"Order {order_id}: {exc}")

        try:
            market = kalshi.get_market(ticker)
        except Exception as exc:
            report.errors.append(f"{ticker}: {exc}")
            continue

        res = settlement_result(market)
        if res is None:
            continue

        if res == "void":
            row["status"] = "void"
            row["result"] = "void"
            row["payout"] = str(stake)
            row["pnl"] = "0"
            row["settled_at"] = now_str
            report.canceled += 1
            changed = True
            continue

        if me.is_final_result(res):
            payout = me.settle_payout(side, res, filled)
            pnl = me.settled_pnl(side, res, filled, stake)
            row["status"] = "won" if pnl > 0 else "lost"
            row["result"] = res
            row["payout"] = str(payout)
            row["pnl"] = str(pnl)
            row["settled_at"] = now_str
            report.settled += 1
            changed = True

    if changed:
        ledger._write_all(all_rows)
    return report
