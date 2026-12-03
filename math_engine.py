"""
math_engine.py - Pure pricing / fee / sizing / evaluation math. Everything is decimal.Decimal.

No network, no file I/O, no clocks: every function is deterministic so it can be unit
tested offline. (Timestamps, where a helper needs one, are passed in by the caller.)

Sections
    0. Name and line normalisation (teams, players, point lines) - the "apples to apples" layer
    1. Odds conversion and devigging (multiplicative, power, Shin)
    2. Multi-book weighted consensus
    3. Kalshi fee model (taker vs maker, per-series fee type)
    4. Net edge, Kelly fraction, and position sizing
    5. Two-sided pricing (maker / taker edge) and settlement payout
    6. Calibration metrics (Brier, log loss, reliability buckets, Wilson intervals)
    7. CLV and price-movement math
    8. Performance, drawdown, and expected-vs-realised summaries

What this module does NOT do: it never claims an edge is real. Every probability in here is an
estimate (a devigged sportsbook consensus), every edge is "estimated edge", and nothing here
guarantees profit. Sections 6-8 exist so the estimates can be checked against outcomes.

Error policy
    * Low-level helpers raise MathInputError (a ValueError subclass) for inputs outside their
      mathematical domain (price outside [0, 1], probability outside [0, 1], crossed book, ...).
      Silent garbage (negative fees, negative probabilities) is worse than a loud failure.
    * size_order() is the last step before an order, so it FAILS CLOSED instead: bad inputs give a
      zero-contract result whose binding_cap says why.
    * build_consensus() skips unusable books and returns None when nothing usable is left; it only
      raises for caller mistakes (unknown devig method, identical outcome labels).

Optional config attributes (read with getattr, so config.py need not define them):
    MAX_BOOK_OVERROUND        default 1.25   two-way books whose implied probabilities sum above
                                             this are treated as bad quotes and skipped
    MIN_SAMPLE_FOR_INFERENCE  default 30     below this many settled bets, summaries carry a
                                             "do not infer skill" note (a heuristic floor for the
                                             normal-approximation intervals, NOT a significance test)
"""
from __future__ import annotations

import re
import unicodedata
from bisect import bisect_right
from contextlib import contextmanager
from dataclasses import dataclass
from decimal import (
    ROUND_CEILING,
    ROUND_FLOOR,
    Decimal,
    DivisionByZero,
    InvalidOperation,
    Overflow,
    localcontext,
)
from typing import Iterable, Mapping, NamedTuple, Sequence, TypeVar

import config

ZERO = Decimal("0")
ONE = Decimal("1")
CENT = Decimal("0.01")
_EPS = Decimal("1e-20")
_SOLVER_PREC = 50  # digits used inside the devig solvers / ln / exp (independent of the ambient context)
_MAX_SOLVER_ITERS = 200
_ROUNDING_TOLERANCE = Decimal("1e-12")  # slack when testing "sum of implied probabilities >= 1"
Z_95 = Decimal("1.96")  # two-sided 95% standard-normal quantile

T = TypeVar("T")


class MathInputError(ValueError):
    """An input is outside its mathematical domain (subclass of ValueError for compatibility)."""


def to_decimal(value) -> Decimal:
    """
    Convert int / str / float / Decimal to Decimal without binary-float artefacts.
    NaN and +/-Infinity are rejected (MathInputError): they silently defeat every comparison.
    Unparseable text still raises decimal.InvalidOperation, as before.
    """
    result = value if isinstance(value, Decimal) else Decimal(str(value))
    if not result.is_finite():
        raise MathInputError(f"Non-finite number is not allowed: {value!r}")
    return result


def ceil_to_cent(value: Decimal) -> Decimal:
    return value.quantize(CENT, rounding=ROUND_CEILING)


def _require_unit(value, name: str) -> Decimal:
    """Return `value` as a Decimal in the closed interval [0, 1], else raise MathInputError."""
    number = to_decimal(value)
    if number < ZERO or number > ONE:
        raise MathInputError(f"{name} must be within [0, 1], got {number}")
    return number


def _configure_solver_context(ctx) -> None:
    """High, fixed precision and strict traps, so results never depend on the caller's thread context."""
    ctx.prec = _SOLVER_PREC
    ctx.traps[InvalidOperation] = True
    ctx.traps[DivisionByZero] = True
    ctx.traps[Overflow] = True


@contextmanager
def _solver_context():
    with localcontext() as ctx:
        _configure_solver_context(ctx)
        yield ctx


def _ln(value: Decimal) -> Decimal:
    with _solver_context():
        return value.ln()


def _sqrt(value: Decimal) -> Decimal:
    with _solver_context():
        return value.sqrt()


# Optional tunables (see module docstring). Defined after to_decimal on purpose.
MAX_BOOK_OVERROUND = to_decimal(getattr(config, "MAX_BOOK_OVERROUND", "1.25"))
MIN_SAMPLE_FOR_INFERENCE = int(getattr(config, "MIN_SAMPLE_FOR_INFERENCE", 30))


# =============================================================================
# 0. Name and line normalisation
# =============================================================================
class SelectionKey(NamedTuple):
    """
    Canonical identity of ONE side of a two-way market, identical on the Kalshi and Odds API sides:

        h2h               ("h2h",            "LAL",          "win",   None)
        spread            ("spreads",        "LAL",          "cover", Decimal("-4.5"))   # LAL -4.5
        total             ("totals",         "game",         "over",  Decimal("224.5"))
        player prop       ("player_points",  "lebron james", "over",  Decimal("25.5"))

    Two quotes are comparable only when their keys are EQUAL, i.e. same market, same team/player,
    same side and exactly the same point line. Decimal equality ignores trailing zeros.
    """

    market: str
    subject: str
    side: str
    line: Decimal | None


def canonical_team_code(code: str | None) -> str | None:
    """Kalshi/odds-site 2-4 letter team code -> canonical 3-letter code, or None."""
    if not code:
        return None
    code = str(code).strip().upper()
    code = config.NBA_TEAM_CODE_ALIASES.get(code, code)
    return code if code in config.NBA_TEAMS else None


def team_code_from_text(text: str | None) -> str | None:
    """
    Resolve free text ("Los Angeles Lakers", "Los Angeles L", "Oklahoma City", "Thunder") to a code.
    Order: explicit aliases -> nickname anywhere -> city prefix (the two LA teams are ambiguous by city).
    Text that names two different teams by nickname ("Lakers at Celtics") is ambiguous and returns
    None; the original silently returned whichever team came first in the table.
    """
    if not text:
        return None
    low = re.sub(r"\s+", " ", str(text).lower()).strip()
    if not low:
        return None
    for alias, code in config.TEAM_TEXT_ALIASES.items():
        if low.startswith(alias):
            return code
    nickname_hits = {
        code
        for code, (_city, nickname) in config.NBA_TEAMS.items()
        if re.search(r"\b" + re.escape(nickname.lower()) + r"\b", low)
    }
    if len(nickname_hits) == 1:
        return next(iter(nickname_hits))
    if len(nickname_hits) > 1:
        return None
    matches = [
        code for code, (city, _nick) in config.NBA_TEAMS.items()
        if city != "Los Angeles" and low.startswith(city.lower())
    ]
    return matches[0] if len(matches) == 1 else None


_NAME_SUFFIXES = {"jr", "sr", "ii", "iii", "iv"}
# Letters that NFKD does not decompose into base letter + combining mark.
_TRANSLIT = str.maketrans(
    {"ø": "o", "đ": "d", "ð": "d", "ł": "l", "ı": "i", "þ": "th", "æ": "ae", "œ": "oe", "ß": "ss"}
)


def normalize_player_name(name: str | None) -> str:
    """'Alperen Şengün' -> 'alperen sengun';  "De'Aaron Fox" -> 'deaaron fox';  'Jaren Jackson Jr.' -> 'jaren jackson'."""
    if not name:
        return ""
    text = unicodedata.normalize("NFKD", name)
    text = "".join(ch for ch in text if not unicodedata.combining(ch)).lower().translate(_TRANSLIT)
    text = re.sub(r"[.'’`]", "", text)
    text = re.sub(r"[^a-z0-9]+", " ", text).strip()
    return " ".join(part for part in text.split() if part not in _NAME_SUFFIXES)


def players_match(a: str, b: str) -> bool:
    """Exact normalised match, or same surname with one first name a prefix of the other (nic / nicolas)."""
    if a == b:
        return True
    ta, tb = a.split(), b.split()
    if len(ta) < 2 or len(tb) < 2 or ta[-1] != tb[-1]:
        return False
    first_a, first_b = ta[0], tb[0]
    short, long_ = sorted((first_a, first_b), key=len)
    return len(short) >= 3 and long_.startswith(short)


def resolve_player(target: str, candidates: Iterable[str]) -> str | None:
    """
    Pick the one candidate that is the same player as `target` (exact first, then tolerant).
    Candidates are de-duplicated first: the same name listed by several books is ONE player, not an
    ambiguity (the original returned None in that case).
    """
    if not target:
        return None
    pool = list(dict.fromkeys(candidates))
    if target in pool:
        return target
    hits = [c for c in pool if players_match(target, c)]
    return hits[0] if len(hits) == 1 else None


def is_half_line(line: Decimal) -> bool:
    """
    True for x.5 lines. Integer lines can push, so they are not comparable to Kalshi's binary markets.
    Uses abs(): Decimal's % takes the sign of the dividend, so the original returned False for every
    negative half line (e.g. a -4.5 spread).
    """
    number = to_decimal(line)
    return abs(number) % 1 == Decimal("0.5")


# =============================================================================
# 1. Odds conversion and devigging
# =============================================================================
_DEVIG_METHODS = ("power", "shin", "multiplicative")


def american_to_implied_prob(american_odds) -> Decimal:
    """American odds -> raw implied probability (still containing the bookmaker's vig)."""
    odds = to_decimal(american_odds)
    if odds == 0 or (-100 < odds < 100):
        raise MathInputError(f"Invalid American odds: {american_odds}")
    with _solver_context():  # fixed precision, so a fair +x / -x pair sums to 1 whatever the caller's context
        if odds > 0:
            return Decimal(100) / (odds + 100)
        return -odds / (-odds + 100)


def _validated_implied(implied: Sequence[Decimal]) -> list[Decimal]:
    """Every implied probability must be in (0, 1) and there must be at least two outcomes."""
    values = [to_decimal(q) for q in implied]
    if len(values) < 2:
        raise MathInputError("Devigging needs at least two outcome probabilities.")
    for q in values:
        if not (ZERO < q < ONE):
            raise MathInputError(f"Implied probability must be inside (0, 1), got {q}")
    return values


def devig_multiplicative(implied: Sequence[Decimal]) -> list[Decimal]:
    """Proportional normalisation: p_i = q_i / sum(q)."""
    values = _validated_implied(implied)
    with _solver_context():
        total = sum(values, ZERO)
        return [q / total for q in values]


def devig_power(implied: Sequence[Decimal]) -> list[Decimal]:
    """
    Power method: find k >= 1 such that sum(q_i ** k) == 1, then p_i = q_i ** k.
    Takes proportionally more margin off longshots than the multiplicative method.

    Solver: Newton's method from k = 1. f(k) = sum(q_i^k) - 1 is convex and strictly decreasing and
    f(1) > 0 whenever there is an overround, so Newton iterates rise monotonically to the root and
    cannot overshoot (the original bisection took ~70 Decimal pow() pairs, ~7 ms per devig; this
    takes under ten ln/exp rounds). Raises ArithmeticError if it fails to converge; build_consensus
    treats that as "skip this book".
    """
    values = _validated_implied(implied)
    with _solver_context():
        total = sum(values, ZERO)
        if total <= ONE:  # no overround (or underround): nothing to strip
            return devig_multiplicative(values)
        logs = [q.ln() for q in values]
        k = ONE
        for _ in range(_MAX_SOLVER_ITERS):
            terms = [(k * lg).exp() for lg in logs]
            excess = sum(terms, ZERO) - ONE
            slope = sum((t * lg for t, lg in zip(terms, logs)), ZERO)  # strictly negative
            k_next = k - excess / slope
            converged = abs(k_next - k) < _EPS
            k = k_next
            if converged:
                break
        else:
            raise ArithmeticError("devig_power did not converge")
        powered = [(k * lg).exp() for lg in logs]
        norm = sum(powered, ZERO)
        return [p / norm for p in powered]  # tiny renormalisation removes solver residue


def devig_shin(implied: Sequence[Decimal]) -> list[Decimal]:
    """
    Shin (1993): models an insider-trading fraction z and solves
        p_i = ( sqrt(z^2 + 4(1-z) q_i^2 / S) - z ) / (2(1-z)),   S = sum(q)
    for the z that makes sum(p_i) == 1. sum(p_i) is strictly decreasing in z (sqrt(S) > 1 at z = 0,
    sum(q^2)/S < 1 as z -> 1), so plain bisection on z is safe.
    """
    values = _validated_implied(implied)
    with _solver_context():
        total = sum(values, ZERO)
        if total <= ONE:
            return devig_multiplicative(values)

        def probs(z: Decimal) -> list[Decimal]:
            denom = 2 * (ONE - z)
            return [((z * z + 4 * (ONE - z) * q * q / total).sqrt() - z) / denom for q in values]

        lo, hi = ZERO, Decimal("0.999999")
        for _ in range(_MAX_SOLVER_ITERS):
            mid = (lo + hi) / 2
            if sum(probs(mid), ZERO) > 1:
                lo = mid
            else:
                hi = mid
            if hi - lo < _EPS:
                break
        result = probs((lo + hi) / 2)
        norm = sum(result, ZERO)
        return [p / norm for p in result]


def _resolve_devig_method(method: str | None) -> str:
    resolved = str(method or config.DEVIG_METHOD).strip().lower()
    if resolved not in _DEVIG_METHODS:
        raise ValueError(f"Unknown devig method: {method or config.DEVIG_METHOD}")
    return resolved


def devig(implied: Sequence[Decimal], method: str | None = None) -> list[Decimal]:
    resolved = _resolve_devig_method(method)
    if resolved == "power":
        return devig_power(implied)
    if resolved == "shin":
        return devig_shin(implied)
    return devig_multiplicative(implied)


# =============================================================================
# 2. Multi-book weighted consensus
# =============================================================================
@dataclass(frozen=True)
class Consensus:
    probs: dict[str, Decimal]  # team name -> consensus no-vig win probability (sums to 1)
    books_used: tuple[str, ...]
    total_weight: Decimal
    sharp_weight_share: Decimal  # fraction of total weight contributed by sharp books
    # Weight-averaged std-dev of book probabilities (disagreement). It is exactly 0 with ONE book,
    # which means "no information about disagreement", not "books agree": check len(books_used).
    dispersion: Decimal
    sharp_books_used: tuple[str, ...]
    # (book_key, that book's own devigged probability of team_a) - for journaling / CLV audits.
    book_probs: tuple[tuple[str, Decimal], ...] = ()


def _book_key(book_key) -> str:
    return str(book_key).strip().lower()


def book_weight(book_key: str) -> Decimal:
    return config.BOOK_WEIGHTS.get(_book_key(book_key), config.DEFAULT_BOOK_WEIGHT)


def build_consensus(
    book_prices: Iterable[tuple[str, Mapping[str, Decimal]]],
    team_names: tuple[str, str],
    method: str | None = None,
) -> Consensus | None:
    """
    book_prices: iterable of (book_key, {outcome_name: american_price}) for ONE market line.
    The two outcome names are arbitrary labels (TrueLine passes ("yes", "no"), already mapped to the
    Kalshi YES / NO sides by exact SelectionKey match). Each book is devigged on its own, then the
    books are combined with sharp-weighted averaging. Returns None if no usable book exists.

    A book is skipped when it: does not quote both outcomes; has a non-positive weight; repeats a
    book already used (first valid quote wins - the original double-counted duplicates); has odds
    that fail to parse; or quotes implied probabilities that sum below 1 (a crossed / mismatched
    pair, never a real two-way market) or above MAX_BOOK_OVERROUND (a stale or broken quote).
    Book keys are matched case-insensitively for weights and sharp status.
    """
    team_a, team_b = team_names
    if team_a == team_b:
        raise MathInputError("team_names must be two distinct outcome labels.")
    resolved = _resolve_devig_method(method)  # a typo here must not look like "no usable books"

    rows: list[tuple[str, str, Decimal, Decimal]] = []  # (raw_key, norm_key, weight, p_team_a)
    seen: set[str] = set()
    for raw_key, prices in book_prices:
        key = _book_key(raw_key)
        if key in seen or team_a not in prices or team_b not in prices:
            continue
        weight = book_weight(key)
        if weight <= 0:
            continue
        try:
            q_a = american_to_implied_prob(prices[team_a])
            q_b = american_to_implied_prob(prices[team_b])
            if not (ONE - _ROUNDING_TOLERANCE <= q_a + q_b <= MAX_BOOK_OVERROUND):
                continue
            p_a, _p_b = devig([q_a, q_b], resolved)
        except (ValueError, ArithmeticError):
            continue
        seen.add(key)
        rows.append((str(raw_key), key, weight, p_a))
    if not rows:
        return None

    total_weight = sum((w for _, _, w, _ in rows), ZERO)
    if len(rows) == 1:
        p_a_mean, variance = rows[0][3], ZERO
    else:
        p_a_mean = sum((w * p for _, _, w, p in rows), ZERO) / total_weight
        variance = sum((w * (p - p_a_mean) ** 2 for _, _, w, p in rows), ZERO) / total_weight
    sharp_rows = [(raw, w) for raw, key, w, _ in rows if key in config.SHARP_BOOKS]
    sharp_weight = sum((w for _, w in sharp_rows), ZERO)
    return Consensus(
        probs={team_a: p_a_mean, team_b: ONE - p_a_mean},
        books_used=tuple(raw for raw, _, _, _ in rows),
        total_weight=total_weight,
        sharp_weight_share=sharp_weight / total_weight,
        dispersion=variance.sqrt(),
        sharp_books_used=tuple(raw for raw, _ in sharp_rows),
        book_probs=tuple((raw, p) for raw, _, _, p in rows),
    )


# =============================================================================
# 3. Kalshi fee model
# =============================================================================
KNOWN_FEE_TYPES = frozenset(
    {"quadratic", "quadratic_with_maker_fees", "quadratic_with_combo_maker_fees"}
)


@dataclass(frozen=True)
class FeeSchedule:
    """
    Per-series fee parameters (the Kalshi series object exposes fee_type and fee_multiplier).
        quadratic                        -> taker 0.07*M, maker 0
        quadratic_with_maker_fees        -> taker 0.07*M, maker 0.0175*M
        quadratic_with_combo_maker_fees  -> taker 0.07*M, maker 0.035*M
        anything else (e.g. a flat fee table) -> NOT modelled; treated as quadratic taker, maker 0.
            `is_modelled` is False for these so callers can refuse or discount such series
            rather than trust a fee number that may be wrong.
    Rates come from config.py exactly as provided; they are not independently verified here.

    Construction normalises its inputs: fee_type is lower-cased and a missing one becomes
    config.FALLBACK_FEE_TYPE; a missing multiplier becomes config.FALLBACK_FEE_MULTIPLIER (the
    conservative fallbacks config.py documents); floats are converted to Decimal; a negative
    multiplier raises MathInputError.
    """

    fee_type: str = "quadratic"
    multiplier: Decimal = ONE

    def __post_init__(self) -> None:
        fee_type = str(self.fee_type).strip().lower() if self.fee_type else ""
        object.__setattr__(self, "fee_type", fee_type or config.FALLBACK_FEE_TYPE)
        multiplier = config.FALLBACK_FEE_MULTIPLIER if self.multiplier is None else to_decimal(self.multiplier)
        if multiplier < 0:
            raise MathInputError(f"Fee multiplier must be >= 0, got {multiplier}")
        object.__setattr__(self, "multiplier", multiplier)

    @property
    def is_modelled(self) -> bool:
        return self.fee_type in KNOWN_FEE_TYPES

    def rate(self, role: str) -> Decimal:
        if role == "taker":
            return config.TAKER_FEE_BASE_RATE * self.multiplier
        if role == "maker":
            if self.fee_type == "quadratic_with_maker_fees":
                return config.MAKER_FEE_BASE_RATE * self.multiplier
            if self.fee_type == "quadratic_with_combo_maker_fees":
                return config.COMBO_MAKER_FEE_BASE_RATE * self.multiplier
            return ZERO
        raise ValueError(f"role must be 'maker' or 'taker', got {role!r}")


def fee_total(price: Decimal, contracts: int, role: str, schedule: FeeSchedule) -> Decimal:
    """
    Exact order fee in dollars: ceil_to_cent(rate * C * P * (1 - P)); zero when rate is zero.
    price must be within [0, 1] (the original returned a NEGATIVE fee for price > 1).
    """
    price = _require_unit(price, "price")
    rate = schedule.rate(role)
    if rate == 0 or contracts <= 0:
        return ZERO
    return ceil_to_cent(rate * contracts * price * (ONE - price))


def fee_per_contract_continuous(price: Decimal, role: str, schedule: FeeSchedule) -> Decimal:
    """Unrounded per-contract fee, used for screening and Kelly before the size is known."""
    price = _require_unit(price, "price")
    return schedule.rate(role) * price * (ONE - price)


def fee_per_contract_exact(price: Decimal, contracts: int, role: str, schedule: FeeSchedule) -> Decimal:
    """Per-contract fee once the order size (and therefore cent rounding) is known."""
    if contracts <= 0:
        return ZERO
    return fee_total(price, contracts, role, schedule) / contracts


# =============================================================================
# 4. Edge, Kelly, sizing
# =============================================================================
def net_edge(fair_prob: Decimal, price: Decimal, fee_per_contract: Decimal) -> Decimal:
    """
    Estimated Net_Edge = Fair_Probability - (Contract_Price + Kalshi_Fee).
    It is only as good as fair_prob, which is an estimate; a positive number is not a guarantee.
    """
    return fair_prob - (price + fee_per_contract)


def net_edge_exact(fair_prob: Decimal, price: Decimal, contracts: int, role: str, schedule: FeeSchedule) -> Decimal:
    """Net edge per contract using the REAL cent-rounded fee for this order size (small orders pay more)."""
    if contracts <= 0:
        raise MathInputError("contracts must be positive for an exact edge.")
    fair = _require_unit(fair_prob, "fair_prob")
    price = _require_unit(price, "price")
    return net_edge(fair, price, fee_per_contract_exact(price, contracts, role, schedule))


def expected_value_dollars(fair_prob: Decimal, price: Decimal, contracts: int, role: str, schedule: FeeSchedule) -> Decimal:
    """Model-expected profit in dollars: contracts * fair_prob - (contracts * price + exact fee). An estimate, not a promise."""
    if contracts <= 0:
        return ZERO
    fair = _require_unit(fair_prob, "fair_prob")
    price = _require_unit(price, "price")
    return contracts * fair - (contracts * price + fee_total(price, contracts, role, schedule))


def kelly_full_fraction(fair_prob: Decimal, cost_per_contract: Decimal) -> Decimal:
    """
    Full-Kelly bankroll fraction for a $1-payout binary contract bought at all-in cost c:
        f* = (p - c) / (1 - c)      (0 when there is no edge)
    fair_prob outside [0, 1] raises MathInputError. Full Kelly assumes fair_prob is exactly right;
    with an estimated probability it over-bets, which is why size_order applies a fractional Kelly.
    """
    fair = _require_unit(fair_prob, "fair_prob")
    cost = to_decimal(cost_per_contract)
    if cost <= 0 or cost >= ONE:
        return ZERO
    fraction = (fair - cost) / (ONE - cost)
    return fraction if fraction > 0 else ZERO


def compute_exposure_room(equity: Decimal, committed: Decimal) -> Decimal:
    """Room left under MAX_TOTAL_EXPOSURE_FRACTION: max(fraction * equity - committed, 0)."""
    room = config.MAX_TOTAL_EXPOSURE_FRACTION * to_decimal(equity) - to_decimal(committed)
    return room if room > ZERO else ZERO


@dataclass(frozen=True)
class SizingResult:
    contracts: int
    total_cost: Decimal  # contracts * price + exact fee (= max loss on the bet)
    fee: Decimal
    kelly_full: Decimal
    kelly_applied: Decimal
    budget: Decimal
    binding_cap: str  # which limit set the budget (or why the size is zero)
    # Added (defaulted, so existing positional construction keeps working):
    net_edge_exact: Decimal = ZERO  # fair_prob - total_cost / contracts (0 when contracts == 0)
    expected_value: Decimal = ZERO  # model-expected $ profit; an estimate, not a promise


def _zero_sizing(reason: str, kelly_full: Decimal = ZERO, kelly_applied: Decimal = ZERO, budget: Decimal = ZERO) -> SizingResult:
    return SizingResult(
        contracts=0, total_cost=ZERO, fee=ZERO, kelly_full=kelly_full, kelly_applied=kelly_applied,
        budget=budget, binding_cap=reason,
    )


def _max_affordable_contracts(price: Decimal, role: str, schedule: FeeSchedule, budget: Decimal, upper: int) -> int:
    """
    Largest n in [0, upper] with price*n + fee_total(n) <= budget. The all-in cost is non-decreasing in
    n (strictly increasing price part + a ceil of an increasing fee), so a binary search is exact.
    """
    lo, hi = 0, max(upper, 0)
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if price * mid + fee_total(price, mid, role, schedule) <= budget:
            lo = mid
        else:
            hi = mid - 1
    return lo


def size_order(
    *,
    fair_prob: Decimal,
    price: Decimal,
    role: str,
    schedule: FeeSchedule,
    equity: Decimal,
    cash_available: Decimal,
    exposure_room: Decimal,
) -> SizingResult:
    """
    Quarter-Kelly stake, then clamp by every hard cap. The budget is a max *loss*
    (price + fee, all-in). Contracts are the largest count whose exact fee-inclusive cost never
    exceeds the budget.

    Fails closed (zero contracts, explanatory binding_cap) for: price outside (0, 1) or fair_prob
    outside [0, 1] ("invalid_input"), and for a size whose EXACT cent-rounded edge is not positive
    ("negative_exact_edge"). Sizing never implies the bet is profitable; fair_prob is an estimate.
    """
    price = to_decimal(price)
    fair_prob = to_decimal(fair_prob)
    equity = to_decimal(equity)
    cash_available = to_decimal(cash_available)
    exposure_room = to_decimal(exposure_room)
    if not (ZERO < price < ONE) or not (ZERO <= fair_prob <= ONE):
        return _zero_sizing("invalid_input")

    unit_cost = price + fee_per_contract_continuous(price, role, schedule)
    k_full = kelly_full_fraction(fair_prob, unit_cost)
    k_applied = k_full * config.KELLY_FRACTION

    caps = {
        "kelly": k_applied * equity,
        "max_bet_fraction": config.MAX_BET_FRACTION * equity,
        "max_bet_dollars": config.MAX_BET_DOLLARS,
        "cash": cash_available,
        "exposure_room": exposure_room,
    }
    binding_cap = min(caps, key=lambda name: caps[name])
    budget = max(caps[binding_cap], ZERO)

    upper = int((budget / price).to_integral_value(rounding=ROUND_FLOOR))
    upper = min(upper, config.MAX_CONTRACTS_PER_ORDER)
    contracts = _max_affordable_contracts(price, role, schedule, budget, upper)
    if contracts <= 0:
        return SizingResult(
            contracts=0, total_cost=ZERO, fee=ZERO, kelly_full=k_full, kelly_applied=k_applied,
            budget=budget, binding_cap=binding_cap,
        )

    fee = fee_total(price, contracts, role, schedule)
    total_cost = price * contracts + fee
    expected_value = contracts * fair_prob - total_cost
    if expected_value <= ZERO:  # cent rounding of the fee ate the whole edge at this size
        return _zero_sizing("negative_exact_edge", k_full, k_applied, budget)
    return SizingResult(
        contracts=contracts,
        total_cost=total_cost,
        fee=fee,
        kelly_full=k_full,
        kelly_applied=k_applied,
        budget=budget,
        binding_cap=binding_cap,
        net_edge_exact=fair_prob - total_cost / contracts,
        expected_value=expected_value,
    )


# =============================================================================
# 5. Two-sided pricing and settlement
# =============================================================================
def _norm_side(side) -> str:
    normalised = str(side).strip().lower()
    if normalised not in ("yes", "no"):
        raise MathInputError(f"side must be 'yes' or 'no', got {side!r}")
    return normalised


def price_sides(
    fair_yes: Decimal, yes_bid: Decimal, no_bid: Decimal, schedule: FeeSchedule
) -> list[dict]:
    """
    Price both sides of one Kalshi market from its best bids (asks are 1 - opposite bid).
    For each side: the resting maker price (best bid + improvement, never crossing the ask) with its
    fee-adjusted maker edge, and the taker edge for lifting the ask immediately.

    Inputs must be in [0, 1]; a crossed book (yes_bid + no_bid > 1) raises MathInputError because
    its prices and edges are meaningless. Extra keys vs the original: "spread" (ask - bid) and
    "maker_viable" (False when ask - tick is below one tick, i.e. no legal non-crossing resting price
    exists; maker_price is then clamped to the minimum tick and must NOT be posted).

    Caveat: maker_edge assumes the order fills at maker_price. Resting orders tend to fill when the
    market moves against them (adverse selection), so a maker edge overstates realised edge by an
    amount this module cannot estimate without fill data.
    """
    fair_yes = _require_unit(fair_yes, "fair_yes")
    yes_bid = _require_unit(yes_bid, "yes_bid")
    no_bid = _require_unit(no_bid, "no_bid")
    if yes_bid + no_bid > ONE:
        raise MathInputError(f"Crossed book: yes_bid {yes_bid} + no_bid {no_bid} > 1")
    out: list[dict] = []
    for side, bid, opposite_bid in (("yes", yes_bid, no_bid), ("no", no_bid, yes_bid)):
        fair = fair_yes if side == "yes" else ONE - fair_yes
        ask = ONE - opposite_bid
        maker_price = min(bid + config.MAKER_PRICE_IMPROVEMENT, ask - config.TICK)
        maker_price = min(max(maker_price, config.TICK), ONE - config.TICK)
        maker_edge = net_edge(fair, maker_price, fee_per_contract_continuous(maker_price, "maker", schedule))
        taker_edge = net_edge(fair, ask, fee_per_contract_continuous(ask, "taker", schedule))
        out.append({"side": side, "fair": fair, "bid": bid, "ask": ask, "maker_price": maker_price,
                    "maker_edge": maker_edge, "taker_edge": taker_edge,
                    "spread": ask - bid, "maker_viable": (ask - config.TICK) >= config.TICK})
    return out


def is_final_result(result) -> bool:
    """True only for a binary settlement ("yes" / "no"). Unsettled ("") , voided or scalar results are not final."""
    return str(result).strip().lower() in ("yes", "no")


def settle_payout(side: str, result: str, filled) -> Decimal:
    """
    Cash returned when a market settles: $1 per filled contract on the winning side, else 0.
    Call this only after is_final_result(result): an unsettled / voided market returns 0 here, which
    would be booked as a total loss. side / result are matched case-insensitively; a negative fill raises.
    """
    side = _norm_side(side)
    count = to_decimal(filled)
    if count < 0:
        raise MathInputError(f"filled must be >= 0, got {count}")
    return count if str(result).strip().lower() == side else ZERO


def settled_pnl(side: str, result: str, filled, cost: Decimal) -> Decimal:
    """Realised P&L of one settled position: payout minus all-in cost (price * contracts + fees paid)."""
    return settle_payout(side, result, filled) - to_decimal(cost)


# =============================================================================
# 6. Calibration metrics
# =============================================================================
def _as_outcome(value) -> int:
    """Accept True/False, 1/0, "1"/"0", Decimal 1/0 -> int 1 or 0; anything else raises."""
    if isinstance(value, bool):
        return int(value)
    number = to_decimal(value)
    if number == ZERO:
        return 0
    if number == ONE:
        return 1
    raise MathInputError(f"Outcome must be 0 or 1, got {value!r}")


def _paired(probs: Iterable, outcomes: Iterable) -> tuple[list[Decimal], list[int]]:
    p_list = [_require_unit(p, "probability") for p in probs]
    o_list = [_as_outcome(o) for o in outcomes]
    if len(p_list) != len(o_list):
        raise MathInputError(f"probs ({len(p_list)}) and outcomes ({len(o_list)}) differ in length")
    return p_list, o_list


def _mean(values: Sequence[Decimal]) -> Decimal:
    return sum(values, ZERO) / len(values)


def _sample_stdev(values: Sequence[Decimal]) -> Decimal | None:
    """Sample (n - 1) standard deviation; None when fewer than two values."""
    if len(values) < 2:
        return None
    mean = _mean(values)
    return _sqrt(sum(((v - mean) ** 2 for v in values), ZERO) / (len(values) - 1))


def _median(values: Sequence[Decimal]) -> Decimal:
    ordered = sorted(values)
    mid = len(ordered) // 2
    return ordered[mid] if len(ordered) % 2 else (ordered[mid - 1] + ordered[mid]) / 2


def brier_score(probs: Iterable, outcomes: Iterable) -> Decimal | None:
    """Mean squared error of probabilities vs 0/1 outcomes (lower is better; 0.25 = always saying 50%). None if empty."""
    p_list, o_list = _paired(probs, outcomes)
    if not p_list:
        return None
    return sum(((p - o) ** 2 for p, o in zip(p_list, o_list)), ZERO) / len(p_list)


def log_loss(probs: Iterable, outcomes: Iterable, eps: Decimal = Decimal("1e-15")) -> Decimal | None:
    """
    Mean negative log-likelihood, -mean[o*ln(p) + (1-o)*ln(1-p)] (lower is better; ln 2 = 0.693 for
    always saying 50%). Probabilities are clipped to [eps, 1-eps] so a confident miss is large but
    finite. None if empty.
    """
    p_list, o_list = _paired(probs, outcomes)
    eps = to_decimal(eps)
    if not (ZERO < eps < Decimal("0.5")):
        raise MathInputError("eps must be inside (0, 0.5)")
    if not p_list:
        return None
    total = ZERO
    for p, o in zip(p_list, o_list):
        clipped = min(max(p, eps), ONE - eps)
        total += _ln(clipped if o == 1 else ONE - clipped)
    return -total / len(p_list)


def brier_skill_score(probs: Iterable, outcomes: Iterable, reference_probs: Iterable | None = None) -> Decimal | None:
    """
    1 - Brier(model) / Brier(reference). Positive = the model beat the reference.
    With reference_probs=None the reference is the constant in-sample base rate (a weak yardstick
    that is slightly flattering to the reference; pass e.g. Kalshi's own implied prices to ask the
    harder question "did we beat the market?"). None if empty or the reference Brier is 0.
    """
    p_list, o_list = _paired(probs, outcomes)
    if not p_list:
        return None
    model = brier_score(p_list, o_list)
    if reference_probs is None:
        base_rate = Decimal(sum(o_list)) / len(o_list)
        reference = [base_rate] * len(o_list)
    else:
        reference = list(reference_probs)
    ref_score = brier_score(reference, o_list)
    if model is None or ref_score is None or ref_score == 0:
        return None
    return ONE - model / ref_score


def wilson_interval(successes: int, trials: int, z: Decimal = Z_95) -> tuple[Decimal, Decimal] | None:
    """Wilson score interval for a win rate (far better than the normal interval at small n). None if trials == 0."""
    if trials < 0 or successes < 0 or successes > trials:
        raise MathInputError(f"Need 0 <= successes <= trials, got {successes}/{trials}")
    z = to_decimal(z)
    if z <= 0:
        raise MathInputError("z must be positive")
    if trials == 0:
        return None
    n = Decimal(trials)
    p_hat = Decimal(successes) / n
    z2 = z * z
    denom = ONE + z2 / n
    centre = (p_hat + z2 / (2 * n)) / denom
    half = z * _sqrt(p_hat * (ONE - p_hat) / n + z2 / (4 * n * n)) / denom
    return max(centre - half, ZERO), min(centre + half, ONE)


def bucket_edges(n_bins: int = 10) -> list[Decimal]:
    """Equal-width edges 0, 1/n, ..., 1 (n_bins + 1 values)."""
    if n_bins < 1:
        raise MathInputError("n_bins must be >= 1")
    return [Decimal(i) / Decimal(n_bins) for i in range(n_bins + 1)]


def _bucket_index(value: Decimal, edges: Sequence[Decimal]) -> int:
    """Bucket i covers [edges[i], edges[i+1]); the last bucket also includes its upper edge."""
    if value < edges[0] or value > edges[-1]:
        raise MathInputError(f"{value} is outside the bucket range [{edges[0]}, {edges[-1]}]")
    return min(bisect_right(edges, value) - 1, len(edges) - 2)


def _checked_edges(edges: Sequence[Decimal] | None, n_bins: int) -> list[Decimal]:
    resolved = bucket_edges(n_bins) if edges is None else [to_decimal(e) for e in edges]
    if len(resolved) < 2 or any(b <= a for a, b in zip(resolved, resolved[1:])):
        raise MathInputError("bucket edges must be at least two strictly increasing values")
    return resolved


@dataclass(frozen=True)
class CalibrationBucket:
    lower: Decimal
    upper: Decimal
    count: int
    wins: int
    mean_predicted: Decimal
    observed_rate: Decimal
    ci_low: Decimal  # Wilson interval of observed_rate
    ci_high: Decimal

    @property
    def gap(self) -> Decimal:
        """observed - predicted: negative means the model was over-confident in this bucket."""
        return self.observed_rate - self.mean_predicted


def calibration_buckets(
    probs: Iterable,
    outcomes: Iterable,
    n_bins: int = 10,
    edges: Sequence[Decimal] | None = None,
    z: Decimal = Z_95,
) -> list[CalibrationBucket]:
    """
    Reliability table: group predictions by probability and compare the mean prediction with the
    observed win rate. Only buckets that contain data are returned (an empty input gives []).
    With few bets per bucket the Wilson interval is wide - read the interval, not just the gap.
    """
    p_list, o_list = _paired(probs, outcomes)
    resolved = _checked_edges(edges, n_bins)
    groups: dict[int, list] = {}
    for p, o in zip(p_list, o_list):
        group = groups.setdefault(_bucket_index(p, resolved), [0, 0, ZERO])
        group[0] += 1
        group[1] += o
        group[2] += p
    buckets: list[CalibrationBucket] = []
    for index in sorted(groups):
        count, wins, sum_p = groups[index]
        interval = wilson_interval(wins, count, z)
        assert interval is not None  # count >= 1 here
        buckets.append(CalibrationBucket(
            lower=resolved[index], upper=resolved[index + 1], count=count, wins=wins,
            mean_predicted=sum_p / count, observed_rate=Decimal(wins) / count,
            ci_low=interval[0], ci_high=interval[1],
        ))
    return buckets


def expected_calibration_error(
    probs: Iterable, outcomes: Iterable, n_bins: int = 10, edges: Sequence[Decimal] | None = None
) -> Decimal | None:
    """Count-weighted mean |observed - predicted| across the buckets (0 = perfectly calibrated). None if empty."""
    buckets = calibration_buckets(probs, outcomes, n_bins, edges)
    total = sum(b.count for b in buckets)
    if total == 0:
        return None
    return sum((b.count * abs(b.gap) for b in buckets), ZERO) / total


@dataclass(frozen=True)
class BucketPerformance:
    lower: Decimal
    upper: Decimal
    count: int
    wins: int
    total_cost: Decimal
    total_pnl: Decimal
    roi: Decimal | None  # total_pnl / total_cost, None when nothing was risked


def performance_by_bucket(
    values: Iterable, pnls: Iterable, costs: Iterable, edges: Sequence[Decimal]
) -> list[BucketPerformance]:
    """
    Group settled bets by a pre-trade value (typically the estimated net edge at entry) and report
    realised ROI per bucket. Tests the claim "bigger estimated edge -> bigger realised return".
    Only buckets that contain data are returned.
    """
    v_list = [to_decimal(v) for v in values]
    pnl_list = [to_decimal(p) for p in pnls]
    cost_list = [to_decimal(c) for c in costs]
    if not (len(v_list) == len(pnl_list) == len(cost_list)):
        raise MathInputError("values, pnls and costs must have the same length")
    resolved = _checked_edges(edges, 1)
    groups: dict[int, list] = {}
    for v, pnl, cost in zip(v_list, pnl_list, cost_list):
        group = groups.setdefault(_bucket_index(v, resolved), [0, 0, ZERO, ZERO])
        group[0] += 1
        group[1] += 1 if pnl > 0 else 0
        group[2] += cost
        group[3] += pnl
    return [
        BucketPerformance(
            lower=resolved[i], upper=resolved[i + 1], count=g[0], wins=g[1], total_cost=g[2],
            total_pnl=g[3], roi=(g[3] / g[2]) if g[2] > 0 else None,
        )
        for i, g in sorted(groups.items())
    ]


# =============================================================================
# 7. CLV and price movement
#
# CLV (closing line value) asks: after we paid `entry`, did the market's no-vig closing probability
# end up higher? Consistently positive CLV is evidence the entry prices beat the market's final
# opinion; it is not proof of profit, and the closing probability is itself an estimate.
# Use the raw contract price as `entry` for the standard market-beat CLV, or the all-in cost
# (price + fee per contract) for a fee-adjusted version. Always pass the closing probability OF THE
# SIDE YOU BOUGHT: use side_probability("no", close_yes) for a NO position.
# =============================================================================
def side_probability(side: str, yes_probability: Decimal) -> Decimal:
    """Probability of the given side when `yes_probability` is the YES probability."""
    yes = _require_unit(yes_probability, "yes_probability")
    return yes if _norm_side(side) == "yes" else ONE - yes


def price_movement(start_yes_prob: Decimal, end_yes_prob: Decimal, side: str = "yes") -> Decimal:
    """
    Signed probability-point move IN FAVOUR of `side` between two YES-probability observations.
    Positive = the side became more likely (a YES price rise is a NO price fall).
    """
    return side_probability(side, end_yes_prob) - side_probability(side, start_yes_prob)


def clv_points(entry: Decimal, close_prob: Decimal) -> Decimal:
    """close_prob - entry, in probability points (0.02 = +2 points). Positive = entry beat the close."""
    return _require_unit(close_prob, "close_prob") - _require_unit(entry, "entry")


def clv_relative(entry: Decimal, close_prob: Decimal) -> Decimal | None:
    """close_prob / entry - 1. None when entry is 0."""
    entry = _require_unit(entry, "entry")
    close = _require_unit(close_prob, "close_prob")
    return None if entry == 0 else close / entry - ONE


def clv_log_odds(entry: Decimal, close_prob: Decimal) -> Decimal | None:
    """logit(close_prob) - logit(entry): CLV on the log-odds scale, which treats longshots and favourites even-handedly. None unless both are strictly inside (0, 1)."""
    entry = _require_unit(entry, "entry")
    close = _require_unit(close_prob, "close_prob")
    if not (ZERO < entry < ONE and ZERO < close < ONE):
        return None
    return _ln(close / (ONE - close)) - _ln(entry / (ONE - entry))


def beat_close(entry: Decimal, close_prob: Decimal) -> bool:
    """True when the closing probability is strictly above what we paid."""
    return clv_points(entry, close_prob) > ZERO


def last_observation_at_or_before(observations: Iterable[tuple[T, Decimal]], cutoff: T) -> Decimal | None:
    """
    From (timestamp, value) pairs return the value with the latest timestamp <= cutoff (later
    pair wins a timestamp tie), or None. The caller supplies the cutoff (e.g. tip-off), so this
    stays clock-free. Timestamps must be mutually comparable (all tz-aware or all naive).
    """
    best_time = None
    best_value: Decimal | None = None
    for stamp, value in observations:
        if stamp <= cutoff and (best_time is None or stamp >= best_time):
            best_time, best_value = stamp, to_decimal(value)
    return best_value


@dataclass(frozen=True)
class CLVSummary:
    n: int
    mean_points: Decimal
    median_points: Decimal
    stdev_points: Decimal | None
    stderr_points: Decimal | None
    mean_ci_low: Decimal | None  # normal-approximation interval of the mean
    mean_ci_high: Decimal | None
    n_beat_close: int
    beat_close_rate: Decimal
    note: str


def summarize_clv(entries: Iterable, close_probs: Iterable, z: Decimal = Z_95) -> CLVSummary | None:
    """Aggregate per-bet CLV (in probability points). None if there are no bets."""
    entry_list = [_require_unit(e, "entry") for e in entries]
    close_list = [_require_unit(c, "close_prob") for c in close_probs]
    if len(entry_list) != len(close_list):
        raise MathInputError("entries and close_probs must have the same length")
    if not entry_list:
        return None
    z = to_decimal(z)
    points = [c - e for e, c in zip(entry_list, close_list)]
    n = len(points)
    mean = _mean(points)
    stdev = _sample_stdev(points)
    stderr = stdev / _sqrt(Decimal(n)) if stdev is not None else None
    beats = sum(1 for p in points if p > ZERO)
    note = (
        f"Only {n} bets: CLV this noisy says little about skill."
        if n < MIN_SAMPLE_FOR_INFERENCE
        else "CLV is evidence about price quality, not a guarantee of profit; the closing probability is itself an estimate."
    )
    return CLVSummary(
        n=n, mean_points=mean, median_points=_median(points), stdev_points=stdev, stderr_points=stderr,
        mean_ci_low=None if stderr is None else mean - z * stderr,
        mean_ci_high=None if stderr is None else mean + z * stderr,
        n_beat_close=beats, beat_close_rate=Decimal(beats) / n, note=note,
    )


# =============================================================================
# 8. Performance, drawdown, expected-vs-realised
# =============================================================================
def equity_curve(starting_equity: Decimal, pnls: Iterable) -> list[Decimal]:
    """[start, start + p1, start + p1 + p2, ...] (length n + 1)."""
    level = to_decimal(starting_equity)
    curve = [level]
    for pnl in pnls:
        level += to_decimal(pnl)
        curve.append(level)
    return curve


@dataclass(frozen=True)
class DrawdownResult:
    max_drawdown: Decimal  # largest peak-to-trough fall in dollars
    peak_index: int  # index of the peak that preceded that fall
    trough_index: int
    max_drawdown_fraction: Decimal | None  # largest (peak - value) / peak; None if the peak was never positive
    current_drawdown: Decimal  # running peak minus the last value
    current_drawdown_fraction: Decimal | None
    peak_equity: Decimal  # highest value seen


def max_drawdown(curve: Iterable) -> DrawdownResult | None:
    """
    Peak-to-trough analysis of an equity curve. Note the dollar and fractional maxima can occur at
    different times, so max_drawdown_fraction is tracked independently. None for an empty curve.
    """
    values = [to_decimal(v) for v in curve]
    if not values:
        return None
    peak, peak_index = values[0], 0
    worst_abs, worst_peak_index, worst_trough_index = ZERO, 0, 0
    worst_fraction: Decimal | None = None
    for index, value in enumerate(values):
        if value > peak:
            peak, peak_index = value, index
        fall = peak - value
        if fall > worst_abs:
            worst_abs, worst_peak_index, worst_trough_index = fall, peak_index, index
        if peak > 0:
            fraction = fall / peak
            if worst_fraction is None or fraction > worst_fraction:
                worst_fraction = fraction
    current = peak - values[-1]
    return DrawdownResult(
        max_drawdown=worst_abs, peak_index=worst_peak_index, trough_index=worst_trough_index,
        max_drawdown_fraction=worst_fraction, current_drawdown=current,
        current_drawdown_fraction=(current / peak) if peak > 0 else None, peak_equity=peak,
    )


def drawdown_fraction(reference_equity: Decimal, current_equity: Decimal) -> Decimal | None:
    """(reference - current) / reference, floored at 0 (a gain is not a negative drawdown). None if reference <= 0."""
    reference = to_decimal(reference_equity)
    if reference <= 0:
        return None
    fraction = (reference - to_decimal(current_equity)) / reference
    return fraction if fraction > ZERO else ZERO


def daily_drawdown_breached(start_of_day_equity: Decimal, current_equity: Decimal, limit: Decimal | None = None) -> bool:
    """
    True when the day's fall has reached `limit` (default config.MAX_DAILY_DRAWDOWN) of the
    start-of-day equity. Fails closed: a start-of-day equity <= 0 counts as breached.
    """
    allowed = config.MAX_DAILY_DRAWDOWN if limit is None else to_decimal(limit)
    fraction = drawdown_fraction(start_of_day_equity, current_equity)
    return True if fraction is None else fraction >= allowed


def longest_losing_streak(pnls: Iterable) -> int:
    """Longest run of consecutive bets with pnl < 0 (any pnl >= 0 ends the run)."""
    longest = run = 0
    for pnl in pnls:
        if to_decimal(pnl) < 0:
            run += 1
            longest = max(longest, run)
        else:
            run = 0
    return longest


@dataclass(frozen=True)
class PerformanceSummary:
    n_trades: int
    n_wins: int
    n_losses: int
    n_pushes: int  # pnl == 0 (voids / refunds); counted in n_trades and in the win-rate denominator
    win_rate: Decimal
    win_rate_ci_low: Decimal  # Wilson interval
    win_rate_ci_high: Decimal
    total_pnl: Decimal
    total_cost: Decimal | None  # sum of costs at risk, when costs were supplied
    roi: Decimal | None  # total_pnl / total_cost
    mean_pnl: Decimal
    stdev_pnl: Decimal | None
    stderr_pnl: Decimal | None
    mean_pnl_ci_low: Decimal | None  # normal approximation; assumes independent bets
    mean_pnl_ci_high: Decimal | None
    avg_win: Decimal | None
    avg_loss: Decimal | None  # negative number
    profit_factor: Decimal | None  # gross wins / gross losses; None when there are no losses
    best_trade: Decimal
    worst_trade: Decimal
    longest_losing_streak: int
    max_drawdown: Decimal
    max_drawdown_fraction: Decimal | None  # only when starting_equity was supplied
    starting_equity: Decimal | None
    ending_equity: Decimal | None
    sample_note: str


def summarize_performance(
    pnls: Iterable,
    costs: Iterable | None = None,
    starting_equity: Decimal | None = None,
    z: Decimal = Z_95,
) -> PerformanceSummary | None:
    """
    Honest summary of SETTLED bets only (exclude open positions; mark-to-market belongs elsewhere).
    pnls are net dollars per bet in settlement order (payout minus all-in cost). costs (optional)
    are the all-in dollars risked per bet. Returns None when there are no bets.

    Intervals assume independent bets; same-game bets are correlated, so real uncertainty is wider.
    `sample_note` always says so, and warns loudly when n < MIN_SAMPLE_FOR_INFERENCE.
    """
    pnl_list = [to_decimal(p) for p in pnls]
    if not pnl_list:
        return None
    z = to_decimal(z)
    n = len(pnl_list)
    cost_list: list[Decimal] | None = None
    if costs is not None:
        cost_list = [to_decimal(c) for c in costs]
        if len(cost_list) != n:
            raise MathInputError("costs and pnls must have the same length")
        if any(c < 0 for c in cost_list):
            raise MathInputError("costs must be >= 0")

    wins = [p for p in pnl_list if p > 0]
    losses = [p for p in pnl_list if p < 0]
    total_pnl = sum(pnl_list, ZERO)
    total_cost = None if cost_list is None else sum(cost_list, ZERO)
    mean = total_pnl / n
    stdev = _sample_stdev(pnl_list)
    stderr = stdev / _sqrt(Decimal(n)) if stdev is not None else None
    interval = wilson_interval(len(wins), n, z)
    assert interval is not None  # n >= 1
    gross_wins = sum(wins, ZERO)
    gross_losses = -sum(losses, ZERO)

    curve = equity_curve(starting_equity if starting_equity is not None else ZERO, pnl_list)
    drawdown = max_drawdown(curve)
    assert drawdown is not None
    if n < MIN_SAMPLE_FOR_INFERENCE:
        note = (f"Only {n} settled bets: results are dominated by variance and say almost nothing "
                "about edge or skill. Past results do not guarantee future profit.")
    else:
        note = (f"{n} settled bets. Intervals assume independent bets; same-game bets are correlated, "
                "so true uncertainty is wider. Past results do not guarantee future profit.")
    return PerformanceSummary(
        n_trades=n, n_wins=len(wins), n_losses=len(losses), n_pushes=n - len(wins) - len(losses),
        win_rate=Decimal(len(wins)) / n, win_rate_ci_low=interval[0], win_rate_ci_high=interval[1],
        total_pnl=total_pnl, total_cost=total_cost,
        roi=(total_pnl / total_cost) if total_cost is not None and total_cost > 0 else None,
        mean_pnl=mean, stdev_pnl=stdev, stderr_pnl=stderr,
        mean_pnl_ci_low=None if stderr is None else mean - z * stderr,
        mean_pnl_ci_high=None if stderr is None else mean + z * stderr,
        avg_win=(gross_wins / len(wins)) if wins else None,
        avg_loss=(sum(losses, ZERO) / len(losses)) if losses else None,
        profit_factor=(gross_wins / gross_losses) if gross_losses > 0 else None,
        best_trade=max(pnl_list), worst_trade=min(pnl_list),
        longest_losing_streak=longest_losing_streak(pnl_list),
        max_drawdown=drawdown.max_drawdown,
        max_drawdown_fraction=drawdown.max_drawdown_fraction if starting_equity is not None else None,
        starting_equity=None if starting_equity is None else to_decimal(starting_equity),
        ending_equity=None if starting_equity is None else curve[-1],
        sample_note=note,
    )


@dataclass(frozen=True)
class ExpectedVsRealized:
    n: int
    expected_pnl: Decimal  # what the model's fair probabilities predicted
    realized_pnl: Decimal
    shortfall: Decimal  # realized - expected (negative = did worse than the model said)
    stdev_pnl: Decimal  # model-implied standard deviation of total P&L (independent bets)
    z_score: Decimal | None  # shortfall / stdev_pnl; None when stdev is 0


def expected_vs_realized(
    fair_probs: Iterable, contracts: Iterable, costs: Iterable, payouts: Iterable
) -> ExpectedVsRealized | None:
    """
    Did results match what the model claimed? Per settled bet i with n_i contracts at fair
    probability p_i, all-in cost c_i and payout x_i ($ returned):
        expected = n_i * p_i - c_i,   realized = x_i - c_i,   variance = n_i^2 * p_i * (1 - p_i)
    A z-score far below 0 over many bets says the fair probabilities (and so the edges) were
    overstated. It treats bets as independent and takes fair_probs as ground truth, so it is a
    consistency check, not a proof either way. None if there are no bets.
    """
    p_list = [_require_unit(p, "fair_prob") for p in fair_probs]
    n_list = [to_decimal(n) for n in contracts]
    c_list = [to_decimal(c) for c in costs]
    x_list = [to_decimal(x) for x in payouts]
    if not (len(p_list) == len(n_list) == len(c_list) == len(x_list)):
        raise MathInputError("fair_probs, contracts, costs and payouts must have the same length")
    if not p_list:
        return None
    if any(n < 0 for n in n_list) or any(c < 0 for c in c_list) or any(x < 0 for x in x_list):
        raise MathInputError("contracts, costs and payouts must be >= 0")
    expected = sum((n * p - c for p, n, c in zip(p_list, n_list, c_list)), ZERO)
    realized = sum((x - c for x, c in zip(x_list, c_list)), ZERO)
    variance = sum((n * n * p * (ONE - p) for p, n in zip(p_list, n_list)), ZERO)
    stdev = _sqrt(variance)
    shortfall = realized - expected
    return ExpectedVsRealized(
        n=len(p_list), expected_pnl=expected, realized_pnl=realized, shortfall=shortfall,
        stdev_pnl=stdev, z_score=None if stdev == 0 else shortfall / stdev,
    )
