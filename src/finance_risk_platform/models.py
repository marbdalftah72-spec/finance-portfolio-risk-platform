"""Core domain models: assets, positions, portfolios, transactions."""
from __future__ import annotations

from dataclasses import dataclass, field, asdict
from datetime import date
from typing import Any

from .errors import ValidationError
from .validation import (require_finite, require_non_negative, require_positive,
                         validate_currency, validate_non_empty_text, validate_ticker)

ASSET_CLASSES = ("equity", "bond", "cash", "commodity", "real_estate",
                 "crypto", "fund", "other")


@dataclass(frozen=True)
class Asset:
    ticker: str
    name: str
    asset_class: str = "equity"
    sector: str = "unknown"
    currency: str = "USD"

    def __post_init__(self) -> None:
        object.__setattr__(self, "ticker", validate_ticker(self.ticker))
        object.__setattr__(self, "name", validate_non_empty_text(self.name, "name"))
        cls = str(self.asset_class).strip().lower()
        if cls not in ASSET_CLASSES:
            raise ValidationError(
                f"asset_class must be one of {ASSET_CLASSES}, got {cls!r}")
        object.__setattr__(self, "asset_class", cls)
        object.__setattr__(self, "sector",
                           validate_non_empty_text(str(self.sector), "sector"))
        object.__setattr__(self, "currency", validate_currency(self.currency))

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Asset":
        return cls(**{k: data[k] for k in
                      ("ticker", "name", "asset_class", "sector", "currency")
                      if k in data})


@dataclass(frozen=True)
class Position:
    asset: Asset
    quantity: float
    average_cost: float
    current_price: float

    def __post_init__(self) -> None:
        if not isinstance(self.asset, Asset):
            raise ValidationError("asset must be an Asset instance")
        object.__setattr__(self, "quantity", require_finite(self.quantity, "quantity"))
        object.__setattr__(self, "average_cost",
                           require_non_negative(self.average_cost, "average_cost"))
        object.__setattr__(self, "current_price",
                           require_positive(self.current_price, "current_price"))

    @property
    def ticker(self) -> str:
        return self.asset.ticker

    @property
    def market_value(self) -> float:
        return self.quantity * self.current_price

    @property
    def cost_basis(self) -> float:
        return self.quantity * self.average_cost

    @property
    def unrealized_pnl(self) -> float:
        return self.market_value - self.cost_basis

    @property
    def unrealized_pnl_pct(self) -> float:
        if self.cost_basis == 0:
            return 0.0
        return self.unrealized_pnl / abs(self.cost_basis)

    @property
    def is_long(self) -> bool:
        return self.quantity > 0

    @property
    def is_short(self) -> bool:
        return self.quantity < 0

    def with_price(self, price: float) -> "Position":
        return Position(self.asset, self.quantity, self.average_cost, price)

    def to_dict(self) -> dict[str, Any]:
        return {"asset": self.asset.to_dict(), "quantity": self.quantity,
                "average_cost": self.average_cost,
                "current_price": self.current_price}

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Position":
        return cls(Asset.from_dict(data["asset"]), float(data["quantity"]),
                   float(data["average_cost"]), float(data["current_price"]))


@dataclass(frozen=True)
class Transaction:
    ticker: str
    side: str  # "buy" or "sell"
    quantity: float
    price: float
    on: date = field(default_factory=date.today)
    fees: float = 0.0

    def __post_init__(self) -> None:
        object.__setattr__(self, "ticker", validate_ticker(self.ticker))
        side = str(self.side).strip().lower()
        if side not in ("buy", "sell"):
            raise ValidationError(f"side must be 'buy' or 'sell', got {side!r}")
        object.__setattr__(self, "side", side)
        object.__setattr__(self, "quantity", require_positive(self.quantity, "quantity"))
        object.__setattr__(self, "price", require_positive(self.price, "price"))
        object.__setattr__(self, "fees", require_non_negative(self.fees, "fees"))
        if isinstance(self.on, str):
            object.__setattr__(self, "on", date.fromisoformat(self.on))

    @property
    def gross_value(self) -> float:
        return self.quantity * self.price

    @property
    def net_cash_flow(self) -> float:
        """Cash impact: buys are outflows (negative), sells inflows."""
        if self.side == "buy":
            return -(self.gross_value + self.fees)
        return self.gross_value - self.fees

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["on"] = self.on.isoformat()
        return data

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Transaction":
        return cls(data["ticker"], data["side"], float(data["quantity"]),
                   float(data["price"]), date.fromisoformat(data["on"]),
                   float(data.get("fees", 0.0)))


@dataclass
class Portfolio:
    name: str
    base_currency: str = "USD"
    cash: float = 0.0
    positions: list[Position] = field(default_factory=list)
    transactions: list[Transaction] = field(default_factory=list)

    def __post_init__(self) -> None:
        self.name = validate_non_empty_text(self.name, "name")
        self.base_currency = validate_currency(self.base_currency)
        self.cash = require_finite(self.cash, "cash")
        seen: set[str] = set()
        for pos in self.positions:
            if pos.ticker in seen:
                raise ValidationError(f"duplicate position for {pos.ticker}")
            seen.add(pos.ticker)

    # -- queries ---------------------------------------------------------
    def position(self, ticker: str) -> Position | None:
        ticker = validate_ticker(ticker)
        for pos in self.positions:
            if pos.ticker == ticker:
                return pos
        return None

    @property
    def tickers(self) -> list[str]:
        return [p.ticker for p in self.positions]

    @property
    def invested_value(self) -> float:
        return sum(p.market_value for p in self.positions)

    @property
    def total_value(self) -> float:
        return self.cash + self.invested_value

    @property
    def total_cost_basis(self) -> float:
        return sum(p.cost_basis for p in self.positions)

    @property
    def unrealized_pnl(self) -> float:
        return sum(p.unrealized_pnl for p in self.positions)

    def weights(self, *, include_cash: bool = True) -> dict[str, float]:
        total = self.total_value
        if total == 0:
            raise ValidationError("portfolio total value is zero; weights undefined")
        result = {p.ticker: p.market_value / total for p in self.positions}
        if include_cash and self.cash != 0:
            result["CASH"] = self.cash / total
        return result

    def allocation_by(self, attribute: str) -> dict[str, float]:
        """Market-value weights grouped by 'sector' or 'asset_class'."""
        if attribute not in ("sector", "asset_class", "currency"):
            raise ValidationError(f"cannot allocate by {attribute!r}")
        total = self.invested_value
        if total == 0:
            return {}
        grouped: dict[str, float] = {}
        for pos in self.positions:
            key = getattr(pos.asset, attribute)
            grouped[key] = grouped.get(key, 0.0) + pos.market_value / total
        return dict(sorted(grouped.items(), key=lambda kv: -kv[1]))

    # -- mutation --------------------------------------------------------
    def add_position(self, position: Position) -> None:
        if self.position(position.ticker) is not None:
            raise ValidationError(f"position already exists for {position.ticker}")
        self.positions.append(position)

    def remove_position(self, ticker: str) -> Position:
        pos = self.position(ticker)
        if pos is None:
            raise ValidationError(f"no position for {ticker}")
        self.positions.remove(pos)
        return pos

    def apply_transaction(self, txn: Transaction,
                          asset: Asset | None = None) -> Position | None:
        """Apply a buy/sell, updating cash, quantity and average cost."""
        self.transactions.append(txn)
        self.cash += txn.net_cash_flow
        existing = self.position(txn.ticker)
        signed = txn.quantity if txn.side == "buy" else -txn.quantity
        if existing is None:
            if asset is None:
                raise ValidationError(
                    f"asset metadata required for new position {txn.ticker}")
            new = Position(asset, signed, txn.price, txn.price)
            self.positions.append(new)
            return new
        new_qty = existing.quantity + signed
        if abs(new_qty) < 1e-12:
            self.positions.remove(existing)
            return None
        # Average cost only changes when increasing exposure in same direction.
        if (existing.quantity > 0) == (signed > 0) and existing.quantity != 0:
            new_cost = ((abs(existing.quantity) * existing.average_cost
                         + txn.quantity * txn.price)
                        / (abs(existing.quantity) + txn.quantity))
        else:
            new_cost = existing.average_cost
        updated = Position(existing.asset, new_qty, new_cost, txn.price)
        self.positions[self.positions.index(existing)] = updated
        return updated

    def mark_to_market(self, prices: dict[str, float]) -> None:
        self.positions = [
            pos.with_price(require_positive(prices[pos.ticker],
                                            f"price[{pos.ticker}]"))
            if pos.ticker in prices else pos
            for pos in self.positions
        ]

    def to_dict(self) -> dict[str, Any]:
        return {"name": self.name, "base_currency": self.base_currency,
                "cash": self.cash,
                "positions": [p.to_dict() for p in self.positions],
                "transactions": [t.to_dict() for t in self.transactions]}

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Portfolio":
        return cls(
            name=data["name"],
            base_currency=data.get("base_currency", "USD"),
            cash=float(data.get("cash", 0.0)),
            positions=[Position.from_dict(p) for p in data.get("positions", [])],
            transactions=[Transaction.from_dict(t)
                          for t in data.get("transactions", [])],
        )
