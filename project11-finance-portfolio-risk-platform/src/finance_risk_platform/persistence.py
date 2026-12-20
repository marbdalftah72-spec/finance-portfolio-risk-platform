"""JSON persistence for portfolios with schema versioning."""
from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path
from typing import Any

from .errors import PersistenceError
from .models import Portfolio

SCHEMA_VERSION = 1


def portfolio_to_envelope(portfolio: Portfolio) -> dict[str, Any]:
    return {"schema_version": SCHEMA_VERSION, "kind": "portfolio",
            "data": portfolio.to_dict()}


def portfolio_from_envelope(envelope: dict[str, Any]) -> Portfolio:
    if not isinstance(envelope, dict):
        raise PersistenceError("persisted portfolio must be a JSON object")
    version = envelope.get("schema_version")
    if version != SCHEMA_VERSION:
        raise PersistenceError(
            f"unsupported schema_version {version!r}; expected {SCHEMA_VERSION}")
    if envelope.get("kind") != "portfolio":
        raise PersistenceError(f"unexpected kind {envelope.get('kind')!r}")
    try:
        return Portfolio.from_dict(envelope["data"])
    except (KeyError, TypeError, ValueError) as exc:
        raise PersistenceError(f"corrupt portfolio data: {exc}") from exc


def save_portfolio(portfolio: Portfolio, path: str | Path) -> Path:
    """Atomically write a portfolio JSON file (temp file + rename)."""
    target = Path(path)
    try:
        target.parent.mkdir(parents=True, exist_ok=True)
        payload = json.dumps(portfolio_to_envelope(portfolio), indent=2) + "\n"
        fd, tmp_name = tempfile.mkstemp(dir=str(target.parent),
                                        prefix=target.name + ".", suffix=".tmp")
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as handle:
                handle.write(payload)
            os.replace(tmp_name, target)
        except BaseException:
            if os.path.exists(tmp_name):
                os.unlink(tmp_name)
            raise
    except OSError as exc:
        raise PersistenceError(f"cannot save portfolio to {target}: {exc}") from exc
    return target


def load_portfolio(path: str | Path) -> Portfolio:
    target = Path(path)
    try:
        text = target.read_text(encoding="utf-8")
    except OSError as exc:
        raise PersistenceError(f"cannot read portfolio {target}: {exc}") from exc
    try:
        envelope = json.loads(text)
    except json.JSONDecodeError as exc:
        raise PersistenceError(f"invalid JSON in {target}: {exc}") from exc
    return portfolio_from_envelope(envelope)


def save_json(data: Any, path: str | Path) -> Path:
    target = Path(path)
    try:
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(data, indent=2, default=str) + "\n",
                          encoding="utf-8")
    except OSError as exc:
        raise PersistenceError(f"cannot write {target}: {exc}") from exc
    return target
