"""Static universe and persisted runtime controls for the alert-only scanner."""
from __future__ import annotations

import json
import os
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional

import yaml

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG_PATH = ROOT / "src/config/watchlist.yaml"
SETTINGS_PATH = ROOT / "data/plunge/settings.json"
REFERENCES = ("prior_close", "intraday_high", "n_day_high")
GROUPS = ("US", "KR", "INDEX", "ETF")


def atomic_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w", dir=path.parent, delete=False, encoding="utf-8") as f:
        tmp = Path(f.name)
        try:
            json.dump(value, f, indent=2, ensure_ascii=False)
            f.flush()
            os.fsync(f.fileno())
        except Exception:
            tmp.unlink(missing_ok=True)
            raise
    try:
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def load_settings(path: Optional[Path] = None) -> dict:
    defaults = dict(enabled=os.getenv("PLUNGE_ENABLED", "1") == "1",
                    groups=list(GROUPS), stock_threshold=5.0, index_threshold=2.0,
                    reference="prior_close", poll_interval_minutes=5, universe="all")
    path = path or SETTINGS_PATH
    if path.exists():
        raw = json.loads(path.read_text(encoding="utf-8"))
        defaults.update(raw)
    validate_settings(defaults)
    return defaults


def validate_settings(s: dict) -> None:
    if type(s["enabled"]) is not bool or not isinstance(s["groups"], list) or not set(s["groups"]) <= set(GROUPS):
        raise ValueError("Invalid enabled/groups")
    if s["reference"] not in REFERENCES or s["poll_interval_minutes"] not in (1, 5, 15) or s["universe"] not in ("all", "watchlist"):
        raise ValueError("Invalid reference, interval or universe")
    for key in ("stock_threshold", "index_threshold"):
        if type(s[key]) not in (int, float) or not 0.5 <= s[key] <= 50:
            raise ValueError("Threshold must be 0.5–50%")


def save_settings(s: dict, path: Optional[Path] = None) -> None:
    validate_settings(s)
    atomic_json(path or SETTINGS_PATH, s)


@dataclass
class TickerConfig:
    symbol: str
    lookback_days: int = 30
    drop_pct_threshold: float = 5.0
    cooldown_minutes: int = 60
    market_hours_only: bool = True
    group: str = "US"
    reference: str = "n_day_high"


@dataclass
class WatchlistConfig:
    poll_interval_minutes: int = 5
    plunge_summary_hours: float = 24.0
    tickers: List[TickerConfig] = field(default_factory=list)
    enabled: bool = True


def classify(symbol: str) -> str:
    if symbol.startswith("^"):
        return "INDEX"
    if symbol.endswith((".KS", ".KQ")):
        return "KR"
    return "US"


def load_watchlist_config(path: Optional[Path] = None) -> WatchlistConfig:
    raw = yaml.safe_load((path or DEFAULT_CONFIG_PATH).read_text("utf-8")) or {}
    tickers = [TickerConfig(symbol=e["symbol"], lookback_days=e.get("lookback_days", 30),
                            drop_pct_threshold=e.get("drop_pct_threshold", 5.0),
                            cooldown_minutes=e.get("cooldown_minutes", 60),
                            market_hours_only=e.get("market_hours_only", True),
                            group=e.get("group", classify(e["symbol"])),
                            reference=e.get("reference", "n_day_high"))
               for e in raw.get("tickers", [])]
    return WatchlistConfig(raw.get("poll_interval_minutes", 5), raw.get("plunge_summary_hours", 24.0), tickers)


def load_runtime_config() -> WatchlistConfig:
    """Merge watchlist, local configured stock universes and optional explicit catalog."""
    from dataclasses import replace
    s = load_settings()
    cfg = load_watchlist_config()
    entries = {t.symbol: t for t in cfg.tickers}
    if s["universe"] == "all":
        for p, key in ((ROOT / "src/config/config.yaml", "tickers"),
                       (ROOT / "src/config/kr_tickers.yaml", "kr_tickers"),
                       (ROOT / "data/plunge/universe.yaml", "tickers")):
            if not p.exists():
                continue
            raw = yaml.safe_load(p.read_text("utf-8")) or {}
            for item in raw.get(key, []):
                symbol = item if isinstance(item, str) else item.get("yf_ticker", item.get("symbol"))
                if not isinstance(symbol, str) or not symbol.strip():
                    continue
                symbol = symbol.strip().upper()
                group = classify(symbol) if isinstance(item, str) else item.get("group", classify(symbol))
                if group in GROUPS:
                    entries.setdefault(symbol, TickerConfig(symbol, group=group))
    tickers = [replace(t, drop_pct_threshold=s["index_threshold"] if t.group == "INDEX" else s["stock_threshold"],
                       reference=s["reference"]) for t in entries.values() if t.group in s["groups"]]
    return WatchlistConfig(s["poll_interval_minutes"], cfg.plunge_summary_hours, tickers, s["enabled"])
