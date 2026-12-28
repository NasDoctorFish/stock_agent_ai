"""Alert-only plunge scanner. Intraday bars are never used for order execution."""
from __future__ import annotations

import json
import logging
import math
from datetime import datetime, timezone
from pathlib import Path
from threading import Lock
from typing import Dict, List
from zoneinfo import ZoneInfo

import pandas as pd

from plunge.config import WatchlistConfig, atomic_json, load_runtime_config

logger = logging.getLogger(__name__)
DATA = Path(__file__).resolve().parents[2] / "data" / "plunge"
ALERTS, STATUS = DATA / "alerts.json", DATA / "status.json"
MAX_ALERTS = 500
_SCAN_LOCK = Lock()
MAX_BAR_AGE_MINUTES = 20


def _read(path: Path, default):
    if not path.exists():
        return default
    return json.loads(path.read_text(encoding="utf-8"))


def market_timezone(symbol: str) -> str:
    if symbol.endswith((".KS", ".KQ")) or symbol in ("^KS11", "^KQ11", "^KS200"):
        return "Asia/Seoul"
    return {"^N225": "Asia/Tokyo", "^HSI": "Asia/Hong_Kong",
            "^STOXX50E": "Europe/Paris"}.get(symbol, "America/New_York")


def market_open(symbol: str, now: datetime) -> bool:
    zone = market_timezone(symbol)
    local = now.astimezone(ZoneInfo(zone))
    windows = {"Asia/Seoul": [((9, 0), (15, 30))],
               "Asia/Tokyo": [((9, 0), (11, 30)), ((12, 30), (15, 30))],
               "Asia/Hong_Kong": [((9, 30), (12, 0)), ((13, 0), (16, 0))],
               "Europe/Paris": [((9, 0), (17, 30))],
               "America/New_York": [((9, 30), (16, 0))]}[zone]
    return local.weekday() < 5 and any(a <= (local.hour, local.minute) < b for a, b in windows)


def _event(symbol, cur, ref, threshold, reference):
    if not all(math.isfinite(x) and x > 0 for x in (cur, ref)):
        return None
    drop = (ref - cur) / ref * 100
    if drop + 1e-9 < threshold:
        return None
    return {"symbol": symbol, "current_price": cur, "reference_price": ref,
            "reference_type": reference, "drop_pct": round(drop, 2), "threshold_pct": threshold}


def evaluate(symbol: str, closes: pd.Series, lookback_days: int, threshold: float):
    """Backward-compatible daily-close evaluation for historical callers."""
    closes = closes.dropna()
    if len(closes) < 2:
        return None
    return _event(symbol, float(closes.iloc[-1]), float(closes.iloc[:-1].tail(lookback_days).max()),
                  threshold, "n_day_high")


def evaluate_intraday(t, bars, daily, now):
    """Return (quote, event), rejecting stale, future or wrong-session data."""
    if bars.empty or "Close" not in bars or not isinstance(bars.index, pd.DatetimeIndex) or bars.index.tz is None:
        return None, None
    zone = ZoneInfo(market_timezone(t.symbol))
    now_local = now.astimezone(zone)
    bars = bars.sort_index().dropna(subset=["Close"])
    bars = bars[bars.index <= pd.Timestamp(now)]
    bars = bars[bars.index.tz_convert(zone).date == now_local.date()]
    if bars.empty:
        return None, None
    stamp = bars.index[-1]
    age = (pd.Timestamp(now) - stamp).total_seconds() / 60
    if age > MAX_BAR_AGE_MINUTES:
        return None, None
    cur = float(bars.Close.iloc[-1])
    if not math.isfinite(cur) or cur <= 0:
        return None, None
    quote = {"symbol": t.symbol, "current_price": cur, "quote_at": stamp.isoformat(),
             "last_checked": now.isoformat(), "state": "ok", "group": t.group}
    if t.reference == "intraday_high":
        prior = bars.iloc[:-1]
        ref = float(prior.High.max()) if "High" in prior and not prior.empty else float("nan")
    else:
        if daily.empty or "Close" not in daily:
            return dict(quote, state="reference_unavailable"), None
        previous = daily.sort_index().loc[daily.index.date < now_local.date(), "Close"].dropna()
        if previous.empty or (now_local.date() - previous.index[-1].date()).days > 7:
            return dict(quote, state="reference_unavailable"), None
        ref = float(previous.iloc[-1] if t.reference == "prior_close" else previous.tail(t.lookback_days).max())
    if not math.isfinite(ref) or ref <= 0:
        return dict(quote, state="reference_unavailable"), None
    event = _event(t.symbol, cur, ref, t.drop_pct_threshold, t.reference)
    quote.update(reference_price=ref, reference_type=t.reference, drop_pct=round((ref-cur)/ref*100, 2))
    return quote, event


def _notify(a: dict) -> None:
    text = (f"🚨 급락 감지 | {a['symbol']}\n"
            f"하락률: -{a['drop_pct']}% (기준: {a['threshold_pct']}%)\n"
            f"비교: {a['reference_type']} · {a['reference_price']:.2f} → {a['current_price']:.2f}\n"
            f"시세 시각: {a['quote_at']}\n"
            "자동주문 없음 · 시세 지연 가능")
    try:
        from reporters.telegram_sender import TelegramSender
        TelegramSender(parse_mode="").send(text)
    except Exception:
        logger.warning("plunge Telegram notification failed")
    try:
        from reporters.discord_notifier import DiscordWebhookNotifier
        DiscordWebhookNotifier().send_text(text)
    except Exception:
        logger.warning("plunge Discord notification failed")


def _frames(symbols, period, interval):
    import yfinance as yf
    for i in range(0, len(symbols), 50):
        chunk = symbols[i:i+50]
        try:
            frame = yf.download(chunk, period=period, interval=interval, auto_adjust=False,
                                prepost=False, progress=False, group_by="ticker",
                                ignore_tz=interval == "1d", threads=4, timeout=15)
            for symbol in chunk:
                if isinstance(frame.columns, pd.MultiIndex):
                    if symbol in frame.columns.get_level_values(0):
                        yield symbol, frame[symbol]
                elif len(chunk) == 1:
                    yield symbol, frame
        except Exception:
            logger.warning("plunge data batch failed (%d symbols)", len(chunk))


def scan(cfg: WatchlistConfig | None = None, notify: bool = True, now: datetime | None = None,
         fetch=_frames) -> List[dict]:
    """One scan, preserving per-symbol episode state even when history is trimmed."""
    if not _SCAN_LOCK.acquire(blocking=False):
        return []
    try:
        cfg = cfg or load_runtime_config()
        if not cfg.enabled or not cfg.tickers:
            return []
        now = now or datetime.now(timezone.utc)
        history, status = _read(ALERTS, []), _read(STATUS, {})
        active = [t for t in cfg.tickers if not t.market_hours_only or market_open(t.symbol, now)]
        syms = [t.symbol for t in active]
        bars = dict(fetch(syms, "1d", "1m" if cfg.poll_interval_minutes == 1 else "5m")) if syms else {}
        daily_syms = [t.symbol for t in active if t.reference != "intraday_high"]
        daily = dict(fetch(daily_syms, f"{2*max((t.lookback_days for t in active), default=30)+10}d", "1d")) if daily_syms else {}
        new = []
        for t in cfg.tickers:
            old = status.get(t.symbol, {})
            if t.market_hours_only and not market_open(t.symbol, now):
                status[t.symbol] = dict(old, symbol=t.symbol, state="market_closed", last_checked=now.isoformat())
                continue
            quote, event = evaluate_intraday(t, bars.get(t.symbol, pd.DataFrame()), daily.get(t.symbol, pd.DataFrame()), now)
            if quote is None or quote["state"] != "ok":
                status[t.symbol] = dict(old, **(quote or {"symbol": t.symbol, "state": "stale_or_unavailable",
                                                          "last_checked": now.isoformat()}))
                continue
            key = f"{t.reference}:{t.drop_pct_threshold}"
            active_episode = old.get("episode_active", False) and old.get("episode_key") == key
            last = old.get("last_alert_at")
            # Recover recent delivery state if the process stopped between JSON writes.
            recorded = next((e for e in reversed(history) if e["symbol"] == t.symbol
                             and e.get("reference_type") == t.reference
                             and e.get("threshold_pct") == t.drop_pct_threshold), None)
            if recorded and (not last or recorded["triggered_at"] > last):
                last, active_episode = recorded["triggered_at"], bool(event)
            cooled = not last or (now - datetime.fromisoformat(last)).total_seconds() >= t.cooldown_minutes * 60
            if event and not active_episode and cooled:
                event.update(triggered_at=now.isoformat(), quote_at=quote["quote_at"],
                             group=t.group, lookback=t.lookback_days)
                new.append(event)
                history.append(event)
                last, active_episode = now.isoformat(), True
            elif not event:
                active_episode = False
            status[t.symbol] = dict(quote, episode_active=active_episode, episode_key=key, last_alert_at=last)
        # Persist before delivery to avoid repeated alerts after a restart.
        atomic_json(ALERTS, history[-MAX_ALERTS:])
        atomic_json(STATUS, status)
        if notify:
            for event in new:
                _notify(event)
        return new
    finally:
        _SCAN_LOCK.release()


def get_alerts(limit: int = 50) -> List[dict]:
    return _read(ALERTS, [])[-limit:][::-1] if limit > 0 else []


def get_status() -> Dict[str, dict]:
    return _read(STATUS, {})
