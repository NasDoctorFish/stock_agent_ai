"""Telegram /plunge settings; can attach to the existing bot update dispatcher.

Call handle_update(update, api) before existing command dispatch. It returns True
for consumed updates; api(method, payload) must return Telegram's result.
Standalone polling is available ONLY when this token has no other update receiver.
"""
from __future__ import annotations

import logging
import os
import time
from threading import Lock

from plunge.config import GROUPS, REFERENCES, load_runtime_config, load_settings, save_settings
from plunge.detector import get_alerts, get_status

logger = logging.getLogger(__name__)
_LOCK = Lock()


def button(text, action):
    return {"text": text, "callback_data": "pl:" + action}


def menu():
    s = load_settings()
    cfg = load_runtime_config()
    statuses = get_status()
    rows = [[button("🟢 활성화" if not s["enabled"] else "🔴 중지", "enabled")],
            [button(("✅ " if g in s["groups"] else "▫️ ") + g, "group:" + g) for g in GROUPS],
            [button(f"주식 −{s['stock_threshold']:g}%", "stock"),
             button(f"지수 −{s['index_threshold']:g}%", "index")],
            [button("비교 기준: " + s["reference"], "reference")],
            [button(f"감지 주기: {s['poll_interval_minutes']}분", "interval")],
            [button("범위: " + ("전체 설정 종목" if s["universe"] == "all" else "관심종목"), "universe")],
            [button("📜 최근 알림", "history"), button("↻ 새로고침", "menu")]]
    states = [statuses.get(t.symbol, {}).get("state") for t in cfg.tickers]
    text = ("📉 Plunge Detector\n"
            f"상태: {'ON' if s['enabled'] else 'OFF'} · {len(cfg.tickers)}개 감시 대상\n"
            f"최근 시세 정상: {states.count('ok')} · 휴장: {states.count('market_closed')}\n"
            "장중 시세는 지연될 수 있습니다. 자동주문 없음.")
    return {"text": text, "reply_markup": {"inline_keyboard": rows}}


def history_menu():
    events = get_alerts(10)
    lines = [f"{e['symbol']} −{e['drop_pct']}% · {e['reference_type']}\n{e['triggered_at']}"
             for e in events]
    return {"text": "📜 최근 급락 알림\n" + ("\n\n".join(lines) if lines else "기록 없음"),
            "reply_markup": {"inline_keyboard": [[button("← 설정", "menu")]]}}


def value_menu(kind):
    options = {"stock": [2, 3, 5, 7, 10, 15], "index": [0.5, 1, 2, 3, 5, 10],
               "interval": [1, 5, 15], "reference": list(REFERENCES)}[kind]
    labels = {"prior_close": "전일 종가", "intraday_high": "당일 고점", "n_day_high": "최근 30일 고점"}
    rows = [[button(labels.get(str(v), str(v) + ("분" if kind == "interval" else "%")), f"set:{kind}:{v}")]
            for v in options]
    return {"text": "감지 조건을 선택하세요.", "reply_markup": {"inline_keyboard": rows + [[button("← 설정", "menu")]]}}


def allowed(chat, sender):
    chat_id, user_id = str(chat.get("id", "")), str(sender.get("id", ""))
    configured = os.getenv("TELEGRAM_CHAT_ID", "")
    owners = {v.strip() for v in os.getenv("PLUNGE_ADMIN_IDS", "").split(",") if v.strip()}
    return bool(configured and chat_id == configured and user_id and
                (user_id in owners if owners else chat.get("type") == "private" and user_id == chat_id))


def handle_update(update, api):
    query = update.get("callback_query") or {}
    msg = query.get("message") or update.get("message") or {}
    words = (msg.get("text") or "").split()
    action = query.get("data", "")
    if query:
        if not action.startswith("pl:"):
            return False
    elif not words or words[0].split("@")[0].lower() != "/plunge":
        return False
    if not allowed(msg.get("chat", {}), (query.get("from") or {}) if query else (msg.get("from") or {})):
        if query:
            api("answerCallbackQuery", {"callback_query_id": query["id"], "text": "권한 없음"})
        return True
    cmd = action[3:] if query else (words[1].lower() if len(words) > 1 else "menu")
    with _LOCK:
        if cmd in ("on", "off", "enabled", "universe") or cmd.startswith(("group:", "set:")):
            s = load_settings()
            if cmd in ("on", "off", "enabled"):
                s["enabled"] = cmd == "on" if cmd != "enabled" else not s["enabled"]
            elif cmd == "universe":
                s["universe"] = "watchlist" if s["universe"] == "all" else "all"
            elif cmd.startswith("group:"):
                group = cmd.split(":", 1)[1]
                if group in GROUPS:
                    s["groups"] = [g for g in GROUPS if (g in s["groups"]) != (g == group)]
            else:
                try:
                    _, kind, raw = cmd.split(":")
                    key = {"stock": "stock_threshold", "index": "index_threshold",
                           "interval": "poll_interval_minutes", "reference": "reference"}[kind]
                    s[key] = raw if kind == "reference" else int(raw) if kind == "interval" else float(raw)
                    from plunge.config import validate_settings
                    validate_settings(s)
                except (ValueError, KeyError):
                    if query:
                        api("answerCallbackQuery", {"callback_query_id": query["id"], "text": "잘못된 설정"})
                    return True
            save_settings(s)
        payload = history_menu() if cmd == "history" else value_menu(cmd) if cmd in ("stock","index","interval","reference") else menu()
    payload["chat_id"] = msg["chat"]["id"]
    if query:
        api("answerCallbackQuery", {"callback_query_id": query["id"]})
        payload["message_id"] = msg["message_id"]
        if payload["text"] != msg.get("text") or payload["reply_markup"] != msg.get("reply_markup"):
            api("editMessageText", payload)
    else:
        api("sendMessage", payload)
    return True


def main():
    import requests
    from dotenv import load_dotenv
    load_dotenv()
    if os.getenv("PLUNGE_STANDALONE_POLL") != "1":
        raise SystemExit("Use existing bot dispatcher, or explicitly set PLUNGE_STANDALONE_POLL=1 for exclusive polling.")
    token = os.environ["TELEGRAM_BOT_KEY"]
    def api(method, payload):
        try:
            response = requests.post(f"https://api.telegram.org/bot{token}/{method}", json=payload, timeout=35)
            body = response.json()
            if not body.get("ok"):
                raise RuntimeError(f"Telegram {method} failed ({body.get('error_code')})")
            return body["result"]
        except requests.RequestException:
            raise RuntimeError(f"Telegram {method} transport error") from None
    if api("getWebhookInfo", {}).get("url"):
        raise SystemExit("Existing webhook detected; use handle_update in its dispatcher.")
    # Drop pre-start command backlog rather than replaying old changes.
    backlog = api("getUpdates", {"offset": -1, "limit": 1, "timeout": 0})
    offset = backlog[-1]["update_id"] + 1 if backlog else None
    while True:
        try:
            updates = api("getUpdates", {"offset": offset, "timeout": 25,
                                        "allowed_updates": ["message", "callback_query"]})
            for update in updates:
                offset = update["update_id"] + 1
                try:
                    handle_update(update, api)
                except Exception:
                    logger.error("Plunge command failed")
        except RuntimeError as exc:
            logger.error("%s", exc)
            if "(409)" in str(exc):
                raise SystemExit("Another Telegram update receiver is active. Stopping.")
            time.sleep(5)


if __name__ == "__main__":
    main()
