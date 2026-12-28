# Torico Plunge Detector — alert-only release

## Implemented scope (1–4)

- Daemon schedules a one-minute heartbeat; scan interval is configured as 1, 5 or 15 minutes. Default enabled, can be disabled initially via PLUNGE_ENABLED=0. Runtime settings override that initial environment default and survive restart.
- Major US/KR/global indices, ETFs, original watchlist and configured stock universe. "All" merges local src/config/config.yaml tickers, kr_tickers.yaml and optional data/plunge/universe.yaml. It **does not enumerate all listed securities** automatically; supply a complete exchange/provider catalog to expand it. Example catalog: `tickers: [{symbol: MSFT, group: US}, {symbol: 005930.KS, group: KR}]`. Use quoted numeric tickers where necessary.
- Batched yfinance intraday bars (1m for one-minute polls, otherwise 5m), regular session only. Previous session closing price, intraday high of previous bars, or N-day previous closing high. Data may be delayed, rate-limited or missing; unavailable/stale data does not generate alerts. Approximate weekday session windows plus fresh quote validation, not a full exchange holiday/early-close calendar. Raw quotes can be affected by corporate actions; do not use these alerts as trade signals. No unattended order connection.
- Persist per-symbol status and up to 500 alert events in ignored data/plunge directory; one alert per ongoing breach, cooldown before another breach can alert. Delivery is best effort; failed notification logs/fallback remain. Run one scanner instance per data directory.

## Telegram

Commands: /plunge, /plunge on, /plunge off, /plunge settings, /plunge history.
Inline keyboard: groups, stock/index thresholds, comparison basis, poll interval, universe, history.
Settings are shared for this daemon; authorized private chat or explicit PLUNGE_ADMIN_IDS in configured chat only.

The current GitHub snapshot has TelegramSender (outbound), not the deployed bot's /add dispatcher.
Integrate in existing bot (preferred): import `from plunge.telegram_commands import handle_update` and call `if handle_update(update, api): return` before routing other commands. api(method, payload) must return Telegram Bot API result. Existing dispatcher must deliver message and callback_query updates.
Do not add a second poller to the same bot token. For a bot with no existing polling/webhook receiver only, run `PLUNGE_STANDALONE_POLL=1 PYTHONPATH=src poetry run python -m plunge.telegram_commands`. It refuses a configured webhook and stops on polling conflict. This standalone receiver handles /plunge only.
Start existing daemon normally after deploying; /plunge off stops monitoring without restart.
Verify via test chat, logs, quote timestamps and recorded event/status before claiming production activation.

## Deferred (5–8) — planning only, no order implementation

Father's request: detect deep overnight US declines and eventually place preauthorized purchases while asleep.

5. Separate risk-policy engine: instrument allowlist, market/session rules, max per-order/day/position exposure, cash and pending orders, limit orders, stale quotes, corporate-action/market halt checks, idempotency and emergency stop; do not use index quote as an orderable instrument.
6. Paper-trading simulation and historical event replay, include slippage, fees and fill failures; compare with passive and no-trade baselines, verify out-of-sample.
7. Select a US broker and confirm market access, order API, permissions and account restrictions. Integrate in sandbox and reconcile open orders, fills and positions.
8. Approval-required orders first; then explicitly opt in to bounded unattended mode only after separate authorization and verification. Morning audit summary: submitted, executed, rejected, remaining budget, and reasoning.

Future /autobuy, /autobuy settings, /autobuy stop are proposals, not active commands. No broker code, order placement, automatic purchase, or trading credentials have been added in this release.
