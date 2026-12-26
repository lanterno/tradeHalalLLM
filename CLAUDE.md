# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project

LLM-powered halal day-trading bot for **US stocks** (Alpaca paper trading via MCP). Python 3.14+, managed with `uv`. Single developer, working directly on `main`. Paper, except a small live experiment on the day-trader's account when `ALPACA_PAPER_TRADE=false` (operator, 2026-12-15); anything larger waits for the written capital gates (see below).

**Crypto trading was abandoned on 2026-10-01**: its code was deleted then, and its tables dropped on 2026-10-08 (migration `732583ae4034`).

**Read `docs/OPERATOR_CONTEXT.md` first.** It holds the non-code-derivable context: the working agreement, the stocks strategy intent (**fast in, slow out**), the LLM provider (Claude since 2026-12-15; the bot won't start without `ANTHROPIC_API_KEY`), operator-gated issues you can't fix in code (reconcile drift and the destructive fix-drift tool; don't touch `_aggregate_stocks_positions`), and the `src/halabot` engineering lessons (validate every edge with `halabot backtest` on disjoint OOS windows; the engine is shadow-only and never trades).

**Issues live in Linear**: team Halalbot (key `HAL`), project [Halalbot](https://linear.app/elghareeb/project/halalbot-e07cf9f9ab96). The team syncs two-way with this repo's GitHub Issues: a new HAL issue gets a GitHub copy, a new GitHub issue gets a HAL one, and updates and comments flow both ways. **Every HAL issue is therefore public**: write it as such (no hosts, addresses, credentials or access details). Open work goes there, not in a file; reference the issue in the commit message (`Fixes HAL-12`, `Part of HAL-12`). `docs/MODERNIZATION_PLAN.md` stays local and git-ignored (never force-add it) as the log of past findings and decisions.

## Common commands

```bash
just dev                # uv sync --extra dev --extra all
just test               # pytest (needs Postgres on localhost:5433; see Database)
just lint / just format # ruff (one version: the lock's, also used by the pre-commit hook)
just typecheck          # mypy strict over all of src/
just precommit          # every pre-commit hook over every tracked file

# The deployed fleet (the Hetzner server `halabot`; docs/DEPLOY.md)
just up                 # postgres + migrate + stocks + shadow + agent + web, in docker
just down / build / rebuild / health / backup <dir> / docker-status
just docker-logs [svc]  # follow one service (default trader-stocks)

# Operator
halal-trader halt --reason "..."   # kill-switch: bots refuse new entries (monitor still exits)
halal-trader resume / halt-status   # resume also resets the day trader's drawdown breaker
halal-trader risk status | set N --reason "..."   # the day trader's risk meter (records only, until HAL-14)
halal-trader db migrate | current | stamp head | revision -m "..."
halal-trader recommend [--show|--scorecard]   # advisory daily pick, never trades
halal-trader agent status | show [id] | rehearse | resume <book>   # the trading agent (paper)
halal-trader foresight status | ideas | read-reports | night   # forecasts and ideas, on paper
halal-trader lab backfill | seed | status   # the rule lab: stored sessions, rules on paper
halabot backtest ... / halabot ab-report      # shadow engine research tools
```

Every compose recipe goes through `compose` in the justfile (`--env-file .env`, project `halabot`). The compose file binds every port to 127.0.0.1 (dashboard 8082, Postgres 5433): on the public server Docker's port rules bypass ufw, so never publish a port on 0.0.0.0. The host side (bootstrap, the nightly off-site backup, health alerts, systemd units) is `infra/server/`. Since 2026-10-14 the fleet runs on the Hetzner server (a CAX21, ARM), its database moved over whole from the Mac; the Mac no longer runs it, and must not while the server does (same Alpaca accounts). The dashboard is reached at `https://trading.elghareeb.space` through a Cloudflare Tunnel (`cloudflared` on the host), behind a Cloudflare Access login limited to the operator's email. The operator chose no off-site backup: the nightly dump (`halabot-backup.timer`) stays on the server, and the evening run judges the off-site copy only once one has been made.

**Database**: Postgres 16 + pgvector, Alembic is the schema authority for every `halal_trader` table (`init_db()` refuses to start on a wrong revision; it never runs DDL). The one exception, by design until the Phase-4 cutover: the shadow engine's `hb_*` tables, which `halabot/platform/db.py:bootstrap_schema` creates additively. The models must match what the migrations build (`tests/test_alembic_migrations.py` compares them): an index or constraint goes in both the model and its migration, or the next `--autogenerate` proposes dropping it. Tests use per-worker `halal_trader_test*` databases on the same server. `tests/conftest.py` refuses any database name that isn't disposable, runs tests without the operator's `.env` (`HALAL_TRADER_ENV_FILE`), and blocks outbound network (`TEST_ALLOW_NETWORK=1` to opt out once).

Dashboard frontend: `cd dashboard && npm install && npm run build` (served from `dashboard/dist` by `web/app.py`); `npm run dev` for hot reload.

## Architecture

Authoritative diagrams: `docs/ARCHITECTURE.md` (where it and the code differ, trust the code).

**One live bot, one trading agent on paper, one shadow engine, one dashboard; four containers, one database.** `trading/scheduler.py:TradingBot` (APScheduler cron, 15-min cycles in market hours) drives `TradingCycleService` → `TradingStrategy` (one LLM tool call) → `TradeExecutor` (Alpaca via the MCP stdio subprocess). Between cycles, `StockPositionMonitor` enforces SL/TP and trailing stops every 30 s, and `StockNewsEventReactor` scores news for half-size "fast in" momentum entries, **in shadow since 2026-10-09** (`stocks.reactor_places_orders = False`: every gate runs, nothing is placed, each decision lands in `reactor_decisions`) until a rebuilt version passes its pre-registered test. `src/halabot` runs alongside as `halabot shadow` and only logs proposals. The web (`web/app.py`) is a separate process: **the database is the only contract between them**. In-process state (`RuntimeView`, `EventBus`) does not reach the web.

**Find** (`find/`, in the web's process; the phone's market section) sorts the halal stocks by lenses a person can read, over figures already on file. `find/lenses.py` defines every rule once; the phone repeats them while a rule is being changed, so a change there changes both sides and the shared sample. Its search reads every name on the screen, halal or not (`find/names.py`). Its files (stars, lenses, each evening's lists) live beside the lab's in the data volume, not in the schema: a migration would stop every container still on an older image at its next restart. An evening's list is written once and never changed. A change between halal and not carries why (`find/because.py`: our rule, the company, or either; say nothing rather than guess). Sectors shown to a person come from `compliance/sectors.py:company_sector` (`shown_sector` where only the filed sector is stored) on every page, the core's, Home and Risk included; the bot's cap, the lab's files and rules and the research keep `sector_of`.

**The trading agent** (`agent/`, its own container and paper account) sits down twice a day with research tools and holds for days. Everything it buys goes through `agent/desk.py`, the only path to its broker: the model proposes a weight and a stop, and `agent/reins.py` sets the size. A new tool for looking goes in `look.py` and never touches the desk. Its twin has the same prompt, limits and orders without the tools, and four more such pairs run on simulated money (`AGENT_PAIRS`), each copied pair on its own two-thirds of the stocks (`agent/worlds.py`): keep the two books of a pair equal in everything else, or the comparison says nothing.

**Foresight** (`foresight/`, run by the agent's process once the day's bars are in) tries to predict, on paper: it has no path to any order. Claude and every surviving idea write tomorrow's forecast in `quant_trials` before it happens; an idea machine invents formulas that code examines (2016-2021 to learn, 2022-2024 to test against a bar that rises with every try, 2025 on sealed until then); the domino map reads each annual report for named customers and suppliers. Never tune anything on the test years, never open the sealed ones for what failed, and never edit a forecast: a past result from a model that may remember those years proves nothing.

**Hex-ish layering.** `domain/ports.py` holds the Protocols (`Broker`, `ComplianceScreener`, `LLMBackend`, …); adapters live in `mcp/` (Alpaca), `halal/` (the strict screen's gate + cache), `core/llm/` (Claude, GLM). Shared maths lives in `signals/` (indicators, multi-timeframe) and `portfolio/` (risk engine, performance analytics).

**LLM: Claude**, on the operator's own API key, through `core/llm/factory.py`, with one model per role: `create_llm` (`LLM_MODEL`: the trading decision, the daily pick, the self-review) and `create_classifier_llm` (`LLM_CLASSIFIER_MODEL`: headline scores and the shadow engine, hundreds of small calls a day). The provider follows from the model id: `claude-*` is `claude.py`; anything else is GLM on an OpenAI-compatible host (`glm.py`), kept as the way back. Claude refuses a forced tool call and a temperature, so a reply without the `submit_decisions` call raises. Research scores count only for headlines published after the scoring model's training (`events/llm_score.py:post_cutoff`): check that date whenever the classifier model changes. A tool call with unparseable arguments, or missing the schema's required keys, is a **failed** call recorded as such, never a silent empty plan.

## Invariants (pinned by `tests/invariants/`)

- **Halal at the order boundary.** Every BUY passes `TradeExecutor._execute_buy`, which refuses any symbol the screener does not hold halal and **fails closed** if the screen can't be read. The prompt's symbol list is advisory; this gate is the rule. Every new order path must go through it.
- **Long-only.** No short action exists; sells are clamped to the broker-held quantity (`core/long_only.py`).
- **Kill-switch first.** `BaseCycleService.run_cycle` checks `core/halt.is_halted` before anything else; the reactor checks it too, and `_execute_buy` reads it again at each buy. The core (`core_executor.run`, shared by the 15:40 job and `core run`) buys nothing while halted but still sells holdings that fail the halal screen, and alerts.
- **A stop rests at Alpaca under every open trade** (`trading/protective_stops.py`). The day-trader's broker is a `ProtectedBroker`: the monitor's tick syncs the stops, and every order for a symbol lifts its stop first, then measures a sell again against what is held, so a stop that fills in between can't turn the sell into a short. Never give a day-trader component the bare client.
- **A buy is recorded before it is sent** (`trading/unsettled.py`), under an id made from its row. A reply without an order id is a refusal only when Alpaca says so; otherwise the row stays `pending`, is protected by its stop if the shares are there, and the monitor asks Alpaca what became of it. A partial sell closes only the shares it sold.
- **The drawdown breaker is stored** (`core/drawdown.py`, per account): 8% below the highest end-of-day equity of the last 20 trading days stops new buys until `halal-trader resume`. It stops the day-trader only, not the core. The self-review sets no limit.
- **Reactor entries obey the cycle's gates**: daily loss limit, the risk engine's last halt, max simultaneous positions. All fail closed.
- **The agent's orders obey `agent/desk.py`** (`tests/agent/`): written down before they are sent, halal-checked at that moment, sized by code, never on another strategy's account, and no buy while an earlier order's outcome is unknown. A fill and the holding it changes are saved in one commit; splits restate a holding before its stop is looked at.
- **Daily loss limit is anchored to the day's first equity** (`daily_pnl`), not to whatever equity a restarted process sees.
- **halabot execution stays dormant** (`tests/halabot/execution/test_dormant.py`; keep `ENGINE_LIVE` unset).
- **The stock process never loads `binance`** (`tests/test_no_crypto_imports.py`).

## Conventions / gotchas

- **Settings are a singleton** (`config.py:get_settings()`); pass `settings` by DI, never construct `Settings` elsewhere. **Only a group's `ENV` fields come from the environment**: secrets, endpoints and the operator's switches. Everything else is a decided value in `config.py`; make a decision rather than add a variable. `.env.example` lists exactly the `ENV` fields (`tests/test_settings_parity.py`).
- **The broker server is frozen.** The image runs alpaca-mcp-server from `infra/alpaca-mcp-server.txt`, an exact `pip freeze` installed at build time; host runs use `uvx alpaca-mcp-server@<AlpacaSettings.mcp_server_version>`. Never let it float: an unpinned server, or a pinned server with floating dependencies, has broken the bot at startup. Upgrade by re-freezing, bumping the version default (a test keeps the two in sync), and smoke-testing a live cycle.
- **Liveness is in the database.** `core/heartbeat.py`: the bot beats `stock.process` (60 s), `stock.cycle`, `stock.monitor` and one row per daily job; the shadow beats `shadow.process`. `assess()` judges loops by age and daily jobs by the trading calendar (`DAILY_JOBS`); the web's watchdog (`web/watchdog.py`) alerts on Telegram when one goes stale (a beat says a job ran, not that its data came: `web/data_alarm.py` asks that of the last session's news, filings and model answers, daily until mended), `/api/health/bot` is 503 when the bot is, and compose healthchecks use `core/healthcheck.py`. Add a beat (and a `DAILY_JOBS` entry for a daily job) for any new long-running component. A restarted bot catches up the daily jobs it missed (`plan_catch_up`).
- **Secrets per container.** One `.env`; `infra/docker-compose.yml` blanks, per service, the secrets that process does not read. A new secret goes into the blank lists of every service that does not need it.
- **Signals.** The bot and the shadow install SIGTERM/SIGINT handlers (they are PID 1 in docker); compose gives them `init: true` and a 30 s grace period. Keep `shutdown()` fast.
- **Deploy live-path changes outside US market hours** (before 09:00 or after 16:00 ET), rebuild with `just build`, recreate only what changed, and watch the first cycle: the failure mode is silent no-action, not a crash.
- **Async repository.** `db/repository.py` is async; one `Repository(engine)` per process. Don't open engines per cycle.
- **Structured events.** `extra={"event": events.X, ...}` with constants from `core/events.py`; correlation ids come from `core/observability.py`.
- **Operator alerts** go through `AlertSink.notify(error_type, details)` (`notifications/telegram.py`), which rate-limits per type.
- **Fill confirmation.** `core/fills.py:confirm_alpaca` fills `submitted_at`/`filled_at`/`filled_price`/`filled_quantity`; never conflate submitted with filled.
- **CLI lazy imports.** Heavy modules are imported inside command functions so `--help` stays fast.

### One way to do each thing

Before writing a query, a client or a job, use the shared helper; a second copy is how the copies came to disagree.

- **Scheduled jobs** run through `TradingBot._job` (job id, start/finish events, alert on failure, the heartbeat only when it finished) at the times `DAILY_JOBS` gives; `_add_daily` schedules them, early-close times included.
- **CLI commands** that need the database use `cli/_run.py`: `run_db(work)` and `fail(message)`. Engines come from `db.models.create_engine`/`init_db`/`open_db` only.
- **The halal screen** is read through `halal/strict.py` (`newest_screen`, `screen_rows`, `verdict`, `halal_universe`); both strategies' order boundaries use `verdict`. A verdict is put in words for a person by `compliance/plain.py:read` and nowhere else. `etf_holdings` holds the lists of SPUS and HLAL only: every fund in it is read as a Shariah board, so another fund's list is never stored there but kept as a file in the data volume (`compliance/boards.py`, `fund_lists.py:Kept`). A pass no halal fund holds counts only for a company somebody has read (`compliance/businesses_read.py`); one whose report names a forbidden part goes in `compliance/exclusions.py`, with its words in `docs/halal_reads/`. Before a rule or a list of the screen changes, `halal-trader compliance preview` lists the stocks whose answer changes; it stores nothing, and neither does `compliance screen --symbols X`. A foreign company is read from its row in `compliance/foreign.py` and nowhere else (no row: doubtful), and one that passes stays `doubtful` in the stored screen while `FOREIGN_TRADED` is off, which only the operator turns on: a path that lets a bot buy goes by the verdict, never by `plain.read`'s state. A screen made by an older `METHOD` is made again the evening after a deploy.
- **Shared reads:** `data.store.last_closes`/`stored_symbols`, `execution.ledger.equity_history`, `research.forward_book.nav_series`/`latest_weights`, `portfolio.snapshots.read_snapshot(s)`, `heartbeat.read_beat(s)`, `portfolio.holdings` (marking, screen view, sectors), `compliance.purification.unpaid`.
- **Accounts:** names from `portfolio/core_account.py` (`day_trader_account()`: `paper` or `live`; `core_account()`), the configured list from `broker_accounts(settings)`; never a literal `'core'`/`'paper'`.
- **Time:** `market_hours.py` (`MARKET_TZ`, `today_eastern()`, the calendar walks); never a private `ZoneInfo` or a UTC "today" for a trading day. SEC filing times: `compliance.sec.filed_at`.
- **News of a company:** `events/publishers.py:Names`. The feed files foreign companies under US tickers, so never take an article for a company's by its ticker alone. How fresh the filings are: `events.daily.read_times` for each company, `filings_read` for the halal, held and watched ones together.
- **What a model was sent:** `agent/kept.py` keeps each page in the data volume, 400 days; a table would need a migration.
- **HTTP:** `core/http.py` (`request` with retries, `Pacer`, `redact`); Alpaca's URLs, auth and timestamps in `execution/alpaca_http.py`; snapshots parsed by `trading.bars.parse_snapshot`; Finnhub news by `sentiment/finnhub.py`.
- **Numbers:** `core.num.to_float`, and `money`/`ratio` for what the API reports (cents, five-decimal fractions).
- **Is a page's data late?** `portfolio/late.py` alone decides and words it (`late` on Find, the board, a stock and the Opening; Operations judges the daily bars by its `owed_close`). Large market answers go through `web/ready.py:Kept`, which makes them again in the background.
- **Web routes** take settings from `ctx.settings`, degrade a failed read with `web/soft.py`, and gate a destructive mutation with `require_confirmation`. The dashboard formats through `formatPct`/`formatUsd` in `dashboard/src/lib/utils.ts`.
- **The optional `[ml]` extra** must degrade gracefully when absent.
- **PEP 758** `except A, B:` (no parentheses) is valid Python 3.14 and what ruff formats to. Don't "fix" it.

## Product strategy

A small home-built bot competing with institutions, now developed full-time. Edge comes from new tech (LLMs, open models), alternative data and fast iteration, **measured** on one research harness before any capital moves. Halal compliance applies to every feature regardless of profitability.
