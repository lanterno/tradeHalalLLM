# Architecture

Halal Trader as it runs today (rewritten 2026-10-01, after the crypto bot,
the dormant ML stack and the inert LLM modes were removed). Paper trading
only; US stocks; long-only; halal-screened.

## Processes

Four long-running processes and one database. They share nothing in
memory: **the database is the only contract between them.**

```
                 ┌───────────────────────────── Postgres 16 + pgvector ─────────────────────────────┐
                 │ trades · daily_pnl · llm_decisions · halal_cache · kill_switch · heartbeats       │
                 │ broker_activities · broker_equity · llm_spend · hb_* (shadow) · daily_bars · ...  │
                 └───────▲───────────────────────────▲───────────────────────────────▲──────────────┘
                         │                           │                               │
   trader-stocks  halal-trader start          trader-shadow  halabot shadow    trader-web  uvicorn create_app
   (the live bot: cycle, monitor,             (belief engine; proposes,         (FastAPI + React SPA;
    news reactor, after-close jobs)            never trades)                     reads the DB)
                         │                           │
                         └──── Alpaca (paper) via the alpaca-mcp-server subprocess ────┘
```

The fourth is `trader-agent` (`halal-trader agent start`), the trading agent
below, which speaks to Alpaca over REST.

`infra/docker-compose.yml` runs them, plus a one-shot `trader-migrate` that
brings the schema to the Alembic head before anything starts.

## The live bot (`trading/`)

`trading/scheduler.py:TradingBot` is the composition root. It runs an
APScheduler cron in US/Eastern time and two supervised background tasks.

| Job | When (ET, Mon-Fri) | What |
|---|---|---|
| pre-market | 09:00 (and at startup) | refresh the halal cache; record the day's starting equity (restart-safe) |
| recommendation | 09:05 | advisory "stock of the day" (never trades) |
| trading cycle | 09:30-15:45, every 15 min | one LLM decision, then execution |
| end of day | 15:50 (12:50 on half days) | flatten cycle positions; reactor positions may hold overnight |
| broker ledger | 16:30 | copy Alpaca's fills and equity; reconcile; alert on drift |
| background | always | `StockPositionMonitor` (SL/TP/trailing every 30 s) and `StockNewsEventReactor` (Finnhub every 60 s), each restarted if it dies |

### A trading cycle

`TradingCycleService` (`trading/cycle.py`) on the `BaseCycleService`
template (`core/cycle.py`):

1. **Kill-switch first** (`core/halt.py`); then the live-mode tripwire.
2. **Daily loss limit** (`trading/portfolio.py`), anchored to the day's
   first equity in `daily_pnl`.
3. **Inputs**: the halal universe (`halal/cache.py`), account and positions,
   snapshots and 60 days of bars per symbol, the portfolio risk engine
   (`portfolio/risk.py`), today's tape of the whole market, 16 minutes late, for each
   name and SPY (`trading/tape.py`), multi-timeframe alignment (`signals/timeframes.py`),
   8-K filings since the last close and the dates of economic releases
   (`trading/catalysts.py`), headlines since the last close (one line an article, two a
   company), recent performance (`portfolio/analytics.py`) and this account's own
   self-review observations. Stages live in `core/cycle_stages.py`. A source that did
   not answer is shown as "not known", never as nothing.
4. **One LLM call** (`trading/strategy.py`): Claude, told to
   answer through the `submit_decisions` tool. A reply without that call, or
   missing required fields, is a
   *failed* call, recorded and alerted, never a silent hold. Each prompt is kept beside
   its decision for 400 days (`core/prompt_log.py`: `prompts/<book>/<day>/<id>.json.gz` in
   the data volume). No call is made when nothing is held and buys are already refused
   for the day.
5. **Execution** (`trading/executor.py`), then a heartbeat.

### Orders: where the invariants live

Every BUY passes `TradeExecutor._execute_buy`, which applies, in order:
halal membership (fails **closed**), the market-close lockout, re-entry
cooldowns, buying power, the per-name and sector caps. The news reactor
enters through the same method and additionally checks the daily loss
limit, the risk engine's last halt and the position cap. Sells are clamped
to the broker-held quantity (`core/long_only.py`: no shorts); LLM sells
cannot close news-momentum positions (`EntryType.REACTOR_MOMENTUM`), which
only the monitor's rule-based exits close. `tests/invariants/` pins each of
these where it is wired.

### The broker boundary

`mcp/client.py` launches `alpaca-mcp-server` over stdio. In the image it is
a build-time install of the frozen closure in `infra/alpaca-mcp-server.txt`;
on a host it is `uvx alpaca-mcp-server@<mcp_server_version>`. Never
unpinned: an upstream change has broken the bot at startup more than once.
Recorded payloads of the pinned release live in `tests/fixtures/`.
Read-only account data for the books comes from Alpaca's REST API
directly (`execution/alpaca_rest.py`).

`execution/alpaca_broker.py` implements the same `Broker` port over REST,
with no subprocess: timeouts, strict parsing, and a `client_order_id` on
every order so a timed-out submission is looked up before it is retried.
The core portfolio trades through it, and `halal-trader broker compare`
checks it against the MCP server the day-trader uses.

## The trading agent (`agent/`)

A second trader, on its own Alpaca paper account (`AGENT_ALPACA_*`): it looks
with tools, holds for days, and runs in its own container, `trader-agent`
(`halal-trader agent start`). Without keys of its own it idles and says so in
its heartbeat.

| Part | Files | What |
|---|---|---|
| Arms | `look.py`, `panel.py`, `ideas.py` | search every halal name, prices, company, news, SEC filings, test an idea on ten years of bars, its own record |
| Legs | `act.py`, `desk.py` | buy with a thesis, a stop and what would prove it wrong; close; raise a stop; ask to be woken |
| Reins | `reins.py`, `desk.py` | market open, kill-switch, records match the broker, drawdown breaker, halal screen, then the size: the smallest of every limit in `AgentSettings` |
| Session | `loop.py`, `briefing.py`, `prompts.py`, `kept.py` | one conversation with Claude, capped in turns and dollars; every step stored in `agent_steps`, and the page it began with kept for 400 days in the data volume (`prompts/agent/<day>/`) |
| Process | `runner.py` | a tick every 30 s (stops, watches, crash recovery), two sessions a day, up to two wakes |
| Proof | `sim.py`, `score.py` | a twin with the same prompt, limits and orders but no tools, on simulated fills; both against SPUS, SPY and the core. Four more pairs (`agent-2` with `agent-twin-2`, to 5), all simulated, so one lucky pick does not decide; each copied pair trades its own fixed two-thirds of the halal stocks, drawn by lot (`worlds.py`), the same for both its books |

The desk writes every order down before sending it, with its own id, and asks
Alpaca what became of any order whose answer was lost before buying again. Each
morning it restates holdings that split (counting the new shares until Alpaca
enters them, which can take days), and it alerts when Alpaca keeps refusing a
resting stop.

**What it is told, and how old it is.** Prices and features are of the last close
(`panel.py`, loaded again when an evening's bars or filings are in). Results days
come from the SEC's filings: every halal, held and watched company is read each
evening and again 15 minutes before each session (`events/daily.py`), the others
weekly. Each company's reading is marked by itself: one EDGAR did not answer for
is asked for again the next evening, a reading that was mostly refused does not
count as made, and a page says for how many companies it is not known. A watch
that comes true in the 15 minutes before a session is left to that session. The
page names who has reported since the last close, and gives a live price for what
the book holds or watches. News is filed by bare ticker since autumn 2026 and
runs an hour or two late (`events/publishers.py`): an article that does not name
the company is marked. What is not known is said to be so.
The first pair comes first: at most four sessions run at once before a copy
waits, and the copies stop at 85% of the month's agent budget.
`halal-trader agent status | show [id]` reads the books;
`agent rehearse` runs one session with simulated fills, at any hour.

`agent status` compares the pairs from the first day all ten books sat, and
gives each book's invested share, its return on the money at work, and SPUS held
in the share it held (a range, by whether a day's buys count from that morning):
the risk limits let a book be about 50 to 70% invested at most, and to 24 December
2026 the ten averaged 28 to 51%, so the plain return against SPUS measures cash
first. `--terms` adds what the
stored figures cannot show: the first agent pays Alpaca's paper fills and its
twin does not, and dividends are credited to neither in full.

**The repair of the inputs** (`core/repair.py`). `INPUTS_REPAIRED_ON` is the
first session decided on the repaired inputs. The scores that read them (the
agent's and foresight's, the daily pick's, the readings', the day-trader's
decisions and `ledger performance`) then show the days before and after it
apart. The core, its forward books and the lab read none of those inputs and
are not cut.

## Books, health, spend

- **Ledger** (`execution/ledger.py`): Alpaca's account activities and daily
  equity are the books of truth; the bot's `trades` are reconciled to them;
  performance is measured from broker equity (`halal-trader ledger`).
- **Heartbeats** (`core/heartbeat.py`): process, cycle, monitor and ledger
  beats in the `heartbeats` table. `/api/health/bot` is 503 when the process
  is stale, or when no cycle completed recently during market hours.
- **LLM spend** (`core/llm/spend.py`): every GLM call reports its cost to
  `llm_spend` and asks first; one daily cap across processes; observe or
  enforce mode.
- **Locks**: a Postgres advisory lock allows one stock bot per database.

## The shadow engine (`src/halabot`)

A Sense → Understand → Convict → Act engine around a persistent per-asset
`BeliefState` (`hb_*` tables). It runs in shadow: it records proposals and
outcomes, and its `execution/` layer is never imported by the running
engine (a fresh-interpreter test enforces this). Its halal verdicts come
from the same universe, refreshed hourly. See `docs/REARCHITECTURE.md`.

## The dashboard (`web/`, `dashboard/`)

FastAPI routes read the database through `DashboardContext`, with two
exceptions. `/api/market/board` (`portfolio/market_board.py`, the home page's
two market boxes) reads Alpaca's 16-minute-late SIP daily bars for the
newest screen's halal names, and keeps one answer for five minutes in session. It
and Find's answers (`find`, its record, `names`, `closes`) are made in the background
(`web/ready.py`) when a new day, a new screen, a finished evening run or a kept evening
changes them, and hourly, so that nobody waits for them. One
stock's page, `/api/market/history/{symbol}` (its chart, 1D to 5Y) and
`/api/market/stock/{symbol}` (`portfolio/stock_page.py`: the quote, risk
against SPUS, the halal verdict in plain words (`compliance/plain.py`), its ratios beside
their limits and the grade they earn
(A+ to C: the tightest ratio's share of its limit, `compliance/aaoifi.py:grade`;
shown only, no order reads it; the board's lines carry it too), and the filings' numbers
beside the sector's halal median), reads Alpaca the same way and the SEC when
a company's numbers (`stock_numbers`, `portfolio/stock_numbers.py`) are
missing or a week old; the agent's night reads the 60 stalest. Its
`deep_dive` (`portfolio/stock_reading.py`) is written in the web's process the
first time a halal stock's page is opened, and again once the company files a newer report
or it is 90 days old: a session of the agent's loop (book `reading`) with only
the read-only news and filings tools, paid from its own pool ("readings", $8 a
month, $2 a day), ending in a stance against the average halal stock over a
year, kept in `stock_readings` with its date and price and never edited. The
page says `deep_dive_status` (ready, writing, paused, failed, off). Its `note`
is the small model's word on what changed since the last reading, written once
the price has moved 3% or news has named the company (at most every six hours,
sooner on an 8% jump; same pool). Its `record` (`portfolio/stock_record.py`)
scores each deep dive, and each note that changed the stance, 3, 6 and 12
months on against the equal-weight average of the names halal that day, from
the stored adjusted closes. Once the inputs' repair has its day, its `sides` count
the readings before and after it; only this answer carries them, and no page shows
them yet.

The board, a stock's page, Find and the Opening carry `late` (`portfolio/late.py`): one
finished sentence when their prices, the halal screen or the news are older than the
trading calendar says they should be, else null. Find's stocks, and those `gone` from the
halal list, carry `because` (`find/because.py`): for each screen where one became halal or
stopped being so, whether our rule moved (`rule`), its own numbers (`company`) or perhaps
both (`either`); absent where nothing is known. A foreign company that passes and is held
back from the bots is `doubtful` in the stored screen, so once starred it is among `gone`,
with `held_back` and its grade.

`/api/trades`, `/api/analytics` and `/api/pnl/daily` read the day trader's configured
account, or the one `account` names (`paper`, `live`); `/api/day-trader/accounts` says
what each holds.

`/api/market/names` (`find/names.py`) is what the phone's search reads: every
name on the newest screen, funds too, with one of six states (passes, unsettled,
left out, fails, unknown, fund), its grade and a sentence saying why.
`/api/market/closes` (`find/closes.py`) is the same names' newest closes, their
year week by week, the splits since 2024 and around when each next reports. It is
one answer for the whole screen, never for one name: whoever keeps a list of
shares works on it where the list is, and this server is not told the list.

The rule lab (`lab/`, `web/routes/lab.py`) keeps files, not tables, in the
data folder (`lab/days`, `lab/rules`, `lab/results`), so it needs no migration
and no other container. Each session of the halal universe since November 2021
is one file of 5-minute bars, previous closes, sector, grade and the first news
since the close (`lab/store.py`); `halal-trader lab backfill` writes the years
before, and the web's process (`lab/writer.py:nightly`, beat `lab.nightly`)
writes each session 20 minutes after its close and puts every rule on it. A
half day ends at 13:00, whatever trades after it. A
rule is a fixed shape (`lab/rules.py`): rank by gain, gap, move since the open
or volume against usual at a buy time, keep the top few after filters, sell at
a time or the close, an optional stop; or the opening-range breakout.
`lab/engine.py` repeats the two pre-registered tests of 2026-12-20
(`research/open_gainers.py`, `research/opening_range.py`) on these files;
sessions before a rule was written down are its test, later ones its paper
(`lab/book.py`). `/api/market/opening` (`lab/opening.py`) shows today's
gainers, losers and names in play from 16-minute-late bars, or the last stored
session, up to that day's own close; `/api/market/lab` lists the rules, `/api/market/lab/{id}` is one
rule's page. `POST /api/market/lab` writes a rule down and tests it in the
background, one test at a time: gated by the token like every write (the phone
reaches it through a fixed reader on the server that sends the token), fixed
choices only, at most 20 a day and 300 in all. No order path reads the lab.

The SPA's
mutations are Halt/Resume (`/api/system/halt`) and the day trader's risk
meter (`/api/system/risk-meter`, `core/risk_meter.py`). Fields that
assumed the bot shared the web's process (`RuntimeView`) are empty in this
deployment and are being replaced by database reads.

## Research (plan Phase 3)

Separate from the live path; nothing here trades.

- `data/`: 10 years of daily SIP bars (raw and adjusted) for a liquidity
  universe plus SPY/QQQ/SPUS/HLAL, monthly bars for every listed and
  delisted stock (the point-in-time universe), and annual SEC
  fundamentals, all from free sources (`halal-trader data`).
- `compliance/`: an in-house AAOIFI-style screen from SEC data with a
  point-in-time verdict history, and the word of the halal funds: SPUS and
  HLAL as their houses publish them each day and as they file them, and
  which companies each could hold (`halal-trader compliance`; the lists of the
  three other funds it reads are kept in the data folder, `fund_lists/`). It is the gate
  both strategies trade behind (`halal/strict.py`). Delisted tickers are
  matched to their filer by name. `compliance preview` screens the newest
  names again and lists whose answer a change would change, storing nothing.
- `research/`: point-in-time backtests (eligible = liquid then x halal
  then) and paper-forward books. Every backtest is a trial in
  `quant_trials`, judged by the Deflated Sharpe Ratio of its returns over
  SPUS across all trials (`halal-trader research`, `quant trials --prefix
  research.`).
- `quant/`: price-range bands and calibration behind the recommendation.
- `foresight/`: forecasts and invented ideas, on paper. `nightly.py` runs in
  the agent's process once the bot's evening run has finished (the day's bars,
  news and filings), or at 04:00 New York without it, once a night, on the
  research pool's budget: new annual reports are read for the customers and
  suppliers they name (`links.py`, kept as `event_facts` of extractor
  `links-v1` and turned into the fields of `domino.py`); Claude gives 40
  stocks a chance of beating the middle halal stock over 5 and 20 sessions
  (`oracle.py`); Claude writes new formulas in a small language that cannot
  look ahead (`machine.py`, `formula.py`) and `exam.py` judges them; one may
  stand on earlier ones as `idea("name")`, written out in full before it is
  stored. Ideas,
  forecasts and wishes are rows of `quant_trials` (`foresight_*`), never
  rewritten; each carries the version of the inputs it was made from
  (`ledger.INPUTS`), and one row says what a new version changed and from which
  night. The pages sent are kept beside the agent's (`prompts/foresight/`).
  `record.py` marks the forecasts and works out the bold book
  (its ten highest, always invested) from them. `learned.py`, a tree model
  over the same inputs, failed its exam and does not run.

## Configuration

`config.py:Settings`, loaded once from the environment and `.env`; every
field is documented in `.env.example` (a test enforces both
directions). Secrets never enter the repo.

## Schema

Alembic is the only schema authority for the bot's tables; `init_db()`
refuses to start on a wrong revision and never runs DDL. The shadow's `hb_*`
tables are created by halabot itself.
