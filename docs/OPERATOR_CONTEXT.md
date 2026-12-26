# Operator context & hard-won lessons

Durable knowledge for any LLM continuing this work — the things that are **not
derivable from the code**: how the operator wants work done, the trading intent
behind the design, open issues that aren't code-fixable, and lessons already
paid for once (don't re-learn them expensively). Distilled from prior working
sessions. Keep it current; delete what goes stale.

---

## Working agreement

Solo home project, "dev mode — no one to review anything." The bottleneck is
throughput, not review.

- **Work directly on `main`.** Commit + push at clean, tested checkpoints
  without asking each time. No PR-review gate.
- **Be autonomous.** "Always keep going." Keep building through the roadmap on
  your own judgment; make the required decisions yourself.
- **The test gate is the quality bar**: `just lint` (ruff), `just typecheck`
  (mypy strict over all of `src/`), `just test`
  (pytest, real Postgres on :5433). All green before every commit.
- **Surface a decision only when it's genuinely operator-only**: spending real
  money, choosing a model/provider, or a destructive/irreversible op. Otherwise
  proceed.
- **Hard invariants that override all of the above** (never violate for
  throughput): paper only until a strategy passes the written capital gates,
  except the small live experiment of 2026-12-15 (both below); halal compliance is non-negotiable (long-only, no short/interest/
  leverage/derivatives); never destabilize the live bot; the `src/halabot`
  engine never trades (see below).

## Direction (decided 2026-10-01)

- **Halal stock trading is the product and is being developed full-time**;
  the refactor aims to *improve* it (edge, universe, execution), not only
  harden it. Open work is tracked in Linear (team Halalbot, `HAL`, synced
  with this repo's GitHub Issues); see CLAUDE.md.
- **Crypto trading is abandoned**; its code is deleted and, since 2026-10-08,
  its tables dropped.
- **Real capital only through staged, pre-signed gates** (paper → small live →
  scale; thresholds in the plan). Until the first gate is signed, everything
  stays paper. A live account would be a cash account (no margin).
- **Free or cheap services first**, paid upgrades only when evidence shows
  they are the binding constraint.
- **Single developer, no PR process**: commit straight to `main`; the
  pre-commit hook and CI are the gate.

## Trading strategy direction (stocks): **fast in, slow out**

Operator decision (2026-05-22), explicitly NOT "fast in, fast out." Motivated by
watching whipsaw bleed a session to ~$565 slippage on $42 net P&L — symmetric
churn kills this bot.

- **Entries can be aggressive**: react to fresh news + a *confirming* price move
  within seconds. The whipsaw guard on entries is the **price-confirmation
  requirement** (must be moving up, not news alone).
- **News contributes to a decision; it does not gate one** (operator, 2026-12-23,
  for the scheduled day-trader). From 2026-10-17 its prompt had made fresh company
  news the only setup, and it bought nothing in its first five live sessions. A
  setup may come from price alone, news alone or both. The measurements against
  chasing stay in the prompt.
- **The bot is shown no live quote and no running volume** (operator, 2026-12-24):
  the free live feed is one small exchange (IEX), 2 to 6% of the shares traded, and
  its gaps read as a thin market with wide spreads. The daily bars are the whole
  market's. Bring them back only from a feed that covers the market.
- **What the day-trader is told was repaired** (end of December 2026; the exact day is
  the first `llm_decisions` row whose `prompt_version` differs from
  the one before). No rule for buying or selling changed. Until then every 09:30 look
  measured the day's move from the close of two sessions ago; the rule against chasing
  was applied to the move since yesterday's close, though it was tested on the move
  since the open with more volume than usual; one economic release, undated, filled the
  block meant for company filings, and none filed after a close could appear; it was not
  told the time; it was told of a trailing stop that does not exist and that a target
  is no ceiling, when the code sells everything there; and the live account read the
  paper account's old reviews. **Looks before and after are not one record.** It is now
  shown the whole market's tape, 16 minutes late and marked so (`trading/tape.py`),
  which gives back today's volume, as a ratio to the usual.
- **Left as they were, for the operator:** whether to switch the trailing stop on at
  the numbers below and stop selling at the target; whether Alphabet's two share
  classes should share one position cap (each has its own 20% today); and ranking the
  20 largest names by today's market value instead of the screen's 36-month average.
- **Exits must be patient**: default trailing stops WIDE (≈2–3% activation,
  1.5–2% trail). Don't tighten on small profits — that exits winners early.
- **Momentum positions are LLM-untouchable.** A position entered on a reactor
  momentum signal (`entry_type='reactor_momentum'`) must not be closed by the
  LLM — only the monitor's rule-based exit (high-water-mark trail or N-bar trend
  break) closes it. The LLM is bad at holding; rule-based monitor exits are good
  at it.
- **Size into conviction**: a fully-confirmed signal (high news score + strong
  price + volume) may size larger than a scheduled-cycle entry.
- ~~Intraday only (must close by EOD)~~ **Superseded 2026-10-02 for event
  trades:** event-driven positions (the reactor, and S2 when it lands) hold
  for **days to weeks**, as long as the trend works. The research on event
  drift points there, and a live account is a cash account, where quick
  round trips on unsettled funds draw broker violations. The scheduled LLM
  day-trader keeps its intraday flatten as the control strategy.
- **The single failure mode to design against**: selling a winner because the
  next 1-min candle is red. Exits require a *structural* break (e.g. close below
  VWAP/20-EMA for N consecutive candles, or drawdown >X% from post-entry high) —
  never any pullback.

## Operator decisions of 2026-10-02

- **Halal screen: the strict option.** The in-house screen applies the
  stricter of AAOIFI and S&P Shariah on every axis (business activities,
  ratios), and treats an index Shariah board's exclusion as a veto. False
  exclusions are acceptable; false passes are not. On 2026-12-22 the operator
  had its gaps repaired (screen v16): weapons makers, small companies whose
  business the code hides, exclusions forgotten when a company shrinks, and fund
  lists two to five months old. The strict rule itself did not change: where the
  two funds differ, the "no" stands. It follows from it that a company no halal
  fund holds waits, `doubtful`, until somebody has read what it does.
  On 2026-12-23 the operator had the money read right too (screen v17), and
  bonds and deposits of any term counted in the 30% cash limit, on the average
  market value of 36 months as before, though it fails companies both halal
  funds hold and whose price has risen fast (Micron).
  Foreign companies are judged since screen v18 on their own annual reports,
  opened one by one (`compliance/foreign.py`). The bots do not buy them: the
  operator turns `FOREIGN_TRADED` on, after the review of 30 January 2027 at
  the earliest, so that the bots under review keep one universe.
- **LLM budget:** superseded on 2026-12-15 (see "LLM provider" below).
- **News:** live news moves to Alpaca, then Benzinga's feed and the one the
  research is backtested on; Finnhub stays as a fallback. Since 2026-11-17 the
  same feed carries fiscal.ai's articles only: an hour or two behind the news,
  sent in half-hourly batches, and filed by bare ticker, so foreign companies
  stand under US ones (`events/publishers.py`). Benzinga backtests say nothing
  about it, the reactor's record since is no test of fast news, and the
  earnings figures read from headlines end on 2026-11-13.

## Operator decisions of 2026-10-09

- **Technology focus, everywhere.** The application concentrates on
  technology companies: software & internet, computer hardware, and
  semiconductors with chip equipment (the screen's industries grouped as
  Technology in `halal/sector_limits.py`). The **core** became tech-only
  (`strict_core.SECTOR`): the 100 largest halal tech names, cap-weighted, from
  its rebalance of 2026-10-12 (`RULE_SINCE`). Its forward book "core" restarted
  on the tech rule; the broad book continues as `core-broad`, and the
  live-money gate's 20-day record restarts with the new book.
- **The engine becomes context- and industry-aware, the LLM a tech-industry
  expert**, measured before it trades (`events tech-score` / `tech-eval`).
- **The news reactor is to be improved, not removed.** Its pre-registered
  minute-bar test failed as built (buying 60 s after positively scored
  headlines lost 0.30% the same day, t -12, net of cost), and so did three
  rebuilt variants (earnings catalysts at the first tradable price, peer
  read-through, negative news as an exit). Its entries run **in shadow**
  until one passes: every gate still runs, nothing is placed, and each
  decision is kept in `reactor_decisions` to measure the next version on.
- **LLM credit:** the OpenRouter account's prepaid balance, not the key's
  limit, is what runs out; the evening run alerts on it.

## Operator decisions of 2026-10-08

- **Both strategies run side by side**, reversing the day-trader's retirement
  of 2026-10-04: the LLM day-trader with its reactor entries (the `ALPACA_*`
  account) and the strict-halal core (the `CORE_ALPACA_*` account), each on
  its own paper account. The operator expects more from the day-trader than
  its first months showed; the core is the measured baseline it has to beat.
  No switch turns either off: the day-trader always runs, the core runs
  whenever its account's keys are set.
- **Zoya removed.** The in-house strict screen is the only halal screen.
- **Mixed-activity sectors need a Shariah board's inclusion** (screen v12):
  restaurants, grocers, convenience, variety and warehouse stores, drug
  stores, grocery wholesale and food manufacturing pass only if SPUS or HLAL
  holds them, since their alcohol, tobacco or pork revenue is not in SEC
  data; otherwise doubtful. Bars and tobacco stores are excluded.

## Operator decisions of 2026-10-27: the day trader's risk meter

The operator wants one control over how much risk the day trader takes
(HAL-13 to HAL-16; the levels are `core/risk_meter.py:LEVELS`).

- **Day trader only.** The core keeps its own rules; the meter never touches
  it, the reactor (in shadow) or the shadow engine.
- **Five levels, 1 Cautious to 5 Max; level 3 is the bot's settings as they
  were** (largest position 20%, five positions, 2% daily loss). Every level is
  long-only and halal-gated; no level adds leverage or a new kind of order.
- **Rolled out in phases.** Phase 1 (done): the level is stored, shown on the
  dashboard and `halal-trader risk status`, set with `risk set` or the
  dashboard, announced on Telegram, and recorded on every buy
  (`trades.risk_level`). It changes no trade. Phase 2 (HAL-14, after the
  HAL-1 review of ~11-02) applies levels 1–3: the prompt takes the level's
  numbers, oversized buys shrink to the level's cap, and the self-review stops
  overriding the limits. Phase 3 opens levels 4–5, still on paper.
- **Level 3 until the 11-02 review**; levels 1–2 open with phase 2.
- **Levels 4–5 unlock only on evidence** (HAL-16): the day trader's entry edge
  over SPY above zero with t ≥ 2 over at least 20 sessions on the decision
  scorecard, and the day trader ahead of the core over the same window.
- **A raise takes effect the next trading day; a cut at the next cycle.** A
  raise can't be a reaction to the day's tape.
- **Drawdown (HAL-12):** the peak is the highest end-of-day equity of the last
  20 trading days, persisted so a restart can't reset it. After a trip, new
  buys stay off until the operator resumes; exits still run.

## Operator decision of 2026-12-15: a small live experiment

The operator wants the day-trader on real money now, with an amount whose
loss does not matter, because a real result is worth more to the work than a
paper one. **No gate was passed and this does not stand in for one**: the
day-trader has not beaten its benchmark, and scaling up still needs G1.

- **Day-trader only**; the core stays on its paper account. Its ledger name is
  `live`, and `trades` and `daily_pnl` carry it, so paper's history never sets
  the live loss limit, statistics or cooldowns.
- **At most $25 in the account** (`LiveModeSettings.max_account_balance_usd`)
  and $5 an order; more money than that halts the bot. A fixed setting, so
  raising it is a commit.
- **Fractions of a share** on the live account only, at least $1.25 an order
  (Alpaca takes none under $1, and the stop must still be sellable). Paper keeps whole shares.
- **An account that could borrow or short is refused at start**
  (`check_live_account`). Alpaca has no cash accounts: under $2,000 the
  multiplier is 1, and `max_margin_multiplier=1` with `no_shorting` set on the
  account keeps it so.
- **Each start needs that day's `LIVE_MODE_CONFIRMATION`.** A restart on a
  later day leaves the bot down until the token is renewed, with any open
  position unmanaged until then.

## Operator decision of 2026-12-16: a halal trading harness

The operator wants the day-trader to become an agent: "improve as much as
possible our trader app, and its trading capabilities, also give it arms and
legs". Agreed order:

1. **Reins** (done 2026-12-16): the drawdown breaker works and survives a
   restart (HAL-12), the self-review no longer moves limits (part of HAL-14),
   and a stop rests at Alpaca under every open trade.
2. **Arms, then legs:** an agent with tools (prices, filings, earnings, news,
   its own record, a test of an idea on stored history) that buys with a
   written thesis, holds for days and asks to be woken (`agent/`, built
   2026-12-16). On the paper account the day-trader leaves when it goes live;
   it idles until that account's keys are its own (`AGENT_ALPACA_*`).
3. **Real money:** after two weeks without faults it takes over the small live
   account. That shows it is safe, not that it makes money.
4. **One tool at a time**, each measured against a twin without it, and
   removed if it doesn't change decisions for the better.

From 2026-12-17 five pairs run instead of one, the four copies on simulated
money: with a single pair, one lucky pick decides which of the two looks better.
On their first day the copies bought what the first pair held, so from
2026-12-19 each copied pair trades its own two-thirds of the halal stocks,
drawn by lot and the same for its agent and its twin (`agent/worlds.py`).

Why the twin: every test of ours on public information (HAL-7) found no edge,
and a six-month record of two LLM trading fleets (arXiv 2609.05663, crypto)
found none in either, while a stop and target attached at entry helped. A
limit belongs in code at the order path, not in the prompt.

## Predicting, on paper (2026-12-17)

The operator wants the app to predict, not only to play safe, and to try ideas
nobody else has. It is built as a tool with a record (`foresight/`): whatever
claims to see ahead writes it down the night before, and money follows only a
record made that way. Two ideas of ours were tested first and failed: growth in
a company's software downloads does not lead its sales (26 companies, 30
quarters), and December's losers do not rebound in January (2016-2025). So did
a model trained on every input we store (rank correlation 0.013 on 2022-2024,
t 1.1).

**The domino map** (a company its customer's shares will pull along, read from
15,488 annual reports, $6.53) failed too: five tests fixed before any result,
none past the learning years. The links are real: a supplier moves with its
named customers over the same five days (rank correlation 0.19, t 29). What is
left the next day is a trace (0.012, t 1.8), and after it nothing, for halal
and other stored names alike. Large companies' news reaches their suppliers
within a day. Its fields stay available to the idea machine; smaller companies,
which are not in the store yet, are where the published effect was strongest.

## Decisions taken under the operator's delegation (2026-10-04)

The operator asked the agent to take the open decisions itself and to
automate as much as possible. Recorded here so they can be revisited:

- **LLM budget enforced** (always, since 2026-10-08 a fixed setting): a week of observe mode
  peaked at $0.58/day for the live pool against its daily cap, then $3.
- **The LLM day-trader was retired** on 2026-10-04 (+2.5%/yr vs SPUS 18.6%);
  reversed on 2026-10-08, see above. The kill-switch stays for emergencies
  and stops every strategy. The core under
  a halt buys nothing but still sells what the screen no longer holds halal
  (alerted as `core.halted_sells`); `halt --close-all core` liquidates it.
- **The core's live-money gate** (portfolio/readiness.py, checked every
  evening): >= 20 trading days on paper, a run on each of the last 20, a
  monthly rebalance that included sells, tracking error vs its forward book
  < 3%/yr and a cumulative gap < 1 point (both from pre-trade equity), no
  refused, unfilled or partly filled order and no halted run in that window.
  A `core.ready` alert asks for the live keys. The switch (live keys +
  `CORE_PAPER=false` + today's `CORE_LIVE_CONFIRMATION`) is the operator's
  step; the bot and `core run` refuse it unless the paper gate passed, the
  account is a cash account (multiplier 1, no shorting) and its keys are not
  the day-trader's. The bot reads the dated token once, at start: a restart
  on a later day leaves the live core refusing (alerted as `core.refused`)
  until the token is renewed. The first live stage holds at most
  `CORE_LIVE_MAX_NOTIONAL` invested. Live history is recorded as account
  `core-live`, apart from paper's `core`.
- **Paper purification is a rehearsal**: shown, but the compliance status
  only turns to "attention" for an account trading real money.
- **No key rotation needed**: the only tokens in old local logs are retired
  ones; the current Finnhub and FRED keys never reached a log.

## LLM provider: Claude, on the operator's own key (2026-12-15)

The operator's decision, replacing GLM-5.2 via OpenRouter (sole provider from
2026-07-01). What set it off: the OpenRouter balance ran out, and no trading
decision succeeded after 2026-11-13 while every container stayed healthy.

- **What it gives up:** GLM is open-weight, so many hosts serve it and
  `FallbackLLM` could chain a second one. Claude here is a single vendor: an
  Anthropic outage means no-action cycles until it ends. The GLM client stays
  in the code for that. `LLM_MODEL` and `LLM_CLASSIFIER_MODEL` set to
  `z-ai/glm-5.2`, with a funded `GLM_API_KEY`, is the whole way back. (On
  OpenRouter, exclude the SiliconFlow and Databricks hosts: no JSON mode or
  function calling.)
- **Cost:** a trading call is about 13-16k tokens in and a few hundred out,
  about 550 calls a month. Claude costs more than GLM for the trading decision
  and less, on Haiku, for the small calls. The operator's
  budget is $150 a month in all: $50 live (day-trader, reactor, shadow; at most
  $5 a day), $75 for the trading agents, $15 research, $8 the stock pages' deep
  dives (at most $2 a day; taken from the headroom on 2026-12-19), $2 headroom.
  The trading decision runs on Opus 5.5,
  estimated at $33-50 a month. The caps stop the calls.
- **The old paper day-trader's record ends on 5 November 2026.** Answers were
  already failing from the 6th (10 of 26), so its flat line to 16 December is a
  bot that got none. Quote 8 October to 5 November: -2.05% from the close of
  7 October (`halal-trader ledger performance --account paper --since 2026-10-07
  --until 2026-11-05`; without the dates it measures the account's whole life).
- **Failure mode is silent no-action cycles**, not crashes: watch the first
  live cycle after any provider, model or key change.
- **Out of credit** is a billing problem, not a rate limit. The strategy alerts
  on it (`llm.quota_exhausted`). Claude publishes no balance to an API key, so
  the evening credit check covers only OpenRouter: turn on auto-reload in the
  Claude Console.
- **Scores start over.** A headline score belongs to the model that gave it,
  and only headlines after that model's training count. Claude's series starts
  on 2026-12-01; GLM's stays in the store under its own scorer id.

## Open operator-gated issues (you cannot fix these in code)

1. ~~Halal screening runs in Zoya SANDBOX~~ **Resolved 2026-10-06:** every
   halal gate reads the strict in-house screen (`halal_screen_results`, weekly
   in the evening research run): the core's order boundary, and since then the
   day-trader's and reactor's (`halal/strict.py` via `HalalScreener`), whose
   universe is the screen's 20 largest halal names (`settings.halal.universe_size`). A stale
   (>10 days) or missing screen makes nothing halal. Zoya was removed on
   2026-10-08: the in-house screen is the only one. The old curated 20-name list
   (`DEFAULT_HALAL_SYMBOLS`) is research-only now: seven of its names fail the
   strict screen.
2. **Chronic ~100% stock reconcile drift** is **ledger hygiene, not a trading
   bug** — the cycle and the monitor both decide off *broker truth*, not the DB
   ledger. Root cause was inconsistent exit recording; it's fixed *forward* (the
   monitor now writes a `filled` SELL row on every exit and clamps sells to the
   broker-held long qty, so it can't go short even on a corrupted ledger). A
   historical backlog of phantom rows remains. Clearing it needs
   `halal-trader reconcile fix-drift --apply`, which is **DESTRUCTIVE** (writes
   synthetic RECONCILE-ADJ rows) and **operator-gated — do NOT auto-run**;
   dry-run (no `--apply`) is safe to preview. **Do not unilaterally change
   `core/reconcile.py:_aggregate_stocks_positions`** — it's shared with the
   destructive fix-drift tool and an "open-buys-only" detection model breaks
   fix-drift's reduce path. See git history around commits e685886/6b35d69 for
   why a clean-looking refactor was reverted.
3. **Claude API credit** — running out is a top-up in the Claude Console, not a
   code fix.

## The `src/halabot` shadow engine — safety + lessons

A strangler-fig rebuild (`src/halabot/`, sibling to legacy `halal_trader/`,
shared Postgres via isolated `hb_` tables outside the Alembic chain). Spec:
`docs/REARCHITECTURE.md`. An always-on **Sense→Understand→Convict→Act** engine
around a persistent per-asset `BeliefState`.

**Safety invariant — do not violate:** the engine is **shadow-only / read-only**;
the `execution/` layer is **DORMANT** (`app.build_engine` never imports it — a
dormancy test enforces this). Live trading only arms via `ENGINE_LIVE` + a dated
`ENGINE_LIVE_TOKEN`, and only after the Phase-3 significance gate passes. **Keep
`ENGINE_LIVE` unset.** Halal is a hard gate on entry AND holds. Quality bar:
`ruff`/`mypy`(strict)/`pytest tests/halabot/` all green (needs Postgres :5433).

**Hard-won engineering lessons (paid for once — don't repeat):**

- **Validate every edge change with `halabot backtest` before shipping it
  default-on.** The bar-cache (`--cache-write`/`--cache-read`) + disjoint
  out-of-sample splits (`--oos-splits N`) are the methodological backbone —
  they killed re-fetch drift between A/B arms (comparing across separate live
  invocations is INVALID — each re-fetches different bars) and exposed
  nested/overlapping windows masquerading as independent evidence.
- **Nested/overlapping windows oversell.** Always OOS on *disjoint* windows
  before trusting a default-on change.
- **Market-relative signals pay off; per-asset technicals don't.** What SHIPPED
  ON and survived disjoint-OOS: the **market-regime gate** ("don't fight the
  tape" — block buys while SPY < its 50-bar SMA) and **relative-strength vs
  SPY**. What was **NO-GO**: a structural/breakout regime signal (Donchian
  breakout entries *lose* in 4/5 windows), and the Appendix-H exit ladder (a
  trailing stop fights the conviction-decay slow-out and exits winners early —
  conviction-decay IS the slow-out).
- **Conviction is already near-optimal; the edge is better INPUTS, not
  reshaping conviction.** Conviction predicts wins (sharp threshold ~0.40) but
  every *mechanical* lever to exploit it fails its A/B (convex sizing, raising
  the entry band, forecaster reweighting). Don't chase post-hoc conviction
  reshaping; add better signals instead.
- **Chronos foundation-model forecaster** (`forecaster_enabled`, `[ml]` extra)
  shipped ON — cleanest OOS profile of any edge (helps in aggregate, never
  hurts a disjoint window); loads lazily and degrades to a silent no-op without
  `[ml]`/weights, so default-on can't crash the engine.
- **Known limitation**: `EvidenceRegimeClassifier` regime is *circular at entry*
  — `signed>0 → TRENDING_UP` is derived from the same weighted evidence sum that
  drives conviction, so every entry is `trending_up` (BREAKOUT never emitted).
  This is why market-relative + structural signals were explored as
  non-circular inputs.
- **The merge-dedup bug**: evidence merge must key on `(source, event_id)`, not
  `event_id` alone — the latter silently dropped all-but-the-first interpreter's
  evidence per bar (the engine ran on ~1 signal). Don't reintroduce it.
- **Finding dead code here**: run static import-reachability from the entrypoints
  (`halal_trader.cli`, `halabot.cli`/`app`, the FastAPI `create_app`), NOT grep —
  a large removed "wave" dead-code layer cross-referenced itself, so grep shows
  false "live". (That cleanup already happened; `halal_trader` is the actual live
  single-user paper bot only.)
- The LLM everywhere in halabot is now **GLM-5.2** (via `create_llm`), not the
  OpenAI backend the older code comments mention. The sparse LLM touches (thesis
  writer, news scorer) degrade to no-ops if the LLM can't init (INV-1: an
  LLM-down run still updates beliefs).

## Advisory features — these NEVER trade

- **Daily "stock of the day" recommendation** (`recommendation/engine.py`, CLI
  `halal-trader recommend`, `/api/recommendation`, dashboard page, 09:05 ET job):
  an LLM picks the single most-promising halal stock from the 30 largest names
  the strict in-house screen passes (no pick when the screen is stale). A failed
  run retries once after 15 minutes. Advisory only — kept out of the execution
  path entirely.
- **Belief Board** (`/beliefs` on the :8082 dashboard): renders the shadow
  engine's live per-asset beliefs + decision stream. Advisory only.
