# Data alarm: the jobs ran, but the news, the filings or the answers did not come

**Severity:** WARN
**Triggers when:** on a pass of the web's watchdog, `web/data_alarm.py` finds
that the last session (judged from 02:00 New York time the next day) lacks one
of these:

| Message | Means |
|---|---|
| News from *publisher* is missing | Fewer articles than its fixed floor (`COUNTED_ON`: 200, or 100 on a half day and from 24 to 31 December), or none reached the live feed while the market was open and all came with the evening's refill |
| Company filings were not read | No full reading of the halal, held and watched companies at the SEC since that session's close |
| The day trader has no answers | Not one usable answer from its model all session, or it never asked. Not sent while the kill-switch is on |
| Trading agents have no answers | The named books had no session with a usable answer. The copied pairs are excused once their share of the month's budget is spent |

It comes again every day, weekends and holidays too, until a later look finds
the condition met; then one "No longer true" message follows. A session that is
excused (kill-switch on, agent switched off, the copies' budget spent) proves
nothing: an open alarm then goes quiet but stays open. Weekends and
holidays themselves are never judged. The open alarms are in the
`web.watchdog` heartbeat's `data`, with the day each was last sent.

One false message is known: a kill-switch that was on for a whole session and was
cleared before 02:00 leaves no trace of when, so that session looks unasked.

## Do

* **News**: count the last days by publisher. If another name has taken its
  place, the feed changed hands: read `events/publishers.py`, decide what the
  bots may be told of the new one, then change `COUNTED_ON` in a commit. Never
  drop a publisher from it only to end the message.

  ```sql
  SELECT published_at::date, payload->>'publisher', count(DISTINCT source_id)
  FROM events WHERE kind = 'news' AND published_at > now() - interval '10 days'
  GROUP BY 1, 2 ORDER BY 1;
  ```
  If the message says that the articles came only with the evening's refill, the
  provider is well and the bot's own polling failed: look for
  `StockNewsEventReactor poll error` in the trader-stocks log.
* **Filings**: the evening run's `research.failed` names the companies it could
  not read. They are read again before each agent session and each evening.
* **Answers**: `halal-trader llm-decisions list`, `halal-trader agent status`.
  An unpaid model account is the usual cause; otherwise look for a tripped
  drawdown breaker or a bot that is down.

---

_Last reviewed: 2026-12-26_
