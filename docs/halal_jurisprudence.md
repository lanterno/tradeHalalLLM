# Halal Jurisprudence Handbook

This document is the project's rulebook for which financial products
are permissible (halal) under Sharia law and the criteria the
screeners use to decide. The bot's `halal/explainer.py` cites
section numbers from this file when it explains a trade decision —
operators (and a future scholar reviewer) can trace every
compliance ruling back to the section that produced it.

This handbook is not a substitute for a personal scholar. It encodes
**one** widely-followed methodology (AAOIFI default with optional
operator-selectable variants) and surfaces every disagreement as a
configuration choice the operator owns. A borderline case is not
halal: the bot does not buy it, and no override exists.

> **Reviewing this handbook:** the project commits to a quarterly
> review by an independent scholar. The "Last reviewed" footer at the
> bottom records the most recent review date and the scholar's
> name (when public consent is given).

---

## Section 1: Foundational prohibitions

These are the hard floors under every methodology in this handbook.
A trade that violates any of them cannot be reached by any operator
configuration; the screen refuses the symbol whatever the
configuration (Section 6).

### 1.1 Riba (interest)

Any product that pays or charges interest as a function of the
holding period itself is forbidden. This rules out:

- Conventional bonds and preferred shares paying interest coupons.
- Margin / leverage products that charge a periodic interest
  rate to hold the position.

The screen catches interest-bearing debt and interest income through
the financial ratios (Section 2).

### 1.2 Maysir (gambling)

Pure speculation with no underlying productive activity is
forbidden. The line between speculation and investment isn't
binary; the bot's screening catches the most-clear cases:

- Leveraged perpetual futures with no underlying delivery
  obligation.
- Prediction markets whose payouts depend on event outcomes
  unrelated to a real-world economic activity.

The bot **does not** trade leveraged products: it is long-only
(`core/long_only.py`), never shorts, and the core portfolio's live
gate requires a cash account with no margin. This is the strongest
mechanical guarantee against Maysir.

### 1.3 Gharar (excessive uncertainty)

Contracts whose value depends on future events outside the
underlying — or where the underlying isn't deliverable — fall
under Gharar. Practical implications:

- Naked options and naked swaps are forbidden.
- Synthetic assets whose backing is unverifiable.

### 1.4 Prohibited industries

Companies whose primary revenue is from forbidden activities:

- Alcohol production / distribution
- Conventional banking, insurance, and lending (interest-based
  finance)
- Pork production
- Adult entertainment
- Conventional gambling and casinos
- Tobacco
- Conventional weapons (the bot does not exempt
  defense-contractor primes): weapons, munitions, warships and combat
  aircraft, and what is made for them. Ordinary goods an army also
  buys, and purely protective gear, are not meant.

The in-house screen (`compliance/aaoifi.py`) rejects these by the
company's SEC SIC code, conservatively (casinos *and* general hotels,
since SIC 7011 does not separate them), and every exclusion names its
reason. Where a code files a forbidden business beside a permissible
one, the company is named instead, from its own annual report
(`compliance/exclusions.py`), or needs a halal fund's word (Section 6).
Until screen v16 (22 December 2026) weapons were on this list and in no
rule: Kratos and AeroVironment passed. What was read, company by company,
is in [`halal_reads/2026-12-22.md`](halal_reads/2026-12-22.md) and
[`2026-12-23.md`](halal_reads/2026-12-23.md); foreign companies are in
[`2026-12-26.md`](halal_reads/2026-12-26.md).

---

## Section 2: AAOIFI financial ratios (default profile)

The Accounting and Auditing Organization for Islamic Financial
Institutions (AAOIFI) publishes the most-cited international
standards for Sharia screening. Standards 21 and 30 set the
financial-ratio bars the bot's screen builds on; where S&P Shariah
is stricter, the stricter bar applies (Section 6).

### 2.1 Interest-bearing debt ≤ 30% of market cap

Companies whose interest-bearing debt reaches 30% of their market
capitalisation are **not halal**. Tightening this further is a
scholar's prerogative; the bot keeps the 30% bar.

Market capitalisation is the shares outstanding times the average
month-end price of the last **36 months** (S&P's method), or today's
price where there is under a year of history. It is deliberately a
backward-looking average rather than spot price: a price spike on the
screening day moves it little.

### 2.2 Non-permissible income ≤ 5% of total revenue

A small amount of non-Sharia-compliant revenue (e.g. an interest
sweep on operating cash, a sliver of revenue from a non-core
unrelated subsidiary) is tolerated *if* the operator commits to
purifying the proportionate share of any capital gain (Section 5).

### 2.3 Interest-bearing deposits and securities ≤ 30% of market cap

AAOIFI 21, clause 3/4/3: "the total amount of interest-taking deposits,
whether short-, medium- or long-term, shall not exceed 30% of the market
capitalization of total equity". S&P held its Shariah indices to 33%, on a
36-month average market value, and moved to 30% on 21 September 2026
(announced on 20 August). A company already in an S&P index may stand up
to two points over for a while; the bot's screen has no such slack.

The screen counts cash, deposits and bonds of any term. Until screen v17
(December 2026) it left out what falls due after a year.

Accounts receivable are held separately to 49% (Section 6).

### 2.4 Implementation in the bot

`compliance/aaoifi.py` applies the ratios to SEC filings, taking the
stricter of AAOIFI and S&P Shariah on every axis (Section 6):

```python
DEBT_LIMIT = 0.30           # interest-bearing debt / market cap
CASH_LIMIT = 0.30           # cash + interest-bearing securities / market cap
IMPURE_INCOME_LIMIT = 0.05  # impermissible income / revenue
RECEIVABLES_LIMIT = 0.49    # accounts receivable / market cap (S&P)
```

Anything that cannot be computed makes the verdict `doubtful`, which
is not halal: the screen fails closed rather than letting a partial
filing approve a company.

---

## Section 3: Asset-class rulings

### 3.1 Equities

Stocks are screened by the in-house AAOIFI-style screen
(`compliance/aaoifi.py`, run by `compliance/runner.py`) from SEC
filings:

- Section 1.4 business-activity exclusions.
- Section 2 financial ratios.

Its verdicts are checked weekly against the holdings of the SPUS and
HLAL halal ETFs. Half the companies that pass their numbers are held by no
halal fund, and a SIC code cannot say what they do: from 18 December 2026
such a pass counts only for a company somebody has read
(`compliance/businesses_read.py`). A new one is `doubtful` until then, and
the weekly check names it.

### 3.2 Commodities (gold, silver)

Gold and silver are explicitly permissible for halal trade per
classical jurisprudence — the prophet's hadith about fair
weight-for-weight exchange is the foundational ruling.
Modern considerations:

- **Spot-physical-delivery** trades are halal. The bot does
  not currently trade physical commodities.
- **ETFs holding physical gold (GLD / SLV with allocated
  custody)** are permissible.
- **Synthetic / paper gold** (futures with no delivery) is
  Maysir-adjacent and the bot rejects.

Gold and silver are not in the bot's tradable universe.

### 3.3 Sukuk (Islamic bonds)

Sukuk represent fractional ownership of a real asset, with
profit derived from rental / project cash-flow rather than
interest. They are permissible by construction (the structure
is the ruling).

The bot does not trade sukuk.

### 3.4 REITs

Real Estate Investment Trusts are permissible if **and only if**:

- The underlying properties are not used for forbidden
  activities (Section 1.4) — no hotels with bars / casinos,
  no conventional bank office towers where the lessee is a
  conventional bank.
- The REIT's debt structure passes Section 2's ratios.

The in-house screen applies Section 2's ratios to a REIT like any
other company, and fails one whose assets are mostly loans as a
lender.

### 3.5 Foreign companies

Only shares that trade in the United States are screened, the foreign
companies among them included. A company is foreign here when it files a
20-F or 40-F instead of a 10-K, trades as depositary shares, or keeps its
accounts in another currency than dollars.

**Judged on its own annual report, opened by a person**
(`compliance/foreign.py`). The figures SEC shares as data are not used: a
foreign company often files its debt under names they do not carry, and it
then looks free of debt. So each has a row with what its report says, the
exchange rate of the balance sheet's day, and the page and words of every
figure in `halal_reads/`. Without a row, or with one figure missing, it is
`doubtful`, whatever the rest says. A row ends fifteen months after its
balance sheet, or when the company files another annual report.

The first 46 rows are the companies a halal fund held in December 2026
([`2026-12-26.md`](halal_reads/2026-12-26.md)). Two readers did each apart,
and where they differed the report was opened again. That page also says how
a line that mixes bonds with shares, a loan repaid in kind or a payment for
metal still to be mined is counted.

The rules are those of Section 2, with these differences:

- **The value is the whole company's.** One US share may stand for several
  ordinary shares or for part of one. The ordinary shares are divided by the
  number the same report gives, then multiplied by the average US price. A
  split or a consolidation after the report, however small, is applied to the
  count. Where the US price rose by 40% or fell as far in one day, the US share
  may have come to stand for another number of shares without our prices
  showing it, so the company is `doubtful` until somebody has found out why.
- **Leases.** Foreign accounts put every lease among the debts and do not say
  which are borrowing. The company is judged with its leases and without: it
  passes only if both pass and fails only if both fail. Otherwise it is
  `doubtful`.
- **A margin.** Its accounts come once a year and its share count with them,
  so it must stay a tenth under each limit: 27% where the limit is 30%, 4.5%
  where it is 5%, 44.1% where it is 49%. Between the two it is `doubtful`.
- **Interest income** is never taken below the estimate of Section 6.
- **Its business** must be vouched for as any other's: a halal fund holds it,
  under its whole name, or somebody has read what it does. The world funds
  hold a choice of companies, so what they leave out says nothing.

**The bots do not buy foreign companies yet.** One that passes all of this is
kept `doubtful` in the stored screen with that reason, so that no order and no
list of halal stocks can take it. Somebody who looks it up is told that it
passes, with its grade, and that the bots do not buy it. The operator decides
when that changes (`FOREIGN_TRADED`), not before 30 January 2027.

---

## Section 4: Decision states

The screener emits one of three decisions for any symbol; the
audit row (`HalalScreening`) records which.

| Decision | Meaning | Bot behaviour |
|---|---|---|
| `halal` | Compliant under the strict screen | Tradable |
| `doubtful` | Insufficient data, edge case, or borderline; or a foreign company that passes (Section 3.5) | Not bought (Section 7) |
| `not_halal` | Fails one or more hard rules | Refused; never in the candidate set |

The rule is conservative throughout: `doubtful` is not halal, and an
index board's exclusion vetoes a `halal` from the screen (Section 6).

---

## Section 5: Purification

Companies with non-zero `non_permissible_income_max` (Section 2.2)
have a sliver of revenue from non-Sharia-compliant sources —
typically interest on operating cash. Capital gains accrued on
those companies must be purified by donating the proportionate
share to charity.

### 5.1 Per-trade purification

When a position closes profitably, `halal/round_trip_purification.py`
computes:

```
purification_due = max(0, capital_gain) × non_permissible_income_pct
```

The result is recorded in `purification_entries` against the
original trade. **Negative gains do not produce a credit** — the
operator never owes themselves charity from a loss.

### 5.2 Dividend purification ledger

`compliance/purification.py` keeps one ledger per account: for every
dividend on a held position it accrues shares held × dividend per
share × the company's impure-income ratio (5%, the most a passing
company may have, where the screen has none), once per dividend. The
operator records donations against it (`halal-trader purify`); nothing
is marked paid automatically, since that needs explicit acknowledgement
after the disbursement actually settles.

### 5.3 Charity choice

The operator picks the disbursement target. The bot doesn't
prefer any particular charity but the recommended pattern is:

- A reputable Islamic charity (Islamic Relief, Penny Appeal,
  Zakat Foundation) with a public Sharia advisory board.
- A direct disbursement (not an investment vehicle) so the
  funds discharge the obligation cleanly.
- Records retained for tax purposes — purification is **not**
  Zakat, but jurisdictions vary on whether it's tax-deductible.

---

## Section 6: The strict screen

Scholars and index providers differ on edge cases. On 2026-10-02 the
operator chose the strict option: wherever AAOIFI and S&P Shariah
differ, the stricter rule applies, and an index Shariah board's
exclusion of a company is a veto (`compliance/index_veto.py`). In
practice:

- Cash, deposits and bonds of any term are held to 30% of market cap
  (AAOIFI 3/4/3, and S&P since September 2026), and accounts receivable
  to 49% (S&P's fourth ratio while it had one).
- Market cap is shares outstanding times the 36-month average
  month-end price where that history exists (S&P's method), so a
  name near a limit does not flip verdict with every price swing.
- Interest income a company does not report is estimated (cash and
  securities at 5%) rather than taken as zero, and never below what it
  does report of it.
- Borrowing that stands only in the text of a report (a car dealer's loans
  on its stock of cars, royalties sold for cash) is added by hand where it
  is 5% of the company's market value or more
  (`compliance/untagged_debt.py`).
- A REIT whose assets are mostly loans fails as a lender.
- Where a company commonly earns impermissible revenue that SEC data
  does not separate (a restaurant's alcohol, a grocer's, convenience
  store's or drugstore's alcohol and tobacco, pork in processed food, an
  aircraft or instrument maker's weapons, a publisher's adverts),
  passing the ratios is not enough: a halal fund, whose Shariah board
  reviewed the company's revenue, must hold it, or the verdict is
  `doubtful`. So for a company whose own report puts such a part at 5% of
  revenue or more or names it without a size, and where the two funds'
  boards are divided on its main business (`compliance/exclusions.py`).
  Bars and tobacco stores are excluded outright. A company whose report
  somebody has read and found nothing in (`compliance/businesses_read.py`) is
  not doubted for its code. Dutch Bros is not among them: its report says
  that it sells food, and not what food.

What a fund leaves out is an exclusion only if it could have held the
company (`compliance/boards.py`):

- SPUS chooses from the S&P 500, so its silence is a "no" for every
  company of that index, whatever its size, and says nothing of others.
  Where only an old list of the index is at hand, a company as large as
  those SPUS holds is refused too: it may have joined since.
- HLAL chooses from FTSE USA, a list nobody publishes freely: it is taken
  to judge companies from the 20th percentile of the sizes it holds.
- A company that a halal fund of the world outside the United States
  holds (SPWO, UMMA) is not a US company to the index houses: neither
  fund could hold it, and that fund's own Shariah board passed it.
- A company a fund left out when it could have held it does not become
  acceptable by shrinking out of its reach: it stays `doubtful` until a
  halal fund holds it, also if it was failing one of our own numbers on
  the day it was left out.

The funds' lists are read as their houses publish them on the day of the
screen, checked for being whole (`compliance/fund_lists.py`). Where one
fails the check the last one that passed it stands, and with none their
SEC filings, two to five months old.

Only the newest screen counts, and only while it is fresh: a stale
or missing screen makes nothing halal (`halal/strict.py`). Every
verdict is stored with its metrics, so each decision can be audited.

---

## Section 7: Doubtful names

A `doubtful` verdict is treated as `not_halal` at the order boundary:
neither strategy buys the name, and the core sells a holding whose
verdict is no longer `halal`. There is no operator override. The
weekly screen re-runs every name, so a doubt that resolves (filings
arrive, or a halal fund comes to hold the company) clears on its own
at the next screen.

An exception queue for operator approvals existed until 2026-10-08.
Nothing ever fed it and no order path read it, so it never authorised
a trade; it was removed rather than wired, because an approval path
would be a manual override of the strict screen.

---

## Section 8: Audit trail

Every trade carries:

- `halal_screening_id` → `HalalScreening` row recording the
  decision, the source(s), the criteria (JSONB blob with the
  ratios that produced the decision), the cache hit flag.
- For the core portfolio, the screen date each order relied on
  (`core_orders.screen_as_of`), whose verdicts stay in
  `halal_screen_results` per method.

A future scholar reviewer can replay any historical trade and
answer "why was this allowed?" without reading code.

The post-trade `halal/audit.py:export_receipt(...)` builds a
JSON receipt joining the trade row with its screening — used
for compliance reporting, which `halal/signing.py` can sign so an
auditor can verify it without trusting the code.

---

## Section 9: Limits and disclaimers

### 9.1 Methodology, not a fatwa

This handbook encodes one widely-followed methodology. It is
**not** a personal legal opinion (fatwa) for any specific
operator or trade. The operator's personal scholar may
disagree with one or more rulings here; the configuration
options in Section 6 are the lever for adapting.

### 9.2 The kill-switch is not Sharia compliance

The bot's `core/halt.py` kill-switch (engage with `halal-trader
halt --reason "..."`) stops new entries immediately. This is a
*risk control*, not a Sharia-compliance mechanism — engaging
halt does not retroactively un-trade a non-compliant symbol.
That's why the screener runs *before* the strategy, not after.

### 9.3 Real money

The bot trades paper by default (`ALPACA_PAPER_TRADE=true` and
`CORE_PAPER=true` in `.env.example`), and going live needs that day's
confirmation token (`core/safeguards.py`). Fiqh rulings on
paper trading are softer than on live trading — but the screener
applies the same rules either way, so the operator can study
the ruleset's behaviour without a real-money commitment.

---

## References and further reading

- AAOIFI Sharia Standards 21 (Financial Papers, Shares and Bonds)
  and 30 (Financial Indices) — the international framework this
  handbook's screen builds on.
- *Introduction to Islamic Finance* — Mufti Taqi Usmani.
- *Islamic Capital Markets: Products and Strategies* — Kabir
  Hassan & Michael Mahlknecht (eds.).
- S&P Dow Jones Indices, *Shariah Indices Methodology* — the source
  of the strict screen's market-cap averaging and receivables ratio.

---

_Last reviewed: 2026-10-08 (project-internal review); Sections 2.1 and 3.5
rewritten on 2026-12-26. Pending
external scholar sign-off; the handbook sections aim to be
ready for review without further engineering work._
