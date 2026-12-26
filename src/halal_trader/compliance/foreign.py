"""Foreign companies: the accounts somebody has opened, and nothing else.

The screen reads US companies from the tags SEC shares. For a foreign one nothing is read
that way: most file under rules whose shared tags have not come out since 2020, a tag that
is missing hides debt instead of saying there is none (Taiwan Semiconductor's bonds are 96%
of what it owes), and one in five annual reports never reached SEC's facts service. So each
company here has the figures of its annual report as a person found them, one row a company,
and a foreign company without a row is doubtful, whatever else is known of it.

A row is written from the report's own pages:

* ``debt``: everything it borrowed at interest, with its bonds; ``leases`` apart, as foreign
  rules do not part a rented office from a machine bought in instalments. The screen judges
  it with them and without, and passes or fails it only when both say the same
  (``aaoifi.screen``);
* ``cash``: cash, deposits and every security that earns interest, whatever its term. A line
  that mixes bonds with shares counts whole, and ``cash_with`` says so;
* ``receivables``, ``revenue``, and ``interest``: the largest figure the report names for
  the interest it earned. Our estimate of 5% on its cash stays the least it can be;
* ``shares``: the ordinary shares that share in its profit, all classes, without those it
  holds itself; and ``per_us_share``: how many of them one US share stands for, **in the
  same report**. A later change shows in the US price as a split and is applied to both;
  a newer ratio beside this report's count would be applied twice.

Amounts are in millions of the report's currency as printed, shares in millions. A figure
the report does not give is None, never 0: a nought is a figure somebody saw. Each one's
page and words are in docs/halal_reads/, on the page of the day it was ``read``, one line
a figure, called as in ``FIGURES``: ``| TSM | debt | 1,032,988 | page F-5 | "..." |``
(tests/test_foreign.py looks each one up).

``per_dollar`` is how much of the currency one dollar bought at the period's end, from the
Federal Reserve's H.10 release; ``per_dollar_ecb`` the same from the European Central Bank,
which must agree within 1%. Mind the way round: H.10 prints euros and pounds as dollars for
one of them, so turn those over (``problems`` refuses a rate that looks upside down).

``jumps_seen``: the sessions its US price rose by 40% or more, or fell as far (to 1/1.4), and
somebody has found out why. A new ratio that our bars were not adjusted for looks like any
such move, and the old ratio beside the new price is a wrong value; so with a jump that is
not named here the company is doubtful. Name one when the price itself moved, or when the
ratio changed before the report and what is left in the average price makes the company look
smaller than it is.

A row lapses ``GOOD_FOR`` after its period's end, when the company files another annual
report, or amends one after the row was read. Then it is doubtful until somebody opens the
new one.

**No bot buys these companies yet.** One that passes everything is stored as doubtful, with
``FOREIGN_HELD_BACK`` as its only reason and its grade beside the numbers; a person is told
that it passes and that the bots do not buy it (compliance/plain.py). Every order and every
list of halal stocks goes by the stored verdict, so ``FOREIGN_TRADED`` is the one switch.
The operator turns it on, not before 30 January 2027: the bots are being judged on the
stocks they have now.
"""

from __future__ import annotations

from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass, replace
from datetime import date, timedelta
from typing import Any, Final

from halal_trader.compliance.aaoifi import (
    ESTIMATED_YIELD,
    UNOPENED,
    Grade,
    ScreenResult,
    grade,
)
from halal_trader.compliance.successors import lineage

FOREIGN_TRADED = False  # the operator's to turn on, after 30 January 2027
FOREIGN_HELD_BACK: Final = "held back: a foreign company that passes; the bots do not buy these yet"

GOOD_FOR: Final = timedelta(days=456)  # fifteen months
FORMS: Final = ("20-F", "40-F", "10-K")

# Currency -> what one dollar has bought of it since 2022, with room on both sides. The
# range tells a rate from the same rate upside down, or from another currency's.
CURRENCIES: Final[Mapping[str, tuple[float, float]]] = {
    "AUD": (1.20, 1.80),
    "BRL": (4.0, 8.0),
    "CAD": (1.15, 1.60),
    "CHF": (0.70, 1.02),
    "CNY": (6.0, 8.0),
    "DKK": (5.5, 8.0),
    "EUR": (0.75, 1.06),
    "GBP": (0.65, 0.95),
    "HKD": (7.7, 7.9),
    "INR": (74.0, 105.0),
    "JPY": (110.0, 175.0),
    "KRW": (1_150.0, 1_650.0),
    "MXN": (15.0, 23.0),
    "NOK": (8.0, 12.5),
    "SEK": (8.0, 12.0),
    "TWD": (27.0, 35.0),
    "USD": (1.0, 1.0),
    "ZAR": (13.0, 21.0),
}
NOT_AT_ECB: Final = frozenset({"TWD"})  # the central bank gives no rate for it


@dataclass(frozen=True, slots=True, kw_only=True)
class Accounts:
    """One annual report of one company, as somebody read it. None: it does not say."""

    symbol: str  # the US line the ratio is of
    end: date  # the balance sheet's day
    form: str
    filed: date
    read: date  # the day it was opened: its page in docs/halal_reads/
    link: str  # to the report on sec.gov
    currency: str
    per_dollar: float
    per_dollar_ecb: float | None = None
    # millions of ``currency``
    debt: float | None
    leases: float | None
    cash: float | None
    receivables: float | None
    revenue: float | None
    interest: float | None
    # millions
    shares: float | None
    per_us_share: float | None
    # finishes "Cash and bonds: 31.0% of its market value, with ..."
    cash_with: str | None = None
    jumps_seen: tuple[date, ...] = ()

    def usd(self, amount: float) -> float:
        return amount * 1e6 / self.per_dollar

    @property
    def source(self) -> str:
        return f"{self.form} to {self.end}, in {self.currency}"


# What a row must give, and how a reason names it.
FIGURES: Final[Mapping[str, str]] = {
    "debt": "debt",
    "leases": "leases",
    "cash": "cash",
    "receivables": "receivables",
    "revenue": "revenue",
    "interest": "interest income",
    "shares": "shares",
    "per_us_share": "shares to one US share",
}

# CIK -> its row, by name. Written from docs/halal_reads/; ``problems`` checks each.
ACCOUNTS: Final[dict[int, Accounts]] = {
    2809: Accounts(  # AGNICO EAGLE MINES LTD
        symbol="AEM",
        end=date(2025, 12, 31),
        form="40-F",
        filed=date(2026, 3, 19),
        read=date(2026, 12, 26),
        link="https://www.sec.gov/Archives/edgar/data/2809/000110465926032153/aem-20251231xex99d2.htm",
        currency="USD",
        per_dollar=1.0,
        debt=196.271,
        leases=125.199,
        cash=2_874.909,
        receivables=197.375,
        revenue=11_907.851,
        interest=58.144,
        shares=500.0466,
        per_us_share=1,
    ),
    1167379: Accounts(  # ALCON INC
        symbol="ALC",
        end=date(2025, 12, 31),
        form="20-F",
        filed=date(2026, 2, 24),
        read=date(2026, 12, 26),
        link="https://www.sec.gov/Archives/edgar/data/1167379/000116737926000014/alc-20251231.htm",
        currency="USD",
        per_dollar=1.0,
        debt=4_737,
        leases=509,
        cash=2_046,
        receivables=2_500,
        revenue=10_401,
        interest=74,
        shares=487.42792,
        per_us_share=1,
        cash_with="the funds set aside for staff pay",
    ),
    1577552: Accounts(  # Alibaba Group Holding Ltd
        symbol="BABA",
        end=date(2026, 3, 31),
        form="20-F",
        filed=date(2026, 5, 20),
        read=date(2026, 12, 26),
        link="https://www.sec.gov/Archives/edgar/data/1577552/000119312526231755/baba-20260331.htm",
        currency="CNY",
        per_dollar=6.898,
        per_dollar_ecb=6.90042,
        debt=259_996,
        leases=21_726,
        cash=808_874,
        receivables=184_779,
        revenue=1_023_670,
        interest=18_806,
        shares=18_580.374278,
        per_us_share=8,
        cash_with="shares of other companies on the same line",
    ),
    1697862: Accounts(  # ARGENX SE
        symbol="ARGX",
        end=date(2025, 12, 31),
        form="20-F",
        filed=date(2026, 3, 19),
        read=date(2026, 12, 26),
        link="https://www.sec.gov/Archives/edgar/data/1697862/000169786226000032/argx-20251231.htm",
        currency="USD",
        per_dollar=1.0,
        debt=0,
        leases=47.16,
        cash=4_444.877,
        receivables=1_743.271,
        revenue=4_151.316,
        interest=163.091,
        shares=61.883306,
        per_us_share=1,
    ),
    1973239: Accounts(  # ARM HOLDINGS PLC /UK
        symbol="ARM",
        end=date(2026, 3, 31),
        form="20-F",
        filed=date(2026, 5, 26),
        read=date(2026, 12, 26),
        link="https://www.sec.gov/Archives/edgar/data/1973239/000197323926000097/arm-20260331.htm",
        currency="USD",
        per_dollar=1.0,
        debt=0,
        leases=491,
        cash=3_614,
        receivables=1_324,
        revenue=4_920,
        interest=111,
        shares=1_064.055252,
        per_us_share=1,
        jumps_seen=(date(2024, 2, 8),),  # its results
    ),
    1122411: Accounts(  # ASE Technology Holding Co., Ltd.
        symbol="ASX",
        end=date(2025, 12, 31),
        form="20-F",
        filed=date(2026, 4, 1),
        read=date(2026, 12, 26),
        link="https://www.sec.gov/Archives/edgar/data/1122411/000119312526135585/d50802d20f.htm",
        currency="TWD",
        per_dollar=31.37,
        debt=264_096.759,
        leases=8_848.107,
        cash=122_140.03,
        receivables=127_541.508,
        revenue=645_387.71,
        interest=1_879.685,
        shares=4_374.088782,
        per_us_share=2,
        cash_with="shares of other companies and currency contracts on the same lines",
    ),
    937966: Accounts(  # ASML HOLDING NV
        symbol="ASML",
        end=date(2025, 12, 31),
        form="20-F",
        filed=date(2026, 2, 25),
        read=date(2026, 12, 26),
        link="https://www.sec.gov/Archives/edgar/data/937966/000162828026011378/asml-20251231.htm",
        currency="EUR",
        per_dollar=0.85208,
        per_dollar_ecb=0.85106,
        debt=4_390.9,
        leases=251.4,
        cash=15_241.9,
        receivables=3_837,
        revenue=32_667.3,
        interest=223,
        shares=385.417665,
        per_us_share=1,
        cash_with="its loans to a supplier",
    ),
    901832: Accounts(  # ASTRAZENECA PLC
        symbol="AZN",
        end=date(2025, 12, 31),
        form="20-F",
        filed=date(2026, 2, 24),
        read=date(2026, 12, 26),
        link="https://www.sec.gov/Archives/edgar/data/901832/000110465926019130/azn-20251231xex15d1.htm",
        currency="USD",
        per_dollar=1.0,
        debt=27_819,
        leases=1_803,
        cash=5_741,
        receivables=16_504,
        revenue=58_739,
        interest=360,
        shares=1_550.76038,
        per_us_share=1,
        # Its US share was half an ordinary one until then: the average errs low.
        jumps_seen=(date(2026, 2, 2),),
    ),
    756894: Accounts(  # BARRICK MINING CORP
        symbol="B",
        end=date(2025, 12, 31),
        form="40-F",
        filed=date(2026, 2, 27),
        read=date(2026, 12, 26),
        link="https://www.sec.gov/Archives/edgar/data/756894/000119312526079253/d833573dex993.htm",
        currency="USD",
        per_dollar=1.0,
        debt=5_112,
        leases=47,
        cash=7_054,
        receivables=1_750,
        revenue=16_956,
        interest=266,
        shares=1_675.360395,
        per_us_share=1,
        cash_with="a loan it made",
    ),
    1651308: Accounts(  # BeOne Medicines Ltd.
        symbol="ONC",
        end=date(2025, 12, 31),
        form="10-K",
        filed=date(2026, 2, 26),
        read=date(2026, 12, 26),
        link="https://www.sec.gov/Archives/edgar/data/1651308/000162828026011946/bgne-20251231.htm",
        currency="USD",
        per_dollar=1.0,
        debt=1_926.162,
        leases=73.638,
        cash=4_615.782,
        receivables=886.861,
        revenue=5_343.033,
        interest=70.505,
        shares=1_441.075618,
        per_us_share=13,
    ),
    811809: Accounts(  # BHP Group Ltd
        symbol="BHP",
        end=date(2026, 6, 30),
        form="20-F",
        filed=date(2026, 8, 18),
        read=date(2026, 12, 26),
        link="https://www.sec.gov/Archives/edgar/data/811809/000119312526354647/bhp-20260630.htm",
        currency="USD",
        per_dollar=1.0,
        debt=23_625,
        leases=3_496,
        cash=18_831,
        receivables=5_090,
        revenue=58_760,
        interest=573,
        shares=5_080.163098,
        per_us_share=2,
    ),
    1009001: Accounts(  # CAMECO CORP
        symbol="CCJ",
        end=date(2025, 12, 31),
        form="40-F",
        filed=date(2026, 3, 19),
        read=date(2026, 12, 26),
        link="https://www.sec.gov/Archives/edgar/data/1009001/000119312526116229/d34605dex992.htm",
        currency="CAD",
        per_dollar=1.3712,
        per_dollar_ecb=1.36919,
        debt=1_236.405,
        leases=14.933,
        cash=1_214.463,
        receivables=360.312,
        revenue=3_481.933,
        interest=23.172,
        shares=435.457978,
        per_us_share=1,
    ),
    16868: Accounts(  # CANADIAN NATIONAL RAILWAY CO
        symbol="CNI",
        end=date(2025, 12, 31),
        form="40-F",
        filed=date(2026, 2, 4),
        read=date(2026, 12, 26),
        link="https://www.sec.gov/Archives/edgar/data/16868/000001686826000011/cni-20251231.htm",
        currency="CAD",
        per_dollar=1.3712,
        per_dollar_ecb=1.36919,
        debt=21_201,
        leases=429,
        cash=363,
        receivables=1_123,
        revenue=17_304,
        interest=None,
        shares=613.3,
        per_us_share=1,
    ),
    1017413: Accounts(  # CANADIAN NATURAL RESOURCES Ltd
        symbol="CNQ",
        end=date(2025, 12, 31),
        form="40-F",
        filed=date(2026, 3, 26),
        read=date(2026, 12, 26),
        link="https://www.sec.gov/Archives/edgar/data/1017413/000101741326000018/cnq-20251231.htm",
        currency="CAD",
        per_dollar=1.3712,
        per_dollar_ecb=1.36919,
        debt=16_617,
        leases=3_106,
        cash=673,
        receivables=3_999,
        revenue=38_762,
        interest=205,
        shares=2_081.578,
        per_us_share=1,
    ),
    1475260: Accounts(  # CENOVUS ENERGY INC.
        symbol="CVE",
        end=date(2025, 12, 31),
        form="40-F",
        filed=date(2026, 2, 19),
        read=date(2026, 12, 26),
        link="https://www.sec.gov/Archives/edgar/data/1475260/000147526026000008/cve-20251231.htm",
        currency="CAD",
        per_dollar=1.3712,
        per_dollar_ecb=1.36919,
        debt=11_032,
        leases=3_175,
        cash=2_996,
        receivables=3_629,
        revenue=49_696,
        interest=141,
        shares=1_878.142,
        per_us_share=1,
    ),
    717826: Accounts(  # ERICSSON LM TELEPHONE CO
        symbol="ERIC",
        end=date(2025, 12, 31),
        form="20-F",
        filed=date(2026, 3, 12),
        read=date(2026, 12, 26),
        link="https://www.sec.gov/Archives/edgar/data/717826/000119312526104149/d948057dex151.htm",
        currency="SEK",
        per_dollar=9.2227,
        per_dollar_ecb=9.20979,
        debt=32_703,
        leases=7_561,
        cash=93_939,
        receivables=51_337,
        revenue=236_681,
        interest=2_322,
        shares=3_333.349459,
        per_us_share=1,
    ),
    1648416: Accounts(  # Ferrari N.V.
        symbol="RACE",
        end=date(2025, 12, 31),
        form="20-F",
        filed=date(2026, 2, 19),
        read=date(2026, 12, 26),
        link="https://www.sec.gov/Archives/edgar/data/1648416/000164841626000024/race-20251231.htm",
        currency="EUR",
        per_dollar=0.85208,
        per_dollar_ecb=0.85106,
        debt=2_722.073,
        leases=162.147,
        cash=1_492.565,
        receivables=2_164.673,
        revenue=7_145.768,
        interest=162.355,
        shares=177.278893,
        per_us_share=1,
        cash_with="shares of another company on the same line",
    ),
    1308648: Accounts(  # FIRST MAJESTIC SILVER CORP
        symbol="AG",
        end=date(2025, 12, 31),
        form="40-F",
        filed=date(2026, 3, 31),
        read=date(2026, 12, 26),
        link="https://www.sec.gov/Archives/edgar/data/1308648/000106299326001765/exhibit99-2.htm",
        currency="USD",
        per_dollar=1.0,
        debt=292.216,
        leases=16.523,
        cash=937.702,
        receivables=138.293,
        revenue=1_257.157,
        interest=14.695,
        shares=491.322304,
        per_us_share=1,
    ),
    1456346: Accounts(  # FRANCO NEVADA Corp
        symbol="FNV",
        end=date(2025, 12, 31),
        form="40-F",
        filed=date(2026, 3, 19),
        read=date(2026, 12, 26),
        link="https://www.sec.gov/Archives/edgar/data/1456346/000110465926032133/fnv-20251231xex99d3.htm",
        currency="USD",
        per_dollar=1.0,
        debt=0,
        leases=None,
        cash=721.1,
        receivables=241.9,
        revenue=1_822.8,
        interest=42.4,
        shares=192.798692,
        per_us_share=1,
    ),
    1434265: Accounts(  # GENMAB A/S
        symbol="GMAB",
        end=date(2025, 12, 31),
        form="20-F",
        filed=date(2026, 2, 17),
        read=date(2026, 12, 26),
        link="https://www.sec.gov/Archives/edgar/data/1434265/000143426526000014/gmab-20251231.htm",
        currency="USD",
        per_dollar=1.0,
        debt=5_274,
        leases=152,
        cash=1_715,
        receivables=1_134,
        revenue=3_720,
        interest=138,
        shares=61.619003,
        per_us_share=0.1,
    ),
    1709048: Accounts(  # GLOBALFOUNDRIES Inc.
        symbol="GFS",
        end=date(2025, 12, 31),
        form="20-F",
        filed=date(2026, 2, 27),
        read=date(2026, 12, 26),
        link="https://www.sec.gov/Archives/edgar/data/1709048/000170904826000022/gfs-20251231.htm",
        currency="USD",
        per_dollar=1.0,
        debt=1_151,
        leases=556,
        cash=3_989,
        receivables=1_643,
        revenue=6_791,
        interest=159,
        shares=555.888455,
        per_us_share=1,
    ),
    1172724: Accounts(  # GOLD FIELDS LTD
        symbol="GFI",
        end=date(2025, 12, 31),
        form="20-F",
        filed=date(2026, 3, 30),
        read=date(2026, 12, 26),
        link="https://www.sec.gov/Archives/edgar/data/1172724/000162828026021904/gfi-20251231.htm",
        currency="USD",
        per_dollar=1.0,
        debt=2_738.2,
        leases=483,
        cash=1_967.3,
        receivables=380.7,
        revenue=8_751.3,
        interest=46.1,
        shares=894.41854,
        per_us_share=1,
        cash_with="a few unlisted shares on the same line",
    ),
    1131399: Accounts(  # GSK plc
        symbol="GSK",
        end=date(2025, 12, 31),
        form="20-F",
        filed=date(2026, 3, 6),
        read=date(2026, 12, 26),
        link="https://www.sec.gov/Archives/edgar/data/1131399/000113139926000004/gsk-20251231.htm",
        currency="GBP",
        per_dollar=0.74366,
        per_dollar_ecb=0.74264,
        debt=16_890,
        leases=969,
        cash=3_406,
        receivables=7_551,
        revenue=32_667,
        interest=169,
        shares=4_012.550322,
        per_us_share=2,
    ),
    1900304: Accounts(  # Haleon plc
        symbol="HLN",
        end=date(2025, 12, 31),
        form="20-F",
        filed=date(2026, 3, 13),
        read=date(2026, 12, 26),
        link="https://www.sec.gov/Archives/edgar/data/1900304/000110465926027443/hln-20251231x20f.htm",
        currency="GBP",
        per_dollar=0.74366,
        per_dollar_ecb=0.74264,
        debt=8_476,
        leases=133,
        cash=1_324,
        receivables=2_095,
        revenue=11_030,
        interest=78,
        shares=8_906.608002,
        per_us_share=2,
    ),
    1060955: Accounts(  # ICON PLC
        symbol="ICLR",
        end=date(2025, 12, 31),
        form="20-F",
        filed=date(2026, 5, 27),
        read=date(2026, 12, 26),
        link="https://www.sec.gov/Archives/edgar/data/1060955/000162828026038487/iclr-20251231.htm",
        currency="USD",
        per_dollar=1.0,
        debt=3_402.378,
        leases=153.404,
        cash=647.295,
        receivables=1_667.355,
        revenue=8_251.34,
        interest=7.109,
        shares=76.567325,
        per_us_share=1,
        jumps_seen=(date(2026, 2, 12),),  # its accounts under investigation
    ),
    1067491: Accounts(  # Infosys Ltd
        symbol="INFY",
        end=date(2026, 3, 31),
        form="20-F",
        filed=date(2026, 6, 15),
        read=date(2026, 12, 26),
        link="https://www.sec.gov/Archives/edgar/data/1067491/000119312526270520/infy-20260331.htm",
        currency="USD",
        per_dollar=1.0,
        debt=0,
        leases=967,
        cash=4_912,
        receivables=5_797,
        revenue=20_158,
        interest=351,
        shares=4_046.940812,
        per_us_share=1,
        cash_with="the funds it holds",
    ),
    701818: Accounts(  # KINROSS GOLD CORP
        symbol="KGC",
        end=date(2025, 12, 31),
        form="40-F",
        filed=date(2026, 3, 26),
        read=date(2026, 12, 26),
        link="https://www.sec.gov/Archives/edgar/data/701818/000110465926035268/kgc-20251231xex99d3.htm",
        currency="USD",
        per_dollar=1.0,
        debt=738.2,
        leases=20.3,
        cash=1_755.8,
        receivables=167.2,
        revenue=7_051.1,
        interest=73,
        shares=1_199.843037,
        per_us_share=1,
    ),
    1495153: Accounts(  # MakeMyTrip Ltd
        symbol="MMYT",
        end=date(2026, 3, 31),
        form="20-F",
        filed=date(2026, 7, 27),
        read=date(2026, 12, 26),
        link="https://www.sec.gov/Archives/edgar/data/1495153/000119312526318134/mmyt-20260331.htm",
        currency="USD",
        per_dollar=1.0,
        debt=1_394.635,
        leases=11.786,
        cash=783.16,
        receivables=172.193,
        revenue=1_043.991,
        interest=27.149,
        shares=94.058662,
        per_us_share=1,
    ),
    924613: Accounts(  # NOKIA CORP
        symbol="NOK",
        end=date(2025, 12, 31),
        form="20-F",
        filed=date(2026, 3, 5),
        read=date(2026, 12, 26),
        link="https://www.sec.gov/Archives/edgar/data/924613/000162828026015034/nok-20251231.htm",
        currency="EUR",
        per_dollar=0.85208,
        per_dollar_ecb=0.85106,
        debt=3_413,
        leases=1_000,
        cash=7_254,
        receivables=6_036,
        revenue=19_889,
        interest=151,
        shares=5_582.534,
        per_us_share=1,
        cash_with="loans and other holdings its report does not part",
    ),
    1114448: Accounts(  # NOVARTIS AG
        symbol="NVS",
        end=date(2025, 12, 31),
        form="20-F",
        filed=date(2026, 2, 4),
        read=date(2026, 12, 26),
        link="https://www.sec.gov/Archives/edgar/data/1114448/000111444826000004/nvs-20251231.htm",
        currency="USD",
        per_dollar=1.0,
        debt=33_456,
        leases=1_920,
        cash=12_343,
        receivables=11_942,
        revenue=56_674,
        interest=373,
        shares=1_908.151679,
        per_us_share=1,
        cash_with="funds whose holdings its report does not name",
    ),
    353278: Accounts(  # NOVO NORDISK A S
        symbol="NVO",
        end=date(2025, 12, 31),
        form="20-F",
        filed=date(2026, 2, 4),
        read=date(2026, 12, 26),
        link="https://www.sec.gov/Archives/edgar/data/353278/000035327826000012/nvo-20251231_d2.htm",
        currency="DKK",
        per_dollar=6.364,
        per_dollar_ecb=6.35651,
        debt=122_386,
        leases=8_572,
        cash=29_103,
        receivables=90_202,
        revenue=309_064,
        interest=1_269,
        shares=4_443.62472,
        per_us_share=1,
        cash_with="a line its report does not describe",
    ),
    771992: Accounts(  # PAN AMERICAN SILVER CORP
        symbol="PAAS",
        end=date(2025, 12, 31),
        form="40-F",
        filed=date(2026, 2, 18),
        read=date(2026, 12, 26),
        link="https://www.sec.gov/Archives/edgar/data/771992/000077199226000019/paas-20251231_d2.htm",
        currency="USD",
        per_dollar=1.0,
        debt=714,
        leases=138,
        cash=1_364,
        receivables=244,
        revenue=3_619,
        interest=29,
        shares=421.847046,
        per_us_share=1,
        cash_with="shares of mining companies on the same lines",
    ),
    929869: Accounts(  # RELX PLC
        symbol="RELX",
        end=date(2025, 12, 31),
        form="20-F",
        filed=date(2026, 2, 19),
        read=date(2026, 12, 26),
        link="https://www.sec.gov/Archives/edgar/data/929869/000110465926017277/relx-20251231xex15d2.htm",
        currency="GBP",
        per_dollar=0.74366,
        per_dollar_ecb=0.74264,
        debt=7_170,
        leases=97,
        cash=131,
        receivables=2_475,
        revenue=9_590,
        interest=12,
        shares=1_819.061446,
        per_us_share=1,
    ),
    863064: Accounts(  # RIO TINTO PLC
        symbol="RIO",
        end=date(2025, 12, 31),
        form="20-F",
        filed=date(2026, 2, 19),
        read=date(2026, 12, 26),
        link="https://www.sec.gov/Archives/edgar/data/863064/000162828026009531/rio-20251231.htm",
        currency="USD",
        per_dollar=1.0,
        debt=21_931,
        leases=1_586,
        cash=11_145,
        receivables=5_232,
        revenue=57_638,
        interest=465,
        shares=1_625.508214,
        per_us_share=1,
        cash_with="shares and currency contracts on the same line",
    ),
    1038683: Accounts(  # RYANAIR HOLDINGS PLC
        symbol="RYAAY",
        end=date(2026, 3, 31),
        form="20-F",
        filed=date(2026, 6, 22),
        read=date(2026, 12, 26),
        link="https://www.sec.gov/Archives/edgar/data/1038683/000110465926076131/tmb-20260331x20f.htm",
        currency="EUR",
        per_dollar=0.86821,
        per_dollar_ecb=0.86972,
        debt=1_346.6,
        leases=144.9,
        cash=3_577,
        receivables=48.7,
        revenue=15_544.3,
        interest=117.8,
        shares=1_043.931708,
        per_us_share=2,
    ),
    1121404: Accounts(  # Sanofi
        symbol="SNY",
        end=date(2025, 12, 31),
        form="20-F",
        filed=date(2026, 2, 17),
        read=date(2026, 12, 26),
        link="https://www.sec.gov/Archives/edgar/data/1121404/000162828026008403/sny-20251231.htm",
        currency="EUR",
        per_dollar=0.85208,
        per_dollar_ecb=0.85106,
        debt=18_590,
        leases=1_739,
        cash=9_774,
        receivables=11_128,
        revenue=46_716,
        interest=320,
        shares=1_207.539375,
        per_us_share=0.5,
        cash_with="the holdings behind a staff pay plan",
    ),
    1000184: Accounts(  # SAP SE
        symbol="SAP",
        end=date(2025, 12, 31),
        form="20-F",
        filed=date(2026, 2, 26),
        read=date(2026, 12, 26),
        link="https://www.sec.gov/Archives/edgar/data/1000184/000110465926020058/sap-20251231x20f.htm",
        currency="EUR",
        per_dollar=0.85208,
        per_dollar_ecb=0.85106,
        debt=5_792,
        leases=1_684,
        cash=10_252,
        receivables=6_893,
        revenue=36_800,
        interest=428,
        shares=1_167.559048,
        per_us_share=1,
        cash_with="the holdings behind staff pay plans",
    ),
    1329394: Accounts(  # Silicon Motion Technology CORP
        symbol="SIMO",
        end=date(2025, 12, 31),
        form="20-F",
        filed=date(2026, 4, 30),
        read=date(2026, 12, 26),
        link="https://www.sec.gov/Archives/edgar/data/1329394/000119312526197184/d17718d20f.htm",
        currency="USD",
        per_dollar=1.0,
        debt=0,
        leases=14.05,
        cash=277.081,
        receivables=211.546,
        revenue=885.627,
        interest=9.663,
        shares=134.24484,
        per_us_share=4,
        jumps_seen=(date(2026, 4, 29),),  # its results
    ),
    932787: Accounts(  # STMicroelectronics N.V.
        symbol="STM",
        end=date(2025, 12, 31),
        form="20-F",
        filed=date(2026, 2, 26),
        read=date(2026, 12, 26),
        link="https://www.sec.gov/Archives/edgar/data/932787/000093278726000009/stm-20251231.htm",
        currency="USD",
        per_dollar=1.0,
        debt=2_030,
        leases=324,
        cash=4_948,
        receivables=3_710,
        revenue=11_800,
        interest=223,
        shares=888.768152,
        per_us_share=1,
    ),
    311337: Accounts(  # SUNCOR ENERGY INC
        symbol="SU",
        end=date(2025, 12, 31),
        form="40-F",
        filed=date(2026, 2, 26),
        read=date(2026, 12, 26),
        link="https://www.sec.gov/Archives/edgar/data/311337/000110465926020411/su-20251231xex99d2.htm",
        currency="CAD",
        per_dollar=1.3712,
        per_dollar_ecb=1.36919,
        debt=9_987,
        leases=4_517,
        cash=3_650,
        receivables=5_497,
        revenue=48_908,
        interest=192,
        shares=1_193.519494,
        per_us_share=1,
    ),
    1046179: Accounts(  # TAIWAN SEMICONDUCTOR MANUFACTURING CO LTD
        symbol="TSM",
        end=date(2025, 12, 31),
        form="20-F",
        filed=date(2026, 4, 16),
        read=date(2026, 12, 26),
        link="https://www.sec.gov/Archives/edgar/data/1046179/000162828026025362/tsm-20251231.htm",
        currency="TWD",
        per_dollar=31.37,
        debt=1_032_987.7,
        leases=35_428,
        cash=3_253_737.4,
        receivables=282_059.2,
        revenue=3_809_054.3,
        interest=105_739.1,
        shares=25_932.524521,
        per_us_share=5,
        cash_with="some shares, and a line its report does not describe",
    ),
    1190723: Accounts(  # TENARIS SA
        symbol="TS",
        end=date(2025, 12, 31),
        form="20-F",
        filed=date(2026, 3, 31),
        read=date(2026, 12, 26),
        link="https://www.sec.gov/Archives/edgar/data/1190723/000155485526000490/ts-20251231.htm",
        currency="USD",
        per_dollar=1.0,
        debt=305.722,
        leases=143.249,
        cash=3_637.492,
        receivables=2_577.731,
        revenue=11_981.157,
        interest=228.369,
        shares=1_011.823958,
        per_us_share=2,
        cash_with="the funds it holds",
    ),
    1075124: Accounts(  # THOMSON REUTERS CORP /CAN/
        symbol="TRI",
        end=date(2025, 12, 31),
        form="40-F",
        filed=date(2026, 3, 5),
        read=date(2026, 12, 26),
        link="https://www.sec.gov/Archives/edgar/data/1075124/000119312526094222/tri-ex99_1.htm",
        currency="USD",
        per_dollar=1.0,
        debt=2_123,
        leases=249,
        cash=511,
        receivables=1_515,
        revenue=7_476,
        interest=40,
        shares=444.96249,
        per_us_share=1,
    ),
    217410: Accounts(  # UNILEVER PLC
        symbol="UL",
        end=date(2025, 12, 31),
        form="20-F",
        filed=date(2026, 3, 12),
        read=date(2026, 12, 26),
        link="https://www.sec.gov/Archives/edgar/data/217410/000021741026000007/ul-20251231.htm",
        currency="EUR",
        per_dollar=0.85208,
        per_dollar_ecb=0.85106,
        debt=26_271,
        leases=1_326,
        cash=5_721,
        receivables=7_648,
        revenue=50_503,
        interest=398,
        shares=2_179.482192,
        per_us_share=1,
        cash_with="fund holdings and shares on the same line",
    ),
    1033767: Accounts(  # UNITED MICROELECTRONICS CORP
        symbol="UMC",
        end=date(2025, 12, 31),
        form="20-F",
        filed=date(2026, 4, 30),
        read=date(2026, 12, 26),
        link="https://www.sec.gov/Archives/edgar/data/1033767/000119312526193757/d91630d20f.htm",
        currency="TWD",
        per_dollar=31.37,
        debt=72_968.867,
        leases=6_000.846,
        cash=130_198.035,
        receivables=33_731.393,
        revenue=237_553.199,
        interest=2_278.551,
        shares=12_588.156344,
        per_us_share=5,
        cash_with="the funds it holds",
    ),
    1323404: Accounts(  # Wheaton Precious Metals Corp.
        symbol="WPM",
        end=date(2025, 12, 31),
        form="40-F",
        filed=date(2026, 3, 31),
        read=date(2026, 12, 26),
        link="https://www.sec.gov/Archives/edgar/data/1323404/000119312526134908/d56281dex993.htm",
        currency="USD",
        per_dollar=1.0,
        debt=0,
        leases=7.905,
        cash=1_153.593,
        receivables=46.723,
        revenue=2_314.6,
        interest=36.729,
        shares=454.03383,
        per_us_share=1,
    ),
}


def problems(cik: int, a: Accounts) -> list[str]:
    """What cannot be right in a row; a row with any is not used."""
    out = []
    if a.form not in FORMS:
        out.append(f"form {a.form}")
    if not any(
        a.link.startswith(f"https://www.sec.gov/Archives/edgar/data/{c}/") for c in lineage(cik)
    ):
        out.append("its link is not to a filing of this company")
    if not a.end < a.filed <= a.read:
        out.append("the period's end, the filing and the reading are not in that order")
    elif a.filed - a.end > timedelta(days=270):
        out.append("filed over nine months after the period's end")
    if a.currency not in CURRENCIES:
        out.append(f"currency {a.currency}")
    else:
        low, high = CURRENCIES[a.currency]
        if not low <= a.per_dollar <= high:
            out.append(f"{a.per_dollar:g} {a.currency} to the dollar (upside down?)")
        elif a.currency != "USD" and a.per_dollar_ecb is None:
            if a.currency not in NOT_AT_ECB:
                out.append("no second rate")
        elif a.per_dollar_ecb is not None:
            if abs(a.per_dollar_ecb / a.per_dollar - 1) > 0.01:
                out.append("the two rates are over 1% apart")
    given = {name: v for name in FIGURES if (v := getattr(a, name)) is not None}
    if below := [name for name, v in given.items() if v < 0]:
        out.append(f"below zero: {', '.join(below)}")
    if none := [n for n in ("revenue", "shares", "per_us_share") if given.get(n) == 0]:
        out.append(f"nought: {', '.join(none)}")
    if a.per_us_share is not None and not 0.01 <= a.per_us_share <= 100:
        out.append(f"{a.per_us_share:g} shares to one US share")
    # Written in thousands or in units: no listed company has two trillion dollars of any
    # of these, nor 200 billion shares.
    money = ("debt", "leases", "cash", "receivables", "revenue", "interest")
    if a.currency in CURRENCIES and a.per_dollar > 0:
        if large := [n for n in money if n in given and a.usd(given[n]) > 2e12]:
            out.append(f"too large to be in millions: {', '.join(large)}")
    if (a.shares or 0.0) > 200_000:
        out.append("too many shares to be in millions")
    return out


def accounts_at(
    cik: int, symbol: str, as_of: date, reports: Sequence[tuple[str, date]]
) -> tuple[Accounts | None, str | None]:
    """The row a screen of ``as_of`` may read for ``cik``, or None and why there is none.

    ``reports``: the (form, day filed) of the company's annual reports and their amendments,
    from SEC's record of it (``SecClient.annual_reports``). The row's own must be there: a
    report we cannot find, we cannot tell from one that has been replaced.
    """

    def no(why: str) -> tuple[None, str]:
        return None, f"accounts (foreign issuer: {why})"

    a = next((ACCOUNTS[c] for c in lineage(cik) if c in ACCOUNTS), None)
    if a is None or a.filed > as_of or a.symbol != symbol:
        return None, UNOPENED
    if wrong := problems(cik, a):
        return no(f"its row does not hold together, {'; '.join(wrong)}".translate(_BRACKETS))
    if as_of - a.end > GOOD_FOR:
        return no(f"those read are to {a.end}, over 15 months old")
    if (a.form, a.filed) not in reports:
        return no(f"its {a.form} of {a.filed} is not in the record of its filings")
    newer = [
        filed
        for form, filed in reports
        if (a.read if form.endswith("/A") else a.filed) < filed <= as_of
    ]
    if newer:
        return no(f"those read are to {a.end}, and it filed newer ones on {max(newer)}")
    if blank := [name for key, name in FIGURES.items() if getattr(a, key) is None]:
        return no(f"its report gives no figure for {', '.join(blank)}")
    return a, None


_BRACKETS: Final = str.maketrans("()", "[]")  # a reason's own brackets close it


NO_RECORD: Final = "accounts (foreign issuer: SEC did not give the record of its filings)"
_JUMPED: Final = "share count (foreign issuer: its US price jumped on "


def jumped(day: date) -> str:
    """Why its shares cannot be counted since a jump nobody has looked at."""
    return f"{_JUMPED}{day}, and one US share may stand for another number of its shares)"


def row_unused(reasons: Sequence[str]) -> str | None:
    """Why a company that has a row could not be judged on it, where somebody can mend that:
    a newer report to read, a jump to look at. None for a company without a row, and for one
    whose report simply does not give a figure."""
    for r in reasons:
        said = r.removeprefix("not computable: ")
        if said == UNOPENED or "its report gives no figure for" in said:
            continue
        if said.startswith(("accounts (foreign issuer: ", _JUMPED)):
            return said.partition("foreign issuer: ")[2].removesuffix(")")
    return None


def interest_income(a: Accounts) -> tuple[float | None, float | None]:
    """(what it earned in interest, the least it can have been), one of the two, in dollars:
    the figure its report names, or, where that is under our estimate on its cash, only the
    least. Birkenstock names 0.1 million of the 5.2 it received."""
    if a.interest is None or a.cash is None:
        return None, None
    named = a.usd(a.interest)
    return (named, None) if named >= ESTIMATED_YIELD * a.usd(a.cash) else (None, named)


# ── a pass the bots may not use yet ───────────────────────────────────


def hold_back(results: Sequence[ScreenResult], foreign: Collection[str]) -> list[ScreenResult]:
    """Every pass of a ``foreign`` company made doubtful, its grade kept, while
    ``FOREIGN_TRADED`` is off. The last word of a screen: nothing may pass one after it."""
    if FOREIGN_TRADED:
        return list(results)
    return [
        replace(
            r,
            verdict="doubtful",
            reasons=[*r.reasons, FOREIGN_HELD_BACK],
            held_back=graded.letter if (graded := grade("halal", r.metrics)) else "",
        )
        if r.verdict == "halal" and r.symbol in foreign
        else r
        for r in results
    ]


def held_back(verdict: str, reasons: Sequence[str]) -> bool:
    """Whether a stored verdict is a pass that only waits for ``FOREIGN_TRADED``."""
    return verdict == "doubtful" and list(reasons) == [FOREIGN_HELD_BACK]


def grade_shown(
    verdict: str, reasons: Sequence[str], metrics: Mapping[str, Any] | None
) -> Grade | None:
    """The grade a person is shown. For a held-back company it is what its numbers earn,
    where ``aaoifi.grade``, which the lists of halal stocks read, gives none."""
    return grade("halal" if held_back(verdict, reasons) else verdict, metrics)
