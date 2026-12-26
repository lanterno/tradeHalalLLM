"""Plain sector names from the SEC's industry (SIC) descriptions.

The screen keeps each filer's SIC description ("Services-Prepackaged
Software"), which is precise and unreadable on a phone. This folds the
roughly 300 descriptions seen in the universe into about fifteen sectors a
person would name. Order matters: the first rule with a keyword at the
start of a word wins, so specific rules ("semiconductor") sit above broad
ones ("electronic"). A "(No ...)" clause is ignored: it says what the code
excludes.

``sector_of`` reads the filed industry alone. The day-trader's sector cap
(halal/sector_limits.py), the lab's stored sessions and the pre-registered
research are built on it, so it does not move. ``company_sector`` is what a
person sees and what a company is compared with (the board, the stock page's
medians, Find, the core's page, the weights on Home and Risk): the same, corrected
company by company where the filed industry puts it among strangers. Nothing trades
on ``company_sector``. ``shown_sector`` is the same answer for whoever holds a
sector already read from the filing, as the lab's stored sessions do (the Opening).
"""

from __future__ import annotations

import re

OTHER = "Other"

# fmt: off
_RULES: tuple[tuple[str, tuple[str, ...]], ...] = (
    # Electrical-equipment makers (GE Vernova, Emerson's peers) would read as
    # computer hardware through "electronic" below.
    ("Industrials", (
        "electronic & other electrical",
    )),
    ("Retail", (
        "retail", "eating", "catalog", "mail-order", "wholesale",
    )),
    ("Semiconductors", (
        "semiconductor", "printed circuit",
    )),
    ("Software & internet", (
        "software", "computer programming", "data processing", "computer processing",
        "computer integrated", "information retrieval", "business services", "computer related",
    )),
    ("Computer hardware", (
        "computer", "electronic", "communications equipment", "telephone & telegraph apparatus",
        "photographic", "office machines", "instruments for meas", "measuring",
        "laboratory analytical", "optical", "calculating",
    )),
    ("Healthcare", (
        "pharmaceutical", "biological", "medical", "medicinal", "surgical", "dental", "health",
        "hospital", "diagnostic", "ophthalmic", "x-ray", "electromedical", "in vitro",
        "doctors", "clinics", "nursing",
    )),
    ("Autos", (
        "motor vehicle", "auto dealers", "tires",
    )),
    ("Energy", (
        "petroleum", "crude", "natural gas", "oil & gas", "oil and gas", "coal", "drilling",
        "pipe lines", "gas transmission", "royalty",
    )),
    ("Utilities", (
        "electric services", "electric & other", "water supply", "gas distribution",
        "cogeneration", "sanitary", "gas & other services",
    )),
    # Nike files as "Rubber & Plastics Footwear": a shoe maker, not a plastics one.
    ("Consumer goods", (
        "footwear",
    )),
    ("Materials & mining", (
        "mining", " ores", "metal", "steel", "chemical", "plastic", "paper", "glass", "cement",
        "lumber", "wood", "nonmetallic", "fertilizer", "paints", "rolling", "smelting",
        "industrial inorganic", "industrial organic", "quarrying", "aluminum", "concrete",
    )),
    ("Real estate", (
        "real estate", "operative builders", "lessors", "land subdividers",
        "nonresidential buildings",
    )),
    ("Financials", (
        "bank", "insurance", "finance", "credit", "security", "investment", "savings",
        "brokers", "loan", "trust", "holding offices", "patent owners",
    )),
    ("Communications & media", (
        "telephone communications", "radiotelephone", "cable", "television", "broadcasting",
        "communications services", "motion picture", "newspapers", "periodicals", "books",
        "advertising", "publishing",
    )),
    ("Transport", (
        "air transportation", "air courier", "airports", "railroad", "trucking",
        "water transportation", "freight", "courier", "transportation services", "deep sea",
        "pipe line",
    )),
    ("Consumer goods", (
        "food", "beverage", "bottled", "soft drinks", "malt", "wines", "candy", "dairy", "meat",
        "cosmetic", "perfume", "soap", "apparel", "garment", "furnishings", "footwear", "shoes",
        "household", "furniture", "toys", "games", "sporting", "jewelry", "tobacco", "hotels",
        "motels", "amusement", "recreation", "personal services", "educational", "cigarettes",
        "textile", "knitting", "watches", "cutlery", "home", "grain mill", "fats & oils",
        "poultry", "canned", "sugar", "confectionery", "agricultural prod", "leather",
        "carpets", "cleaning", "motorcycles",
    )),
    ("Industrials", (
        "machinery", "equipment", "engines", "construction", "contractors", "industrial",
        "electrical", "pumps", "valves", "tools", "conveyors", "elevators", "ball & roller",
        "refrigeration", "heating", "engineering", "guided missiles", "ordnance", "fabricated",
        "management services", "staffing", "help supply", "facilities support", "detective",
        "services-", "miscellaneous manufacturing", "aeronautical", "aircraft", "ship & boat",
        "navigation", "air-cond", "refrig", "refuse", "waste", "switchgear",
        "motors & generators", "wire", "auto controls",
    )),
)
# fmt: on


def _pattern(keyword: str) -> re.Pattern[str]:
    # A keyword matches at the start of a word only: "eating" must not find
    # "Heating", nor "paper" "Newspapers". It may run on ("paper" finds
    # "Paperboard", "metal" "Metals").
    return re.compile(r"(?<![a-z])" + re.escape(keyword.strip()))


_PATTERNS = tuple((sector, tuple(_pattern(k) for k in keywords)) for sector, keywords in _RULES)
# "(No Computer Equip)", "(No Diagnostic Substances)": what a code excludes
# is not what the company does.
_NEGATED = re.compile(r"\(\s*no\b[^)]*\)")


def sector_of(sic_description: str | None) -> str:
    text = _NEGATED.sub(" ", (sic_description or "").lower())
    for sector, patterns in _PATTERNS:
        if any(p.search(text) for p in patterns):
            return sector
    return OTHER


# Companies whose filed industry says the wrong thing, placed after GICS and
# their business (the halal list of November and December 2026, read name by
# name). Lam Research files as "special industry machinery", Qualcomm as radio
# equipment, Fastenal as a hardware store: beside those neighbours "cheap for
# its sector" would mean nothing.
_COMPANIES: dict[str, str] = {
    **dict.fromkeys(
        ("LRCX", "KLAC", "TER", "ACLS", "QCOM", "ENTG", "OLED", "PI"), "Semiconductors"
    ),
    **dict.fromkeys(("PANW", "ROP", "IT"), "Software & internet"),
    # Contract makers, connectors, glass fibre, optics and scanners.
    **dict.fromkeys(
        ("FLEX", "JBL", "TTMI", "PLXS", "TEL", "GLW", "ZBRA", "NOVT", "VIAV", "AAOI", "LASR"),
        "Computer hardware",
    ),
    **dict.fromkeys(
        (
            "A",
            "WAT",
            "ILMN",
            "RVTY",
            "BRKR",
            "BIO",
            "TXG",
            "DHR",
            "MCK",
            "CAH",
            "HNGE",
            "DOCS",
            "TMO",
        ),
        "Healthcare",
    ),
    **dict.fromkeys(
        (
            # filed as instruments, electronics or software
            *("MMM", "FTV", "VLTO", "ROK", "MIR", "ESE", "HUBB", "VRT", "MRCY", "PL", "BMI"),
            *("RBA", "PSN", "NXT", "OSK", "ECG"),
            # filed as metal, plastic or household goods
            *("DOV", "LECO", "SPXC", "CR", "WTS", "NPO", "VMI", "MLI", "AWI", "TREX", "WMS"),
            *("HXL", "SNA", "TTC", "AOS", "CTAS", "UNF"),
            # distributors to trades and factories, filed as shops
            *("FAST", "GWW", "CNM", "FERG", "WSO", "MSM", "AIT", "SITE"),
        ),
        "Industrials",
    ),
    **dict.fromkeys(("ECL", "CTVA", "RGLD", "RS"), "Materials & mining"),
    **dict.fromkeys(("CNR", "TDW"), "Energy"),
    **dict.fromkeys(("GRMN", "BFAM", "DHI", "PHM", "NVR"), "Consumer goods"),
    "WRBY": "Retail",
    "IMAX": "Communications & media",
}

# Every name a sector may have, for whoever offers them as a choice.
SECTORS: tuple[str, ...] = (*dict.fromkeys(sector for sector, _ in _RULES), OTHER)


def company_sector(symbol: str, sic_description: str | None) -> str:
    """The sector ``symbol`` is shown in and compared within."""
    return shown_sector(symbol, sector_of(sic_description))


def shown_sector(symbol: str, filed_sector: str) -> str:
    """``company_sector``, from the sector its filed industry gives (``sector_of``)."""
    return _COMPANIES.get(symbol.upper()) or filed_sector
