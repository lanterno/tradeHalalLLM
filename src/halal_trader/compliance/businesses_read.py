"""The companies whose annual report somebody has opened and found nothing in to list.

A SIC code is coarse, and where no halal fund holds a company the screen's numbers are
all it has: a betting company with little debt would pass. So from ``SINCE`` on a pass
that no halal fund holds counts only for a company named here; until somebody has read
what it does it is doubtful (``index_veto.require_board``), and the weekly check names it
(``validate.weekly_check``).

Every name here has its row in docs/halal_reads/, with a link to the report that was read
(``tests/test_screen_exclusions.py`` checks it). Where a report showed a forbidden part of
5% or more, or of no given size, the company is in ``exclusions`` instead. A company that
a halal fund holds or refuses and nobody has read is in neither: a pass of theirs rests on
that fund, and if it lets go of one, the company waits until somebody has read it.

To add a company, read in its newest report:

* the business section and the table of revenue: what it sells, and any part of it that
  ``exclusions`` would list;
* the balance sheet and the note on debt: all it has borrowed. What no standard tag
  carries, when it is 5% of its market value or more, goes in ``untagged_debt``;
* its interest income of the year, beside its revenue.

Then write its row, and put it here or there. A company that changes its business is on
the wrong list until somebody notices.
"""

from __future__ import annotations

from datetime import date
from typing import Final

from halal_trader.compliance.successors import lineage

SINCE: Final = date(2026, 12, 18)


def known(cik: int | None, as_of: date) -> bool:
    """Whether a screen of ``as_of`` need not ask who has read the company. Before
    ``SINCE`` nobody had read any, and a past screen is not made to say otherwise."""
    return as_of < SINCE or (cik is not None and any(c in READ for c in lineage(cik)))


def cleared(cik: int | None, as_of: date) -> bool:
    """Whether somebody has read the company and found nothing: what its industry code
    says it may hide (``aaoifi.MIXED_ACTIVITY_SIC``) is then answered. Dutch Bros sells
    coffee under the code of restaurants that sell alcohol."""
    return as_of >= SINCE and known(cik, as_of)


# CIK -> the filer's name, by name.
READ: Final[dict[int, str]] = {
    824142: "AAON, INC.",
    1018840: "ABERCROMBIE & FITCH CO",
    1467373: "Accenture plc",
    1144215: "ACUITY INC. (DE)",
    1604028: "ADVANCED DRAINAGE SYSTEMS, INC.",
    927003: "ADVANCED ENERGY INDUSTRIES INC",
    1520262: "Alkermes plc.",
    866291: "ALLEGRO MICROSYSTEMS, INC.",
    1280263: "AMBARELLA INC",
    919012: "AMERICAN EAGLE OUTFITTERS INC",
    1632970: "American Healthcare REIT, Inc.",
    1796209: "APi Group Corp",
    109563: "APPLIED INDUSTRIAL TECHNOLOGIES INC",
    1158114: "APPLIED OPTOELECTRONICS, INC.",
    896622: "APTARGROUP, INC.",
    100591: "ARGAN INC",
    7431: "ARMSTRONG WORLD INDUSTRIES INC",
    879407: "ARROWHEAD PHARMACEUTICALS, INC.",
    1034670: "AUTOLIV INC",
    1113232: "AXCELIS TECHNOLOGIES INC",
    1579428: "Axsome Therapeutics, Inc.",
    9092: "BADGER METER INC",
    12208: "BIO-RAD LABORATORIES, INC.",
    1610250: "Boot Barn Holdings, Inc.",
    1372612: "BOX INC",
    1676238: "Braze, Inc.",
    1743881: "BridgeBio Pharma, Inc.",
    1437578: "BRIGHT HORIZONS FAMILY SOLUTIONS INC.",
    1109354: "BRUKER CORP",
    16160: "CAL-MAINE FOODS INC",
    1530721: "Capri Holdings Ltd",
    2019410: "Caris Life Sciences, Inc.",
    790051: "CARLISLE COMPANIES INC",
    911177: "CASELLA WASTE SYSTEMS INC",
    278166: "CAVCO INDUSTRIES, INC.",
    1341766: "Celsius Holdings, Inc.",
    949157: "CENTURY ALUMINUM CO",
    90896: "Champion Homes, Inc.",
    19584: "CHEMED CORP",
    1486159: "Chord Energy Corp",
    772406: "CIRRUS LOGIC, INC.",
    822818: "CLEAN HARBORS INC",
    215466: "Coeur Mining, Inc.",
    851205: "COGNEX CORP",
    1058290: "COGNIZANT TECHNOLOGY SOLUTIONS CORP",
    1169561: "COMMVAULT SYSTEMS INC",
    900075: "COPART INC",
    1088856: "CORCEPT THERAPEUTICS INC",
    1856525: "Core & Main, Inc.",
    1710366: "Core Natural Resources, Inc.",
    1334036: "Crocs, Inc.",
    1089063: "DICK'S SPORTING GOODS, INC.",
    1582961: "DigitalOcean Holdings, Inc.",
    28917: "DILLARD'S, INC.",
    1261333: "DOCUSIGN, INC.",
    1866581: "Dutch Bros Inc.",
    1773383: "Dynatrace, Inc.",
    1600033: "e.l.f. Beauty, Inc.",
    918646: "EAGLE MATERIALS INC",
    49600: "EASTGROUP PROPERTIES INC",
    1707753: "Elastic N.V.",
    785161: "Encompass Health Corp",
    1463101: "Enphase Energy, Inc.",
    1125376: "ENSIGN GROUP, INC",
    1352010: "EPAM Systems, Inc.",
    2015845: "Everus Construction Group, Inc.",
    939767: "EXELIXIS, INC.",
    1408710: "Fabrinet",
    1517413: "Fastly, Inc.",
    1288847: "Five9, Inc.",
    1507079: "Floor & Decor Holdings, Inc.",
    1868941: "Fluence Energy, Inc.",
    2080126: "Forgent Power Solutions, Inc.",
    1039399: "FORMFACTOR INC",
    1544522: "Freshworks Inc.",
    1590364: "FTAI Aviation Ltd.",
    887936: "FTI CONSULTING, INC",
    1818331: "GeneDx Holdings Corp.",
    1653482: "Gitlab Inc.",
    1192448: "GLAUKOS Corp",
    1237831: "GLOBUS MEDICAL INC",
    42888: "GRACO INC",
    1576280: "Guardant Health, Inc.",
    1464521: "Heartflow, Inc.",
    719413: "HECLA MINING CO",
    1773751: "Hims & Hers Health, Inc.",
    1673743: "Hinge Health, Inc.",
    882184: "HORTON D R INC",
    1404655: "HUBSPOT INC",
    1048268: "IES Holdings, Inc.",
    1326110: "ImmunityBio, Inc.",
    1114995: "IMPINJ INC",
    903651: "INNODATA INC",
    1609550: "Inspire Medical Systems, Inc.",
    1580905: "Installed Building Products, Inc.",
    1405495: "InterDigital, Inc.",
    1425205: "IOVANCE BIOTHERAPEUTICS, INC.",
    1388658: "iRhythm Holdings, Inc.",
    1159152: "James Hardie Industries plc",
    1037976: "JONES LANG LASALLE INC",
    56047: "KIRBY CORP",
    1835830: "Klaviyo, Inc.",
    1492691: "Knight-Swift Transportation Holdings Inc.",
    56978: "KULICKE & SOFFA INDUSTRIES INC",
    853816: "LANDSTAR SYSTEM INC",
    1521036: "Lantheus Holdings, Inc.",
    855658: "LATTICE SEMICONDUCTOR CORP",
    2052568: "Legence Corp.",
    94845: "LEVI STRAUSS & CO",
    1819576: "Liquidia Corp",
    889331: "LITTELFUSE INC",
    1032975: "LOGITECH INTERNATIONAL S.A.",
    60519: "LOUISIANA-PACIFIC CORP",
    2098430: "Madison Air Solutions Corp",
    1157601: "MADRIGAL PHARMACEUTICALS, INC.",
    1056696: "MANHATTAN ASSOCIATES INC",
    1288469: "MAXLINEAR, INC",
    1668397: "Medpace Holdings, Inc.",
    856982: "MERIT MEDICAL SYSTEMS INC",
    2062583: "MiniMed Group, Inc.",
    1809987: "Mirion Technologies, Inc.",
    1759425: "Mirum Pharmaceuticals, Inc.",
    67347: "MODEXUS SOLUTIONS, INC.",
    851968: "MOHAWK INDUSTRIES INC",
    865752: "Monster Beverage Corp",
    700923: "MYR GROUP INC.",
    914475: "NEUROCRINE BIOSCIENCES INC",
    1852131: "Nextpower Inc.",
    1076930: "NOVANTA INC",
    1618732: "Nutanix, Inc.",
    1720635: "nVent Electric plc",
    704532: "ONTO INNOVATION INC.",
    1014739: "Option Care Health, Inc.",
    1792580: "Ovintiv Inc.",
    1064728: "PEABODY ENERGY CORP",
    1013857: "PEGASYSTEMS INC",
    1019849: "PENSKE AUTOMOTIVE GROUP, INC.",
    1321732: "Penumbra Inc",
    1658566: "Permian Resources Corp",
    945841: "POOL CORP",
    80420: "POWELL INDUSTRIES INC",
    1361538: "Primoris Services Corp",
    1611052: "PROCORE TECHNOLOGIES, INC.",
    822416: "PULTEGROUP INC",
    1107843: "QUALYS, INC.",
    315852: "RANGE RESOURCES CORP",
    861884: "RELIANCE, INC.",
    730272: "REPLIGEN CORP",
    315213: "ROBERT HALF INC.",
    85535: "ROYAL GOLD INC",
    110621: "RPM INTERNATIONAL INC",
    1943896: "Rubrik, Inc.",
    1177702: "SAIA INC",
    88941: "SEMTECH CORP",
    1583708: "SentinelOne, Inc.",
    832988: "SIGNET JEWELERS LTD",
    1038074: "SILICON LABORATORIES INC.",
    1650729: "SiteOne Landscape Supply, Inc.",
    1451809: "SITIME Corp",
    2064953: "Solstice Advanced Materials Inc.",
    874238: "STERLING INFRASTRUCTURE, INC.",
    1157408: "Stride, Inc.",
    817720: "SYNAPTICS Inc",
    1681459: "TechnipFMC plc",
    96943: "TELEFLEX INC",
    1660280: "Tenable Holdings, Inc.",
    816761: "TERADATA CORP",
    1001316: "TG THERAPEUTICS, INC.",
    730263: "THOR INDUSTRIES INC",
    737758: "TORO CO",
    916365: "TRACTOR SUPPLY CO",
    1756262: "TransMedics Group, Inc.",
    1438533: "Travere Therapeutics, Inc.",
    1069878: "TREX CO INC",
    1581280: "Twist Bioscience Corp",
    1901440: "UL Solutions Inc.",
    1515673: "Ultragenyx Pharmaceutical Inc.",
    717954: "UNIFIRST CORP",
    1005284: "UNIVERSAL DISPLAY CORP PA",
    912615: "URBAN OUTFITTERS INC",
    102729: "VALMONT INDUSTRIES INC",
    1361113: "VARONIS SYSTEMS INC",
    1856437: "Victoria's Secret & Co.",
    1482981: "Vita Coco Company, Inc.",
    102752: "VSE CORP",
    1504776: "Warby Parker Inc.",
    1691303: "WARRIOR MET COAL, INC.",
    105016: "WATSCO INC",
    795403: "WATTS WATER TECHNOLOGIES INC",
    1603923: "Weatherford International Corp",
    1445305: "WORKIVA INC",
    1166003: "XPO, Inc.",
    1670592: "YETI Holdings, Inc.",
}
