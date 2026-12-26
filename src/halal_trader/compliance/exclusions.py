"""Companies whose prohibited activity their SIC code does not show.

The activity screen reads a company's SIC code (aaoifi.PROHIBITED_SIC), and
a SIC code is coarse: hotel and casino landlords file as REITs (6798), a
billboard company as a REIT, Constellation Brands' beer and wine as plain
"Beverages" (2080), Kratos' combat drones beside space rockets, Flutter's betting
as computer programming. Where a halal fund could hold the company, its Shariah
board catches these (compliance/index_veto.py); elsewhere nothing did. These are
the hand-kept lists for the rest, keyed by CIK (tickers change, CIKs do not), each
entry naming the company and its reason. The name must be the filer's.

``DENIED``: the company fails. Its main business is impermissible under
the strict option (AAOIFI plus S&P Shariah's exclusions: alcohol, tobacco,
pork, gambling, conventional finance and insurance, weapons, hotels and casinos
as SIC 7011 already treats them, advertising and media, entertainment), stated
in its own filings, and a SIC code hides it. Two smaller things fail a company
too, because the 5% a permissible one may earn (docs/halal_jurisprudence.md,
2.2) needs no judgement there and no tag shows them: interest on clients' money
booked as revenue, and nicotine in a fuel station's shop.

``NEEDS_A_BOARD``: any other forbidden part, where a Shariah board can weigh what we
cannot. A pass stands only if a halal fund holds the company, as in the sectors of
``aaoifi.MIXED_ACTIVITY_SIC``, for one of three reasons:

* its own report puts such a part at 5% of revenue or more, alone or inside a wider
  line ("defence", "aerospace and defence", Apple's services);
* its report names such a part without saying how much;
* the boards are divided on its main business. Of the websites that live from
  adverts both US funds held Google on 2026-12-21, HLAL alone Meta and SPUS alone
  Reddit; of the companies that sell credit scores SPUS held Equifax and Fair Isaac
  and HLAL neither. Of those that process payments (Visa, Mastercard, PayPal, Block,
  Fiserv) neither held one.

A supplier of armies that names no weapon is here and not in ``DENIED``. General
work is no ground, whoever buys it: both funds hold Salesforce and Adobe, whose tools
marketers use, and Accenture's advice to banks is advice. Nor is purely protective
gear (radiation detectors, armour fibre).

Being named changes nothing for a company a halal fund holds, and says something to
the person who looks it up: compliance/plain.py shows the reason beside the fund's word.
So a new one is written "kind: what its own report says", or "partly kind: ..." when it
is a side of the business, in words a person can read. Shares are of the fiscal year in
the newest annual report on the day it was read, and age with it. What each was read
from, with the words of the report, is in docs/halal_reads/; the companies read and
left alone are in ``businesses_read``.

``NON_ALCOHOLIC_2080`` is the other side: SIC 2080 ("Beverages") is now an
excluded code because it holds Constellation Brands and Diageo beside
Coca-Cola, and these filers under it make only non-alcoholic drinks.
"""

from __future__ import annotations

from collections.abc import Mapping

from halal_trader.compliance.successors import lineage

_HOTEL_REIT = (
    "hotel REIT: owns and leases hotels (lodging with alcohol service and "
    "gaming-adjacent resorts; SIC 7011's exclusion, filed under 6798)"
)

# CIK -> (company, reason)
DENIED: dict[int, tuple[str, str]] = {
    # Hotels and casinos filed as REITs (SIC 6798).
    1070750: ("Host Hotels & Resorts, Inc.", _HOTEL_REIT),
    1040829: (
        "Ryman Hospitality Properties, Inc.",
        "hotel REIT (Gaylord convention resorts) and Opry Entertainment (S&P: entertainment), "
        "filed under 6798",
    ),
    1617406: ("Park Hotels & Resorts Inc.", _HOTEL_REIT),
    1418121: ("Apple Hospitality REIT, Inc.", _HOTEL_REIT),
    1474098: ("Pebblebrook Hotel Trust", _HOTEL_REIT),
    1295810: ("Sunstone Hotel Investors, Inc.", _HOTEL_REIT),
    1298946: ("DiamondRock Hospitality Co", _HOTEL_REIT),
    1511337: ("RLJ Lodging Trust", _HOTEL_REIT),
    1616000: ("Xenia Hotels & Resorts, Inc.", _HOTEL_REIT),
    1497645: ("Summit Hotel Properties, Inc.", _HOTEL_REIT),
    1476045: ("Chatham Lodging Trust", _HOTEL_REIT),
    1232582: ("Ashford Hospitality Trust Inc", _HOTEL_REIT),
    1574085: ("Braemar Hotels & Resorts Inc.", _HOTEL_REIT),
    945394: (
        "Service Properties Trust",
        "REIT whose largest segment is hotels (lodging with alcohol service)",
    ),
    1705696: (
        "VICI Properties Inc.",
        "casino REIT: owns Caesars Palace, MGM Grand and other casino resorts (gambling)",
    ),
    1575965: ("Gaming & Leisure Properties, Inc.", "casino REIT: owns casinos (gambling)"),
    1045450: (
        "EPR Properties",
        "experiential REIT: movie theatres, casinos and amusement venues (S&P: entertainment; "
        "gambling)",
    ),
    # Advertising filed as a REIT.
    1090425: (
        "Lamar Advertising Co",
        "billboard advertising (S&P: advertising and media), filed under 6798",
    ),
    1579877: (
        "OUTFRONT Media Inc.",
        "billboard advertising (S&P: advertising and media), filed under 6798",
    ),
    # Alcohol and tobacco under codes that do not say so.
    16918: ("Constellation Brands, Inc.", "beer, wine and spirits (alcohol), filed as Beverages"),
    1731348: ("Tilray Brands, Inc.", "cannabis and craft beer"),
    102037: ("Universal Corp", "leaf tobacco merchant, filed as farm-product wholesale"),
    1290677: ("Turning Point Brands, Inc.", "tobacco: chewing tobacco, papers, nicotine products"),
    # Gambling under codes that do not say so.
    750004: ("Light & Wonder, Inc.", "gaming machines and casino systems (gambling)"),
    1793659: ("Rush Street Interactive, Inc.", "online casino and sports betting (gambling)"),
    1071255: ("Golden Entertainment, Inc.", "casinos and slot-route operations (gambling)"),
    907242: ("Monarch Casino & Resort Inc", "casinos (gambling)"),
    # Cruise lines (SIC 4400, shared with shipping): onboard casinos and bars.
    884887: (
        "ROYAL CARIBBEAN CRUISES LTD",
        "cruise line: onboard revenue includes casino operations (gambling) and drinks",
    ),
    1513761: (
        "Norwegian Cruise Line Holdings Ltd.",
        "cruise line: onboard revenue includes casino operations (gambling) and drinks",
    ),
    815097: (
        "Carnival Corp Ltd.",
        "cruise line: bars and lounges across the fleet; onboard and other revenue, including "
        "drinks, is 35% of the total (alcohol)",
    ),
    # Conventional finance under business-services codes (SIC 7389).
    1428336: (
        "HealthEquity, Inc.",
        "custodial revenue (over a third of revenue) is interest earned placing HSA members' cash "
        "with banks and insurers",
    ),
    1662991: (
        "Sezzle Inc.",
        "consumer credit (buy now, pay later): about half its revenue is fees on its loans to "
        "shoppers, filed as RevenueNotFromContractWithCustomer",
    ),
    # Interest on clients' money, over 5% of revenue and booked as ordinary revenue.
    8670: (
        "AUTOMATIC DATA PROCESSING INC",
        "interest: what it earns on clients' payroll and tax money before it is paid out is 6.2% "
        "of revenue, and the limit is 5%",
    ),
    1786352: (
        "BILL Holdings, Inc.",
        "interest: what it earns on customers' money before it is paid out is 9% of revenue, and "
        "the limit is 5%; payment fees are most of the rest",
    ),
    1590955: (
        "Paycom Software, Inc.",
        "interest: what it earns on clients' payroll money before wages and taxes are paid is "
        "5.5% of revenue, and the limit is 5%",
    ),
    1591698: (
        "Paylocity Holding Corp",
        "interest: what it earns on clients' payroll money before it is paid out is 6.8% of "
        "revenue, and the limit is 5%",
    ),
    1309108: (
        "WEX Inc.",
        "interest: it is 8.4% of revenue, mostly from health savings it holds for others, and the "
        "limit is 5%; card payment fees are its largest line",
    ),
    # Weapons, or work for armies with weapons in it, as the main business, under codes shared
    # with civil work.
    1368622: (
        "AeroVironment Inc",
        "weapons: attack drones that strike their target, with drone interceptors and "
        "signal-jamming gear, are 42.9% of sales",
    ),
    1486957: (
        "BWX Technologies, Inc.",
        "weapons: nuclear reactors and fuel that drive American navy submarines and aircraft "
        "carriers",
    ),
    16058: (
        "CACI INTERNATIONAL INC /DE/",
        "armies: 78% of sales come from the American defence department and intelligence "
        "agencies, and its products include electronic warfare technology",
    ),
    26324: (
        "CURTISS WRIGHT CORP",
        "weapons: defence is 58% of sales, with parts for navy ships, gun turrets and weapons "
        "handling",
    ),
    1027664: (
        "ELBIT SYSTEMS LTD",
        "weapons: artillery, ammunition, guided rockets and missiles, drones and electronic "
        "warfare, sold mostly to governments and defence contractors",
    ),
    40533: (
        "GENERAL DYNAMICS CORP",
        "weapons: navy submarines and warships, tanks and ammunition are 49.4% of sales",
    ),
    1501585: (
        "HUNTINGTON INGALLS INDUSTRIES, INC.",
        "weapons: warships, with 81% of its revenue from the American navy",
    ),
    2040127: (
        "Karman Holdings Inc.",
        "weapons: parts and motors for missiles are 68% of sales, the rest is space rockets",
    ),
    1069258: (
        "KRATOS DEFENSE & SECURITY SOLUTIONS, INC.",
        "weapons: military drones, engines for missiles, rocket motors, and electronics for radar "
        "and missile systems",
    ),
    202058: (
        "L3HARRIS TECHNOLOGIES, INC. /DE/",
        "weapons: missile motors, precision weapons, targeting sensors and military radios, with "
        "75% of sales to the American government",
    ),
    1336920: (
        "Leidos Holdings, Inc.",
        "armies: 49% of sales come from the American defence department and intelligence "
        "agencies, and it makes parts for very fast missiles",
    ),
    936468: (
        "LOCKHEED MARTIN CORP",
        "weapons: fighter jets, missiles and military helicopters; the F-35 alone is 27% of sales",
    ),
    1049521: (
        "MERCURY SYSTEMS INC",
        "weapons: 97% of sales are defence and government work, with electronics for military "
        "radar, jamming and missiles",
    ),
    1124796: (
        "NLIGHT, INC.",
        "weapons: defence and aerospace are 67% of sales, including powerful lasers for laser "
        "weapons",
    ),
    1133421: (
        "NORTHROP GRUMMAN CORP /DE/",
        "weapons: bomber aircraft, nuclear missiles, ammunition and military radar, with 84% of "
        "sales to the American government",
    ),
    748268: (
        "Red Cat Holdings, Inc.",
        "weapons: scouting drones for the American army and new unmanned weapon boats; 73% of "
        "sales go to the American government",
    ),
    101829: (
        "RTX Corp",
        "weapons: sales to governments, mostly for armies, are 52%, with missiles, air defence "
        "and fighter jet engines",
    ),
    1571123: (
        "Science Applications International Corp",
        "armies: 52% of sales come from the American defence department, and its work includes "
        "building and maintaining weapon systems",
    ),
    1788060: (
        "Voyager Technologies, Inc./TX",
        "weapons: 72.1% of sales come from its defence and national security arm, including "
        "rocket motor systems for missile interceptors",
    ),
    # Advertising firms filed as software: they place other companies' adverts.
    1751008: (
        "AppLovin Corp",
        "adverts: nearly all its revenue is fees from advertisers whose adverts it places in apps "
        "and websites",
    ),
    1671933: (
        "Trade Desk, Inc.",
        "adverts: it takes a cut of what advertisers spend buying adverts through its system",
    ),
    1810806: (
        "Unity Software Inc.",
        "adverts: the line made up mostly of advert services for apps and games is 66.4% of "
        "revenue",
    ),
    # Fuel stations whose shops sell more nicotine than the 5% limit (SIC 5500).
    726958: (
        "CASEYS GENERAL STORES INC",
        "tobacco: cigarettes and other nicotine are about 9% of sales, and its stores also sell "
        "alcohol; the limit is 5%",
    ),
    1573516: (
        "Murphy USA Inc.",
        "tobacco: cigarettes and other nicotine are about 14% of sales by our estimate; the limit "
        "is 5%",
    ),
    # Lenders under codes that do not say so (a property trust's, a shop's, or none).
    1423689: (
        "AGNC Investment Corp.",
        "lending: it borrows money to buy bundles of American home loans and earns the interest, "
        "3.5 billion dollars in 2025",
    ),
    1043219: (
        "ANNALY CAPITAL MANAGEMENT INC",
        "lending: it invests in American home loans and earns the interest, almost 6 billion "
        "dollars in 2025",
    ),
    1287750: (
        "ARES CAPITAL CORP",
        "lending: it lends to companies, and interest was 71.5% of its income",
    ),
    1428205: (
        "Armour Residential REIT, Inc.",
        "lending: it borrows money to buy bundles of American home loans and earns the interest, "
        "800 million dollars in 2025",
    ),
    826675: (
        "DYNEX CAPITAL INC",
        "lending: it buys bundles of American home and property loans and earns the interest, 534 "
        "million dollars in 2025",
    ),
    840489: (
        "FirstCash Holdings, Inc.",
        "lending: it runs pawnshops, and charges on pawn loans and shoppers' credit were 31.8% of "
        "its revenue",
    ),
    1556593: (
        "Rithm Capital Corp.",
        "lending: it makes and manages home loans, and interest alone was 40.8% of its revenue",
    ),
    1465128: (
        "STARWOOD PROPERTY TRUST, INC.",
        "lending: it lends mainly against property, and interest was 84.2% of its revenue",
    ),
    # Betting and television under codes that do not say so.
    1415404: (
        "EchoStar CORP",
        "media: paid television is 64.6% of revenue, through the DISH TV and SLING TV "
        "subscriptions",
    ),
    1635327: (
        "Flutter Entertainment plc",
        "gambling: sports betting and online casino, poker and lottery games are 96.7% of revenue",
    ),
}

# CIK -> (company, what its report names): a pass stands only if a halal fund holds it.
NEEDS_A_BOARD: dict[int, tuple[str, str]] = {
    # Weapons or defence, 5% of sales or more, or a line that large that contains them.
    1817358: (
        "Academy Sports & Outdoors, Inc.",
        "partly guns: they are about 6% of sales in its sports shops, with ammunition sold on top",
    ),
    868857: (
        "AECOM",
        "partly armies: engineering and project management for American defence agencies; all its "
        "work for the American government is 7% of revenue",
    ),
    1037868: (
        "AMETEK INC/",
        "partly armies: parts for military aircraft and ground vehicles, inside an aerospace and "
        "power line that is about 30% of sales",
    ),
    820313: (
        "AMPHENOL CORP /DE/",
        "partly weapons: connectors for missiles, tanks, radar and other military equipment; the "
        "defence market is about 9% of sales",
    ),
    1899287: (
        "Amprius Technologies, Inc.",
        "partly weapons: its batteries go into combat drones, and 45% of sales were shipped to "
        "customers in Ukraine",
    ),
    6281: (
        "ANALOG DEVICES INC",
        "partly defence: chips for radar and for electronic surveillance and countermeasures; its "
        "report does not say how much of its sales",
    ),
    1018963: (
        "ATI INC",
        "partly weapons: defence is 12% of sales, with metals for military jet engines, armour "
        "and munitions",
    ),
    1069183: (
        "AXON ENTERPRISE, INC.",
        "partly weapons: electric stun weapons for police, sold under the Taser name, are 32.9% "
        "of sales",
    ),
    1070235: (
        "BLACKBERRY Ltd",
        "partly defence: its software is used in some defence systems, and armed forces use its "
        "crisis messages; its report gives no share",
    ),
    12927: (
        "BOEING CO",
        "partly weapons: its defence and space arm is 30.4% of sales, with fighter jets, military "
        "helicopters and weapons systems",
    ),
    1443646: (
        "Booz Allen Hamilton Holding Corp",
        "armies: 71% of sales come from American defence and intelligence agencies, mostly the "
        "military, for technology, cyber security and advice",
    ),
    17843: (
        "CARPENTER TECHNOLOGY CORP",
        "partly weapons: it sells special metals used in missiles, and does not say how much of "
        "its sales that is",
    ),
    1030894: (
        "CELESTICA INC",
        "partly defence: electronics for aerospace and defence customers, one of four businesses "
        "that together bring 26% of revenue",
    ),
    1944013: (
        "Crane Co",
        "partly weapons: military parts are 17.5% of sales, including brakes for fighter jets and "
        "parts for radar",
    ),
    29644: (
        "DONALDSON Co INC",
        "partly weapons: filters for missile systems and military vehicles; aerospace and defence "
        "together are 5.1% of sales",
    ),
    1551182: (
        "Eaton Corp plc",
        "partly armies: fuel and hydraulic systems for military aircraft, inside an aerospace "
        "arm, also civil, that is about 15% of sales",
    ),
    1289308: (
        "EnerSys",
        "partly armies: batteries for submarines, military vehicles and soldiers; its report does "
        "not say how much of its sales",
    ),
    1164863: (
        "Enpro Inc.",
        "partly defence: it makes metal parts used in defence; all aerospace sales are 8.1% of "
        "revenue, and the defence share is not given",
    ),
    866706: (
        "ESCO TECHNOLOGIES INC",
        "partly weapons: sales to governments by its aircraft and navy business are 32.8% of all "
        "its sales, with submarine and missile parts",
    ),
    717826: (
        "ERICSSON LM TELEPHONE CO",
        "partly defence: mobile networks for armies as well as for rescue services; its report "
        "does not say how much of its sales",
    ),
    40545: (
        "GENERAL ELECTRIC CO",
        "partly weapons: engines for fighters, bombers and military helicopters, in a defence and "
        "propulsion arm that is about 23% of sales; old insurance contracts bring another 7.7%",
    ),
    1709048: (
        "GLOBALFOUNDRIES Inc.",
        "partly defence: it makes chips for aerospace and defence, inside a line with home and "
        "factory devices that is 18% of sales",
    ),
    46619: (
        "HEICO CORP",
        "partly weapons: defence and space are 33% of sales, with parts for guided bombs and "
        "targeting systems",
    ),
    717605: (
        "HEXCEL CORP /DE/",
        "partly weapons: about 35% of sales is military, with light materials for fighter jets "
        "and army helicopters",
    ),
    4281: (
        "Howmet Aerospace Inc.",
        "partly armies: engine parts, fasteners and structural parts for defence aerospace, "
        "including military aircraft, are 17% of sales",
    ),
    216228: (
        "ITT INC.",
        "partly defence: connectors, cables and valves for aircraft and defence are 18.3% of "
        "sales, and the defence part is not given",
    ),
    1357615: (
        "KBR, INC.",
        "armies: 43% of sales come from American defence and intelligence agencies, its largest "
        "customer group, for engineering, supply and support",
    ),
    1601046: (
        "Keysight Technologies, Inc.",
        "partly defence: test and measuring tools for aerospace, defence and government customers "
        "are together about 20% of sales",
    ),
    59527: (
        "LINCOLN ELECTRIC HOLDINGS INC",
        "partly defence: beside welding gear it builds machines for the factories of aerospace "
        "and defence firms; its report does not say how much of its sales",
    ),
    2000178: (
        "Loar Holdings Inc.",
        "partly armies: defence is about 25% of sales, with parts for military aircraft and "
        "systems",
    ),
    1493594: (
        "MACOM Technology Solutions Holdings, Inc.",
        "partly weapons: chips for military radar, jammers and smart munitions, inside a group "
        "worth 40% of sales",
    ),
    1104657: (
        "MATERION Corp",
        "partly defence: aerospace and defence together are 12% of sales, and the defence part is "
        "not given",
    ),
    827054: (
        "MICROCHIP TECHNOLOGY INC",
        "partly defence: some of its chips go into defence and military hardware; its report does "
        "not say how much of its sales",
    ),
    68505: (
        "Motorola Solutions, Inc.",
        "partly armies: radios and networks for armed forces; the whole American government, "
        "military and civil, is about 8% of sales",
    ),
    1003078: (
        "MSC INDUSTRIAL DIRECT CO INC",
        "partly armies: ordinary tools and supplies; public bodies, the American defence "
        "department and military bases among them, are 9% of sales",
    ),
    89439: (
        "MUELLER INDUSTRIES INC",
        "partly weapons: one unit makes metal parts used in military ordnance, among other "
        "things; its report gives no size for it",
    ),
    1282637: (
        "NEWMARKET CORP",
        "partly weapons: it makes rocket fuel chemicals for missiles and space launch, together "
        "6.7% of sales",
    ),
    924613: (
        "NOKIA CORP",
        "partly defence: networks for armies, for which it is starting a unit; they are inside a "
        "line with data centres and other businesses that is 15.5% of sales",
    ),
    74303: (
        "OLIN Corp",
        "partly weapons: Winchester ammunition is 25.4% of sales; ammunition and related work for "
        "armies and police is 16%",
    ),
    1646188: (
        "Ondas Inc.",
        "partly weapons: drones that stop other drones, with attack drones being added; its unit "
        "mainly for defence and security is 98% of sales",
    ),
    775158: (
        "OSHKOSH CORP",
        "partly weapons: defence is 15.6% of sales, with army trucks, light combat vehicles and a "
        "gun system",
    ),
    1321655: (
        "Palantir Technologies Inc.",
        "partly armies: battlefield software for armies and intelligence agencies; government "
        "customers of all kinds are 54% of sales, defence not shown separately",
    ),
    76334: (
        "Parker-Hannifin Corp",
        "partly armies: parts and maintenance for military aircraft engines and airframes are "
        "about 10% of sales",
    ),
    275880: (
        "PARSONS CORP",
        "partly weapons: defence and intelligence are 29.4% of sales, including missile defence "
        "and electronic warfare",
    ),
    1836833: (
        "Planet Labs PBC",
        "armies: defence and intelligence customers bring 58.6% of sales, buying satellite "
        "pictures and services, not arms",
    ),
    785786: (
        "PLEXUS CORP",
        "partly defence: aircraft and defence electronics together are 17.1% of sales, and the "
        "defence part is not given",
    ),
    2041385: (
        "Ralliant Corp",
        "partly weapons: defence and space together are 17.2% of sales, with explosive materials "
        "and igniters for military systems",
    ),
    1324948: (
        "RBC Bearings INC",
        "partly weapons: defence is 16.9% of sales, with bearings and parts for warships, fighter "
        "jets and missiles",
    ),
    1819810: (
        "Redwire Corp",
        "armies: 46.9% of sales come from military and other national security customers, its "
        "largest group; it makes surveillance drones for armies",
    ),
    1819994: (
        "Rocket Lab Corp",
        "partly armies: sensors for missile tracking and military satellites; work for the "
        "American government of all kinds is about 47% of sales",
    ),
    4127: (
        "SKYWORKS SOLUTIONS, INC.",
        "partly weapons: its chips support radar and electronic warfare for defence customers; "
        "its report gives no share",
    ),
    88205: (
        "SPX Technologies, Inc.",
        "partly armies: a unit selling networking systems mainly to the defence industry is 3.8% "
        "of sales; other defence sales are not given",
    ),
    2025410: (
        "StandardAero, Inc.",
        "partly armies: 17.8% of sales is repairing engines and parts for military aircraft",
    ),
    932787: (
        "STMicroelectronics N.V.",
        "partly defence: one of its plants packs chips for space and defence; its report does not "
        "say how much of its sales",
    ),
    1385157: (
        "TE Connectivity plc",
        "partly defence: electronic parts for defence, inside a line with civil aircraft and "
        "marine uses that is about 8% of sales",
    ),
    1094285: (
        "TELEDYNE TECHNOLOGIES INC",
        "partly weapons: the American military is 19.7% of sales, with parts for weapons, radar "
        "and target-finding cameras",
    ),
    831641: (
        "TETRA TECH INC",
        "partly armies: American defence agencies bring 10% of revenue; its work for governments "
        "is water, buildings, the environment and computer systems",
    ),
    97476: (
        "TEXAS INSTRUMENTS INC",
        "partly defence: chips for aerospace and defence, one of ten parts of its industrial "
        "sales, which are 33% of revenue",
    ),
    217346: (
        "TEXTRON INC",
        "partly weapons: 27% of sales go to the American government, including military "
        "helicopters, armoured vehicles and weapons",
    ),
    1260221: (
        "TransDigm Group INC",
        "partly armies: defence is 42.5% of sales, with parts for nearly all military aircraft",
    ),
    1116942: (
        "TTM TECHNOLOGIES INC",
        "partly weapons: electronics for military radar, jamming and missiles; aerospace and "
        "defence are 44% of sales",
    ),
    101538: (
        "UNITED STATES ANTIMONY CORP",
        "partly weapons: it sells antimony, a metal, some of it used in ammunition primers and "
        "other munitions",
    ),
    1956955: (
        "Unusual Machines, Inc.",
        "partly armies: it makes drone parts, including motors ordered by the American army for "
        "battlefield drones; its report gives no size",
    ),
    797721: (
        "VIASAT INC",
        "partly armies: its defence and technology arm, with secure and battlefield "
        "communications, is 28.9% of sales, some of it for civil customers",
    ),
    912093: (
        "VIAVI SOLUTIONS INC.",
        "partly armies: navigation and test gear for armed forces, and optics for guidance "
        "systems; the military share is not given",
    ),
    751978: (
        "VICOR CORP",
        "partly defence: power modules for defence electronics, radar among them; its report "
        "does not say how much of its sales",
    ),
    108312: (
        "Woodward, Inc.",
        "partly weapons: defence is 19.6% of sales, with parts for guided bombs, missiles, "
        "fighter jets and attack helicopters",
    ),
    # Websites that live from adverts, and homes for sale or rent advertised on them.
    1577552: (
        "Alibaba Group Holding Ltd",
        "partly adverts: shops pay for places in its search results, inside a line with its "
        "commissions that is 45% of revenue; it also has films and games",
    ),
    1652044: (
        "Alphabet Inc.",
        "adverts: those on Google search, YouTube and partner sites bring in 73.2% of its revenue",
    ),
    1057352: (
        "COSTAR GROUP, INC.",
        "adverts: owners and agents pay to advertise homes and offices on its sites, about 55% of "
        "revenue by our estimate",
    ),
    1516513: (
        "Doximity, Inc.",
        "adverts: drug makers and hospitals pay to show sponsored articles and videos to doctors",
    ),
    1326801: (
        "Meta Platforms, Inc.",
        "adverts: showing them on Facebook, Instagram and its other apps brings in 97.6% of its "
        "revenue",
    ),
    1506293: (
        "PINTEREST, INC.",
        "adverts: nearly all its revenue comes from adverts shown on the Pinterest website and app",
    ),
    1713445: ("Reddit, Inc.", "adverts: about 94% of its revenue comes from those shown on Reddit"),
    1564408: ("Snap Inc", "adverts: those shown on Snapchat bring in about 87% of its revenue"),
    1617640: (
        "ZILLOW GROUP, INC.",
        "adverts: property agents, builders and landlords pay to advertise homes and reach buyers "
        "and renters; it also makes home loans",
    ),
    # Adverts, games, film and music beside something else, or as the main business.
    1018724: (
        "AMAZON COM INC",
        "partly adverts: they are 9.6% of revenue; Prime and other subscriptions, which include "
        "video and music, are another 6.9%",
    ),
    320193: (
        "Apple Inc.",
        "partly adverts: they are counted with app sales, music, television and other services, "
        "which together make 25.8% of revenue",
    ),
    1562088: (
        "Duolingo, Inc.",
        "partly adverts: those shown to people who learn without paying bring 7.7% of its revenue",
    ),
    1065088: (
        "EBAY INC",
        "partly adverts: sellers pay to promote what they list, which brings about 18% of revenue",
    ),
    1648416: (
        "Ferrari N.V.",
        "partly adverts: sponsors pay to be shown on its racing cars, inside a line with its "
        "brand and its museums that is 11.5% of revenue; lending to buyers is another 2%",
    ),
    1579091: (
        "Maplebear Inc.",
        "partly adverts: selling them to grocery brands is about 28% of revenue; it also delivers "
        "alcohol for shops",
    ),
    789019: (
        "MICROSOFT CORP",
        "partly games: Xbox games, consoles and subscriptions are 6.6% of revenue; search adverts "
        "are another 4.6%",
    ),
    313838: (
        "Sony Group Corp",
        "media: games and consoles, music, films and television are 65.3% of sales, with games "
        "and consoles alone 36.6%",
    ),
    946581: (
        "TAKE TWO INTERACTIVE SOFTWARE INC",
        "media: it makes video games, about 93% of revenue; adverts inside them are the rest",
    ),
    1075124: (
        "THOMSON REUTERS CORP /CAN/",
        "partly media: the Reuters news agency is 11.4% of its revenue; legal and tax "
        "information is most of the rest",
    ),
    1543151: (
        "Uber Technologies, Inc",
        "partly adverts: shops and brands pay to be shown in its apps; its report gives no total "
        "for these adverts",
    ),
    1657573: (
        "Xometry, Inc.",
        "partly adverts: adverts and marketing for suppliers are most of a services line that is "
        "8.3% of revenue",
    ),
    1851003: (
        "Zeta Global Holdings Corp.",
        "partly adverts: it buys and places them for brands, alongside marketing software, and "
        "does not say how much is which",
    ),
    # Finance: insurance sold or run, money lent, work for lenders and bond markets, payments
    # processed.
    1433195: (
        "APPFOLIO INC",
        "partly insurance: it insures renters and takes fees on rent payments, without saying how "
        "much each brings",
    ),
    1512673: (
        "Block, Inc.",
        "payments: the line holding its card and payment fees is its largest, 48% of revenue; it "
        "also lends and sells bitcoin",
    ),
    1383312: (
        "BROADRIDGE FINANCIAL SOLUTIONS, INC.",
        "partly banks: systems for trade processing and wealth management at financial firms "
        "bring in about 26% of its revenue",
    ),
    1690820: (
        "CARVANA CO.",
        "partly lending: it lends to car buyers, then sells the loans at a gain worth 5.9% of "
        "revenue",
    ),
    18230: (
        "CATERPILLAR INC",
        "partly lending: its finance arm, with loans, equipment leases and insurance for "
        "customers and dealers, brings 5.3% of revenue",
    ),
    1818201: (
        "CCC Intelligent Solutions Holdings Inc.",
        "insurers: software car insurers use to handle claims is about 49% of revenue",
    ),
    1175454: (
        "CORPAY, INC.",
        "payments: company payments and vehicle payments, such as fuel cards and tolls, are 83% "
        "of revenue",
    ),
    1298675: (
        "CubeSmart",
        "partly protection plans: for what tenants store, without giving the amount",
    ),
    33185: (
        "EQUIFAX INC",
        "partly banks: the line with its American credit reports, used by lenders and others, "
        "brings in about 30% of its revenue",
    ),
    1297989: (
        "ExlService Holdings, Inc.",
        "insurers and banks: claims, underwriting support and policy work for insurers are 34% of "
        "revenue, with work for banks on top",
    ),
    1013237: (
        "FACTSET RESEARCH SYSTEMS INC",
        "partly banks: investment banks are among the clients for its financial data and "
        "software; its report gives no share",
    ),
    814547: (
        "FAIR ISAAC CORP",
        "banks: 92% of its revenue comes from the banking industry, which uses its credit scores "
        "and software",
    ),
    1136893: (
        "Fidelity National Information Services, Inc.",
        "banks: it runs account, loan and card systems for banks; its banking part is 68% of "
        "revenue",
    ),
    798354: (
        "FISERV INC",
        "payments: card payments for shops and digital payments for banks are about 66% of "
        "revenue, by our estimate",
    ),
    1398659: (
        "Genpact LTD",
        "insurers and banks: loan, debt collection and claims work and the rest of that division "
        "are 26.7% of revenue",
    ),
    1123360: (
        "GLOBAL PAYMENTS INC",
        "payments: it processes card and digital payments for businesses; most of its revenue is "
        "a fee on each payment",
    ),
    1528396: (
        "Guidewire Software, Inc.",
        "insurers: the core software insurers use to price, sell and bill policies and handle "
        "claims",
    ),
    12659: (
        "H&R BLOCK INC",
        "partly finance: refund transfers, cards, its Wave payments business and loan interest "
        "together make 9.3% of revenue",
    ),
    1067491: (
        "Infosys Ltd",
        "partly banks: computer work for banks and insurers is 27.9% of revenue, with its own "
        "system for running a bank, Finacle",
    ),
    896878: (
        "INTUIT INC.",
        "partly finance: lenders pay its Credit Karma site when users get loans or cards; that "
        "site brings 12.3% of revenue",
    ),
    779152: (
        "JACK HENRY & ASSOCIATES INC",
        "banks: it provides the main computer systems and payment services of community and "
        "regional banks and credit unions",
    ),
    1141391: ("Mastercard Inc", "payments: fees from its card payment network are 59% of revenue"),
    1099590: (
        "MERCADOLIBRE INC",
        "partly lending: loans to shoppers and sellers and its own credit card brought in 20% of "
        "its 2025 revenue",
    ),
    1059556: (
        "MOODYS CORP /DE/",
        "debt ratings: rating bonds and other debt brings in about 53% of its revenue",
    ),
    1408198: (
        "MSCI Inc.",
        "partly banks: banks and insurers are among the buyers of its market indexes and risk "
        "tools; its report gives no share",
    ),
    1639723: (
        "Navan, Inc.",
        "partly payments: it issues company payment cards and earns fees on what is spent, "
        "without giving the amount; it also books hotels for business trips",
    ),
    723531: (
        "PAYCHEX INC",
        "partly insurance: its report counts the commissions with outsourced staff management, "
        "together 22% of revenue",
    ),
    1633917: (
        "PayPal Holdings, Inc.",
        "payments: fees on payments and transfers are about 90% of revenue; it also earns "
        "interest on loans and customers' balances",
    ),
    1393311: (
        "Public Storage",
        "partly insurance: premiums for insuring the goods its tenants store, with the company "
        "carrying the risk, are 5.2% of revenue",
    ),
    1046102: (
        "RB GLOBAL INC.",
        "partly lending: it matches equipment buyers with lenders for a fee and lends a little, "
        "without giving the amount",
    ),
    929869: (
        "RELX PLC",
        "partly insurers: data that insurers set prices and settle claims with is about 15% of "
        "revenue; lenders and betting firms are among its customers too",
    ),
    1782170: (
        "Remitly Global, Inc.",
        "payments: fees and exchange rate margins on money that people send to other countries",
    ),
    1038683: (
        "RYANAIR HOLDINGS PLC",
        "partly insurance: for travel, on its website; on board it sells drinks and duty-free "
        "goods, and its report gives no amount for either",
    ),
    64040: (
        "S&P Global Inc.",
        "partly debt ratings: rating bonds and other debt brings in about 30% of its revenue",
    ),
    1638826: (
        "ServiceTitan, Inc.",
        "partly payments: fees from one outside company that handles customers' payments and "
        "financing are about 13% of revenue",
    ),
    1794669: (
        "Shift4 Payments, Inc.",
        "payments: processing payments for shops, restaurants, hotels and other businesses is 83% "
        "of revenue",
    ),
    1594805: (
        "SHOPIFY INC.",
        "payments: services to shops bring 76% of revenue, mainly payment fees; about 2% of "
        "revenue is from lending to shops",
    ),
    91440: (
        "Snap-on Inc",
        "partly lending: mostly interest on credit to buyers of its tools and on loans to its "
        "franchise owners, 8% of revenue",
    ),
    1402436: (
        "SS&C Technologies Holdings Inc",
        "insurers and banks: software for managing loans and processing of health insurance "
        "claims, with no share given in its report",
    ),
    1650164: (
        "Toast, Inc.",
        "payments: fees on restaurants' card payments, with some restaurant loan fees, are 81.9% "
        "of revenue",
    ),
    1552033: (
        "TransUnion",
        "banks: credit reports and related services for American banks and lenders, its largest "
        "line, are 36.8% of revenue",
    ),
    860731: (
        "TYLER TECHNOLOGIES INC",
        "partly payments: a line of fees for each transaction, for payments, online government "
        "services and court filing, is about 35% of revenue",
    ),
    1442145: (
        "Verisk Analytics, Inc.",
        "insurers: about 70% of revenue comes from home, car and business insurers in the United "
        "States",
    ),
    1403161: (
        "VISA INC.",
        "payments: it runs the Visa card network and earns mainly from the amount and number of "
        "payments made on it",
    ),
    1990354: (
        "Waystar Holding Corp.",
        "partly payments: about a quarter of revenue is usage fees on tools that help doctors and "
        "hospitals collect patients' payments, cards included",
    ),
    1365135: (
        "Western Union CO",
        "payments: sending money from one person to another, mostly across borders, is 87% of "
        "revenue",
    ),
    # Food, drink and travel under codes that say nothing of it.
    1075531: (
        "Booking Holdings Inc.",
        "hotel bookings: places to stay booked online are about 89% of its 2025 revenue, homes "
        "and apartments included",
    ),
    1324424: (
        "Expedia Group, Inc.",
        "hotel bookings: places to stay are 80% of its 2025 revenue, holiday homes included; "
        "adverts are another 8%",
    ),
    1433660: (
        "JBT MAREL Corp",
        "partly pork producers: slaughter and cutting machines for pork, poultry, fish and beef, "
        "which its report does not split",
    ),
    1495153: (
        "MakeMyTrip Ltd",
        "hotel bookings: hotels and holiday packages, flights in them included, are 51% of its "
        "revenue; it also passes on travel insurance and credit",
    ),
    88121: ("SEABOARD CORP /DE/", "partly pork: raising hogs and selling pork is 20.7% of sales"),
    311337: (
        "SUNCOR ENERGY INC",
        "partly fuel stations: under the Petro-Canada name, with shops; its report does not say "
        "what these sell or how much",
    ),
    1745201: (
        "Viking Holdings Ltd",
        "cruises: drinks on board are inside a line that is 6.9% of sales, with no figure of "
        "their own; its report says its ships have no casinos",
    ),
}


# SIC 2080 filers that make no alcoholic drinks.
NON_ALCOHOLIC_2080: dict[int, str] = {
    21344: "The Coca-Cola Company",
    77476: "PepsiCo, Inc.",
    1418135: "Keurig Dr Pepper Inc.",
    1482981: "The Vita Coco Company, Inc.",
    2042694: "Primo Brands Corp (bottled water)",
}


def _entry[T](lists: Mapping[int, T], cik: int | None) -> T | None:
    """A company's entry, also under the registrant it was before (compliance/successors.py)."""
    if cik is None:
        return None
    return next((lists[c] for c in lineage(cik) if c in lists), None)


def denied(cik: int | None) -> str | None:
    """The reason a company is excluded by name, or None."""
    if (entry := _entry(DENIED, cik)) is None:
        return None
    company, reason = entry
    return f"{reason} ({company}, excluded by name)"


def needs_a_board(cik: int | None) -> str | None:
    """What a company's own report names that only a halal fund's word lets pass, or None."""
    entry = _entry(NEEDS_A_BOARD, cik)
    return entry[1] if entry is not None else None
