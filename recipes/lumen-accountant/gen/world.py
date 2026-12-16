"""Shared synthetic 'world': banks, merchants, categories, money/date formatting, noise.

Everything here is fictional or generic. No real customer data is used anywhere.
"""
from __future__ import annotations

import random
from dataclasses import dataclass
from datetime import datetime, timedelta

# --------------------------------------------------------------------------- categories

CATEGORIES = [
    "food_dining", "groceries", "transport", "fuel", "shopping", "utilities", "telecom",
    "housing_rent", "health_medical", "insurance", "education", "entertainment",
    "subscriptions", "travel", "personal_care", "gifts_donations", "fees_charges",
    "transfers", "income_salary", "income_other", "investments", "taxes_government",
    "cash_withdrawal", "business_expense", "other",
]

# --------------------------------------------------------------------------- currencies

@dataclass(frozen=True)
class Currency:
    code: str
    exp: int          # minor-unit exponent
    symbol: str
    lo: int           # typical purchase range in major units
    hi: int

CURRENCIES = {
    "THB": Currency("THB", 2, "฿", 20, 6000),
    "USD": Currency("USD", 2, "$", 2, 400),
    "EUR": Currency("EUR", 2, "€", 2, 350),
    "GBP": Currency("GBP", 2, "£", 2, 300),
    "SGD": Currency("SGD", 2, "S$", 3, 450),
    "JPY": Currency("JPY", 0, "¥", 150, 40000),
    "CAD": Currency("CAD", 2, "C$", 2, 400),
    "VND": Currency("VND", 0, "₫", 20000, 3000000),
    "INR": Currency("INR", 2, "₹", 50, 20000),
}


# rough units of currency per 1 USD, only used to make FX pairs look plausible
FX_PER_USD = {"USD": 1.0, "THB": 34.5, "EUR": 0.92, "GBP": 0.79, "SGD": 1.34, "JPY": 151.0, "CAD": 1.37, "VND": 25400.0, "INR": 83.5}


def fx_convert(minor: int, src: str, dst: str, rng: random.Random) -> int:
    """Convert minor units src->dst at a jittered plausible rate (synthetic only)."""
    major = minor / 10 ** CURRENCIES[src].exp
    rate = FX_PER_USD[dst] / FX_PER_USD[src] * rng.uniform(0.98, 1.03)
    return max(1, int(round(major * rate * 10 ** CURRENCIES[dst].exp)))


def rand_minor(rng: random.Random, cur: str, scale: float = 1.0) -> int:
    c = CURRENCIES[cur]
    major = rng.lognormvariate(0, 0.9) * (c.lo + c.hi) / 6 * scale
    major = max(c.lo * 0.5, min(c.hi * scale, major))
    minor = int(round(major * 10 ** c.exp))
    if c.exp == 0 and c.code in ("JPY", "VND"):
        minor = int(round(minor, -1 if c.code == "JPY" else -3)) or 10
    elif rng.random() < 0.35:                      # round-ish prices are common
        minor = int(round(minor, -c.exp)) or 10 ** c.exp
    return max(minor, 1)


def canon(minor: int, cur: str) -> str:
    """Canonical decimal string used in gold JSON (no separators, fixed exponent)."""
    exp = CURRENCIES[cur].exp
    if exp == 0:
        return str(minor)
    s = f"{abs(minor) // 10**exp}.{abs(minor) % 10**exp:0{exp}d}"
    return ("-" if minor < 0 else "") + s


def _group(int_part: str, sep: str) -> str:
    out = []
    while len(int_part) > 3:
        out.insert(0, int_part[-3:])
        int_part = int_part[:-3]
    out.insert(0, int_part)
    return sep.join(out)


def fmt_amount(minor: int, cur: str, style: str = "en") -> str:
    """Render a positive amount in a locale style: en '1,234.56', de '1.234,56', plain '1234.56'."""
    exp = CURRENCIES[cur].exp
    sign = "-" if minor < 0 else ""
    whole, frac = divmod(abs(minor), 10**exp) if exp else (abs(minor), None)
    if style == "plain":
        ip = str(whole)
        dec = "."
    elif style == "de":
        ip = _group(str(whole), ".")
        dec = ","
    elif style == "fr":
        ip = _group(str(whole), "\u202f")
        dec = ","
    else:
        ip = _group(str(whole), ",")
        dec = "."
    return sign + (ip if frac is None else f"{ip}{dec}{frac:0{exp}d}")


def money(rng: random.Random, minor: int, cur: str, style: str = "en", how: str | None = None) -> str:
    """Amount with a currency marker in one of several common placements."""
    amt = fmt_amount(minor, cur, style)
    c = CURRENCIES[cur]
    how = how or rng.choice(["code_pre", "sym_pre", "code_post", "bare"])
    if how == "code_pre":
        return f"{cur} {amt}"
    if how == "sym_pre":
        return f"{c.symbol}{amt}"
    if how == "code_post":
        return f"{amt} {cur}"
    if how == "thai":
        return f"{amt} บาท" if cur == "THB" else f"{amt} {cur}"
    if how == "thai_short":
        return f"{amt}บ." if cur == "THB" else f"{amt} {cur}"
    return amt

# --------------------------------------------------------------------------- dates

TH_MONTHS = ["ม.ค.", "ก.พ.", "มี.ค.", "เม.ย.", "พ.ค.", "มิ.ย.", "ก.ค.", "ส.ค.", "ก.ย.", "ต.ค.", "พ.ย.", "ธ.ค."]
EN_MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
DE_MONTHS = ["Jan.", "Feb.", "März", "Apr.", "Mai", "Juni", "Juli", "Aug.", "Sep.", "Okt.", "Nov.", "Dez."]


def rand_dt(rng: random.Random, start: datetime, days: int) -> datetime:
    return start + timedelta(days=rng.randrange(days), minutes=rng.randrange(6 * 60, 23 * 60 + 59))


def fmt_date(d: datetime, style: str) -> str:
    """Date styles seen in the wild. 'th_be*' use the Buddhist Era (Gregorian + 543)."""
    be = d.year + 543
    return {
        "dmy_slash": d.strftime("%d/%m/%Y"),
        "dmy_slash2": d.strftime("%d/%m/%y"),
        "mdy_slash": d.strftime("%m/%d/%Y"),
        "mdy_short": d.strftime("%m/%d"),
        "iso": d.strftime("%Y-%m-%d"),
        "dmon": f"{d.day:02d}-{EN_MONTHS[d.month-1]}-{d.year}",
        "mon_d": f"{EN_MONTHS[d.month-1]} {d.day}",
        "d_mon": f"{d.day:02d} {EN_MONTHS[d.month-1].upper()}",
        "de": f"{d.day:02d}.{d.month:02d}.{d.year}",
        "de_long": f"{d.day}. {DE_MONTHS[d.month-1]} {d.year}",
        "th_be": f"{d.day:02d}/{d.month:02d}/{be}",
        "th_be2": f"{d.day:02d}/{d.month:02d}/{be % 100:02d}",
        "th_mon": f"{d.day} {TH_MONTHS[d.month-1]} {be % 100:02d}",
        "jp": d.strftime("%Y/%m/%d"),
    }[style]

# --------------------------------------------------------------------------- merchants

@dataclass
class Merchant:
    name: str
    category: str
    raws: list[str]                 # raw descriptor templates; {n} branch no, {c} city
    regions: tuple[str, ...] = ("*",)
    recurring: bool = False
    scale: float = 1.0              # relative ticket size


M = Merchant
MERCHANTS: list[Merchant] = [
    M("7-Eleven", "groceries", ["7-ELEVEN #{n}", "7-11 {c}", "CP ALL 7-ELEVEN {n}", "SEVEN ELEVEN {c}"], ("TH", "JP", "US", "SG"), scale=0.15),
    M("Lotus's", "groceries", ["LOTUSS {c}", "LOTUS'S EXPRESS {n}", "EK-CHAI DISTRIBUTION LOTUSS"], ("TH",), scale=0.6),
    M("Big C", "groceries", ["BIG C SUPERCENTER {c}", "BIGC {n}"], ("TH",), scale=0.6),
    M("Tops", "groceries", ["TOPS MARKET {c}", "CENTRAL FOOD RETAIL TOPS"], ("TH",), scale=0.5),
    M("Makro", "groceries", ["MAKRO {c} {n}", "CP AXTRA MAKRO"], ("TH",), scale=1.2),
    M("Whole Foods", "groceries", ["WHOLEFDS {c} {n}", "WHOLE FOODS MKT #{n}"], ("US",), scale=0.7),
    M("Tesco", "groceries", ["TESCO STORES {n}", "TESCO EXPRESS {c}"], ("GB",), scale=0.5),
    M("REWE", "groceries", ["REWE MARKT GMBH {c}", "REWE {n} {c}"], ("DE",), scale=0.5),
    M("FairPrice", "groceries", ["NTUC FAIRPRICE {c}", "FAIRPRICE XTRA {n}"], ("SG",), scale=0.5),
    M("Starbucks", "food_dining", ["STARBUCKS {c} {n}", "STARBUCKS COFFEE #{n}", "SBUX {n}"], scale=0.08),
    M("Café Amazon", "food_dining", ["CAFE AMAZON {n}", "PTTOR CAFE AMAZON {c}"], ("TH",), scale=0.06),
    M("McDonald's", "food_dining", ["MCDONALD'S {n}", "MCD {c} {n}", "MCDONALDS F{n}"], scale=0.12),
    M("MK Restaurants", "food_dining", ["MK RESTAURANT {c}", "MK SUKI {n}"], ("TH",), scale=0.5),
    M("Grab Food", "food_dining", ["GRAB*FOOD {n}", "GRABFOOD BKK", "GRAB* A-{n}FOOD"], ("TH", "SG", "VN"), scale=0.2),
    M("LINE MAN", "food_dining", ["LINEMAN*{n}", "LINE MAN WONGNAI", "LMWN FOOD {n}"], ("TH",), scale=0.2),
    M("Uber Eats", "food_dining", ["UBER *EATS", "UBER EATS {c}"], ("US", "GB", "JP", "CA"), scale=0.25),
    M("Grab", "transport", ["GRAB*TRANSPORT {n}", "GRAB RIDE {c}", "GRAB* A-{n}"], ("TH", "SG", "VN"), scale=0.15),
    M("Bolt", "transport", ["BOLT.EU/O/{n}", "BOLT RIDE {c}"], ("TH", "DE", "GB"), scale=0.12),
    M("Uber", "transport", ["UBER *TRIP {n}", "UBER   TRIP HELP.UBER.COM"], ("US", "GB", "CA", "JP"), scale=0.2),
    M("BTS Skytrain", "transport", ["BTS RABBIT {n}", "BTSC TOPUP {c}"], ("TH",), scale=0.1),
    M("PTT Station", "fuel", ["PTT STATION {c} {n}", "PTTOR {n}"], ("TH",), scale=0.5),
    M("Shell", "fuel", ["SHELL {c} {n}", "SHELL OIL {n}"], scale=0.5),
    M("Shopee", "shopping", ["SHOPEE TH {n}", "SHOPEEPAY*{n}", "SHP*ORDER{n}"], ("TH", "SG", "VN"), scale=0.4),
    M("Lazada", "shopping", ["LAZADA {n}", "LZD*{n} BANGKOK"], ("TH", "SG", "VN"), scale=0.4),
    M("Amazon", "shopping", ["AMZN MKTP US*{n}", "AMAZON.COM*{n}", "AMZN Mktp DE {n}"], ("US", "DE", "GB", "JP", "CA"), scale=0.5),
    M("Uniqlo", "shopping", ["UNIQLO {c}", "UNIQLO {n} {c}"], scale=0.6),
    M("IKEA", "shopping", ["IKEA {c}", "IKEA {n}"], scale=1.4),
    M("Central Department Store", "shopping", ["CENTRAL DEPT {c}", "CENTRAL {n} CHIDLOM"], ("TH",), scale=1.0),
    M("Apple", "shopping", ["APPLE STORE {c}", "APPLE ONLINE STORE"], scale=2.5),
    M("Netflix", "subscriptions", ["NETFLIX.COM", "NETFLIX {n}"], recurring=True, scale=0.08),
    M("Spotify", "subscriptions", ["SPOTIFY P{n}", "Spotify AB"], recurring=True, scale=0.05),
    M("YouTube Premium", "subscriptions", ["GOOGLE *YouTubePremium", "GOOGLE*YOUTUBE {n}"], recurring=True, scale=0.06),
    M("iCloud", "subscriptions", ["APPLE.COM/BILL", "APPLE.COM/BILL ITUNES.COM"], recurring=True, scale=0.03),
    M("ChatGPT", "subscriptions", ["OPENAI *CHATGPT SUBSCR", "OPENAI CHATGPT"], recurring=True, scale=0.2),
    M("Disney+", "subscriptions", ["DISNEYPLUS {n}", "DISNEY PLUS"], recurring=True, scale=0.06),
    M("Fitness First", "personal_care", ["FITNESS FIRST {c}", "FF MEMBERSHIP {n}"], recurring=True, scale=0.4),
    M("Boots", "health_medical", ["BOOTS {c} {n}", "BOOTS PHARMACY"], ("TH", "GB"), scale=0.2),
    M("Bumrungrad Hospital", "health_medical", ["BUMRUNGRAD INTL", "BUMRUNGRAD HOSP {n}"], ("TH",), scale=3.0),
    M("CVS Pharmacy", "health_medical", ["CVS/PHARMACY #{n}"], ("US",), scale=0.3),
    M("AIA Insurance", "insurance", ["AIA THAILAND PREM", "AIA CO LTD {n}"], ("TH", "SG"), recurring=True, scale=2.0),
    M("Muang Thai Life", "insurance", ["MUANG THAI LIFE ASSUR", "MTL PREMIUM {n}"], ("TH",), recurring=True, scale=2.0),
    M("GEICO", "insurance", ["GEICO *AUTO"], ("US",), recurring=True, scale=1.0),
    M("MEA Electricity", "utilities", ["MEA BILL PAYMENT", "METROPOLITAN ELEC {n}"], ("TH",), recurring=True, scale=0.8),
    M("MWA Water", "utilities", ["MWA WATER BILL", "MWA {n}"], ("TH",), recurring=True, scale=0.2),
    M("PG&E", "utilities", ["PGANDE WEB ONLINE"], ("US",), recurring=True, scale=0.9),
    M("AIS", "telecom", ["AIS MOBILE {n}", "ADVANCED INFO SERVICE"], ("TH",), recurring=True, scale=0.3),
    M("True", "telecom", ["TRUE MOVE H {n}", "TRUEONLINE"], ("TH",), recurring=True, scale=0.3),
    M("Verizon", "telecom", ["VZWRLSS*APOCC VISB"], ("US",), recurring=True, scale=0.5),
    M("Major Cineplex", "entertainment", ["MAJOR CINEPLEX {c}", "MAJOR {n}"], ("TH",), scale=0.2),
    M("Steam", "entertainment", ["STEAMGAMES.COM {n}", "STEAM PURCHASE"], scale=0.3),
    M("Agoda", "travel", ["AGODA.COM {n}", "AGODA COMPANY PTE"], scale=3.0),
    M("Thai Airways", "travel", ["THAI AIRWAYS {n}", "TG ONLINE {n}"], ("TH",), scale=5.0),
    M("AirAsia", "travel", ["AIRASIA {n}", "AIRASIA.COM"], scale=2.0),
    M("Booking.com", "travel", ["BOOKING.COM HOTEL", "BKG*HOTEL AT BOOKING.C"], scale=3.0),
    M("Chulalongkorn University", "education", ["CHULA TUITION {n}"], ("TH",), scale=10.0),
    M("Coursera", "education", ["COURSERA.ORG", "COURSERA {n}"], recurring=True, scale=0.4),
    M("Thai Red Cross", "gifts_donations", ["THAI RED CROSS DONATE", "TRCS DONATION {n}"], ("TH",), scale=1.0),
    M("UNICEF", "gifts_donations", ["UNICEF DONATION", "UNICEF*{n}"], scale=0.8),
    M("Revenue Department", "taxes_government", ["RD E-FILING PAYMENT", "REVENUE DEPT {n}"], ("TH",), scale=5.0),
    M("AWS", "business_expense", ["AWS EMEA", "AMAZON WEB SERVICES"], recurring=True, scale=0.6),
    M("WeWork", "business_expense", ["WEWORK {n} {c}"], recurring=True, scale=2.0),
    M("Krungsri Asset SSF/RMF", "investments", ["KSAM RMF SUBSCRIPT", "KRUNGSRI ASSET MGMT {n}"], ("TH",), scale=8.0),
    M("Vanguard", "investments", ["VANGUARD BUY {n}"], ("US",), scale=8.0),
    M("Condo Juristic Office", "housing_rent", ["JURISTIC PERSON {n} COMMON FEE"], ("TH",), recurring=True, scale=1.5),
]
# Ambiguous descriptors: the right answer is 'other' + needs_review.
# gold for these: merchant "unknown", category "other", needs_review true
AMBIGUOUS_RAWS = ["PAYPAL *{n}XYZ", "SQ *JKL {n}", "SUMUP *{n}", "POS PURCHASE {n}", "OMISE*{n}", "2C2P*{n} BKK", "STRIPE* {n}"]

CITIES = {
    "TH": ["BANGKOK", "BKK", "CHIANG MAI", "PHUKET", "SIAM PARAGON", "ASOK", "THONGLOR", "NONTHABURI", "PATTAYA"],
    "US": ["SAN FRANCISCO", "NEW YORK", "SEATTLE", "AUSTIN", "SAN JOSE CA"],
    "GB": ["LONDON", "MANCHESTER", "LEEDS"],
    "DE": ["BERLIN", "MUENCHEN", "KOELN"],
    "SG": ["ORCHARD", "TAMPINES", "JURONG"],
    "JP": ["SHIBUYA", "SHINJUKU", "OSAKA"],
    "CA": ["TORONTO", "VANCOUVER"],
    "VN": ["HO CHI MINH", "HANOI"],
}


def merchants_for(region: str) -> list[Merchant]:
    return [m for m in MERCHANTS if "*" in m.regions or region in m.regions]


def raw_descriptor(rng: random.Random, m: Merchant, region: str) -> str:
    t = rng.choice(m.raws)
    city = rng.choice(CITIES.get(region, CITIES["US"]))
    return t.format(n=rng.randrange(10, 9999), c=city)


THAI_NAMES = ["SOMCHAI J.", "NARUMOL K.", "PRAPHAN S.", "KANYARAT T.", "WICHAI P.", "MALEE R."]
WEST_NAMES = ["J. SMITH", "ANNA MUELLER", "DAVID CHEN", "SARAH O'NEIL", "LUKAS WEBER"]

# --------------------------------------------------------------------------- noise

OCR_SUBS = {"O": "0", "0": "O", "l": "1", "1": "l", "S": "5", "5": "S", "B": "8", "I": "l", "rn": "m", "m": "rn", "e": "c"}


def ocr_noise(rng: random.Random, s: str, rate: float) -> str:
    """Character confusions + dropped/duplicated spaces. Only apply to non-critical text."""
    if rate <= 0:
        return s
    out = []
    i = 0
    while i < len(s):
        two = s[i:i + 2]
        if two == "rn" and rng.random() < rate:
            out.append("m"); i += 2; continue
        ch = s[i]
        r = rng.random()
        if ch in OCR_SUBS and r < rate:
            out.append(OCR_SUBS[ch])
        elif ch == " " and r < rate:
            out.append(rng.choice(["", "  "]))
        else:
            out.append(ch)
        i += 1
    return "".join(out)


def ocr_amount(rng: random.Random, s: str, rate: float) -> str:
    """Recoverable amount noise only: O for 0, stray space after separator."""
    if rng.random() >= rate:
        return s
    if "0" in s and rng.random() < 0.6:
        idx = rng.choice([i for i, c in enumerate(s) if c == "0"])
        return s[:idx] + "O" + s[idx + 1:]
    return s.replace(",", ", ", 1) if "," in s else s


def lang_ratio(text: str) -> float:
    """Fraction of letters that are Thai."""
    letters = [c for c in text if c.isalpha()]
    if not letters:
        return 0.0
    return sum(1 for c in letters if "\u0e00" <= c <= "\u0e7f") / len(letters)
