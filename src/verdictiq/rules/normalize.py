"""Small normalisation helpers shared by rule templates."""
from __future__ import annotations

import re
from datetime import date, datetime

_COMPANY_SUFFIXES = {
    "ltd", "llc", "inc", "pvt", "gmbh", "co", "corp", "limited",
    "corporation", "incorporated", "private", "plc", "llp", "bv", "sa", "ag",
}
_DATE_FORMATS = ("%Y-%m-%d", "%d/%m/%Y", "%d-%m-%Y", "%d %b %Y", "%d %B %Y", "%b %d, %Y", "%B %d, %Y")


def money(x: float | int | str | None) -> float:
    """Parse a money value ("$1,234.50", 1234.5) and round to 2dp."""
    if x is None:
        return 0.0
    if isinstance(x, str):
        cleaned = re.sub(r"[^0-9.\-]", "", x.strip())
        if cleaned in ("", "-", ".", "-."):
            raise ValueError(f"not a money value: {x!r}")
        return round(float(cleaned), 2)
    return round(float(x), 2)


def company(name: str | None) -> str:
    """Canonical company name: casefold, no punctuation, no legal suffixes."""
    if not name:
        return ""
    text = re.sub(r"[^\w\s]", " ", name.casefold())
    words = [w for w in text.split() if w not in _COMPANY_SUFFIXES]
    return " ".join(words)


def lane_key(lane: str, service: str) -> str:
    """Canonical lane+service key, e.g. ("Chennai - Rotterdam", "40 HC") -> "CHENNAIROTTERDAM|40HC"."""
    def squash(s: str) -> str:
        return re.sub(r"[\s\-‐-―_/>]+", "", (s or "").upper())
    return f"{squash(lane)}|{squash(service)}"


def invoice_no(number: str | None) -> str:
    """Canonical invoice number: casefold, alphanumerics only."""
    return re.sub(r"[^0-9a-z]", "", (number or "").casefold())


def parse_date(value: date | datetime | str) -> date:
    """Parse a date from a date/datetime or common string formats."""
    if isinstance(value, datetime):
        return value.date()
    if isinstance(value, date):
        return value
    s = value.strip()
    for fmt in _DATE_FORMATS:
        try:
            return datetime.strptime(s, fmt).date()
        except ValueError:
            continue
    raise ValueError(f"unrecognised date: {value!r}")
