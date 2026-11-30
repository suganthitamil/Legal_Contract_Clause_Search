"""Load CUAD contracts into our `Contract` model.

WHERE THE DATA COMES FROM (decision — see docs/DECISIONS.md):
  - TEXT  -> CUAD_v1.json  (510 contracts; the SAME text the gold clause offsets
                            `answer_start` refer to, so evaluation lines up later)
  - DATES, PARTIES -> master_clauses.csv (510 rows)
  We do NOT use full_contract_txt/: only 499 files and the names don't match the CSV.

HOW WE JOIN JSON <-> CSV:
  The names differ in spaces, dots, case and endings (".pdf"), e.g.
      CSV : "ELECTRAMECCANICA VEHICLES CORP. - Manufacturing Agreement "
      JSON: "ELECTRAMECCANICA VEHICLES CORP - Manufacturing Agreement"
  Keeping ONLY lower-case letters and digits makes them identical -> all 510 match.
"""

import calendar
import json
import re
from dataclasses import dataclass
from datetime import date, datetime
from pathlib import Path

import pandas as pd

from legal_contract_clause_search.config import Settings
from legal_contract_clause_search.model import Contract

# ---------------------------------------------------------------------------
# Step 1 — small helper functions (each does ONE thing, easy to test)
# ---------------------------------------------------------------------------

def make_key(name: str) -> str:
    """Turn a file name/title into a join key: lower-case letters + digits only.

    "ACME Corp. - Supply Agreement .pdf"  ->  "acmecorpsupplyagreementpdf"
    """
    # TODO (YOU DO): build the result from the characters of `name.lower()`
    # that are letters or digits. Hint: str.isalnum() + "".join(...) + a comprehension.
    result = ""
    for c in name.lower():
        if c.isalnum():
            result +=c 
  
    return result


# (keyword to look for in the lower-cased title, canonical type)
# Module-level constant (ALL_CAPS): built ONCE when the file is imported,
# not rebuilt on every function call.
# ORDER MATTERS: the first keyword found wins -> specific rules before general ones.
CONTRACT_TYPE_RULES = [
    ("co-branding", "Co-Branding"), ("co_branding", "Co-Branding"), ("cobranding", "Co-Branding"),
    ("strategic alliance", "Strategic Alliance"),
    ("joint venture", "Joint Venture"), ("joint filing", "Joint Venture"),
    ("non-compete", "Non-Compete"), ("non_compete", "Non-Compete"), ("noncompetition", "Non-Compete"),
    ("non-competition", "Non-Compete"), ("non competition", "Non-Compete"),
    ("non-disclosure", "NDA"), ("nondisclosure", "NDA"), ("confidentiality agreement", "NDA"),
    ("affiliate", "Affiliate"), ("franchise", "Franchise"), ("sponsorship", "Sponsorship"),
    ("endorsement", "Endorsement"), ("collaboration", "Collaboration"), ("cooperation", "Collaboration"),
    ("outsourcing", "Outsourcing"), ("consulting", "Consulting"), ("reseller", "Reseller"),
    ("distribut", "Distributor"),        # matches distributor AND distribution
    ("hosting", "Hosting"), ("development", "Development"), ("manufactur", "Manufacturing"),
    ("supply", "Supply"), ("transportation", "Transportation"), ("promotion", "Promotion"),
    ("marketing", "Marketing"), ("agency", "Agency"), ("maintenance", "Maintenance"),
    ("intellectual property", "IP"), ("license", "License"), ("licensing", "License"),
    ("service", "Service"), ("servicing", "Service"),   # very general, so they go LAST
]


def contract_type_labels() -> list[str]:
    """Every value the `contract_types` filter accepts (what GET /contract-types returns)."""
    return sorted({label for _, label in CONTRACT_TYPE_RULES} | {"Other"})


def normalize_contract_types(values: list[str]) -> list[str]:
    """Map user input to the stored spelling, ignoring case: "license" -> "License".

    An unknown value raises ValueError naming the valid ones, instead of silently
    returning no results (a typo would otherwise look like "no such contracts").
    """
    by_lower = {label.lower(): label for label in contract_type_labels()}
    out, unknown = [], []
    for v in values:
        label = by_lower.get(v.strip().lower())
        (out if label else unknown).append(label or v)
    if unknown:
        raise ValueError(f"Unknown contract type(s) {unknown}. Valid values: {', '.join(by_lower.values())}")
    return out


def parse_contract_type(title: str) -> str:
    """Map a contract title to one of ~25 canonical types (or "Other").

    We search the WHOLE title: cutting it at "-" first would turn
    "Co-Branding" into "Branding" and the co-branding rule could never match.
    """
    title = title.lower()                # lower-case once, before the loop
    for pattern, contract_type in CONTRACT_TYPE_RULES:
        if pattern in title:
            return contract_type         # first match wins
    return "Other"                       # loop finished, nothing matched

def parse_date(raw) -> date | None:
    """Your function from Lesson 6. Also handles pandas NaN (empty cells)."""
    if pd.isna(raw):          # NaN / None -> no date   (I added this line for pandas)
        return None
    else:
        if(not isinstance(raw, str)):
                return None
        else:
            try:
                return datetime.strptime(raw, "%m/%d/%y").date()
            except ValueError:
                return None


@dataclass
class SignDate:
    """A sign date that may be only partly known.

    CUAD writes unknown parts as "[]":  "[]/[]/2015" (year only), "09/[]/2019" (month + year).
    `start`/`end` are the earliest/latest day it can be, so a date filter can still use it.
    """
    start: date | None = None
    end: date | None = None
    precision: str | None = None        # "day" | "month" | "year" | None (unknown)


_PARTIAL = re.compile(r"^\s*(\d{1,2}|\[\])/(\d{1,2}|\[\])/(\d{4})\s*$")


def parse_sign_date(raw) -> SignDate:
    """Full dates via `parse_date`, plus CUAD's partial dates with "[]" blanks.

    "5/8/14" -> day; "09/[]/2019" -> Sept 2019; "[]/[]/2015" -> year 2015.
    "04/30/[]" (no year) or "[]/[]/20[]" (no full year) are too vague -> unknown.
    "07/31/2000; 07/[]/2000" (two dates) -> the first one.
    """
    if not isinstance(raw, str):
        return SignDate()
    raw = raw.split(";")[0].strip()
    if (d := parse_date(raw)) is not None:
        return SignDate(d, d, "day")
    m = _PARTIAL.match(raw)
    if not m:
        return SignDate()
    month, day, year = m.group(1), m.group(2), int(m.group(3))
    try:
        if month != "[]" and day != "[]":
            d = date(year, int(month), int(day))
            return SignDate(d, d, "day")
        if month != "[]":
            mo = int(month)
            return SignDate(date(year, mo, 1), date(year, mo, calendar.monthrange(year, mo)[1]), "month")
        return SignDate(date(year, 1, 1), date(year, 12, 31), "year")
    except ValueError:                     # e.g. month 13
        return SignDate()


def parse_parties(raw) -> list[str]:
    """'Rogers Cable ("Rogers"); EuroMedia ("Licensor")' -> ['Rogers Cable ("Rogers")', 'EuroMedia ("Licensor")']"""
    if pd.isna(raw):
        return []
    # Split on ";" , strip spaces, drop empty pieces.
    return [p.strip() for p in str(raw).split(";") if p.strip()]


# ---------------------------------------------------------------------------
# Step 2 — read the two sources
# ---------------------------------------------------------------------------

def read_csv_metadata(csv_path: Path) -> dict[str, dict]:
    """Return {join_key: {"sign_date": ..., "parties": [...]}} from master_clauses.csv."""
    df = pd.read_csv(csv_path)
    metadata = {}
    for _, row in df.iterrows():
        key = make_key(Path(row["Filename"]).stem)      # .stem drops ".pdf"
        metadata[key] = {
            "sign_date": parse_sign_date(row["Agreement Date-Answer"]),
            "parties": parse_parties(row["Parties-Answer"]),
        }
    return metadata


def read_json_contracts(json_path: Path) -> list[dict]:
    """Return [{"title": ..., "text": ...}, ...] from CUAD_v1.json (SQuAD format).

    Shape of the file:
      {"data": [ {"title": "...", "paragraphs": [ {"context": FULL TEXT, "qas": [...]} ]}, ... ]}
    Each contract has exactly ONE paragraph, whose "context" is the full contract text.
    """
    payload = json.loads(json_path.read_text(encoding="utf-8"))
    return [
        {"title": item["title"], "text": item["paragraphs"][0]["context"]}
        for item in payload["data"]
    ]


# ---------------------------------------------------------------------------
# Step 3 — join them into Contract objects
# ---------------------------------------------------------------------------

def load_cuad(settings: Settings) -> list[Contract]:
    # TODO (YOU DO, config.py): these two paths need a `cuad_dir` setting
    # pointing at the "CUAD_v1" FOLDER (not the csv file). Change config.py.
    metadata = read_csv_metadata(settings.cuad_dir / "master_clauses.csv")
    raw_contracts = read_json_contracts(settings.cuad_dir / "CUAD_v1.json")

    contracts = []
    for raw in raw_contracts:
        key = make_key(raw["title"])
        meta = metadata.get(key)            # .get -> None if not found (no crash)
        if meta is None:
            print(f"WARNING: no CSV row for {raw['title']!r}")
            meta = {"sign_date": SignDate(), "parties": []}

        contracts.append(
            Contract(
                doc_id=key,                 # stable: same input -> same id every run
                title=raw["title"],
                contract_type=parse_contract_type(raw["title"]),
                sign_date=meta["sign_date"].start,
                sign_date_end=meta["sign_date"].end,
                sign_date_precision=meta["sign_date"].precision,
                parties=meta["parties"],
                text=raw["text"],
            )
        )
    return contracts


# ---------------------------------------------------------------------------
# Run this file directly to check your work:
#   uv run python -m legal_contract_clause_search.loaders.cuad
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    # Quick self-checks for YOUR functions
    assert make_key("ACME Corp. - Supply Agreement .pdf") == "acmecorpsupplyagreementpdf"
    assert parse_contract_type("ACCURAYINC_09_01_2010-EX-10.31-DISTRIBUTOR AGREEMENT") == "Distributor"
    assert parse_contract_type("2ThemartComInc_19990826_EX-10.10_Co-Branding Agreement_ Agency Agreement") == "Co-Branding"
    assert parse_contract_type("XYZ_EX-10.1_Content License Agreement") == "License"
    assert parse_contract_type("Random Document") == "Other"
    assert parse_date("5/8/14") == date(2014, 5, 8)
    assert parse_date(float("nan")) is None
    assert parse_sign_date("[]/[]/2015") == SignDate(date(2015, 1, 1), date(2015, 12, 31), "year")
    assert parse_sign_date("04/30/[]") == SignDate()
    print("helper checks passed")

    contracts = load_cuad(Settings())
    print("contracts loaded:", len(contracts))                       # expect 510
    with_date = sum(c.sign_date is not None for c in contracts)
    print(f"with sign_date: {with_date} ({with_date / len(contracts):.0%})")
    for prec in ("day", "month", "year", None):
        print(f"  precision {prec}: {sum(c.sign_date_precision == prec for c in contracts)}")
    print(contracts[0].doc_id, "|", contracts[0].contract_type, "|", contracts[0].sign_date)
    print(contracts[0].parties)

    # Count contracts per type (a dict used as a counter)
    counts: dict[str, int] = {}
    for c in contracts:
        counts[c.contract_type] = counts.get(c.contract_type, 0) + 1
    for contract_type, n in sorted(counts.items(), key=lambda kv: -kv[1])[:15]:
        print(f"{n:4d}  {contract_type}")
