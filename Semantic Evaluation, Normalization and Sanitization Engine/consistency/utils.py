from __future__ import annotations

import re
import unicodedata
from difflib import SequenceMatcher
from typing import Any, Iterable

import numpy as np
import pandas as pd

try:  # optional speed-up, pure-python fallback below
    from rapidfuzz import fuzz as _rf
except ImportError:  # pragma: no cover
    _rf = None

# ---------------------------------------------------------------------------
# Unified audit schema (every stage writes the same columns)
# ---------------------------------------------------------------------------
AUDIT_COLUMNS = [
    "stage",            # normalization | canonicalization | entity_resolution | target_guard
    "column",
    "operation",
    "original_value",
    "new_value",
    "occurrences",      # number of rows affected
    "confidence",
    "method",
    "detail",
]

MISSING_TEXT = "<NA>"


def _fmt(v: Any) -> str:
    if v is None:
        return MISSING_TEXT
    try:
        if pd.isna(v):
            return MISSING_TEXT
    except (TypeError, ValueError):
        pass
    return str(v)


def make_audit(rows: list[dict]) -> pd.DataFrame:
    if not rows:
        return pd.DataFrame(columns=AUDIT_COLUMNS)
    df = pd.DataFrame(rows)
    for c in AUDIT_COLUMNS:
        if c not in df.columns:
            df[c] = None
    df["original_value"] = df["original_value"].map(_fmt)
    df["new_value"] = df["new_value"].map(_fmt)
    return df[AUDIT_COLUMNS]


def combine_frames(*frames: pd.DataFrame | None) -> pd.DataFrame:
    valid = [f for f in frames if f is not None and not f.empty]
    if not valid:
        return pd.DataFrame()
    return pd.concat(valid, ignore_index=True, sort=False)


# ---------------------------------------------------------------------------
# Value helpers
# ---------------------------------------------------------------------------
def to_object(series: pd.Series) -> pd.Series:
    """Work on plain python objects regardless of category / string / arrow dtype."""
    if series.dtype == object:
        return series
    return series.astype(object).where(series.notna(), np.nan)


def apply_replacements(series: pd.Series, repl: dict) -> pd.Series:
    """Vectorised replacement of a few unique values; everything else untouched."""
    if not repl:
        return series
    mapped = series.map(repl)
    return series.where(mapped.isna(), mapped)


def strip_accents(text: str) -> str:
    return "".join(c for c in unicodedata.normalize("NFKD", text) if not unicodedata.combining(c))


_DROP = re.compile(r"[.'’`]")
_PUNCT = re.compile(r"[^\w\s]|_", re.UNICODE)


def match_key(value: Any) -> str:
    """
    Aggressive canonical key used ONLY for grouping, never written to the data:
    case, accents, punctuation, spacing are ignored.  'U.S.A.' == 'USA' == 'usa'.
    """
    text = strip_accents(str(value)).casefold().replace("&", " and ")
    text = _DROP.sub("", text)
    text = _PUNCT.sub(" ", text)
    key = " ".join(text.split())
    return key or str(value).strip().casefold()


def parse_numeric(strings: pd.Series) -> pd.Series:
    """Parse numeric-looking strings (handles '1,234.5' but not European decimals)."""
    s = strings.astype(str).str.strip()
    thousands = s.str.match(r"^-?\d{1,3}(,\d{3})+(\.\d+)?$")
    s = s.where(~thousands, s.str.replace(",", "", regex=False))
    return pd.to_numeric(s, errors="coerce")


# ---------------------------------------------------------------------------
# Similarity + "these are different things" guard
# ---------------------------------------------------------------------------
def lexical_sim(a: str, b: str) -> float:
    if a == b:
        return 1.0
    if _rf is not None:
        return max(_rf.ratio(a, b), _rf.token_sort_ratio(a, b)) / 100.0
    r = SequenceMatcher(None, a, b).ratio()
    ta, tb = " ".join(sorted(a.split())), " ".join(sorted(b.split()))
    if ta != a or tb != b:
        r = max(r, SequenceMatcher(None, ta, tb).ratio())
    return r


_NEGATIONS = {"not", "non", "no", "without", "never", "none", "anti"}
_DIRECTIONAL_MODIFIERS = {
    "north", "south", "east", "west", "northern", "southern", "eastern", "western",
    "central", "upper", "lower", "inner", "outer", "new", "old",
}
_ROLE_MODIFIERS = {
    "senior", "sr", "junior", "jr", "lead", "principal", "staff", "chief",
    "assistant", "associate", "intern", "trainee", "entry", "executive",
    "vice", "deputy", "head", "i", "ii", "iii", "iv", "v",
}


def has_discriminator(a_key: str, b_key: str) -> bool:
    """
    Domain-agnostic veto: values that differ in a digit, a short token, a negation,
    a directional/role modifier, or a distinct whole word (>= 2 edits) are different
    categories even if embeddings or overall edit distance say they are 'close'.
    """
    ta, tb = a_key.split(), b_key.split()
    sa, sb = set(ta), set(tb)
    da, db = sa - sb, sb - sa
    if not da and not db:
        return False  # same tokens, different order
    if any(any(ch.isdigit() for ch in t) for t in da | db):
        return True
    if (da | db) & (_NEGATIONS | _DIRECTIONAL_MODIFIERS | _ROLE_MODIFIERS):
        return True
    if len(da) == 1 and len(db) == 1:
        x, y = next(iter(da)), next(iter(db))
        if len(x) <= 2 and len(y) <= 2:
            return True
        if len(ta) == len(tb) >= 2:
            if min(len(x), len(y)) <= 3 or edit_distance(x, y, cap=3) >= 2:
                return True
    if len(ta) == 1 and len(tb) == 1 and max(len(a_key), len(b_key)) <= 2:
        return True     # 'ny' vs 'nj', 'm' vs 'f'
    return False


def char_ngrams(key: str, n: int = 3) -> set[str]:
    padded = f" {key} "
    if len(padded) <= n:
        return {padded}
    return {padded[i : i + n] for i in range(len(padded) - n + 1)}


def pick_representative(variants: Iterable[str], counts: dict[str, int]) -> str:
    """Most frequent raw spelling; ties prefer 'has capitals', then tidy casing, then alphabetical."""
    return max(
        variants,
        key=lambda v: (counts.get(v, 0), v != v.lower(), v.istitle() or v.isupper(), [-ord(c) for c in v]),
    )


def edit_distance(a: str, b: str, cap: int = 4) -> int:
    """Damerau-Levenshtein (adjacent transposition) distance, returns cap+1 if larger than cap."""
    if a == b:
        return 0
    la, lb = len(a), len(b)
    if abs(la - lb) > cap:
        return cap + 1
    prev2, prev = None, list(range(lb + 1))
    for i in range(1, la + 1):
        cur = [i] + [0] * lb
        for j in range(1, lb + 1):
            cost = 0 if a[i - 1] == b[j - 1] else 1
            cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + cost)
            if i > 1 and j > 1 and a[i - 1] == b[j - 2] and a[i - 2] == b[j - 1]:
                cur[j] = min(cur[j], prev2[j - 2] + 1)
        if min(cur) > cap:
            return cap + 1
        prev2, prev = prev, cur
    return min(prev[lb], cap + 1)


def max_typo_edits(a: str, b: str) -> int:
    """How many character edits still look like a typo (grows with word length)."""
    n = min(len(a), len(b))
    return 1 if n <= 8 else 2 if n <= 15 else 3


_LIST_SEP = re.compile(r"[;,/|]")


def list_conflict(a_raw: str, b_raw: str) -> bool:
    """
    Multi-select / list answers ('Ohio, Wyoming' vs 'Ohio, Washington', 'Scotland, UK' vs 'Scotland')
    are different answers whenever their item sets differ - never merge them on similarity.
    """
    if not (_LIST_SEP.search(a_raw) or _LIST_SEP.search(b_raw)):
        return False
    sa = {match_key(x) for x in _LIST_SEP.split(a_raw) if x.strip()}
    sb = {match_key(x) for x in _LIST_SEP.split(b_raw) if x.strip()}
    return sa != sb


_FORMATTED_NUM_RE = re.compile(r"^[+-]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?(?:[eE][+-]?\d+)?$")
_CURRENCY_CODES = {
    "USD", "GBP", "EUR", "CAD", "AUD", "NZD", "JPY", "CNY", "INR",
    "CHF", "SEK", "NOK", "DKK", "SGD", "HKD", "ZAR", "BRL", "MXN",
}
_CURRENCY_SYMBOLS = "$£€¥₹₩₽"


def has_complex_values(series: pd.Series) -> bool:
    """Return True if any non-null entry in `series` is a list, dict, set, tuple, or ndarray."""
    for value in series.dropna():
        if isinstance(value, (list, tuple, dict, set)) or getattr(value, "ndim", 0) > 0:
            return True
    return False


def parse_formatted_number(value: Any) -> float:
    """Parse formatted numbers such as '$75,000', '75,000 USD', '(1,200)', or '12.5%'; return NaN on failure."""
    import numbers

    try:
        missing = pd.isna(value)
        if bool(missing) if not hasattr(missing, "__len__") else False:
            return float("nan")
    except (TypeError, ValueError):
        return float("nan")

    if isinstance(value, numbers.Number) and not isinstance(value, bool):
        return float(value)
    if not isinstance(value, str):
        return float("nan")

    text = value.strip().replace("\u00a0", " ")
    if not text:
        return float("nan")
    negative_parentheses = text.startswith("(") and text.endswith(")")
    if negative_parentheses:
        text = text[1:-1].strip()
    text = text.replace(" ", "")
    for symbol in _CURRENCY_SYMBOLS:
        text = text.replace(symbol, "")
    if text.endswith("%"):
        text = text[:-1]
    upper = text.upper()
    for code in _CURRENCY_CODES:
        if upper.startswith(code):
            text = text[len(code):]
            break
        if upper.endswith(code):
            text = text[:-len(code)]
            break
    if not _FORMATTED_NUM_RE.fullmatch(text):
        return float("nan")
    try:
        num = float(text.replace(",", ""))
        return -num if negative_parentheses else num
    except ValueError:
        return float("nan")
