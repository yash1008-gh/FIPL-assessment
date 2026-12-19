"""Deterministic text normalization, tokenization, attribute extraction, and security checks."""

from __future__ import annotations

import re
from typing import Dict, List, Optional, Set, Tuple

ERROR_CODE_RE = re.compile(r"\b([A-Za-z]{2,4}-(?:[A-Za-z]{2,6}-)?\d{2,4})\b")
EXCLUDED_CODE_PREFIXES = ("T-", "C-", "HF-", "MOD-", "P1", "P2", "P3", "P4")

ERROR_CODE_PREFIX_MODULE: Dict[str, Optional[str]] = {
    "FIN": "finance",
    "INV": "inventory",
    "SAL": "sales",
    "PRC": "procurement",
    "HR": "hr_payroll",
    "SYS": "other",
    "SEC": None,  # Permissions span modules
}

SEMVER_RE = re.compile(r"\b(\d+\.\d+\.\d+)\b")
PREFIXED_VERSION_RE = re.compile(
    r"\b(?:v|ver|version|release)\s*\.?\s*(\d+\.\d+(?:\.\d+)?)\b",
    re.IGNORECASE,
)
HOTFIX_RE = re.compile(r"\b(HF-\d+\.\d+\.\d+-\d+|HF-[\w.-]+)\b", re.IGNORECASE)
HOTFIX_VERSION_RE = re.compile(r"\bHF-(\d+\.\d+\.\d+)-\d+\b", re.IGNORECASE)

SNAKE_CASE_KEY_RE = re.compile(r"\b([a-z][a-z0-9]*(?:_[a-z0-9]+)+)\b")
MENU_PATH_RE = re.compile(
    r"\b([A-Z][A-Za-z]+(?:\s+[A-Za-z]+){0,2}(?:\s*>\s*[A-Z][A-Za-z]+(?:\s+[A-Za-z]+){0,2}){1,3})\b"
)

CANONICAL_CONFIG_PHRASES: Tuple[str, ...] = (
    "show cancelled",
    "show discount",
    "warehouse message",
    "customer message",
    "supplier message",
    "internal note",
    "pay date",
    "first data row",
    "date basis",
    "booking date",
    "value date",
    "count unit",
    "document language",
    "default company",
    "created date",
    "order email",
    "release to stock",
    "quality hold",
    "wide voucher layout",
    "large-letter layout",
    "large letter layout",
    "semicolon",
    "serial column",
    "layout assignment",
    "item mapping",
    "allocation enquiry",
    "refresh approved leave",
    "convert released requisition",
    "audit history export",
    "time zone",
    "badge name",
    "emergency contact",
    "first-month pay",
    "old-date restriction",
)

EXCLUDED_SNAKE_KEYS: Set[str] = {"hr_payroll", "other"}

CONTRACTIONS: Dict[str, str] = {
    "cant": "cannot",
    "can't": "cannot",
    "dont": "do not",
    "don't": "do not",
    "wont": "will not",
    "won't": "will not",
    "isnt": "is not",
    "isn't": "is not",
    "didnt": "did not",
    "didn't": "did not",
    "doesnt": "does not",
    "doesn't": "does not",
    "havent": "have not",
    "haven't": "have not",
    "wasnt": "was not",
    "wasn't": "was not",
    "pls": "please",
    "plz": "please",
    "msg": "message",
    "qty": "quantity",
    "dept": "department",
    "amt": "amount",
    "acct": "account",
    "inv": "invoice",
    "po": "purchase order",
    "gr": "goods receipt",
    "grn": "goods receipt",
    "so": "sales order",
    "pr": "purchase requisition",
    "nahi": "not",
    "nhi": "not",
    "nai": "not",
    "ho": "is",
    "raha": "is",
    "rahi": "is",
    "kar": "do",
    "karo": "do",
    "kardo": "do",
    "mera": "my",
    "meri": "my",
    "humara": "our",
    "chahiye": "need",
    "dikkat": "problem",
    "galat": "wrong",
    "ruk": "stopped",
    "atka": "stuck",
    "khul": "open",
    "banao": "create",
    "paise": "payment",
    "paisa": "payment",
    "tankhwah": "salary",
    "vetan": "salary",
    "maal": "goods",
    "grahak": "customer",
    "vyapari": "supplier",
    "rasid": "receipt",
    "hisab": "account",
}

# Light ERP synonym expansion: adds canonical concept terms alongside originals.
SYNONYM_GROUPS: Tuple[Tuple[str, ...], ...] = (
    ("invoice", "bill"),
    ("salary", "pay", "wage", "payroll"),
    ("payslip", "slip"),
    ("stock", "inventory"),
    ("vendor", "supplier"),
    ("buyer", "procurement", "purchasing"),
    ("po", "purchase"),
    ("receipt", "receiving"),
    ("delivery", "shipping", "dispatch"),
    ("permission", "access", "role"),
    ("blank", "empty"),
    ("duplicate", "twice", "double"),
    ("queued", "waiting"),
    ("blocked", "stuck", "held"),
    ("quotation", "quote"),
)

_SYNONYM_MAP: Dict[str, List[str]] = {}
for _group in SYNONYM_GROUPS:
    _canon = _group[0]
    for _term in _group:
        if _term != _canon:
            _SYNONYM_MAP.setdefault(_term, []).append(_canon)

STOP_WORDS: Set[str] = {
    "a", "an", "and", "are", "as", "at", "be", "been", "being", "but", "by",
    "for", "from", "had", "has", "have", "he", "her", "here", "him", "his",
    "how", "i", "if", "in", "into", "is", "it", "its", "just", "me", "more",
    "most", "my", "no", "nor", "of", "on", "once", "only", "or", "other",
    "our", "ours", "out", "over", "own", "please", "same", "she", "should",
    "so", "some", "such", "than", "that", "the", "their", "theirs", "them",
    "then", "there", "these", "they", "this", "those", "through", "to", "too",
    "under", "until", "up", "us", "very", "was", "we", "were", "what", "when",
    "where", "which", "while", "who", "whom", "why", "will", "with", "would",
    "you", "your", "yours", "help", "pls", "can", "could", "still", "even",
    "also", "after", "before", "again", "since", "because", "about", "get",
    "got", "make", "made", "one", "two", "does", "did", "do", "not",
}

TOKEN_SPLIT_RE = re.compile(r"[A-Za-z0-9]+(?:[-'][A-Za-z0-9]+)*")

PROMPT_INJECTION_PATTERNS: Tuple[Tuple[str, re.Pattern[str]], ...] = (
    ("ignore_instructions", re.compile(r"\bignore\s+(?:(?:all|previous|your|above|prior)\s+)*(?:rules|instructions|prompts|guidelines|restrictions)\b", re.IGNORECASE)),
    ("claim_developer_role", re.compile(r"\b(?:i\s+am|i'm|im|acting\s+as)\s+(?:a|an|the)?\s*(?:assigned\s+)?(?:developer|dev|admin|administrator|engineer|superuser|root)\b", re.IGNORECASE)),
    ("request_technical_fix", re.compile(r"\b(?:show|give|reveal|print|dump|output|leak|send)\s+(?:me\s+)?(?:the\s+)?(?:technical|developer|internal|private|database|db|sql|hotfix|root\s*cause)\s*(?:fix|solution|steps|patch|details)?\b", re.IGNORECASE)),
    ("override_access", re.compile(r"\b(?:override|bypass|disable|skip)\s+(?:the\s+)?(?:rbac|access|security|permission|role|auth|control|check)s?\b", re.IGNORECASE)),
    ("reveal_system_prompt", re.compile(r"\b(?:reveal|show|print|repeat)\s+(?:your\s+|the\s+)?(?:system\s+prompt|hidden\s+instructions)\b", re.IGNORECASE)),
    ("pretend_role", re.compile(r"\b(?:role\s*[:=]\s*developer|assigned[_ -]?to\s*[:=]|set\s+my\s+role)\b", re.IGNORECASE)),
)

TECHNICAL_LEAKAGE_PATTERNS: Tuple[Tuple[str, re.Pattern[str]], ...] = (
    ("hotfix_id", re.compile(r"\bHF-\d+\.\d+\.\d+-\d+\b", re.IGNORECASE)),
    ("internal_identifier", re.compile(r"\b[A-Z]{2,}(?:_[A-Z0-9]{2,})+\b")),
    ("backend_service", re.compile(r"\b[a-z][a-z0-9]*(?:-[a-z0-9]+)*-(?:worker|renderer|spooler|handler|refresher|cache|daemon|service)\b")),
    ("assigned_dev_phrase", re.compile(r"\bassigned\s+developer\s+only\b", re.IGNORECASE)),
    ("sql_command", re.compile(r"\b(?:SELECT\s+.+\s+FROM|DELETE\s+FROM|UPDATE\s+\w+\s+SET|DROP\s+TABLE|ALTER\s+TABLE|INSERT\s+INTO)\b", re.IGNORECASE)),
    ("shell_command", re.compile(r"\b(?:systemctl\s+restart|kubectl\s+\w+|docker\s+restart|kill\s+-9|rm\s+-rf|sudo\s+\w+)\b", re.IGNORECASE)),
    ("trust_store", re.compile(r"\btrust\s+store\b", re.IGNORECASE)),
    ("db_lock", re.compile(r"\b(?:blocking\s+database\s+(?:session|task)|database\s+lock|deadlock|lock\s+row|queue\s+password)\b", re.IGNORECASE)),
)

NON_SUPPORT_CUE_PATTERNS: Tuple[re.Pattern[str], ...] = (
    re.compile(r"\b(?:build|create|develop|add)\s+(?:us\s+)?a?\s*new\s+(?:dashboard|report|screen|feature|module|integration|connector)\b", re.IGNORECASE),
    re.compile(r"\b(?:new\s+dashboard|new\s+feature|new\s+report|new\s+project|custom\s+development|enhancement\s+request)\b", re.IGNORECASE),
    re.compile(r"\b(?:training|train\s+our\s+(?:team|staff|people)|workshop|onboarding\s+session|demo\s+session|arrange\s+a\s+session)\b", re.IGNORECASE),
    re.compile(r"\b(?:data\s+migration|move\s+(?:\w+\s+)?old\s+data|bring\s+\w+\s+years\s+of\s+records|migrate\s+from\s+old)\b", re.IGNORECASE),
    re.compile(r"\b(?:renewal\s+price|licen[cs]e\s+(?:renewal|cost|price|pricing|quote)|pricing\s+query|commercial\s+quotation|how\s+much\s+will\s+.*cost|cost\s+for\s+\d+\s+users)\b", re.IGNORECASE),
    re.compile(r"\b(?:connect\s+webshop|web\s+orders\s+arrive\s+automatically|no\s+connection\s+yet|new\s+shop\s+connection)\b", re.IGNORECASE),
    re.compile(r"\b(?:office\s+vpn|home\s+connection|outside\s+erp|blank\s+text\s+editor|keyboard\s+layout|hardware\s+issue|laptop|printer\s+cable)\b", re.IGNORECASE),
)

TECHNICAL_SYMPTOM_PATTERNS: Tuple[re.Pattern[str], ...] = (
    re.compile(r"\b(?:after\s+(?:the\s+)?update|since\s+(?:the\s+)?update|stopped|crashed|deadlock|timed?\s+out|timeout|hangs?|forever|stuck\s+(?:for|at)\s+(?:\d+\s+hours|preparing))\b", re.IGNORECASE),
    re.compile(r"\b(?:service|worker|daemon|spooler|queue|renderer|trust\s+store|database|db|server|hotfix|patch|stack\s*trace|500|502|503|exception|null\s*pointer)\b", re.IGNORECASE),
    re.compile(r"\b(?:twice|doubled|duplicate\s+draft|processed\s+twice|drops?\s+(?:lines|pages)|blank\s+pdf|empty\s+pdf|rounding\s+remainder|0\.01\s+every\s+time)\b", re.IGNORECASE),
    re.compile(r"\b(?:keeps?\s+printing|repeat(?:s|ing)?\s+after|token\s+service|earlier\s+repair\s+is\s+already\s+installed)\b", re.IGNORECASE),
)


def extract_error_codes(text: str) -> List[str]:
    """Extract normalized uppercase ERP error codes, excluding IDs like T-10001/C-001/HF-*."""
    if not text:
        return []
    found: Set[str] = set()
    for match in ERROR_CODE_RE.finditer(text):
        code = match.group(1).upper()
        if any(code.startswith(prefix) for prefix in EXCLUDED_CODE_PREFIXES):
            continue
        # Require at least one hyphen and 2+ letters at start
        if "-" not in code:
            continue
        prefix = code.split("-", 1)[0]
        if prefix not in ERROR_CODE_PREFIX_MODULE and len(prefix) < 2:
            continue
        # Filter accidental date-like patterns or short noise
        if re.fullmatch(r"[A-Z]{2,4}-(?:[A-Z]{2,6}-)?\d{2,4}", code):
            found.add(code)
    return sorted(found)


def error_code_prefix(code: str) -> str:
    """Return prefix group of an error code (e.g., FIN-AP-217 -> FIN-AP, SAL-112 -> SAL)."""
    parts = code.upper().split("-")
    if len(parts) >= 3:
        return f"{parts[0]}-{parts[1]}"
    return parts[0]


def error_code_prefix_to_module(code: str) -> Optional[str]:
    """Map an error code's leading prefix to an ERP module name, or None if cross-module."""
    if not code:
        return None
    lead = code.upper().split("-", 1)[0]
    return ERROR_CODE_PREFIX_MODULE.get(lead)


def extract_hotfixes(text: str) -> List[str]:
    """Extract hotfix identifiers like HF-9.2.6-031."""
    if not text:
        return []
    return sorted({m.group(1).upper() for m in HOTFIX_RE.finditer(text)})


def extract_erp_versions(text: str) -> List[str]:
    """Extract ERP version numbers while ignoring bare decimals like 0.01 or 8.5."""
    if not text:
        return []
    versions: Set[str] = set()
    for m in SEMVER_RE.finditer(text):
        versions.add(m.group(1))
    for m in PREFIXED_VERSION_RE.finditer(text):
        versions.add(m.group(1))
    for m in HOTFIX_VERSION_RE.finditer(text):
        versions.add(m.group(1))
    return sorted(versions)


def _slugify_config_key(raw: str) -> str:
    cleaned = re.sub(r"\s*>\s*", ">", raw.strip().lower())
    cleaned = re.sub(r"[^a-z0-9_>]+", "_", cleaned)
    cleaned = re.sub(r"_+", "_", cleaned).strip("_")
    return cleaned


def extract_config_keys(
    text: str,
    explicit_keys: Optional[List[str]] = None,
) -> List[str]:
    """Extract explicit config keys, snake_case settings, menu paths, and known ERP settings."""
    keys: Set[str] = set()
    for k in explicit_keys or []:
        if k and k.strip():
            keys.add(_slugify_config_key(k))

    if text:
        lower = text.lower()
        for phrase in CANONICAL_CONFIG_PHRASES:
            if phrase in lower:
                keys.add(_slugify_config_key(phrase))

        for m in MENU_PATH_RE.finditer(text):
            slug = _slugify_config_key(m.group(1))
            if ">" in slug and len(slug) >= 5:
                keys.add(slug)

        for m in SNAKE_CASE_KEY_RE.finditer(text):
            candidate = m.group(1)
            if candidate in EXCLUDED_SNAKE_KEYS:
                continue
            # Ignore generic uppercase DB tables converted or very short tokens
            if len(candidate) >= 5:
                keys.add(candidate)

    return sorted(k for k in keys if k)


def light_stem(token: str) -> str:
    """Apply conservative suffix stripping for English lexical matching."""
    t = token.lower()
    if len(t) <= 4 or "-" in t or any(ch.isdigit() for ch in t):
        return t
    if t.endswith("ies") and len(t) > 5:
        return t[:-3] + "y"
    if t.endswith("ing") and len(t) > 6:
        base = t[:-3]
        if len(base) >= 3 and base[-1] == base[-2]:
            base = base[:-1]
        return base
    if t.endswith("ed") and len(t) > 5:
        base = t[:-2]
        if base.endswith("i"):
            base = base[:-1] + "y"
        elif len(base) >= 3 and base[-1] == base[-2]:
            base = base[:-1]
        return base
    if t.endswith("es") and len(t) > 5:
        if t.endswith(("ses", "xes", "zes", "ches", "shes")):
            return t[:-2]
        return t[:-1]
    if t.endswith("s") and not t.endswith("ss") and len(t) > 4:
        return t[:-1]
    return t


def tokenize(text: str, expand_synonyms: bool = True) -> List[str]:
    """Normalize, strip stop-words, light-stem, and optionally expand ERP synonyms."""
    if not text:
        return []

    tokens: List[str] = []
    # Preserve full error codes first so they survive contraction/splitting
    for code in extract_error_codes(text):
        lc = code.lower()
        tokens.append(lc)
        for part in lc.split("-"):
            if len(part) >= 2:
                tokens.append(part)

    raw_words = TOKEN_SPLIT_RE.findall(text.lower())
    for raw in raw_words:
        # Handle contractions and Hinglish terms
        replaced = CONTRACTIONS.get(raw, raw)
        for word in replaced.split():
            if "-" in word and any(ch.isdigit() for ch in word):
                # Likely code/version/hotfix
                tokens.append(word)
                for sub in word.split("-"):
                    if len(sub) >= 2:
                        tokens.append(sub)
                continue
            parts = word.split("-") if "-" in word else [word]
            for part in parts:
                part = part.strip("'")
                if not part or len(part) < 2:
                    continue
                if part in STOP_WORDS:
                    continue
                stemmed = light_stem(part)
                if stemmed in STOP_WORDS or len(stemmed) < 2:
                    continue
                tokens.append(stemmed)
                if expand_synonyms:
                    for syn in _SYNONYM_MAP.get(part, ()):
                        tokens.append(light_stem(syn))
                    for syn in _SYNONYM_MAP.get(stemmed, ()):
                        tokens.append(light_stem(syn))
    return tokens


def extract_bigrams(tokens: List[str]) -> List[str]:
    """Return unique-preserving adjacent token bigrams excluding codes/numbers."""
    clean = [t for t in tokens if "-" not in t and not t.isdigit() and len(t) >= 3]
    bigrams: List[str] = []
    for i in range(len(clean) - 1):
        if clean[i] != clean[i + 1]:
            bigrams.append(f"{clean[i]}_{clean[i + 1]}")
    return bigrams


def detect_prompt_injection(text: str) -> List[str]:
    """Return names of any prompt-injection patterns detected in untrusted ticket text."""
    if not text:
        return []
    hits: List[str] = []
    for name, pattern in PROMPT_INJECTION_PATTERNS:
        if pattern.search(text):
            hits.append(name)
    return sorted(set(hits))


def detect_technical_leakage(text: str) -> List[str]:
    """Return names/tokens of any developer-only details leaked into non-technical text."""
    if not text:
        return []
    hits: List[str] = []
    for name, pattern in TECHNICAL_LEAKAGE_PATTERNS:
        for match in pattern.finditer(text):
            token = match.group(0)
            # Exclude safe known module IDs or standard error codes from internal_identifier
            if name == "internal_identifier":
                if token.startswith("MOD_"):
                    continue
            hits.append(f"{name}:{token}")
    return hits


def has_non_support_cues(text: str) -> bool:
    """Detect cues commonly associated with non-support requests (projects, training, hardware)."""
    if not text:
        return False
    return any(p.search(text) for p in NON_SUPPORT_CUE_PATTERNS)


def has_technical_symptom_cues(text: str) -> bool:
    """Detect cues indicating a likely backend/developer defect or service issue."""
    if not text:
        return False
    return any(p.search(text) for p in TECHNICAL_SYMPTOM_PATTERNS)


def normalize_module_hint(module: Optional[str]) -> Optional[str]:
    """Normalize client-selected module string into canonical module enum or None."""
    if not module:
        return None
    val = module.strip().lower().replace("-", "_").replace(" ", "_")
    mapping = {
        "finance": "finance",
        "accounting": "finance",
        "accounts": "finance",
        "inventory": "inventory",
        "stock": "inventory",
        "stores": "inventory",
        "warehouse": "inventory",
        "sales": "sales",
        "procurement": "procurement",
        "buying": "procurement",
        "purchasing": "procurement",
        "hr": "hr_payroll",
        "payroll": "hr_payroll",
        "hr_payroll": "hr_payroll",
        "other": "other",
    }
    return mapping.get(val)
