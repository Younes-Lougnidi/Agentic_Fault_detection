"""Industrial-domain tokenizer and light query expander for BM25 retrieval.

Designed specifically for vibration analytics, OEM datasheets, and ISO/IEC standards:
- Preserves exact model codes, bearing designations, part numbers, and standard codes
  (e.g., 'NK80-250', '6309.Z.C4', '96579599', 'ISO 20816-3', 'IEC 60034-14', '2X', 'BPFO')
- Emits normalized sub-tokens so 'NK 80-250/270' matches 'NK80-250' and '6309' matches '6309.Z.C4'
- Applies lightweight, high-precision technical abbreviation expansion on queries only
"""

from __future__ import annotations

import re

STOPWORDS: frozenset[str] = frozenset(
    {
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "been",
        "by",
        "for",
        "from",
        "has",
        "have",
        "in",
        "is",
        "it",
        "its",
        "of",
        "on",
        "or",
        "that",
        "the",
        "this",
        "to",
        "was",
        "were",
        "will",
        "with",
        "what",
        "which",
        "who",
        "how",
        "does",
        "do",
        "can",
        "there",
        "their",
        "they",
        "them",
        "we",
        "our",
        "your",
        "all",
        "any",
        "per",
        "not",
        "also",
        "into",
        "such",
        "than",
        "then",
        "when",
        "where",
        "only",
        # Common French stopwords for bilingual OCP queries
        "le",
        "la",
        "les",
        "un",
        "une",
        "des",
        "de",
        "du",
        "au",
        "aux",
        "et",
        "ou",
        "est",
        "sont",
        "pour",
        "par",
        "sur",
        "dans",
        "avec",
        "sans",
        "pas",
        "plus",
        "ce",
        "cet",
        "cette",
        "ces",
        "que",
        "qui",
        "quoi",
        "quel",
        "quelle",
        "quels",
        "quelles",
        "il",
        "elle",
        "nous",
        "vous",
        "ils",
        "elles",
        "mon",
        "notre",
        "votre",
        "suffit",
        "peut",
        "faut",
    }
)

# High-precision domain synonym/acronym expansions applied ONLY at query time
QUERY_SYNONYMS: dict[str, list[str]] = {
    "bpfo": ["outer", "race", "bearing"],
    "bpfi": ["inner", "race", "bearing"],
    "bsf": ["ball", "spin", "bearing"],
    "ftf": ["cage", "bearing"],
    "vpf": ["vane", "pass", "impeller"],
    "gmf": ["gear", "mesh", "gearbox"],
    "mcsa": ["current", "rotor", "bar", "sideband"],
    "rul": ["remaining", "useful", "life"],
    "unbalance": ["imbalance"],
    "imbalance": ["unbalance"],
    "grease": ["lubricant", "lubrication", "unirex"],
    "regrease": ["relubrication", "grease", "lubrication", "unirex"],
    "lubricant": ["grease", "lubrication"],
    "lubrication": ["grease", "lubricant"],
    "misalignment": ["alignment", "coupling"],
    "alignment": ["misalignment", "coupling"],
    "elastomeric": ["rubber", "coupling", "blocks"],
    "elastomer": ["rubber", "coupling", "blocks"],
    "cavitation": ["npsh", "suction", "impeller"],
    "looseness": ["loose", "foot", "bolts"],
    "loose": ["looseness", "foot"],
    "stator": ["winding", "ptc", "insulation"],
    "bearing": ["ball"],
    "seal": ["bqqe", "epdm", "sic", "bellows"],
    "spares": ["spare", "kit", "part"],
    "parts": ["spare", "kit", "part"],
    "vibration": ["rms", "velocity", "severity"],
    "threshold": ["limit", "zone", "severity"],
    "thresholds": ["limit", "zone", "severity"],
    # French <-> English industrial vibration terms (supports E19 and bilingual OCP queries)
    "désalignement": ["misalignment", "2x", "1x", "coupling"],
    "desalignement": ["misalignment", "2x", "1x", "coupling"],
    "balourd": ["unbalance", "imbalance", "1x"],
    "déséquilibre": ["unbalance", "imbalance", "1x"],
    "desequilibre": ["unbalance", "imbalance", "1x"],
    "desserrage": ["looseness", "loose", "foot", "bolts"],
    "roulement": ["bearing", "ball", "race"],
    "roulements": ["bearing", "ball", "race"],
    "palier": ["bearing", "bracket"],
    "paliers": ["bearing", "bracket"],
    "vitesse": ["speed", "rpm", "1x", "2x"],
    "pic": ["peak", "amplitude", "2x", "1x"],
    "deux": ["2x", "twice"],
    "graissage": ["relubrication", "lubrication", "grease"],
    "graisse": ["grease", "lubricant", "unirex"],
    "lubrification": ["relubrication", "lubrication", "grease"],
    "accouplement": ["coupling", "spacer", "rubber"],
    "garniture": ["seal", "mechanical", "bqqe"],
    "étanchéité": ["seal", "bqqe", "epdm"],
    "etancheite": ["seal", "bqqe", "epdm"],
    "roue": ["impeller"],
    "pompe": ["pump", "centrifugal"],
    "moteur": ["motor"],
    "seuil": ["limit", "zone", "severity", "alarm"],
    "seuils": ["limit", "zone", "severity", "alarm"],
    "limite": ["limit", "zone", "severity"],
    "limites": ["limit", "zone", "severity"],
    "arrêt": ["shutdown", "stop"],
    "arret": ["shutdown", "stop"],
    "pièce": ["spare", "kit", "part"],
    "pièces": ["spare", "kit", "part"],
    "rechange": ["spare", "kit", "part"],
    "capteur": ["sensor", "accelerometer", "adxl1005"],
    "capteurs": ["sensor", "accelerometer", "adxl1005"],
    "courant": ["current", "mcsa", "phase"],
    "ultrasonic": ["see", "150", "500", "nyquist"],
    "npsh3": ["npsh", "cavitation", "inception", "head"],
    "licence": ["license", "commercial", "rights"],
    "license": ["licence", "commercial", "rights"],
}

# Patterns that should be normalized into unified compound tokens
_MODEL_PATTERNS: list[tuple[re.Pattern[str], str]] = [
    # "NK 80-250/270" or "NK 80-250" -> also add "nk80-250"
    (re.compile(r"\bnk\s*80[\s\-]?250(?:/\d+)?\b", re.IGNORECASE), "nk80-250"),
    (re.compile(r"\bnk\s*80[\s\-]?160(?:/\d+)?\b", re.IGNORECASE), "nk80-160"),
    (re.compile(r"\bmg\s*160\s*ma\w*\b", re.IGNORECASE), "mg160ma"),
    (re.compile(r"\bmg\s*180\s*mb\w*\b", re.IGNORECASE), "mg180mb"),
    (re.compile(r"\biso[\s\-]*20816(?:[\s\-]*3)?\b", re.IGNORECASE), "iso20816-3"),
    (re.compile(r"\biso[\s\-]*13373(?:[\s\-]*9)?\b", re.IGNORECASE), "iso13373-9"),
    (re.compile(r"\biso[\s\-]*20958\b", re.IGNORECASE), "iso20958"),
    (re.compile(r"\biso[\s\-]*10816(?:[\s\-]*7)?\b", re.IGNORECASE), "iso10816-7"),
    (re.compile(r"\biso[\s\-]*15243\b", re.IGNORECASE), "iso15243"),
    (re.compile(r"\biso[\s\-]*13379(?:[\s\-]*1)?\b", re.IGNORECASE), "iso13379-1"),
    (re.compile(r"\biec[\s\-]*60034(?:[\s\-]*14)?\b", re.IGNORECASE), "iec60034-14"),
    (re.compile(r"\bnln[\s\-]*emp\b", re.IGNORECASE), "nln-emp"),
    (re.compile(r"\bmcc5[\s\-]*thu\b", re.IGNORECASE), "mcc5-thu"),
    (re.compile(r"\bzzu[\s\-]*mcc5\b", re.IGNORECASE), "zzu-mcc5"),
    (re.compile(r"\bvbl[\s\-]*va001\b", re.IGNORECASE), "vbl-va001"),
]

# Matches technical tokens including hyphenated/dotted codes and accented French letters
_TOKEN_RE = re.compile(r"[a-zA-ZÀ-ÿ0-9]+(?:[.\-_/][a-zA-ZÀ-ÿ0-9]+)*")


def _light_stem(token: str) -> str:
    """Very conservative English suffix normalization that never corrupts codes or numbers."""
    if len(token) <= 4 or any(ch.isdigit() for ch in token) or "-" in token or "." in token:
        return token
    if token.endswith("ies") and len(token) > 5:
        return token[:-3] + "y"
    if token.endswith("ing") and len(token) > 6:
        return token[:-3]
    if token.endswith("ed") and len(token) > 5 and not token.endswith(("eed", "ted")):
        return token[:-2]
    if token.endswith("s") and not token.endswith(("ss", "us", "is", "ms")):
        return token[:-1]
    return token


def tokenize(text: str, *, expand_query: bool = False) -> list[str]:
    """Tokenize industrial text into BM25 terms.

    Preserves compound technical identifiers alongside their split components so
    both exact code queries ('6309.Z.C4', 'NK80-250') and partial queries
    ('6309', '250', 'NK') retrieve accurately.
    """
    if not text:
        return []

    lowered = text.lower()
    tokens: list[str] = []

    # 1. Inject canonical compound tokens for known equipment/standards
    for pattern, canonical in _MODEL_PATTERNS:
        for _ in pattern.finditer(lowered):
            tokens.append(canonical)

    # 2. Extract raw alphanumeric + technical-punctuation tokens
    for match in _TOKEN_RE.finditer(lowered):
        raw = match.group(0)
        if raw in STOPWORDS:
            continue

        # Keep exact compound code if it contains separators (e.g., 6309.z.c4, nk80-250, 20816-3)
        if any(sep in raw for sep in (".", "-", "_", "/")):
            # Ignore pure decimal numbers with commas/dots like "0.50" as compound-only
            if not re.fullmatch(r"\d+\.\d+", raw):
                tokens.append(raw)
                for part in re.split(r"[.\-_/]+", raw):
                    if part and part not in STOPWORDS and (len(part) > 1 or part.isdigit()):
                        tokens.append(_light_stem(part))
            else:
                tokens.append(raw)
        else:
            if len(raw) == 1 and not raw.isdigit():
                continue
            stemmed = _light_stem(raw)
            if stemmed not in STOPWORDS:
                tokens.append(stemmed)
                # Keep original if stemmed differs and looks technical
                if stemmed != raw and len(raw) >= 4:
                    tokens.append(raw)

    # 3. Optional lightweight query-time synonym expansion (deduplicated)
    if expand_query:
        seen = set(tokens)
        extras: list[str] = []
        for tok in list(tokens):
            for syn in QUERY_SYNONYMS.get(tok, ()):
                syn_s = _light_stem(syn)
                if syn_s not in seen:
                    extras.append(syn_s)
                    seen.add(syn_s)
        tokens.extend(extras)

    return tokens
