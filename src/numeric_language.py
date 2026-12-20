"""Closed English number and unit patterns for the optional numeric profile."""

import re

from nlp import NUMBER, SECONDS

COMPOUND_TIME = re.compile(
    r"\b(?:(?P<seconds>a|one|two|three|four|five|six|seven|eight|nine|ten|\d+)\s+seconds?\s+and\s+a\s+half"
    r"(?:\s+seconds?\b)?|(?P<bare>(?<=first )|(?<=last )|(?<=opening )|(?<=final ))"
    r"second\s+and\s+a\s+half|(?P<half>half)\s+(?:a|one)\s+second)\b", re.I
)
AMBIGUOUS_HALF_TIME = re.compile(r"\bhalf\s+(?:a|one)\s+second\s+and\s+a\s+half\b", re.I)
SECOND_COUNT = dict(zip("a one two three four five six seven eight nine ten".split(),
                        (1, 1, *range(2, 11))))
THROUGH = re.compile(rf"(?P<a>{NUMBER}\s*{SECONDS})\s+through\s+(?={NUMBER}\s*{SECONDS})", re.I)
SPEED_SCOPE = re.compile(
    rf"(?P<scope>(?:from {NUMBER}\s*(?:{SECONDS}\s*)?to {NUMBER}\s*{SECONDS}|"
    rf"between {NUMBER}\s*(?:{SECONDS}\s*)?and {NUMBER}\s*{SECONDS}|"
    rf"{NUMBER}\s*{SECONDS} to {NUMBER}\s*{SECONDS}|"
    r"(?:the )?(?:whole|entire) (?:clip|motion|trajectory)|throughout))$", re.I
)
PERCENT = rf"(?P<amount>{NUMBER})\s*(?:%|percent)"
SPEED_CHANGE = re.compile(
    rf"(?P<verb>slow(?: down)?|speed up|increase (?:the )?(?:playback )?speed|"
    rf"(?:decrease|reduce) (?:the )?(?:playback )?speed)"
    rf"(?: (?:it|the motion|the clip))? (?P<relation>to|by) {PERCENT}"
    r"(?: of (?:its |the )?original speed)?", re.I
)
FRACTION_CHANGE = re.compile(
    r"(?P<verb>increase|decrease|reduce) (?:the )?(?:playback )?(?P<axis>speed|duration)"
    r" by (?:a|one) (?P<part>quarter|third)", re.I
)
FIXED_SPEED = re.compile(
    r"(?:make (?:it|the motion|the clip) twice as fast|"
    r"(?:play|retime)(?: it| the motion| the clip)? at (?P<speed>half speed|twice (?:the )?speed))",
    re.I
)


def compound_seconds(match: re.Match) -> str:
    if match["bare"] is not None:
        return "1.5"
    whole = match["seconds"]
    if whole is None:
        return "0.5"
    return f"{int(whole) if whole.isdecimal() else SECOND_COUNT[whole.lower()]}.5"


def normalize_explicit_speed(text: str) -> str:
    """Rewrite only complete speed requests that specify a time scope."""
    clean = text.lower().strip().rstrip(".?!")
    scope = SPEED_SCOPE.search(clean)
    if scope is None:
        return text
    action = clean[:scope.start()].strip(" ,")
    factor = None
    if match := SPEED_CHANGE.fullmatch(action):
        fraction = float(match["amount"]) / 100
        increasing = match["verb"].startswith(("speed up", "increase"))
        if fraction <= 0:
            return text
        if match["relation"] == "to":
            factor = fraction
            if (increasing and factor < 1) or (not increasing and factor > 1):
                return text
        else:
            factor = 1 + fraction if increasing else 1 - fraction
    elif match := FRACTION_CHANGE.fullmatch(action):
        fraction = 0.25 if match["part"] == "quarter" else 1 / 3
        ratio = 1 + fraction if match["verb"] == "increase" else 1 - fraction
        factor = ratio if match["axis"] == "speed" else 1 / ratio
    elif match := FIXED_SPEED.fullmatch(action):
        factor = 0.5 if match["speed"] == "half speed" else 2.0
    if factor is None or not 0 < factor < float("inf"):
        return text
    # Decimal syntax is required by the existing rule parser.
    from decimal import Decimal

    return f"Play at {Decimal(str(factor)):f}x {scope['scope']}"


def explicit_speed_factor(text: str) -> float | None:
    rewritten = normalize_explicit_speed(text)
    if rewritten == text:
        return None
    return float(rewritten.split()[2].removesuffix("x"))
