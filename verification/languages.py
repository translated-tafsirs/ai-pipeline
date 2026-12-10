import re

from .errors import InvalidInput

_TAG = re.compile(
    r"(?P<language>[A-Za-z]{2,3})"
    r"(?:-(?P<script>[A-Za-z]{4}))?"
    r"(?:-(?P<region>[A-Za-z]{2}|[0-9]{3}))?"
)

# normalisation of language tags to avoid duplicate git history for the same language 
def normalise_language(language: str) -> str:
    if not isinstance(language, str):
        raise InvalidInput("Language must be a string.")

    match = _TAG.fullmatch(language.strip())

    if not match:
        raise InvalidInput(
            "Expected a language, optional script and region."
        )

    primary, script, region = match.groups()

    parts = [primary.lower()]

    if script:
        parts.append(script.title())

    if region:
        parts.append(region.upper())

    return "-".join(parts)