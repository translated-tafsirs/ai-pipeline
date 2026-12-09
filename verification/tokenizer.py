import regex


def tokenize(
    text: str,
    language: str
) -> list[str]:

    primary_language = language.split("-")[0].lower()

    # Languages where whitespace is not a reliable
    # indicator of word boundaries.
    if primary_language in {"zh", "ja", "th", "lo", "km", "my"}:

        return regex.findall(r"\X", text)

    # Preserve words, combining marks, punctuation
    # and whitespace as separate tokens.
    return regex.findall(
        r"[\p{L}\p{M}\p{N}]+|\s+|\X",
        text
    )