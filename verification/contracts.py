import json

from dataclasses import dataclasses

from .errors import InvalidInput
from .languages import normalise_language

def require_text(value, field: str) -> str:

    if not isinstance(value, str) or not value.strip():
        raise InvalidInput(
            f"{field} must be a non-empty string."
        )

    return value


@dataclass(frozen=True)
class TranslationInput:

    segment_id: str
    source_arabic: str
    language: str
    text: str

    @classmethod
    def from_report(
        cls,
        report: dict,
        language: str | None = None
    ):

        if not isinstance(report, dict):
            raise InvalidInput(
                "QA report must be a dictionary."
            )

        try:
            json.dumps(report, allow_nan=False)
        except (TypeError, ValueError) as exc:
            raise InvalidInput(
                "QA report must be JSON serializable."
            ) from exc

        segment_id = require_text(
            report.get("segment_id"),
            "segment_id"
        )

        if segment_id != segment_id.strip():
            raise InvalidInput(
                "segment_id cannot have surrounding whitespace."
            )

        source = require_text(
            report.get("source_arabic"),
            "source_arabic"
        )

        declared = report.get("language")

        declared = (
            normalize_language(declared)
            if declared is not None
            else None
        )

        supplied = (
            normalize_language(language)
            if language is not None
            else None
        )

        if declared and supplied and declared != supplied:
            raise InvalidInput("Language mismatch.")

        target = declared or supplied

        if "translation" in report:

            if not target:
                raise InvalidInput(
                    "Translation language is required."
                )

            text = require_text(
                report["translation"],
                "translation"
            )

            if "english" in report and (
                target != "en"
                or report["english"] != text
            ):
                raise InvalidInput(
                    "Conflicting translation and english fields."
                )

        elif "english" in report:

            target = target or "en"

            if target != "en":
                raise InvalidInput(
                    "English QA reports must use language 'en'."
                )

            text = require_text(
                report["english"],
                "english"
            )

        else:
            raise InvalidInput(
                "Translation text is missing."
            )

        return cls(
            segment_id=segment_id,
            source_arabic=source,
            language=target,
            text=text
        )