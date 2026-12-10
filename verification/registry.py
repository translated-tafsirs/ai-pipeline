from .errors import Conflict, NotFound
from .languages import normalize_language
from .models import Translation
from .verifier import register_translation


class TranslationRegistry:

    def __init__(self):

        self._translations: dict[
            tuple[str, str], Translation
        ] = {}

    def register(
        self,
        qa_report: dict,
        language: str | None = None
    ) -> Translation:

        return self.add(
            register_translation(qa_report, language)
        )

    def get(
        self,
        segment_id: str,
        language: str
    ) -> Translation:

        key = (
            segment_id,
            normalize_language(language)
        )

        if key not in self._translations:
            raise NotFound(
                "Translation not found for this language."
            )

        return self._translations[key]

    def add(
        self,
        translation: Translation
    ) -> Translation:

        language = normalize_language(
            translation.language
        )

        key = (
            translation.segment_id,
            language
        )

        if key in self._translations:
            raise Conflict(
                "A translation already exists for "
                "this segment and language."
            )

        translation.language = language

        self._translations[key] = translation

        return translation

    def contains(
        self,
        segment_id: str,
        language: str
    ) -> bool:

        key = (
            segment_id,
            normalize_language(language)
        )

        return key in self._translations

    def replace(
        self,
        translation: Translation
    ) -> None:

        key = (
            translation.segment_id,
            normalize_language(translation.language)
        )

        current = self.get(*key)

        if current.id != translation.id:
            raise Conflict(
                "Translation identity mismatch."
            )

        translation.language = key[1]

        self._translations[key] = translation