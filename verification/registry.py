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

        translation = register_translation(
            qa_report, language
        )

        return self.add(translation)

    def get(
        self,
        segment_id: str,
        language: str
    ) -> Translation:

        key = (segment_id, language)

        if key not in self._translations:
            raise ValueError(
                "Translation not found for this language."
            )

        return self._translations[key]

    def add(self, translation: Translation) -> Translation:

        key = (
            translation.segment_id,
            translation.language
        )

        if key in self._translations:
            raise ValueError(
                "A translation already exists for "
                "this segment and language"
            )

        self._translations[key] = translation

        return translation
    def contains(self, segment_id: str, language: str) -> bool:
        return (segment_id, language) in self._translations

    def replace(self, translation: Translation) -> None:
        key = (translation.segment_id, translation.language)
        current = self.get(*key)
        if current.id != translation.id:
            raise ValueError("Translation identity mismatch.")
        self._translations[key] = translation
