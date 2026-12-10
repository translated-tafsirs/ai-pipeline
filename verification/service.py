"""Application entry point for single-process JSON-backed verification."""
from copy import deepcopy
from pathlib import Path

from . import verifier
from .languages import normalize_language

from .repository import (
    JsonTranslationRepository,
    TranslationRepository
)


class VerificationService:

    def __init__(
        self,
        directory: str | Path = "storage",
        *,
        repository: TranslationRepository | None = None
    ):

        self._repository = (
            repository
            if repository is not None
            else JsonTranslationRepository(directory)
        )

    def register(
        self,
        qa_report,
        language=None
    ):

        translation = verifier.register_translation(
            qa_report,
            language
        )

        self._repository.create(translation)

        return deepcopy(translation)

    def get(
        self,
        segment_id,
        language
    ):

        return deepcopy(
            self._repository.get(
                segment_id,
                normalize_language(language)
            )
        )

    def _change(
        self,
        segment_id,
        language,
        operation,
        **kwargs
    ):

        with self._repository.edit(
            segment_id,
            normalize_language(language)
        ) as candidate:

            result = operation(
                candidate,
                **kwargs
            )

        return deepcopy(result)

    def amend(
        self,
        segment_id,
        language,
        base_version,
        new_text,
        author,
        reason
    ):

        return self._change(
            segment_id,
            language,
            verifier.amend_revision,
            base_version=base_version,
            new_text=new_text,
            author=author,
            reason=reason
        )

    def approve(
        self,
        segment_id,
        language,
        version,
        reviewer,
        comment
    ):

        return self._change(
            segment_id,
            language,
            verifier.approve_revision,
            version=version,
            reviewer=reviewer,
            comment=comment
        )

    def reject(
        self,
        segment_id,
        language,
        version,
        reviewer,
        comment
    ):

        return self._change(
            segment_id,
            language,
            verifier.reject_revision,
            version=version,
            reviewer=reviewer,
            comment=comment
        )

    def history(
        self,
        segment_id,
        language
    ):

        return verifier.get_revision_history(
            self.get(segment_id, language)
        )

    def approved(
        self,
        segment_id,
        language
    ):

        return verifier.get_approved_revision(
            self.get(segment_id, language)
        )

    def compare(
        self,
        segment_id,
        language,
        old_version,
        new_version
    ):

        return verifier.compare_revisions(
            self.get(segment_id, language),
            old_version,
            new_version
        )