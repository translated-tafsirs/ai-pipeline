"""Application entry point for single-process JSON-backed verification."""
from copy import deepcopy
from pathlib import Path
from uuid import UUID

from .registry import TranslationRegistry
from .storage import export_translation, import_translation
from . import verifier


class VerificationService:
    def __init__(self, directory: str | Path = "storage"):
        self.directory = Path(directory)
        self._registry = TranslationRegistry()
        for path in sorted(self.directory.glob("*.json")):
            translation = import_translation(path)
            if path.name != self._path(translation).name:
                raise ValueError(f"Unexpected translation filename: {path}")
            self._registry.add(translation)

    def _path(self, translation):
        return self.directory / f"{UUID(translation.id)}.json"

    def register(self, qa_report, language=None):
        translation = verifier.register_translation(qa_report, language)
        key = (translation.segment_id, translation.language)
        if self._registry.contains(*key):
            raise ValueError("A translation already exists for this segment and language.")
        export_translation(translation, self._path(translation))
        self._registry.add(translation)
        return deepcopy(translation)

    def get(self, segment_id, language):
        return deepcopy(self._registry.get(segment_id, language))

    def _change(self, segment_id, language, operation, **kwargs):
        current = self._registry.get(segment_id, language)
        candidate = deepcopy(current)
        result = operation(candidate, **kwargs)
        export_translation(candidate, self._path(candidate))
        self._registry.replace(candidate)
        return deepcopy(result)

    def amend(self, segment_id, language, base_version, new_text, author, reason):
        return self._change(segment_id, language, verifier.amend_revision,
                            base_version=base_version, new_text=new_text,
                            author=author, reason=reason)

    def approve(self, segment_id, language, version, reviewer, comment):
        return self._change(segment_id, language, verifier.approve_revision,
                            version=version, reviewer=reviewer, comment=comment)

    def reject(self, segment_id, language, version, reviewer, comment):
        return self._change(segment_id, language, verifier.reject_revision,
                            version=version, reviewer=reviewer, comment=comment)

    def history(self, segment_id, language):
        return verifier.get_revision_history(self.get(segment_id, language))

    def approved(self, segment_id, language):
        return verifier.get_approved_revision(self.get(segment_id, language))

    def compare(self, segment_id, language, old_version, new_version):
        return verifier.compare_revisions(self.get(segment_id, language), old_version, new_version)
