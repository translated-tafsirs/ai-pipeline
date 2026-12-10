from contextlib import contextmanager
from copy import deepcopy
from pathlib import Path
from threading import RLock
from typing import ContextManager, Iterator, Protocol
from uuid import UUID

from .errors import Conflict
from .languages import normalize_language
from .models import Translation
from .registry import TranslationRegistry
from .storage import export_translation, import_translation


class TranslationRepository(Protocol):

    def create(
        self,
        translation: Translation
    ) -> None:
        ...

    def get(
        self,
        segment_id: str,
        language: str
    ) -> Translation:
        ...

    def edit(
        self,
        segment_id: str,
        language: str
    ) -> ContextManager[Translation]:
        ...


class JsonTranslationRepository:

    """
    Development repository.

    Use one instance per storage directory.
    """

    def __init__(
        self,
        directory: str | Path = "storage"
    ):

        self.directory = Path(directory)

        self._registry = TranslationRegistry()

        self._lock = RLock()

        for path in sorted(
            self.directory.glob("*.json")
        ):

            translation = import_translation(path)

            if path.name != self._path(translation).name:
                raise Conflict(
                    f"Unexpected translation filename: {path}"
                )

            self._registry.add(translation)

    def _path(
        self,
        translation: Translation
    ) -> Path:

        return (
            self.directory
            / f"{UUID(translation.id)}.json"
        )

    def create(
        self,
        translation: Translation
    ) -> None:

        with self._lock:

            candidate = deepcopy(translation)

            candidate.language = normalize_language(
                candidate.language
            )

            key = (
                candidate.segment_id,
                candidate.language
            )

            if (
                self._registry.contains(*key)
                or self._path(candidate).exists()
            ):
                raise Conflict(
                    "Translation already exists."
                )

            export_translation(
                candidate,
                self._path(candidate)
            )

            self._registry.add(candidate)

    def get(
        self,
        segment_id: str,
        language: str
    ) -> Translation:

        with self._lock:

            return deepcopy(
                self._registry.get(
                    segment_id,
                    language
                )
            )

    @contextmanager
    def edit(
        self,
        segment_id: str,
        language: str
    ) -> Iterator[Translation]:

        with self._lock:

            current = self._registry.get(
                segment_id,
                language
            )

            candidate = deepcopy(current)

            yield candidate

            if (
                candidate.id,
                candidate.segment_id,
                candidate.language,
                candidate.source_arabic
            ) != (
                current.id,
                current.segment_id,
                current.language,
                current.source_arabic
            ):
                raise Conflict(
                    "Translation identity and source "
                    "cannot be changed."
                )

            export_translation(
                candidate,
                self._path(candidate)
            )

            self._registry.replace(
                deepcopy(candidate)
            )