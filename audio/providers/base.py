"""Structural interface for verse-level recitation providers."""
from typing import Protocol

from ..models import AudioTrack, Reciter


class RecitationProvider(Protocol):
    def list_reciters(self, language: str = "en") -> list[Reciter]: ...

    def get_ayah_audio(self, ayah_key: str, recitation_id: int) -> AudioTrack: ...
