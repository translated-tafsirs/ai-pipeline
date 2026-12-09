import re
from collections.abc import Mapping

from .models import AudioPlaylist
from .providers.base import RecitationProvider


# Verse counts in the standard 114-surah numbering used by the Content API.
VERSE_COUNTS = (7,286,200,176,120,165,206,75,129,109,123,111,43,52,99,128,111,110,98,135,112,78,118,64,77,227,93,88,69,60,34,30,73,54,45,83,182,88,75,85,54,53,89,59,37,35,38,29,18,45,60,49,62,55,78,96,29,22,24,13,14,11,11,18,12,12,30,52,52,44,28,28,20,56,40,31,50,40,46,42,29,19,36,25,22,17,19,26,30,20,15,21,11,8,8,19,5,8,8,11,11,8,3,9,5,4,7,3,6,3,5,4,5,6)


def validate_ayah_key(key):
    if not isinstance(key, str) or not re.fullmatch(r"[1-9][0-9]{0,2}:[1-9][0-9]{0,2}", key):
        raise ValueError("Ayah key must use the format 'surah:ayah', e.g. '2:255'.")
    chapter, verse = map(int, key.split(":"))
    if chapter > len(VERSE_COUNTS) or verse > VERSE_COUNTS[chapter - 1]:
        raise ValueError(f"Invalid ayah key: {key}.")
    return key


class AudioService:
    def __init__(self, provider: RecitationProvider):
        self.provider = provider

    def list_reciters(self, language="en"):
        return self.provider.list_reciters(language)

    def get_ayah_audio(self, ayah_keys, recitation_id):
        if type(recitation_id) is not int or recitation_id < 1:
            raise ValueError("recitation_id must be a positive integer.")
        if isinstance(ayah_keys, str):
            ayah_keys = [ayah_keys]
        if not isinstance(ayah_keys, (list, tuple)) or not ayah_keys:
            raise ValueError("ayah_keys must contain at least one ayah key.")
        keys = [validate_ayah_key(key) for key in ayah_keys]
        # Repeated keys remain repeated in the playlist, without repeat HTTP calls.
        tracks = {}
        for key in keys:
            if key not in tracks:
                tracks[key] = self.provider.get_ayah_audio(key, recitation_id)
        return AudioPlaylist(recitation_id, tuple(tracks[key] for key in keys))

    def from_payload(self, payload, recitation_id):
        if not isinstance(payload, Mapping) or "ayah_keys" not in payload:
            raise ValueError("Payload must contain ayah_keys.")
        return self.get_ayah_audio(payload["ayah_keys"], recitation_id)
