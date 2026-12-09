# Standard audio request and request json structure

from dataclasses import dataclass, asdict


@dataclass(frozen=True)
class Reciter:
    recitation_id: int
    name: str
    style: str | None
    display_name: str

    def to_dict(self):
        return asdict(self)


@dataclass(frozen=True)
class AudioTrack:
    ayah_key: str
    audio_url: str


@dataclass(frozen=True)
class AudioPlaylist:
    recitation_id: int
    playlist: tuple[AudioTrack, ...]
    audio_type: str = "recitation"
    provider: str = "quran_foundation"
    language: str = "ar"
    synthetic: bool = False

    def to_dict(self):
        data = asdict(self)
        data["playlist"] = [asdict(track) for track in self.playlist]
        return data
