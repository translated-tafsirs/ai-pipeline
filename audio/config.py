# API credentials and provider settings

import os
from dataclasses import dataclass, field

from .exceptions import ConfigurationError


@dataclass(frozen=True)
class AudioConfig:
    client_id: str
    client_secret: str = field(repr=False)
    environment: str = "prelive"
    scope: str = "content.audio.read"
    timeout: float = 15.0

    def __post_init__(self):
        if not self.client_id or not self.client_secret:
            raise ConfigurationError("Quran Foundation credentials are required.")
        if self.environment not in {"prelive", "production"}:
            raise ConfigurationError("QF_ENV must be prelive or production.")
        if not self.scope or self.timeout <= 0:
            raise ConfigurationError("Invalid scope or timeout.")

    @classmethod
    def from_env(cls):
        return cls(
            client_id=os.getenv("QF_CLIENT_ID", ""),
            client_secret=os.getenv("QF_CLIENT_SECRET", ""),
            environment=os.getenv("QF_ENV", "prelive"),
            scope=os.getenv("QF_AUDIO_SCOPE", "content.audio.read"),
        )

    @property
    def auth_url(self):
        prefix = "prelive-" if self.environment == "prelive" else ""
        return f"https://{prefix}oauth2.quran.foundation/oauth2/token"

    @property
    def api_url(self):
        suffix = "-prelive" if self.environment == "prelive" else ""
        return f"https://apis{suffix}.quran.foundation/content/api/v4"
