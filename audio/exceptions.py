# invalid ayahs, unavialble audio and API errors

class AudioError(Exception):
    """Base exception for the audio layer."""


class ConfigurationError(AudioError):
    pass


class ProviderError(AudioError):
    def __init__(self, message, status_code=None):
        super().__init__(message)
        self.status_code = status_code


class AudioUnavailable(AudioError):
    pass
