# quran reciter lookup and audio retrieval

import time
from threading import Lock
from urllib.parse import urljoin, urlsplit

import requests

from ..config import AudioConfig
from ..exceptions import AudioUnavailable, ProviderError
from ..models import AudioTrack, Reciter


AUDIO_BASE = "https://verses.quran.foundation/"


def normalize_audio_url(value):
    if not isinstance(value, str) or not value.strip():
        raise ProviderError("Missing audio URL.")
    try:
        url = urljoin(AUDIO_BASE, value.strip())
        parsed = urlsplit(url)
        if parsed.scheme != "https" or not parsed.hostname or parsed.username or parsed.password:
            raise ValueError
        if any(c.isspace() or ord(c) < 32 for c in url):
            raise ValueError
    except ValueError:
        raise ProviderError("Invalid HTTPS audio URL.") from None
    return url


class QuranFoundationProvider:
    """Backend-only HTTP client; reuse an instance for token caching."""

    def __init__(self, config: AudioConfig, session=None):
        self.config = config
        self.session = session if session is not None else requests.Session()
        self._token = None
        self._expires = 0.0
        self._token_lock = Lock()

    def _request(self, method, url, **kwargs):
        try:
            return self.session.request(method, url, timeout=self.config.timeout,
                                        allow_redirects=False, **kwargs)
        except requests.RequestException:
            raise ProviderError("Quran Foundation network request failed.") from None

    @staticmethod
    def _json(response):
        if not 200 <= response.status_code < 300:
            raise ProviderError(f"Quran Foundation returned HTTP {response.status_code}.",
                                response.status_code)
        try:
            data = response.json()
        except ValueError:
            raise ProviderError("Quran Foundation returned invalid JSON.") from None
        if not isinstance(data, dict):
            raise ProviderError("Unexpected Quran Foundation response.")
        return data

    def _access_token(self, rejected=None):
        with self._token_lock:
            if self._token and self._token != rejected and time.monotonic() < self._expires:
                return self._token
            started = time.monotonic()
            response = self._request(
                "POST", self.config.auth_url,
                auth=(self.config.client_id, self.config.client_secret),
                data={"grant_type": "client_credentials", "scope": self.config.scope},
            )
            data = self._json(response)
            token = data.get("access_token")
            try:
                lifetime = float(data["expires_in"])
                if not 0 < lifetime < float("inf") or not isinstance(token, str) or not token:
                    raise ValueError
            except (KeyError, TypeError, ValueError):
                raise ProviderError("Invalid OAuth token response.") from None
            self._token = token
            self._expires = started + lifetime - min(60, lifetime / 10)
            return token

    def _get(self, path, **params):
        token = self._access_token()
        for attempt in range(2):
            response = self._request(
                "GET", self.config.api_url + path,
                headers={"x-auth-token": token, "x-client-id": self.config.client_id},
                params=params,
            )
            if response.status_code == 401 and attempt == 0:
                token = self._access_token(rejected=token)
                continue
            return self._json(response)

    def list_reciters(self, language="en"):
        data = self._get("/resources/recitations", language=language)
        rows = data.get("recitations")
        if not isinstance(rows, list):
            raise ProviderError("Missing recitations list.")
        result = []
        for row in rows:
            if not isinstance(row, dict):
                raise ProviderError("Invalid reciter entry.")
            rid, name = row.get("id"), row.get("reciter_name")
            if type(rid) is not int or rid < 1 or not isinstance(name, str) or not name:
                raise ProviderError("Invalid reciter metadata.")
            translated = row.get("translated_name") or {}
            display = translated.get("name") if isinstance(translated, dict) else None
            result.append(Reciter(rid, name, row.get("style"), display or name))
        return result

    def get_ayah_audio(self, ayah_key, recitation_id):
        data = self._get(f"/recitations/{recitation_id}/by_ayah/{ayah_key}")
        rows = data.get("audio_files")
        if not isinstance(rows, list):
            raise ProviderError("Missing audio_files list.")
        # Never assign an unrelated verse's recording to the requested verse.
        matches = [row for row in rows if isinstance(row, dict) and row.get("verse_key") == ayah_key]
        if not matches:
            raise AudioUnavailable(f"No matching audio for ayah {ayah_key} (recitation {recitation_id}).")
        return AudioTrack(ayah_key, normalize_audio_url(matches[0].get("url")))

    def close(self):
        self.session.close()
