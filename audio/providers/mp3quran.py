"""Discovery of recorded tafsir. Does not infer verse-level alignment."""
from urllib.parse import urlsplit

import requests

from ..exceptions import AudioUnavailable, ProviderError


class MP3QuranProvider:
    BASE_URL = "https://api.mp3quran.net/v4"

    def __init__(self, session=None, timeout=15.0):
        self.session = session if session is not None else requests.Session()
        self.timeout = timeout

    def _list(self, path, **params):
        try:
            response = self.session.get(
                self.BASE_URL + path, params={"all": "true", **params},
                timeout=self.timeout,
            )
            if not 200 <= response.status_code < 300:
                try:
                    body = response.json()
                    error = body.get("error", {}) if isinstance(body, dict) else {}
                    detail = error.get("message") if isinstance(error, dict) else None
                except ValueError:
                    detail = None
                detail = detail if isinstance(detail, str) and detail else response.text
                detail = " ".join(str(detail).split())[:500]
                raise ProviderError(
                    f"MP3Quran returned HTTP {response.status_code}: {detail}",
                    response.status_code,
                )
            data = response.json()
        except requests.RequestException:
            raise ProviderError("MP3Quran request failed.") from None
        except ValueError:
            raise ProviderError("MP3Quran returned invalid JSON.") from None
        if not isinstance(data, dict) or not isinstance(data.get("data"), list):
            raise ProviderError("MP3Quran returned an unexpected list response.")
        if any(not isinstance(row, dict) for row in data["data"]):
            raise ProviderError("MP3Quran returned an invalid catalogue item.")
        links = data.get("links") or {}
        if isinstance(links, dict) and links.get("next"):
            raise ProviderError("MP3Quran returned a partial list despite all=true.")
        return data["data"]

    def list_tafsirs(self, language="ar"):
        # The live v4 API rejects kind as a query parameter.
        rows = self._list("/tafsirs", language=language)
        return [row for row in rows if row.get("kind") == "quran"]

    def get_items(self, tafsir_id, surah=None):
        if type(tafsir_id) is not int or tafsir_id < 1:
            raise ValueError("tafsir_id must be a positive integer.")
        if surah is not None and (type(surah) is not int or not 1 <= surah <= 114):
            raise ValueError("surah must be an integer from 1 to 114.")
        rows = self._list(f"/tafsirs/{tafsir_id}/items")
        if surah is not None:
            rows = [row for row in rows if row.get("surah") == surah]
        if not rows:
            raise AudioUnavailable("No matching tafsir recordings.")
        items = []
        for row in rows:
            url = row.get("url")
            try:
                parsed = urlsplit(url) if isinstance(url, str) else None
                if (not parsed or parsed.scheme != "https" or not parsed.hostname
                        or parsed.username or parsed.password
                        or any(c.isspace() or ord(c) < 32 for c in url)):
                    raise ValueError
            except ValueError:
                raise ProviderError("Invalid MP3Quran audio URL.") from None
            items.append({**row, "audio_url": url})
        return {
            "audio_type": "tafsir", "provider": "mp3quran",
            "tafsir_id": tafsir_id, "requested_surah": surah,
            "alignment": "surah_catalogue_only", "exact_text_match": False,
            "items": items,
        }

    def close(self):
        self.session.close()
