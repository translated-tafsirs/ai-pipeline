import unittest
from unittest.mock import Mock

import requests

from audio import AudioConfig, AudioService, QuranFoundationProvider
from audio.exceptions import AudioUnavailable, ConfigurationError, ProviderError
from audio.providers.quran_foundation import normalize_audio_url
from audio.service import validate_ayah_key


def response(data=None, status=200):
    r = Mock(status_code=status)
    r.json.return_value = data
    return r


def token(value="token1"):
    return response({"access_token": value, "expires_in": 3600})


def audio(key, url="AbdulBaset/Mujawwad/mp3/001001.mp3"):
    return response({"audio_files": [{"verse_key": key, "url": url}]})


class AudioTests(unittest.TestCase):
    def setUp(self):
        self.session = Mock()
        self.config = AudioConfig("test-id", "test-secret")
        self.provider = QuranFoundationProvider(self.config, self.session)
        self.service = AudioService(self.provider)

    def test_reciters(self):
        self.session.request.side_effect = [token(), response({"recitations": [
            {"id": 1, "reciter_name": "AbdulBaset", "style": "Mujawwad",
             "translated_name": {"name": "Abdul Basit"}},
            {"id": 2, "reciter_name": "Another", "style": None}]})]
        result = self.service.list_reciters("ar")
        self.assertEqual([r.recitation_id for r in result], [1, 2])
        self.assertEqual(result[0].display_name, "Abdul Basit")
        self.assertEqual(result[1].display_name, "Another")
        calls = self.session.request.call_args_list
        self.assertEqual(calls[0].kwargs["data"]["scope"], "content.audio.read")
        self.assertEqual(calls[0].kwargs["auth"], ("test-id", "test-secret"))
        self.assertEqual(calls[1].kwargs["params"], {"language": "ar"})
        self.assertEqual(calls[1].kwargs["headers"]["x-auth-token"], "token1")

    def test_payload_playlist_order_and_duplicate(self):
        self.session.request.side_effect = [token(), audio("2:255", "https://verses.quran.foundation/example.mp3"), audio("1:1")]
        result = self.service.from_payload({"ayah_keys": ["2:255", "1:1", "2:255"], "source_arabic": "ignored"}, 1).to_dict()
        self.assertEqual([t["ayah_key"] for t in result["playlist"]], ["2:255", "1:1", "2:255"])
        self.assertEqual(self.session.request.call_count, 3)
        self.assertFalse(result["synthetic"])
        self.assertEqual(result["playlist"][1]["audio_url"], "https://verses.quran.foundation/AbdulBaset/Mujawwad/mp3/001001.mp3")
        self.assertTrue(self.session.request.call_args_list[1].args[1].endswith("/recitations/1/by_ayah/2:255"))

    def test_invalid_ayahs(self):
        for key in ("0:1", "115:1", "1:8", "2:287", "01:1", "1:0", "../1", None):
            with self.subTest(key=key), self.assertRaises(ValueError):
                self.service.get_ayah_audio(["1:1", key], 1)
        self.session.request.assert_not_called()
        self.assertEqual(validate_ayah_key("114:6"), "114:6")

    def test_invalid_inputs(self):
        for rid in (True, 0, -1, "1"):
            with self.assertRaises(ValueError):
                self.service.get_ayah_audio("1:1", rid)
        for keys in ([], None, {}):
            with self.assertRaises(ValueError):
                self.service.get_ayah_audio(keys, 1)
        with self.assertRaises(ValueError):
            self.service.from_payload({}, 1)
        self.session.request.assert_not_called()

    def test_refresh_once(self):
        self.session.request.side_effect = [token(), response(status=401), token("token2"), audio("1:1")]
        self.service.get_ayah_audio("1:1", 1)
        self.assertEqual(self.session.request.call_count, 4)
        self.assertEqual(self.session.request.call_args.kwargs["headers"]["x-auth-token"], "token2")

    def test_second_401_fails(self):
        self.session.request.side_effect = [token(), response(status=401), token("token2"), response(status=401)]
        with self.assertRaises(ProviderError) as ctx:
            self.service.get_ayah_audio("1:1", 1)
        self.assertEqual(ctx.exception.status_code, 401)
        self.assertEqual(self.session.request.call_count, 4)

    def test_expired_token(self):
        self.session.request.side_effect = [token(), audio("1:1"), token("token2"), audio("1:2")]
        self.service.get_ayah_audio("1:1", 1)
        self.provider._expires = 0
        self.service.get_ayah_audio("1:2", 1)
        self.assertEqual(self.session.request.call_count, 4)

    def test_mismatched_verse(self):
        self.session.request.side_effect = [token(), audio("1:2")]
        with self.assertRaises(AudioUnavailable):
            self.service.get_ayah_audio("1:1", 1)

    def test_missing_audio(self):
        self.session.request.side_effect = [token(), response({"audio_files": []})]
        with self.assertRaises(AudioUnavailable):
            self.service.get_ayah_audio("1:1", 1)

    def test_malformed_response(self):
        self.session.request.side_effect = [token(), response({"wrong": []})]
        with self.assertRaises(ProviderError):
            self.service.get_ayah_audio("1:1", 1)

    def test_http_error(self):
        self.session.request.side_effect = [token(), response(status=403)]
        with self.assertRaises(ProviderError) as ctx:
            self.service.get_ayah_audio("1:1", 1)
        self.assertEqual(ctx.exception.status_code, 403)
        self.assertEqual(self.session.request.call_count, 2)

    def test_timeout(self):
        self.session.request.side_effect = requests.Timeout()
        with self.assertRaises(ProviderError):
            self.service.get_ayah_audio("1:1", 1)

    def test_urls(self):
        self.assertEqual(normalize_audio_url("/sample.mp3"), "https://verses.quran.foundation/sample.mp3")
        for url in (None, "", "javascript:alert(1)", "http://example.com/file.mp3", "https://user:password@example.com/a"):
            with self.subTest(url=url), self.assertRaises(ProviderError):
                normalize_audio_url(url)

    def test_configuration(self):
        config = AudioConfig("id", "hidden-secret", "production", "content")
        self.assertEqual(config.auth_url, "https://oauth2.quran.foundation/oauth2/token")
        self.assertEqual(config.api_url, "https://apis.quran.foundation/content/api/v4")
        self.assertNotIn("hidden-secret", repr(config))
        with self.assertRaises(ConfigurationError):
            AudioConfig("", "")


if __name__ == "__main__":
    unittest.main()
