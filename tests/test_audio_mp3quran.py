import unittest
from unittest.mock import Mock

from audio.exceptions import AudioUnavailable, ProviderError
from audio.providers.mp3quran import MP3QuranProvider


class MP3QuranTests(unittest.TestCase):
    def setUp(self):
        self.session = Mock()
        self.provider = MP3QuranProvider(self.session)

    def response(self, rows, status=200, **extra):
        self.session.get.return_value = Mock(status_code=status)
        self.session.get.return_value.json.return_value = {"data": rows, **extra}

    def test_catalogue(self):
        rows = [{"id": 3, "name": "Example tafsir", "kind": "quran"}]
        self.response(rows)
        self.assertEqual(self.provider.list_tafsirs(), rows)
        self.session.get.assert_called_once_with(
            "https://api.mp3quran.net/v4/tafsirs",
            params={"all": "true", "language": "ar"}, timeout=15.0)

    def test_live_catalogue_shape(self):
        row = {"id": 1, "name": "الخلاصة من تفسير الطبري", "kind": "quran",
               "mufassir": None, "language": "ar", "item_count": 307,
               "links": {"self": "/v4/tafsirs/1", "items": "/v4/tafsirs/1/items"}}
        self.response([row, {"id": 2, "kind": "podcast"}],
                      meta={"count": 1, "catalogue_version": 17, "locale": "ar"},
                      links={"self": "/v4/tafsirs"})
        self.assertEqual(self.provider.list_tafsirs(), [row])

    def test_error_message_from_api(self):
        self.session.get.return_value = Mock(status_code=400)
        self.session.get.return_value.json.return_value = {
            "error": {"code": "unknown_parameter", "message": "Unknown query parameter: kind",
                      "field": "kind"}}
        with self.assertRaisesRegex(ProviderError, "Unknown query parameter: kind") as err:
            self.provider.list_tafsirs()
        self.assertEqual(err.exception.status_code, 400)

    def test_surah_selection_does_not_assert_exact_alignment(self):
        self.response([{"surah": 1, "position": 1, "url": "https://example.org/1.mp3"},
                       {"surah": 2, "position": 2, "url": "https://example.org/2.mp3"}])
        result = self.provider.get_items(3, 1)
        self.assertEqual(len(result["items"]), 1)
        self.assertEqual(result["items"][0]["audio_url"], "https://example.org/1.mp3")
        self.assertFalse(result["exact_text_match"])
        self.assertEqual(result["alignment"], "surah_catalogue_only")

    def test_no_recording(self):
        self.response([])
        with self.assertRaises(AudioUnavailable):
            self.provider.get_items(3, 1)

    def test_bad_url(self):
        self.response([{"surah": 1, "url": "javascript:alert(1)"}])
        with self.assertRaises(ProviderError):
            self.provider.get_items(3, 1)

    def test_http_error(self):
        self.response([], status=404)
        with self.assertRaises(ProviderError) as error:
            self.provider.get_items(3)
        self.assertEqual(error.exception.status_code, 404)

    def test_partial_catalogue(self):
        self.response([], links={"next": "next-page"})
        with self.assertRaises(ProviderError):
            self.provider.list_tafsirs()

    def test_invalid_inputs(self):
        for args in [(0, 1), (3, 115), (True, 1)]:
            with self.assertRaises(ValueError):
                self.provider.get_items(*args)
        self.session.get.assert_not_called()


if __name__ == "__main__":
    unittest.main()
