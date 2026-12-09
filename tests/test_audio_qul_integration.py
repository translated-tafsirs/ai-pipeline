import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock

from audio import AudioService
from audio.models import AudioTrack
from qul_tafsir import load_qul_quran_script


class QulAudioIntegrationTests(unittest.TestCase):
    def setUp(self):
        self.provider = Mock()
        self.provider.get_ayah_audio.side_effect = lambda key, rid: AudioTrack(
            key, f"https://example.invalid/{rid}/{key}.mp3"
        )
        self.service = AudioService(self.provider)
        with tempfile.TemporaryDirectory() as directory:
            script = Path(directory) / "script.json"
            tafsir = Path(directory) / "tafsir.json"
            script.write_text(json.dumps({"1:1": "a", "1:2": "b"}), encoding="utf-8")
            tafsir.write_text(json.dumps({
                "1:1": {"text": "fixture", "ayah_keys": ["1:1", "1:2"]},
                "1:2": "1:1"
            }), encoding="utf-8")
            self.ayat = load_qul_quran_script(script)
            self.ayat.add_tafsir_from_qul_json(tafsir, "as-saadi")

    def test_single_ayah(self):
        ayah = self.ayat["1:2"]
        result = self.service.get_ayah_audio(ayah.key, 1)
        self.assertEqual([track.ayah_key for track in result.playlist], ["1:2"])
        self.provider.get_ayah_audio.assert_called_once_with("1:2", 1)

    def test_grouped_tafsir_ayahs(self):
        entry = self.ayat["1:2"].get_tafsir("as-saadi")
        self.assertIs(entry, self.ayat["1:1"].get_tafsir("as-saadi"))
        result = self.service.get_ayah_audio(entry.ayah_keys, 1)
        self.assertEqual([track.ayah_key for track in result.playlist], ["1:1", "1:2"])

    def test_range(self):
        keys = [ayah.key for ayah in self.ayat["1:1", "1:2"]]
        result = self.service.get_ayah_audio(keys, 2)
        self.assertEqual(result.recitation_id, 2)
        self.assertEqual([track.ayah_key for track in result.playlist], keys)


if __name__ == "__main__":
    unittest.main()
