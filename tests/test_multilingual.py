import unittest

from verification.registry import TranslationRegistry

from verification.verifier import (
    register_translation,
    amend_revision,
    approve_revision,
    get_revision_history,
    get_approved_revision
)


class TestMultilingual(unittest.TestCase):

    def setUp(self):

        self.registry = TranslationRegistry()

        self.segment_id = "tafsir-test:2:1:seg-001"

        self.english_report = {
            "segment_id": self.segment_id,
            "source_arabic": "القرآن كتاب هداية ورحمة",
            "english": "The Quran is a book of guidance and mercy."
        }

        self.chinese_report = {
            "segment_id": self.segment_id,
            "source_arabic": "القرآن كتاب هداية ورحمة",
            "language": "zh-Hans",
            "translation": "古兰经是一本引导和慈悯的书。"
        }

        self.english = self.registry.register(
            self.english_report
        )

        self.chinese = self.registry.register(
            self.chinese_report
        )

    def test_language_registration(self):

        self.assertEqual(
            self.english.language, "en"
        )

        self.assertEqual(
            self.chinese.language, "zh-Hans"
        )

        self.assertNotEqual(
            self.english.id,
            self.chinese.id
        )

    def test_correct_language_retrieval(self):

        translation = self.registry.get(
            self.segment_id,
            "zh-Hans"
        )

        self.assertEqual(
            translation.revisions[0].text,
            self.chinese_report["translation"]
        )

    def test_independent_revision_histories(self):

        amend_revision(
            self.chinese,
            1,
            "古兰经是一本指引和慈悯的书。",
            "contributor_001",
            "Terminology adjustment."
        )

        self.assertEqual(
            len(get_revision_history(self.chinese)),
            2
        )

        self.assertEqual(
            len(get_revision_history(self.english)),
            1
        )

    def test_independent_approval(self):

        approve_revision(
            self.chinese,
            1,
            "reviewer_001",
            "Approved."
        )

        self.assertIsNotNone(
            get_approved_revision(self.chinese)
        )

        self.assertIsNone(
            get_approved_revision(self.english)
        )

    def test_duplicate_translation_blocked(self):

        with self.assertRaises(ValueError):

            self.registry.register(
                self.chinese_report
            )

    def test_language_mismatch_blocked(self):

        with self.assertRaises(ValueError):

            register_translation(
                self.english_report,
                language="zh-Hans"
            )

    def test_missing_language_blocked(self):

        with self.assertRaises(ValueError):

            self.registry.get(
                self.segment_id,
                "es"
            )


if __name__ == "__main__":
    unittest.main()