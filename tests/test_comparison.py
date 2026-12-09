import unittest

from verification.tokenizer import tokenize

from verification.verifier import (
    register_translation,
    amend_revision,
    compare_revisions
)


class TestComparison(unittest.TestCase):

    def create_translation(
        self,
        old_text,
        new_text,
        language
    ):

        report = {
            "segment_id": "test:1:1:seg-001",
            "source_arabic": "نص تجريبي",
            "language": language,
            "translation": old_text
        }

        translation = register_translation(report)

        amend_revision(
            translation,
            1,
            new_text,
            "contributor_001",
            "Comparison test."
        )

        return translation

    def test_english_replacement(self):

        translation = self.create_translation(
            "Guidance and mercy.",
            "Guidance and compassion.",
            "en"
        )

        changes = compare_revisions(
            translation, 1, 2
        )

        self.assertIn(
            {
                "operation": "replace",
                "old_text": "mercy",
                "new_text": "compassion"
            },
            changes
        )

    def test_chinese_replacement(self):

        translation = self.create_translation(
            "古兰经是一本引导和慈悯的书。",
            "古兰经是一本指引和慈悯的书。",
            "zh-Hans"
        )

        changes = compare_revisions(
            translation, 1, 2
        )

        unchanged = [
            change for change in changes
            if change["operation"] == "equal"
        ]

        self.assertTrue(unchanged)

    def test_paragraph_preservation(self):

        text = "First paragraph.\n\nSecond paragraph."

        tokens = tokenize(text, "en")

        self.assertEqual("".join(tokens), text)

    def test_unicode_preservation(self):

        samples = [
            ("بِسْمِ اللهِ", "ar"),
            ("क़ुरआन मार्गदर्शन", "hi"),
            ("قرآن ہدایت", "ur"),
            ("古兰经", "zh-Hans"),
            ("Café", "fr"),
            ("日本語", "ja")
        ]

        for text, language in samples:

            with self.subTest(language=language):

                self.assertEqual(
                    "".join(tokenize(text, language)),
                    text
                )

    def test_comparison_preserves_original_text(self):

        old_text = "Guidance.\n\nMercy."
        new_text = "Guidance.\n\nCompassion."

        translation = self.create_translation(
            old_text,
            new_text,
            "en"
        )

        changes = compare_revisions(
            translation, 1, 2
        )

        reconstructed_old = "".join(
            change["old_text"]
            for change in changes
        )

        reconstructed_new = "".join(
            change["new_text"]
            for change in changes
        )

        self.assertEqual(
            reconstructed_old, old_text
        )

        self.assertEqual(
            reconstructed_new, new_text
        )


if __name__ == "__main__":
    unittest.main()