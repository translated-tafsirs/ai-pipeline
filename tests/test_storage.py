import unittest

from pathlib import Path
from tempfile import TemporaryDirectory

from verification.models import VerificationStatus

from verification.storage import (
    export_translation,
    import_translation
)

from verification.registry import TranslationRegistry

from verification.verifier import (
    register_translation,
    approve_revision,
    amend_revision
)


class TestStorage(unittest.TestCase):

    def setUp(self):

        self.report = {
            "segment_id": "test:1:1:seg-001",
            "source_arabic": "القرآن كتاب هداية ورحمة",
            "language": "zh-Hans",
            "translation": "古兰经是一本引导和慈悯的书。",
            "status": "flagged"
        }

        self.translation = register_translation(
            self.report
        )

    def test_export_creates_file(self):

        with TemporaryDirectory() as directory:

            path = Path(directory) / "translation.json"

            export_translation(self.translation, path)

            self.assertTrue(path.exists())

    def test_export_import_round_trip(self):

        with TemporaryDirectory() as directory:

            path = Path(directory) / "translation.json"

            export_translation(self.translation, path)

            restored = import_translation(path)

            self.assertEqual(restored, self.translation)

    def test_revision_and_review_preservation(self):

        approve_revision(
            self.translation,
            1,
            "reviewer_001",
            "Approved."
        )

        amend_revision(
            self.translation,
            1,
            "古兰经是一本指引和慈悯的书。",
            "contributor_001",
            "Terminology adjustment."
        )

        with TemporaryDirectory() as directory:

            path = Path(directory) / "translation.json"

            export_translation(self.translation, path)

            restored = import_translation(path)

            self.assertEqual(restored, self.translation)

            self.assertEqual(len(restored.revisions), 2)

            self.assertEqual(
                restored.revisions[0].status,
                VerificationStatus.APPROVED
            )

            self.assertEqual(
                restored.revisions[1].status,
                VerificationStatus.PENDING
            )

            self.assertEqual(
                len(restored.revisions[0].reviews),
                1
            )

    def test_unicode_preservation(self):

        with TemporaryDirectory() as directory:

            path = Path(directory) / "translation.json"

            export_translation(self.translation, path)

            restored = import_translation(path)

            self.assertEqual(
                restored.revisions[0].text,
                self.report["translation"]
            )

            self.assertEqual(
                restored.source_arabic,
                self.report["source_arabic"]
            )

    def test_restore_into_registry(self):

        with TemporaryDirectory() as directory:

            path = Path(directory) / "translation.json"

            export_translation(self.translation, path)

            restored = import_translation(path)

            registry = TranslationRegistry()

            registry.add(restored)

            retrieved = registry.get(
                self.report["segment_id"],
                "zh-Hans"
            )

            self.assertEqual(retrieved, self.translation)


if __name__ == "__main__":
    unittest.main()