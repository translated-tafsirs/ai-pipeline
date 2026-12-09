import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
from verification.service import VerificationService
from verification.models import VerificationStatus


class TestService(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.path = Path(directory.name)
        self.service = VerificationService(self.path)
        self.key = ('test:1:1:seg-001', 'en')
        self.report = dict(segment_id=self.key[0], source_arabic='نص', english='Original.')
        self.translation = self.service.register(self.report)

    def restart(self):
        return VerificationService(self.path)

    def test_registration_saved(self):
        self.assertEqual(self.restart().get(*self.key), self.translation)

    def test_review_and_amendment_saved(self):
        self.service.approve(*self.key, 1, 'reviewer', 'Accepted')
        self.service.amend(*self.key, 1, 'Changed.', 'author', 'Correction')
        restored = self.restart()
        self.assertEqual(restored.approved(*self.key).version, 1)
        self.assertEqual(restored.history(*self.key)[1].status, VerificationStatus.PENDING)
        restored.reject(*self.key, 2, 'reviewer', 'Rejected')
        self.assertEqual(self.restart().history(*self.key)[1].status, VerificationStatus.REJECTED)

    def test_new_approval_saved(self):
        self.service.amend(*self.key, 1, 'Changed.', 'author', 'Correction')
        self.service.approve(*self.key, 2, 'reviewer', 'Accepted')
        self.assertEqual(self.restart().approved(*self.key).version, 2)

    def test_language_isolation(self):
        self.service.register(dict(segment_id=self.key[0], source_arabic='نص', language='zh-Hans', translation='原文'))
        self.service.amend(self.key[0], 'zh-Hans', 1, '修改', 'author', 'Correction')
        restored = self.restart()
        self.assertEqual(len(restored.history(*self.key)), 1)
        self.assertEqual(len(restored.history(self.key[0], 'zh-Hans')), 2)

    def test_duplicate_blocked_after_restart(self):
        with self.assertRaises(ValueError):
            self.restart().register(self.report)
        self.assertEqual(len(list(self.path.glob('*.json'))), 1)

    def test_failed_write_does_not_change_memory_or_disk(self):
        with patch('verification.storage.os.replace', side_effect=OSError('write failed')):
            with self.assertRaises(OSError):
                self.service.approve(*self.key, 1, 'reviewer', 'Accepted')
        self.assertEqual(self.service.get(*self.key), self.translation)
        self.assertEqual(self.restart().get(*self.key), self.translation)
        self.assertEqual(len(list(self.path.iterdir())), 1)

    def test_returned_objects_are_copies(self):
        self.translation.revisions[0].text = 'Tampered'
        self.assertEqual(self.service.get(*self.key).revisions[0].text, 'Original.')

    def test_invalid_review_does_not_save(self):
        with self.assertRaises(ValueError):
            self.service.approve(*self.key, 1, 'translation_system', 'Self approval')
        self.assertEqual(self.restart().get(*self.key), self.translation)
