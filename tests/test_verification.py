import unittest

from verification.models import VerificationStatus

from verification.verifier import (
    register_translation,
    get_revision,
    approve_revision,
    reject_revision,
    amend_revision,
    get_approved_revision,
    get_revision_history
)


class TestVerification(unittest.TestCase):

    def setUp(self):

        self.report = {
            "segment_id": "tafsir-test:2:1:seg-001",
            "source_arabic": "القرآن كتاب هداية ورحمة",
            "english": "The Quran is a book of guidance and mercy.",
            "status": "flagged",
            "overall_risk": "high"
        }

        self.translation = register_translation(
            self.report
        )

    def test_registration(self):

        revision = get_revision(self.translation, 1)

        self.assertEqual(revision.version, 1)

        self.assertEqual(
            revision.status,
            VerificationStatus.PENDING
        )

        self.assertEqual(
            revision.text,
            self.report["english"]
        )

    def test_approval(self):

        review = approve_revision(
            self.translation,
            1,
            "reviewer_001",
            "Translation is accurate."
        )

        revision = get_revision(self.translation, 1)

        self.assertEqual(
            revision.status,
            VerificationStatus.APPROVED
        )

        self.assertEqual(len(revision.reviews), 1)

        self.assertEqual(
            review.reviewer,
            "reviewer_001"
        )

    def test_rejection(self):

        reject_revision(
            self.translation,
            1,
            "reviewer_001",
            "Requires correction."
        )

        revision = get_revision(self.translation, 1)

        self.assertEqual(
            revision.status,
            VerificationStatus.REJECTED
        )

    def test_self_approval_blocked(self):

        with self.assertRaises(ValueError):

            approve_revision(
                self.translation,
                1,
                "translation_system",
                "Self-approval."
            )

    def test_duplicate_review_blocked(self):

        approve_revision(
            self.translation,
            1,
            "reviewer_001",
            "Approved."
        )

        with self.assertRaises(ValueError):

            reject_revision(
                self.translation,
                1,
                "reviewer_002",
                "Second review."
            )

    def test_qa_report_preserved(self):

        approve_revision(
            self.translation,
            1,
            "reviewer_001",
            "Approved despite QA warnings."
        )

        revision = get_revision(self.translation, 1)

        self.assertEqual(
            revision.qa_report,
            self.report
        )

    def test_amendment(self):

        revision = amend_revision(
            self.translation,
            1,
            "The Quran is a book of guidance and compassion.",
            "contributor_001",
            "Terminology adjustment."
        )

        self.assertEqual(revision.version, 2)

        self.assertEqual(
            revision.status,
            VerificationStatus.PENDING
        )

        self.assertIsNone(revision.qa_report)

        self.assertEqual(revision.reviews, [])

        self.assertEqual(
            len(self.translation.revisions),
            2
        )

    def test_unchanged_amendment_blocked(self):

        with self.assertRaises(ValueError):

            amend_revision(
                self.translation,
                1,
                self.report["english"],
                "contributor_001",
                "Unchanged text."
            )

    def test_stale_amendment_blocked(self):

        amend_revision(
            self.translation,
            1,
            "First amendment.",
            "contributor_001",
            "Correction."
        )

        with self.assertRaises(ValueError):

            amend_revision(
                self.translation,
                1,
                "Second amendment.",
                "contributor_002",
                "Another correction."
            )

    def test_latest_approved_revision(self):

        approve_revision(
            self.translation,
            1,
            "reviewer_001",
            "Approved."
        )

        amend_revision(
            self.translation,
            1,
            "Amended translation.",
            "contributor_001",
            "Correction."
        )

        approved = get_approved_revision(
            self.translation
        )

        self.assertEqual(approved.version, 1)

        approve_revision(
            self.translation,
            2,
            "reviewer_002",
            "Amendment accepted."
        )

        approved = get_approved_revision(
            self.translation
        )

        self.assertEqual(approved.version, 2)

    def test_no_approved_revision(self):

        self.assertIsNone(
            get_approved_revision(self.translation)
        )

    def test_history_is_independent_copy(self):

        history = get_revision_history(
            self.translation
        )

        history[0].text = "Accidentally modified."

        self.assertEqual(
            self.translation.revisions[0].text,
            self.report["english"]
        )


if __name__ == "__main__":
    unittest.main()