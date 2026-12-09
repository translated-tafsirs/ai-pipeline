from verification.verifier import (
    register_translation,
    get_revision,
    approve_revision,
    reject_revision,
    amend_revision
)


sample_report = {
    "segment_id": "tafsir-test:2:1:seg-001",
    "source_arabic": "القرآن كتاب هداية ورحمة",
    "english": "The Quran is a book of guidance and mercy.",
    "status": "flagged",
    "overall_risk": "high"
}


# Register translation
translation = register_translation(sample_report)

revision = get_revision(translation, version=1)

print("Before review:", revision.status.value)


# Approve translation
review = approve_revision(
    translation=translation,
    version=1,
    reviewer="reviewer_001",
    comment="Translation accurately reflects the Arabic source."
)

print("After review:", revision.status.value)
print("Reviewer:", review.reviewer)
print("Comment:", review.comment)
print("Reviewed at:", review.created_at)
print("QA status:", revision.qa_report["status"])


# Test rejection using a separate translation
translation_2 = register_translation(sample_report)

reject_revision(
    translation=translation_2,
    version=1,
    reviewer="reviewer_002",
    comment="Translation requires further examination."
)

print(
    "Second translation:",
    get_revision(translation_2, 1).status.value
)

# Attempt to review an already approved revision

try:
    reject_revision(
        translation=translation,
        version=1,
        reviewer="reviewer_003",
        comment="Attempting to change the decision."
    )

except ValueError as error:
    print("Blocked:", error)


# Attempt self-approval

translation_3 = register_translation(sample_report)

try:
    approve_revision(
        translation=translation_3,
        version=1,
        reviewer="translation_system",
        comment="Self-approval attempt."
    )

except ValueError as error:
    print("Blocked:", error)

print("\n--- Amendment test ---")

new_revision = amend_revision(
    translation=translation,
    base_version=1,
    new_text="The Quran is a book of guidance and compassion.",
    author="contributor_001",
    reason="Proposed terminology adjustment."
)

print("New revision:", new_revision.version)
print("New text:", new_revision.text)
print("Author:", new_revision.author)
print("Reason:", new_revision.amendment_reason)
print("Verification status:", new_revision.status.value)
print("QA report:", new_revision.qa_report)

print("\n--- Revision history ---")

for revision in translation.revisions:
    print(
        revision.version,
        revision.status.value,
        revision.text
    )

print("\n--- Stale amendment test ---")

try:
    amend_revision(
        translation=translation,
        base_version=1,
        new_text="Another proposed translation.",
        author="contributor_002",
        reason="Alternative wording."
    )

except ValueError as error:
    print("Blocked:", error)


print("\n--- Unchanged amendment test ---")

try:
    amend_revision(
        translation=translation,
        base_version=2,
        new_text=new_revision.text,
        author="contributor_002",
        reason="Testing unchanged text."
    )

except ValueError as error:
    print("Blocked:", error)