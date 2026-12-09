from verification.service import VerificationService

service = VerificationService("storage")

report = {
    "segment_id": "tafsir-test:2:1:seg-001",
    "source_arabic": "القرآن كتاب هداية ورحمة",
    "english": "The Quran is a book of guidance and mercy.",
    "status": "flagged",
    "overall_risk": "high"
}

# 1. Register translation
translation = service.register(report)

# 2. Approve original translation
service.approve(
    segment_id=translation.segment_id,
    language="en",
    version=1,
    reviewer="reviewer_001",
    comment="Original translation approved."
)

# 3. Submit amendment
service.amend(
    segment_id=translation.segment_id,
    language="en",
    base_version=1,
    new_text="The Quran is a book of guidance and compassion.",
    author="contributor_001",
    reason="Proposed terminology improvement."
)

# 4. Restart service to test persistent storage
service = VerificationService("storage")

# 5. Retrieve saved history
history = service.history(
    segment_id=translation.segment_id,
    language="en"
)

for revision in history:
    print(revision.version, revision.status.value, revision.text)

# 6. Verify restored data
assert len(history) == 2
assert history[0].status.value == "approved"
assert history[1].status.value == "pending"
assert len(history[0].reviews) == 1

print("Persistence test passed.")