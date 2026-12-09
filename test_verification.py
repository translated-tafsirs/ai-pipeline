from verification.verifier import register_translation


sample_report = {
    "segment_id": "tafsir-test:2:1:seg-001",
    "source_arabic": "القرآن كتاب هداية ورحمة",
    "english": "The Quran is a book of guidance and mercy.",
    "status": "flagged",
    "overall_risk": "high"
}


translation = register_translation(sample_report)

print("Translation ID:", translation.id)
print("Segment ID:", translation.segment_id)
print("Language:", translation.language)
print("Revision:", translation.revisions[0].version)
print("Text:", translation.revisions[0].text)
print("QA status:", translation.revisions[0].qa_report["status"])
print("Verification status:", translation.revisions[0].status.value)