from copy import deepcopy

from .models import Translation, TranslationRevision, Review, VerificationStatus

def register_translation(
    qa_report: dict,
    language: str = "en"
) -> Translation:

    translation = Translation(
        segment_id=qa_report["segment_id"],
        language=language,
        source_arabic=qa_report["source_arabic"]
    )

    initial_revision = TranslationRevision(
        version=1,
        text=qa_report["english"],
        author="translation_system",
        qa_report=deepcopy(qa_report)
    )

    translation.revisions.append(initial_revision)

    return translation

    # register it into the qa layer through the following:
    # from verification.verifier import register_translation
    #
    # translation = register_translation(report.to_dict())
    # print(translation.segment_id)
    # print(translation.revisions[0].status.value)

def get_revision(
    translation: Translation,
    version: int
) -> TranslationRevision:

    for revision in translation.revisions:
        if revision.version == version:
            return revision

    raise ValueError(f"Revision {version} does not exist.")

def _review_revision(
    translation: Translation,
    version: int,
    reviewer: str,
    decision: VerificationStatus,
    comment: str
) -> Review:

    revision = get_revision(translation, version)

    if revision.status != VerificationStatus.PENDING:
        raise ValueError("Only pending revisions can be reviewed.")

    if decision not in (
        VerificationStatus.APPROVED,
        VerificationStatus.REJECTED
    ):
        raise ValueError("Invalid review decision.")

    if not reviewer.strip():
        raise ValueError("Reviewer cannot be empty.")

    if (
        decision == VerificationStatus.APPROVED
        and reviewer == revision.author
    ):
        raise ValueError("Authors cannot approve their own revisions.")

    if not comment.strip():
        raise ValueError("A review comment is required.")

    review = Review(
        reviewer=reviewer,
        decision=decision,
        comment=comment
    )

    revision.reviews.append(review)
    revision.status = decision

    return review

def approve_revision(
    translation: Translation,
    version: int,
    reviewer: str,
    comment: str
) -> Review:

        return _review_revision(
            translation=translation,
            version=version,
            reviewer=reviewer,
            decision=VerificationStatus.APPROVED,
            comment=comment
        )

def reject_revision(
    translation: Translation,
    version: int,
    reviewer: str,
    comment: str
) -> Review:

    return _review_revision(
        translation=translation,
        version=version,
        reviewer=reviewer,
        decision=VerificationStatus.REJECTED,
        comment=comment
    )

def amend_revision(
    translation: Translation,
    base_version: int,
    new_text: str,
    author: str,
    reason: str
) -> TranslationRevision:

    base_revision = get_revision(
        translation, base_version
    )

    latest_revision = translation.revisions[-1]

    if base_version != latest_revision.version:
        raise ValueError(
            "Amendments must be based on the latest revision."
        )

    if not new_text.strip():
        raise ValueError("Translation cannot be empty.")

    if new_text.strip() == base_revision.text.strip():
        raise ValueError("No changes have been made.")

    if not author.strip():
        raise ValueError("Author cannot be empty.")

    if not reason.strip():
        raise ValueError("An amendment reason is required.")

    new_revision = TranslationRevision(
        version=latest_revision.version + 1,
        text=new_text,
        author=author,
        amendment_reason=reason,
        qa_report=None
    )

    translation.revisions.append(new_revision)

    return new_revision