from copy import deepcopy
from difflib import SequenceMatcher

from .tokenizer import tokenize
from .contracts import TranslationInput, require_text
from .errors import InvalidInput, NotFound, Conflict

from .models import (
    Translation,
    TranslationRevision,
    Review,
    VerificationStatus
)

def register_translation(
    qa_report: dict,
    language: str | None = None
) -> Translation:

    data = TranslationInput.from_report(
        qa_report,
        language
    )

    translation = Translation(
        segment_id=data.segment_id,
        language=data.language,
        source_arabic=data.source_arabic
    )

    initial_revision = TranslationRevision(
        version=1,
        text=data.text,
        author="translation_system",
        qa_report=deepcopy(qa_report)
    )

    translation.revisions.append(initial_revision)

    return translation

def get_revision(
    translation: Translation,
    version: int
) -> TranslationRevision:

    if type(version) is not int or version < 1:
        raise InvalidInput(
            "Version must be a positive integer."
        )

    for revision in translation.revisions:

        if revision.version == version:
            return revision

    raise NotFound(
        f"Revision {version} does not exist."
    )

def _review_revision(
    translation: Translation,
    version: int,
    reviewer: str,
    decision: VerificationStatus,
    comment: str
) -> Review:

    revision = get_revision(
        translation,
        version
    )

    if revision.status != VerificationStatus.PENDING:
        raise Conflict(
            "Only pending revisions can be reviewed."
        )

    if decision not in (
        VerificationStatus.APPROVED,
        VerificationStatus.REJECTED
    ):
        raise InvalidInput(
            "Invalid review decision."
        )

    reviewer = require_text(
        reviewer,
        "Reviewer"
    ).strip()

    require_text(
        comment,
        "Review comment"
    )

    if decision == VerificationStatus.APPROVED:

        if version != translation.revisions[-1].version:
            raise Conflict(
                "Only the latest revision can be approved."
            )

        if reviewer == revision.author.strip():
            raise Conflict(
                "Authors cannot approve their own revisions."
            )

    review = Review(
        reviewer=reviewer,
        decision=decision,
        comment=comment
    )

    revision.reviews.append(review)
    revision.status = decision

    return review

def amend_revision(
    translation: Translation,
    base_version: int,
    new_text: str,
    author: str,
    reason: str
) -> TranslationRevision:

    base_revision = get_revision(
        translation,
        base_version
    )

    latest_revision = translation.revisions[-1]

    if base_version != latest_revision.version:
        raise Conflict(
            "Amendments must be based on the latest revision."
        )

    require_text(
        new_text,
        "Translation"
    )

    author = require_text(
        author,
        "Author"
    ).strip()

    require_text(
        reason,
        "Amendment reason"
    )

    if new_text.strip() == base_revision.text.strip():
        raise Conflict(
            "No changes have been made."
        )

    new_revision = TranslationRevision(
        version=latest_revision.version + 1,
        text=new_text,
        author=author,
        amendment_reason=reason,
        qa_report=None
    )

    translation.revisions.append(new_revision)

    return new_revision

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

def get_revision_history(
    translation: Translation
) -> list[TranslationRevision]:

    return deepcopy(translation.revisions)

def get_approved_revision(
    translation: Translation
) -> TranslationRevision | None:

    for revision in reversed(translation.revisions):
        if revision.status == VerificationStatus.APPROVED:
            return deepcopy(revision)

    return None

# functionality similar to git diff
def compare_revisions(
    translation: Translation,
    old_version: int,
    new_version: int
) -> list[dict]:

    old_revision = get_revision(
        translation, old_version
    )

    new_revision = get_revision(
        translation, new_version
    )

    old_tokens = tokenize(
        old_revision.text,
        translation.language
    )

    new_tokens = tokenize(
        new_revision.text,
        translation.language
    )

    matcher = SequenceMatcher(
        None,
        old_tokens,
        new_tokens,
        autojunk=False
    )

    changes = []

    for operation, i1, i2, j1, j2 in matcher.get_opcodes():

        changes.append({
            "operation": operation,
            "old_text": "".join(old_tokens[i1:i2]),
            "new_text": "".join(new_tokens[j1:j2])
        })

    return changes