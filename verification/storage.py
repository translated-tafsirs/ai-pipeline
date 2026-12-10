import json
import os
from tempfile import NamedTemporaryFile
from .languages import normalize_language
from dataclasses import asdict
from datetime import datetime
from pathlib import Path

from .models import (
    Translation,
    TranslationRevision,
    Review,
    VerificationStatus
)

def export_translation(
    translation: Translation,
    file_path: str | Path
) -> Path:

    file_path = Path(file_path)

    file_path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    temporary_path = None
    try:
        with NamedTemporaryFile(
            mode="w", encoding="utf-8", dir=file_path.parent,
            delete=False
        ) as file:
            temporary_path = Path(file.name)
            json.dump(asdict(translation), file, ensure_ascii=False,
                      indent=4, default=str)
            file.flush()
            os.fsync(file.fileno())
        os.replace(temporary_path, file_path)
    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)

    return file_path

def import_translation(
    file_path: str | Path
) -> Translation:

    file_path = Path(file_path)

    with file_path.open("r", encoding="utf-8") as file:
        data = json.load(file)

    translation = Translation(
        id=data["id"],
        segment_id=data["segment_id"],
        language=normalize_language(data["language"]),
        source_arabic=data["source_arabic"],
    )

    for revision_data in data["revisions"]:

        revision = TranslationRevision(
            version=revision_data["version"],
            text=revision_data["text"],
            author=revision_data["author"],
            qa_report=revision_data["qa_report"],
            amendment_reason=revision_data["amendment_reason"],
            status=VerificationStatus(
                revision_data["status"]
            ),
            created_at=datetime.fromisoformat(
                revision_data["created_at"]
            )
        )

        for review_data in revision_data["reviews"]:

            review = Review(
                reviewer=review_data["reviewer"],
                decision=VerificationStatus(
                    review_data["decision"]
                ),
                comment=review_data["comment"],
                created_at=datetime.fromisoformat(
                    review_data["created_at"]
                )
            )

            revision.reviews.append(review)
        
        translation.revisions.append(revision)

    return translation