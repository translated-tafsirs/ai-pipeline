from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
from uuid import uuid4

class VerificationStatus(str, Enum):
    PENDING = "pending"
    APPROVED = "approved"
    REJECTED = "rejected"

@dataclass
class Review:
    reviewer: str
    decision: VerificationStatus
    comment: str

    created_at: datetime = field(
        default_factory=lambda: datetime.now(timezone.utc)
    )

@dataclass
class TranslationRevision:
    version: int
    text: str
    author: str

    qa_report: dict | None = None
    amendment_reason: str = ""

    status: VerificationStatus = VerificationStatus.PENDING

    created_at: datetime = field(
        default_factory=lambda: datetime.now(timezone.utc)
    )

    reviews: list[Review] = field(default_factory=list)

@dataclass
class Translation:
    segment_id: str
    language: str
    source_arabic: str

    id: str = field(
        default_factory=lambda: str(uuid4())
    )

    revisions: list[TranslationRevision] = field(
        default_factory=list
    )