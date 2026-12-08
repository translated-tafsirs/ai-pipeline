# standard shape of the qa report

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass
class Issue:
    code: str
    severity: str  # info | low | medium | high | critical
    message: str
    evidence: str = ""
    source_span: str | None = None
    translation_span: str | None = None
    back_span: str | None = None
    recommendation: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class CheckResult:
    passed: bool
    issues: list[Issue] = field(default_factory=list)
    metrics: dict[str, Any] = field(default_factory=dict)


@dataclass
class QAReport:
    segment_id: str
    tafsir_source: str
    group_key: str
    ayah_keys: list[str]
    segment_kind: str
    segment_order: int

    source_arabic: str
    english: str
    back_arabic: str | None

    status: str
    overall_risk: str
    recommended_action: str
    confidence: float

    checks: dict[str, CheckResult]
    critic_summary: list[str]

    def to_dict(self) -> dict[str, Any]:
        return {
            "segment_id": self.segment_id,
            "tafsir_source": self.tafsir_source,
            "group_key": self.group_key,
            "ayah_keys": self.ayah_keys,
            "segment_kind": self.segment_kind,
            "segment_order": self.segment_order,
            "source_arabic": self.source_arabic,
            "english": self.english,
            "back_arabic": self.back_arabic,
            "status": self.status,
            "overall_risk": self.overall_risk,
            "recommended_action": self.recommended_action,
            "confidence": self.confidence,
            "checks": {
                name: {
                    "passed": result.passed,
                    "issues": [asdict(issue) for issue in result.issues],
                    "metrics": result.metrics,
                }
                for name, result in self.checks.items()
            },
            "critic_summary": self.critic_summary,
        }