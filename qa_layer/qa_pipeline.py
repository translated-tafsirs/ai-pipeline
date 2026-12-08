from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from .backtranslation import BackTranslator
from .config import QAConfig
from .embeddings import build_embedding_backend
from .interpretation import interpretation_check
from .preservation import preservation_check
from .report import assess_report
from .schemas import QAReport
from .semantic import semantic_similarity_check
from .structural import structural_check
from .tafsir_checks import attribution_check, hadith_boundary_check, quran_quote_check


@dataclass
class QAInput:
    segment_id: str
    tafsir_source: str
    group_key: str
    ayah_keys: list[str]
    segment_kind: str
    segment_order: int

    source_arabic: str
    english: str

    back_arabic: str | None = None
    reference_english: str | None = None

    context_before: str = ""
    context_after: str = ""

    quran_quotes: list[dict[str, Any]] | None = None


class QAPipeline:
    def __init__(
        self,
        config: QAConfig | None = None
    ):
        self.config = config or QAConfig()
        self.back_translator = BackTranslator(self.config)
        self.embedding_backend = build_embedding_backend(
            self.config.embedding_backend,
            self.config.embedding_model,
        )

    def run(self, item: QAInput) -> QAReport:
        back_arabic = item.back_arabic

        if item.segment_kind == "prose" and back_arabic is None and item.english:
            back_arabic = self.back_translator.backtranslate(item.english)

        checks: dict[str, Any] = {}

        checks["structural"] = structural_check(
            item.source_arabic,
            item.english,
            self.config,
        )

        checks["preservation"] = preservation_check(
            item.source_arabic,
            item.english,
            back_arabic,
            self.config,
        )

        semantic = semantic_similarity_check(
            item.source_arabic,
            back_arabic,
            item.english,
            self.embedding_backend,
            self.config,
            item.reference_english,
        )

        checks["semantic_similarity"] = semantic.result

        checks["hadith_boundary"] = hadith_boundary_check(
            item.source_arabic,
            item.english,
        )

        checks["attribution"] = attribution_check(
            item.source_arabic,
            item.english,
        )

        if item.segment_kind == "quran_quote":
            quote = (item.quran_quotes or [{}])[0]

            checks["quran_quote"] = quran_quote_check(
                item.source_arabic,
                quote.get("published_english"),
                item.english,
            )

        checks["interpretation"] = interpretation_check(
            item.source_arabic,
            item.english,
            back_arabic,
        )

        report = QAReport(
            segment_id=item.segment_id,
            tafsir_source=item.tafsir_source,
            group_key=item.group_key,
            ayah_keys=item.ayah_keys,
            segment_kind=item.segment_kind,
            segment_order=item.segment_order,
            source_arabic=item.source_arabic,
            english=item.english,
            back_arabic=back_arabic,
            status="pending",
            overall_risk="low",
            recommended_action="pass",
            confidence=0.0,
            checks=checks,
            critic_summary=[],
        )

        return assess_report(
            report,
            self.config.critical_codes,
            self.config.high_codes,
        )