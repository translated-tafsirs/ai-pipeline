import json
from pathlib import Path

from qa_layer.config import QAConfig
from qa_layer.qa_pipeline import QAInput, QAPipeline

payload = json.loads(Path("sample_payload.json").read_text(encoding="utf-8"))

config = QAConfig()

pipeline = QAPipeline(config)

item = QAInput(
    segment_id=payload["segment_id"],
    tafsir_source=payload["tafsir_source"],
    group_key=payload["group_key"],
    ayah_keys=payload["ayah_keys"],
    segment_kind=payload["segment_kind"],
    segment_order=payload["segment_order"],
    source_arabic=payload["source_arabic"],
    english=payload["english"],
    reference_english=payload.get("reference_english"),
    context_before=payload.get("context_before", ""),
    context_after=payload.get("context_after", ""),
    quran_quotes=payload.get("quran_quotes"),
)

report = pipeline.run(item)

print(json.dumps(report.to_dict(), ensure_ascii=False, indent=2))