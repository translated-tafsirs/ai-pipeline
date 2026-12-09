from copy import deepcopy

from .models import Translation, TranslationRevision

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