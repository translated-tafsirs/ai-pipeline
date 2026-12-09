<<<<<<< HEAD
# Verification integration patch
Copy main.py, verification/service.py, verification/registry.py, verification/storage.py and tests/test_service.py into the matching locations in your project. Other included Python files are unchanged reference copies; keep your existing tests and package initializers. Install regex if needed. Run `python -m unittest discover -s tests -v` from the project root. The five uploaded storage tests and eight new service tests passed in the isolated copy. The earlier 24 automated tests were not supplied in their latest form.

Use one VerificationService instance per running application. All writes must go through service.register/amend/approve/reject; low-level verifier functions are intentionally in-memory. Startup loads UUID-named JSON files from storage; existing files with arbitrary names must be renamed to their internal UUID before loading. Do not run concurrent writers. Add /storage/ to .gitignore. The service returns detached copies, so fetch again after changes. No QA pipeline or Django integration is included.
=======
# Proposed Architecture
Django modular monolith + PostgreSQL + background workers for load balancing

**Suggestion**: The manual review triggers the translation layer improvement rather than a separate critiquer LLM. 

# Base functionality
- Register a new translation with a pending status (Connected to QA Layer code, importing verifier class)
- Allow a reviewer to approve or reject a translation
- Allow a reviewer to propose an amendment
- Preserve previous versions of the translation
- Retrieve a translation's current status and history

<img width="671" height="633" alt="image" src="https://github.com/user-attachments/assets/06404138-1f16-4bab-bc59-6999106ce954" />

# Table Structure

<img width="609" height="745" alt="image" src="https://github.com/user-attachments/assets/596eca75-68ed-4914-9cff-fe931ae566e7" />

- **models.py** - Defines the translations, revisions, reviews and statuses
- **verifier.py** - Implements the verification functionality
- **registry.py** - Storage of individual translation objects with its own revision history

# Example:
```
{
    ("tafsir-test:2:1:seg-001", "en"): english_translation,
    ("tafsir-test:2:1:seg-001", "zh-Hans"): chinese_translation,
    ("tafsir-test:2:1:seg-001", "es"): spanish_translation
}
```

# Initial use of the verifier per translation generated

```
from verification.verifier import Verifier

verifier = Verifier()

# Register a machine-generated translation
translation = verifier.register_translation(
    source_id="ayah:1:1",
    language="en",
    text="In the name of Allah, the Most Gracious, the Most Merciful.",
    author="translation_system"
)

# Check its verification status
verifier.get_status(translation.id)

# Approve the initial revision
verifier.approve(
    translation_id=translation.id,
    revision=1,
    reviewer="reviewer_001",
    comment="Translation accurately reflects the source."
)

# Propose an amendment
verifier.amend(
    translation_id=translation.id,
    base_revision=1,
    text="In the name of Allah, the Entirely Merciful, the Especially Merciful.",
    author="contributor_001",
    comment="Terminology adjustment."
)

# Retrieve revision history
verifier.get_history(translation.id)
```

# Multilingual architecture
<img width="642" height="535" alt="image" src="https://github.com/user-attachments/assets/6ad683d6-87f7-480e-b826-dbdcfd191134" />

We should be using **BCP 47** language tags which are widely used:
English - en
Simplified Chinese - zh-Hans
Japanese - ja

The QA report json format should be updated to include multilingual support:
```
{
    "segment_id": "tafsir-test:2:1:seg-001",
    "source_arabic": "القرآن كتاب هداية ورحمة",
    "language": "zh-Hans",
    "translation": "《古兰经》是一部引导与慈悯之书。"
}
```
# Django Implementation

When the DJango backend is integrated, the registry.py should be instead replaced by a database query:
```
class Meta:
    constraints = [
        models.UniqueConstraint(
            fields=["segment_id", "language"],
            name="unique_segment_language"
        )
    ]
```

# Remaining limitations and work needed

- **Language identifiers:** The current registry uses exact language tags. We need to standardise the tags such that zh-Hans and zh-hans does not trigger separate amendment histories, they both refer to the same thing.
- **Language permissions:** Even if revision history is split between languages, it does not stop an English reviewer approving a Chinese translation.
- **QA format:** QA Report format needs to be updated to support multilingual compatibility as currently it just hardcodes english.
- **Connect to persistent storage**
  
>>>>>>> e55c47816e645ab8bc910093312275c9743cefa1
