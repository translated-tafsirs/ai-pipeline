from tempfile import TemporaryDirectory
from verification.service import VerificationService

with TemporaryDirectory() as directory:
    service = VerificationService(directory)
    segment = 'demo:1:1:seg-001'
    service.register({'segment_id': segment, 'source_arabic': 'نص تجريبي', 'english': 'Example text.'})
    service.approve(segment, 'en', 1, 'reviewer_001', 'Accepted for demo.')
    service.amend(segment, 'en', 1, 'Revised example text.', 'contributor_001', 'Demo correction.')
    service = VerificationService(directory)
    for revision in service.history(segment, 'en'):
        print(revision.version, revision.status.value, revision.text)
