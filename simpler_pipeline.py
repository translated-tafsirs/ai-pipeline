from pathlib import Path

from dotenv import load_dotenv

from qul_tafsir import load_qul_quran_script
from simpler_pipeline import ExtractTermsNode


def generate_collection():
    ayat = load_qul_quran_script('./data/imlaei-script-ayah-by-ayah.json')
    for tafsir_json in Path('./tafsirs/').iterdir():
        ayat.add_tafsir_from_qul_json(str(tafsir_json), tafsir_json.stem.removeprefix('tafsir-'))

    return ayat

load_dotenv()
entry = generate_collection()[1:1].get_tafsir('ibn-kathir')


shared = {
    'entry': entry,
    "term_model": "knowledgator/gliner-multitask-large-v0.5"
}


ExtractTermsNode().run(shared)

print(shared['terms'])
