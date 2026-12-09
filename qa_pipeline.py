import json
from pathlib import Path

from dotenv import load_dotenv

from qa_layer.pipeline import QAPipeline
from qul_tafsir import load_qul_quran_script


def generate_collection():
    ayat = load_qul_quran_script('./imlaei-script-ayah-by-ayah.json')
    for tafsir_json in Path('./tafsirs/').iterdir():
        ayat.add_tafsir_from_qul_json(str(tafsir_json), tafsir_json.stem.removeprefix('tafsir-'))

    return ayat

load_dotenv()
ayah = generate_collection()[1:1].tafsirs['ibn-kathir']
