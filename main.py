from pathlib import Path

from dotenv import load_dotenv

from qul_tafsir import load_qul_quran_script
from translator import TafsirTranslator, load_config


def generate_collection():
    ayat = load_qul_quran_script('./imlaei-script-ayah-by-ayah.json')
    for tafsir_json in Path('./tafsirs/').iterdir():
        ayat.add_tafsir_from_qul_json(str(tafsir_json), tafsir_json.stem.removeprefix('tafsir-'))

    return ayat

if __name__ == "__main__":
    load_dotenv()

    cfg = load_config("config.toml")
    ayat = generate_collection()
    translator = TafsirTranslator.from_config("config.toml")
    results = translator.translate_collection(
        ayat[1:1, 1:2],
        source_tafsir=cfg.paths.source_tafsir_name,
        target_tafsir_name=cfg.paths.target_tafsir_name,
        checkpoint_path=cfg.paths.checkpoint_path,
    )
    ayat[1:1, 1:2].export_qul_tafsir_json(cfg.paths.target_tafsir_name, cfg.paths.output_json)
