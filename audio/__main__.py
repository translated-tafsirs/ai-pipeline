import argparse
import json
import sys
import webbrowser
from pathlib import Path

from . import AudioConfig, AudioService, QuranFoundationProvider
from .exceptions import AudioError
from .providers.mp3quran import MP3QuranProvider


def main():
    parser = argparse.ArgumentParser(description="Retrieve Quran recitation and recorded tafsir URLs.")
    commands = parser.add_subparsers(dest="command", required=True)
    reciters = commands.add_parser("reciters", help="List available recitation IDs.")
    reciters.add_argument("--language", default="en")
    play = commands.add_parser("recitation", help="Build an ordered playlist.")
    play.add_argument("--reciter", type=int, required=True, help="Ayah-level recitation ID.")
    inputs = play.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--ayah", nargs="+")
    inputs.add_argument("--payload", type=Path)
    play.add_argument("--open", action="store_true", help="Open the first recording in a browser.")
    tafsirs = commands.add_parser("tafsirs", help="List recorded tafsir collections.")
    tafsirs.add_argument("--language", default="ar")
    tafsir = commands.add_parser("tafsir", help="List recordings from a tafsir collection.")
    tafsir.add_argument("--id", type=int, required=True)
    tafsir.add_argument("--surah", type=int)
    tafsir.add_argument("--position", type=int, help="Choose a specific catalogue item.")
    tafsir.add_argument("--open", action="store_true")
    args = parser.parse_args()
    provider = None
    try:
        if args.command in {"tafsirs", "tafsir"}:
            provider = MP3QuranProvider()
            if args.command == "tafsirs":
                output = provider.list_tafsirs(args.language)
            else:
                output = provider.get_items(args.id, args.surah)
                if args.position is not None:
                    output["items"] = [item for item in output["items"]
                                       if item.get("position") == args.position]
                    if not output["items"]:
                        raise ValueError("No item with the requested position.")
            # ASCII escaping keeps Windows terminals with legacy codepages safe.
            print(json.dumps(output, ensure_ascii=True, indent=2))
            if args.command == "tafsir" and args.open:
                if len(output["items"]) != 1:
                    raise ValueError("Select a single recording with --surah and/or --position.")
                webbrowser.open(output["items"][0]["audio_url"])
            return 0
        provider = QuranFoundationProvider(AudioConfig.from_env())
        service = AudioService(provider)
        if args.command == "reciters":
            output = [r.to_dict() for r in service.list_reciters(args.language)]
        else:
            if args.payload:
                payload = json.loads(args.payload.read_text(encoding="utf-8-sig"))
                output = service.from_payload(payload, args.reciter).to_dict()
            else:
                output = service.get_ayah_audio(args.ayah, args.reciter).to_dict()
        print(json.dumps(output, ensure_ascii=True, indent=2))
        if args.command == "recitation" and args.open:
            webbrowser.open(output["playlist"][0]["audio_url"])
    except (AudioError, ValueError, OSError) as exc:
        print(f"Audio error: {exc}", file=sys.stderr)
        return 1
    finally:
        if provider is not None:
            provider.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
