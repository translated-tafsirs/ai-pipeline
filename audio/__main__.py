import argparse
import json
import sys
import webbrowser
from pathlib import Path

from . import AudioConfig, AudioService, QuranFoundationProvider
from .exceptions import AudioError


def main():
    parser = argparse.ArgumentParser(description="Retrieve Quran recitation URLs.")
    commands = parser.add_subparsers(dest="command", required=True)
    reciters = commands.add_parser("reciters", help="List available recitation IDs.")
    reciters.add_argument("--language", default="en")
    play = commands.add_parser("recitation", help="Build an ordered playlist.")
    play.add_argument("--reciter", type=int, required=True, help="Ayah-level recitation ID.")
    inputs = play.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--ayah", nargs="+")
    inputs.add_argument("--payload", type=Path)
    play.add_argument("--open", action="store_true", help="Open the first recording in a browser.")
    args = parser.parse_args()
    provider = None
    try:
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
