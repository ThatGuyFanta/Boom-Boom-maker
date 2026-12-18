#!/usr/bin/env python3
"""
BOOM BOOM MAKER — Song tools CLI

Examples:
  python -m songmaker generate --style hardcore --bpm 180 --bars 16 -o out.wav
  python -m songmaker generate --style zaag --bpm 200 --mp3 -o zaag_track.mp3
  python -m songmaker convert song.mp3 --style hardcore --bpm 185 -o song_hc.mp3
  python -m songmaker convert song.wav --style uptempo --intensity 0.9
"""

from __future__ import annotations
import argparse
import sys
from pathlib import Path


def main(argv=None):
    parser = argparse.ArgumentParser(
        prog="songmaker",
        description="BOOM BOOM MAKER — generative hardcore tracks + song-to-hardcore",
    )
    sub = parser.add_subparsers(dest="cmd", required=True)

    g = sub.add_parser("generate", help="Generate a hardcore/uptempo/zaag track")
    g.add_argument("--style", choices=["hardcore", "uptempo", "raw", "zaag"], default="hardcore")
    g.add_argument("--bpm", type=float, default=180.0)
    g.add_argument("--bars", type=int, default=16)
    g.add_argument("--seed", type=int, default=42)
    g.add_argument("-o", "--output", default="hardcore_track.wav")
    g.add_argument("--mp3", action="store_true", help="Export MP3")

    c = sub.add_parser("convert", help="Convert MP3/WAV song to hardcore style")
    c.add_argument("input", help="Input audio (mp3, wav, ...)")
    c.add_argument("--style", choices=["hardcore", "uptempo", "raw", "zaag"], default="hardcore")
    c.add_argument("--bpm", type=float, default=180.0, help="Target BPM (speed toward this)")
    c.add_argument("--intensity", type=float, default=0.75)
    c.add_argument("--no-kicks", action="store_true")
    c.add_argument("-o", "--output", default=None)
    c.add_argument("--mp3", action="store_true")

    args = parser.parse_args(argv)

    if args.cmd == "generate":
        from .generate import generate_and_save
        path = generate_and_save(
            args.output,
            bpm=args.bpm,
            bars=args.bars,
            style=args.style,
            mp3=args.mp3,
        )
        print(f"Generated: {path}")
        return 0

    if args.cmd == "convert":
        from .convert import convert_to_hardcore
        if not Path(args.input).is_file():
            print(f"File not found: {args.input}", file=sys.stderr)
            return 1
        path = convert_to_hardcore(
            args.input,
            output_path=args.output,
            target_bpm=args.bpm,
            intensity=args.intensity,
            style=args.style,
            inject_kicks=not args.no_kicks,
            mp3=args.mp3 or (args.output or "").lower().endswith(".mp3"),
        )
        print(f"Converted: {path}")
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())