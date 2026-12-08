#!/usr/bin/env python3
"""Convert a dataset CSV to the pipe format expected by prepare_vietnamese_dataset.py.

Supports two CSV formats (auto-detected from the header):

  Format A — raw recordings:
    audio,country,gender,style,script
    audio/file.mp3,...,"Transcript"
    MP3 files are converted to 24 kHz mono WAV automatically.

  Format B — pre-split clips (diem-my-v2 style):
    id,filename,text,...
    DM0001_001,audio/DM0001_SG001.wav,"Transcript",...
    WAV files are used as-is (already 24 kHz mono).

Grouped layout (written by train_separate.py) — use --voice-dir:
    data/<voice>/voice/MT0001/MT0001_SG001.wav, metadata.csv
    data/<voice>/voice/MT0002/...
  Loops over every voice/*/metadata.csv and writes one combined pipe file at
  data/<voice>/metadata_pipe.txt with rows voice/MT0001/MT0001_SG001.wav|text|<voice>.

Output: audio/xxx.wav|transcript|speaker_label  (pipe-separated)

Usage (grouped layout):
    python scripts/convert_csv_metadata.py --voice-dir data/minh_thu

Usage (single CSV):
    python scripts/convert_csv_metadata.py \
        --source-root /path/to/diem-my-v2 \
        --metadata /path/to/diem-my-v2/metadata.csv \
        --speaker diem-my \
        --output /path/to/diem-my-v2/metadata_pipe.txt
"""

from __future__ import annotations

import argparse
import csv
import subprocess
import sys
from pathlib import Path


def convert_mp3_to_wav(mp3_path: Path, wav_path: Path) -> None:
    wav_path.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-i", str(mp3_path),
            "-ac", "1",
            "-ar", "24000",
            "-sample_fmt", "s16",
            str(wav_path),
        ],
        check=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )


def detect_format(header: list[str]) -> str:
    """Return 'B' if header matches the pre-split format, else 'A'."""
    cols = [c.strip().lower().lstrip('﻿') for c in header]
    if 'filename' in cols and 'text' in cols:
        return 'B'
    return 'A'


def convert(args: argparse.Namespace) -> None:
    source_root = args.source_root.resolve()
    metadata_path = args.metadata.resolve()
    output_path = args.output.resolve()
    speaker = args.speaker

    rows_out: list[str] = []
    skipped = 0
    fmt: str | None = None
    col_audio: int = 0
    col_text: int = 4

    with metadata_path.open("r", encoding="utf-8-sig") as f:
        reader = csv.reader(f)
        for row_no, row in enumerate(reader, 1):
            # Detect format from header row
            if fmt is None:
                fmt = detect_format(row)
                if fmt == 'B':
                    cols = [c.strip().lower() for c in row]
                    col_audio = cols.index('filename')
                    col_text = cols.index('text')
                    print(f"  detected format B (pre-split, columns: filename={col_audio}, text={col_text})")
                else:
                    print("  detected format A (raw recordings)")
                continue

            if len(row) <= max(col_audio, col_text):
                print(f"  skip row {row_no}: too few columns", file=sys.stderr)
                skipped += 1
                continue

            audio_rel = row[col_audio].strip()
            script = row[col_text].strip()

            if not audio_rel or not script:
                skipped += 1
                continue

            if fmt == 'B':
                # Audio already WAV — use as-is
                audio_path = source_root / audio_rel
                if not audio_path.exists():
                    print(f"  skip row {row_no}: not found — {audio_path}", file=sys.stderr)
                    skipped += 1
                    continue
                rows_out.append(f"{audio_rel}|{script}|{speaker}")

            else:
                # Format A: may be MP3, convert to WAV
                mp3_path = source_root / audio_rel
                wav_rel = str(Path(audio_rel).with_suffix(".wav"))
                wav_path = source_root / wav_rel

                if not mp3_path.exists() and not wav_path.exists():
                    print(f"  skip row {row_no}: not found — {mp3_path}", file=sys.stderr)
                    skipped += 1
                    continue

                if mp3_path.exists() and mp3_path.suffix.lower() == ".mp3":
                    if wav_path.exists():
                        print(f"  wav exists, skipping conversion: {wav_path.name}")
                    else:
                        print(f"  converting {mp3_path.name} → {wav_path.name}")
                        convert_mp3_to_wav(mp3_path, wav_path)

                rows_out.append(f"{wav_rel}|{script}|{speaker}")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as f:
        f.write("\n".join(rows_out) + "\n")

    print(f"\nWrote {len(rows_out)} rows → {output_path}")
    if skipped:
        print(f"Skipped {skipped} rows (see stderr above)")


def convert_voice_dir(voice_dir: Path, speaker: str | None, output: Path | None) -> None:
    """Combine every <voice_dir>/voice/*/metadata.csv into one pipe file."""
    voice_dir = voice_dir.resolve()
    groups_dir = voice_dir / "voice"
    csvs = sorted(groups_dir.glob("*/metadata.csv"))
    if not csvs:
        sys.exit(f"no metadata.csv found under {groups_dir}/*/")
    speaker = speaker or voice_dir.name
    output = (output or voice_dir / "metadata_pipe.txt").resolve()

    rows_out: list[str] = []
    skipped = 0
    for csv_path in csvs:
        group = csv_path.parent
        n = 0
        with csv_path.open("r", encoding="utf-8-sig", newline="") as f:
            for r in csv.DictReader(f):
                name = (r.get("filename") or "").strip()
                text = (r.get("text") or "").strip()
                wav = group / Path(name).name
                if not name or not text or not wav.exists():
                    print(f"  skip {group.name}: {name or '<empty>'} (missing text/audio)", file=sys.stderr)
                    skipped += 1
                    continue
                rel = wav.relative_to(voice_dir).as_posix()
                rows_out.append(f"{rel}|{text}|{speaker}")
                n += 1
        print(f"  {group.name}: {n} clips")

    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8", newline="") as f:
        f.write("\n".join(rows_out) + "\n")
    print(f"\nWrote {len(rows_out)} rows from {len(csvs)} folders -> {output}")
    if skipped:
        print(f"Skipped {skipped} rows (see stderr above)")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Convert CSV metadata to pipe format and convert MP3 → WAV")
    parser.add_argument("--voice-dir", type=Path, help="Voice dir with voice/*/metadata.csv, e.g. data/minh_thu (grouped layout)")
    parser.add_argument("--source-root", type=Path, help="Dataset root (single-CSV mode)")
    parser.add_argument("--metadata", type=Path, help="Source CSV metadata file (single-CSV mode)")
    parser.add_argument("--speaker", type=str, default=None, help="Speaker label (default: voice dir name, or diem-my in single-CSV mode)")
    parser.add_argument("--output", type=Path, help="Output pipe file (default in --voice-dir mode: <voice-dir>/metadata_pipe.txt)")
    args = parser.parse_args()
    if not args.voice_dir and not (args.source_root and args.metadata and args.output):
        parser.error("use --voice-dir, or all of --source-root, --metadata and --output")
    return args


if __name__ == "__main__":
    _args = parse_args()
    if _args.voice_dir:
        convert_voice_dir(_args.voice_dir, _args.speaker, _args.output)
    else:
        _args.speaker = _args.speaker or "diem-my"
        convert(_args)
