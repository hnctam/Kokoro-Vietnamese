"""Restructure a flat voice dataset into per-source folders.

Flat (input):
    data/<voice>/audio/MT0001_SG001.wav ...
    data/<voice>/metadata.csv

Grouped (output):
    data/<voice>/voice/MT0001/MT0001_SG001.wav ...
    data/<voice>/voice/MT0001/metadata.csv      # rows of that source only

Grouping uses the `source_id` column of metadata.csv. The original `audio/`
folder is left untouched (files are copied, not moved).

Usage:
    python scripts/train_data_restructure.py --voice-dir data/minh_thu
    python scripts/train_data_restructure.py --voice-dir data/minh_thu --dry-run
"""

import argparse
import csv
import shutil
from collections import defaultdict
from pathlib import Path


def restructure(voice_dir: Path, audio_name: str, out_name: str, dry_run: bool) -> None:
    metadata_path = voice_dir / "metadata.csv"
    audio_dir = voice_dir / audio_name
    out_dir = voice_dir / out_name

    with metadata_path.open(encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        fieldnames = reader.fieldnames
        rows = list(reader)

    groups: dict[str, list[dict]] = defaultdict(list)
    for row in rows:
        groups[row["source_id"]].append(row)

    copied, missing = 0, []
    for source_id, group in sorted(groups.items()):
        src_out = out_dir / source_id
        new_rows = []
        for row in group:
            wav_name = Path(row["filename"]).name
            src = audio_dir / wav_name
            if not src.exists():
                missing.append(str(src))
                continue
            if not dry_run:
                src_out.mkdir(parents=True, exist_ok=True)
                shutil.copy2(src, src_out / wav_name)
            copied += 1
            # filename is relative to the per-source metadata.csv
            new_rows.append({**row, "filename": wav_name})

        if not dry_run and new_rows:
            with (src_out / "metadata.csv").open("w", encoding="utf-8", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=fieldnames)
                writer.writeheader()
                writer.writerows(new_rows)
        print(f"{source_id}: {len(new_rows)} clips")

    print(f"\n{'[dry-run] ' if dry_run else ''}{copied} clips -> {out_dir} "
          f"({len(groups)} sources)")
    if missing:
        print(f"WARNING: {len(missing)} files listed in metadata but missing:")
        for m in missing:
            print("  ", m)

    on_disk = {p.name for p in audio_dir.glob("*.wav")}
    listed = {Path(r["filename"]).name for r in rows}
    orphans = sorted(on_disk - listed)
    if orphans:
        print(f"WARNING: {len(orphans)} wav files not in metadata (not copied): {orphans[:5]}...")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--voice-dir", type=Path, required=True, help="e.g. data/minh_thu")
    p.add_argument("--audio-name", default="audio", help="flat audio folder name")
    p.add_argument("--out-name", default="voice", help="output folder name")
    p.add_argument("--dry-run", action="store_true")
    args = p.parse_args()
    restructure(args.voice_dir, args.audio_name, args.out_name, args.dry_run)


if __name__ == "__main__":
    main()
