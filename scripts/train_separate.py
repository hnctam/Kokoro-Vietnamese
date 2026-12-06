#!/usr/bin/env python3
"""Split a long recording into sentence-level 24 kHz mono WAV clips.

Input is a voice name plus one audio entry of that voice's raw recordings CSV
(data/<voice>/origin/metadata.csv, columns: audio,country,gender,style,script).
The script decodes the mp3, splits its transcript into sentences, aligns the
sentences to the pauses found in the audio, and writes:

  data/<voice>/voice/MT0015/MT0015_SG001.wav ...
  data/<voice>/voice/MT0015/metadata.csv
      (id,filename,text,start_sec,end_sec,duration_sec,sample_rate,channels,
       source_id,source_filename)

Re-running replaces the previous output for that recording.

Alignment is text-free of any ASR: pauses are detected from the signal and a
dynamic program picks the pauses whose resulting segment lengths best match
the number of syllables in each sentence.

Usage:
    python scripts/train_separate.py minh_thu audio/minh_thu_0015.mp3
    python scripts/train_separate.py minh_thu audio/minh_thu_0015.mp3 --dry-run
"""

from __future__ import annotations

import argparse
import csv
import re
import subprocess
import sys
import wave
from pathlib import Path

import numpy as np

# ============================== CONFIG (tune here) ===========================
CONFIG = {
    "sample_rate": 24000,   # output wav sample rate
    "min_sec": 2.5,         # clips shorter than this are merged with a neighbour
    "max_sec": 13.0,        # sentences longer than this are split at commas
    "min_pause": 0.15,      # shortest silence (s) usable as a cut candidate
    "long_pause": 0.8,      # silence (s) that counts as a "[long pause]" tag
    "silence_db": -35.0,    # silence = this many dB below the loud level (95th pct)
    "trim_db": 35.0,        # per-clip trim: keep audio within this many dB of the peak
    "pad_sec": 0.15,        # margin kept around each clip after trimming
    "overlap": 0.0,         # extend each clip start back by this many seconds
    "pause_bonus": 0.3,     # DP: reward for cutting at a longer pause (0 = ignore pause length)
    "pause_bonus_cap": 0.6, # DP: pause length (s) beyond which no extra reward
}
# =============================================================================

SR = CONFIG["sample_rate"]
CSV_FIELDS = [
    "id", "filename", "text", "start_sec", "end_sec", "duration_sec",
    "sample_rate", "channels", "source_id", "source_filename",
]
ROOT = Path(__file__).resolve().parent.parent


# --------------------------------------------------------------------- audio
def decode_audio(path: Path) -> np.ndarray:
    """Decode any audio file to float32 mono at 24 kHz using ffmpeg."""
    cmd = ["ffmpeg", "-v", "error", "-i", str(path), "-ac", "1", "-ar", str(SR), "-f", "f32le", "-"]
    proc = subprocess.run(cmd, capture_output=True)
    if proc.returncode != 0:
        raise RuntimeError(f"ffmpeg failed: {proc.stderr.decode(errors='replace')}")
    return np.frombuffer(proc.stdout, dtype=np.float32).copy()


def write_wav(path: Path, audio: np.ndarray) -> None:
    pcm = (np.clip(audio, -1.0, 1.0) * 32767.0).astype("<i2")
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(SR)
        w.writeframes(pcm.tobytes())


def find_pauses(audio: np.ndarray, min_pause: float, rel_db: float) -> list[tuple[float, float]]:
    """Return (start, end) seconds of low-energy regions lasting >= min_pause."""
    hop = int(0.01 * SR)
    n = len(audio) // hop
    frames = audio[: n * hop].reshape(n, hop)
    rms = np.sqrt((frames ** 2).mean(axis=1) + 1e-12)
    db = 20 * np.log10(rms + 1e-9)
    ref = np.percentile(db, 95)
    quiet = db < ref + rel_db
    pauses, start = [], None
    for i, q in enumerate(quiet):
        if q and start is None:
            start = i
        elif not q and start is not None:
            if (i - start) * 0.01 >= min_pause:
                pauses.append((start * 0.01, i * 0.01))
            start = None
    if start is not None and (n - start) * 0.01 >= min_pause:
        pauses.append((start * 0.01, n * 0.01))
    return pauses


# ---------------------------------------------------------------------- text
def normalize_text(text: str) -> str:
    # "[long pause]"-style tags mark hard breaks and are not spoken
    text = re.sub(r"\s*\[[^\]]*\]\s*", "\n", text)
    text = text.replace("“", '"').replace("”", '"').replace("’", "'")
    text = re.sub(r"[^\S\n]+", " ", text)
    # scripts sometimes glue sentences: "nhộn nhịp.Ở Sài Gòn"
    text = re.sub(r"([.!?…])(?=[^\s\"'.!?…)])", r"\1 ", text)
    return text.strip()


def split_sentences(text: str) -> list[str]:
    """Split on sentence-final punctuation, keeping closing quotes attached."""
    out: list[str] = []
    for block in text.split("\n"):
        parts = re.findall(r'.+?(?:[.!?…]+["\')]*(?=\s|$)|$)', block)
        out += [p.strip() for p in parts if p.strip()]
    return out


def split_clauses(sentence: str) -> list[str]:
    parts = re.findall(r"[^,;:]+(?:[,;:]+|$)", sentence)
    return [p.strip() for p in parts if p.strip()]


def n_syllables(text: str) -> int:
    return max(1, len(re.findall(r"\w+", text)))


def clean_for_training(text: str) -> str:
    return text.replace('"', "").strip()


# ----------------------------------------------------------------- alignment
def align_units(words: list[int], t0: float, t1: float, pauses: list[tuple[float, float]]) -> list[float] | None:
    """Pick len(words)-1 cut times (pause centres) between t0 and t1.

    DP over candidate pauses: each unit's duration should be close to
    words * average seconds-per-word.
    """
    k = len(words)
    if k == 1:
        return []
    cands = [(a + b) / 2 for a, b in pauses if t0 < (a + b) / 2 < t1]
    plen = [b - a for a, b in pauses if t0 < (a + b) / 2 < t1]
    if len(cands) < k - 1:
        return None
    sec_per_word = (t1 - t0) / sum(words)
    pts = [t0] + cands + [t1]
    m = len(pts)
    INF = float("inf")

    def cost(i: int, a: int, b: int) -> float:
        dur = pts[b] - pts[a]
        exp = words[i] * sec_per_word
        return (dur - exp) ** 2 / (exp + 0.5)

    # best[i][j]: min cost with first i+1 units placed, unit i ending at pts[j]
    best = np.full((k, m), INF)
    back = np.zeros((k, m), dtype=int)
    for j in range(1, m):
        best[0][j] = cost(0, 0, j) - CONFIG["pause_bonus"] * min(plen[j - 1] if j < m - 1 else 0, CONFIG["pause_bonus_cap"])
    for i in range(1, k):
        for j in range(i + 1, m):
            bonus = CONFIG["pause_bonus"] * min(plen[j - 1], CONFIG["pause_bonus_cap"]) if j < m - 1 else 0.0
            for a in range(i, j):
                if best[i - 1][a] == INF:
                    continue
                c = best[i - 1][a] + cost(i, a, j) - bonus
                if c < best[i][j]:
                    best[i][j], back[i][j] = c, a
    j, cuts = m - 1, []
    for i in range(k - 1, 0, -1):
        j = back[i][j]
        cuts.append(pts[j])
    return cuts[::-1]


def trim_bounds(audio: np.ndarray, t0: float, t1: float, pad: float = 0.1) -> tuple[float, float]:
    """Tighten [t0, t1] to the voiced part (plus a small pad)."""
    s, e = int(t0 * SR), int(t1 * SR)
    seg = audio[s:e]
    hop = int(0.01 * SR)
    n = len(seg) // hop
    if n == 0:
        return t0, t1
    db = 20 * np.log10(np.sqrt((seg[: n * hop].reshape(n, hop) ** 2).mean(axis=1)) + 1e-9)
    voiced = np.where(db > db.max() - CONFIG["trim_db"])[0]
    if len(voiced) == 0:
        return t0, t1
    return max(t0, t0 + voiced[0] * 0.01 - pad), min(t1, t0 + (voiced[-1] + 1) * 0.01 + pad)


def segment(
    audio: np.ndarray, script: str, min_sec: float, max_sec: float, min_pause: float, rel_db: float
) -> list[tuple[str, float, float]]:
    total = len(audio) / SR
    pauses = find_pauses(audio, min_pause, rel_db)
    t0, t1 = 0.0, total
    voiced = trim_bounds(audio, 0.0, total, pad=0.05)
    t0, t1 = voiced

    blocks = [b for b in normalize_text(script).split("\n") if b.strip()]
    block_bounds = [t0, t1]
    if len(blocks) > 1:
        # each "[long pause]" tag -> one of the longest silences in the audio
        need = len(blocks) - 1
        long = [pz for pz in pauses if pz[1] - pz[0] >= CONFIG["long_pause"]]
        if len(long) >= need:
            top = sorted(sorted(long, key=lambda pz: pz[0] - pz[1])[:need])
            if len(long) > need:
                print(f"  note: {len(long)} long pauses for {need} tags; using the {need} longest")
            block_bounds = [t0] + [(a + b) / 2 for a, b in top] + [t1]
        else:
            print(f"  warning: {len(long)} pauses >= {CONFIG['long_pause']}s for {need} tags; "
                  f"falling back to syllable alignment (try a smaller long_pause)")
            words = [n_syllables(b) for b in blocks]
            cuts = align_units(words, t0, t1, pauses)
            if cuts is None:
                sys.exit("not enough pauses to align tags")
            block_bounds = [t0] + cuts + [t1]

    units: list[tuple[str, float, float]] = []
    for blk, ba, bb in zip(blocks, block_bounds, block_bounds[1:]):
        sents = split_sentences(blk)
        cuts = align_units([n_syllables(x) for x in sents], ba, bb, pauses)
        if cuts is None:
            sys.exit(f"Only {len(pauses)} pauses found for {len(sents)} sentences; "
                     f"try a smaller min_pause or larger silence_db.")
        sb = [ba] + cuts + [bb]
        units += [(x, sb[i], sb[i + 1]) for i, x in enumerate(sents)]

    # split over-long sentences at clause boundaries when pauses allow it
    refined: list[tuple[str, float, float]] = []
    for text, a, b in units:
        if b - a > max_sec:
            clauses = split_clauses(text)
            sub = align_units([n_syllables(c) for c in clauses], a, b, pauses) if len(clauses) > 1 else None
            if sub is not None:
                sb = [a] + sub + [b]
                refined += [(c, sb[i], sb[i + 1]) for i, c in enumerate(clauses)]
                continue
        refined.append((text, a, b))

    # merge units shorter than min_sec with a neighbour (if it stays <= max_sec)
    merged: list[tuple[str, float, float]] = []
    for u in refined:
        if merged and (merged[-1][2] - merged[-1][1] < min_sec) and (u[2] - merged[-1][1] <= max_sec):
            p = merged.pop()
            merged.append((p[0] + " " + u[0], p[1], u[2]))
        else:
            merged.append(u)
    if len(merged) > 1 and merged[-1][2] - merged[-1][1] < min_sec \
            and merged[-1][2] - merged[-2][1] <= max_sec:
        last, prev = merged.pop(), merged.pop()
        merged.append((prev[0] + " " + last[0], prev[1], last[2]))
    return merged


# ---------------------------------------------------------------------- main
def load_entry(metadata: Path, key: str) -> dict:
    with open(metadata, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    norm = key.replace("\\", "/")
    for r in rows:
        if r["audio"] == norm or Path(r["audio"]).name == Path(norm).name or Path(r["audio"]).stem == Path(norm).stem:
            return r
    sys.exit(f"'{key}' not found in {metadata}")


def resolve_voice_dir(voice: str) -> Path:
    """data/<voice>, tolerating '-' vs '_' (e.g. data/minh_thu or data/minh-thu)."""
    data = ROOT / "data"
    for name in (voice, voice.replace("_", "-"), voice.replace("-", "_")):
        if (data / name).is_dir():
            return data / name
    return data / voice


def write_metadata(out: Path, rows: list[dict]) -> None:
    with open(out / "metadata.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=CSV_FIELDS)
        w.writeheader()
        w.writerows(rows)


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("voice", help="voice name, e.g. minh_thu")
    ap.add_argument("audio", help="audio entry in the CSV, e.g. audio/minh_thu_0015.mp3")
    ap.add_argument("--metadata", type=Path, default=None, help="raw recordings CSV (default: data/<voice>/origin/metadata.csv)")
    ap.add_argument("--out", type=Path, default=None, help="output dir (default: data/<voice>/voice/<source_id>)")
    ap.add_argument("--source-id", default=None, help="e.g. MT0015 (default: derived from file number)")
    ap.add_argument("--min-sec", type=float, default=CONFIG["min_sec"], help="merge clips shorter than this")
    ap.add_argument("--max-sec", type=float, default=CONFIG["max_sec"], help="split sentences longer than this at commas")
    ap.add_argument("--min-pause", type=float, default=CONFIG["min_pause"], help="shortest pause (s) usable as a cut")
    ap.add_argument("--silence-db", type=float, default=CONFIG["silence_db"], help="pause threshold relative to loud level (dB)")
    ap.add_argument("--long-pause", type=float, default=CONFIG["long_pause"], help="silence (s) that counts as a [long pause] tag")
    ap.add_argument("--overlap", type=float, default=CONFIG["overlap"], help="extend each clip's start back by this many seconds")
    ap.add_argument("--dry-run", action="store_true", help="print the segmentation, write nothing")
    args = ap.parse_args()

    CONFIG["long_pause"] = args.long_pause
    voice_dir = resolve_voice_dir(args.voice)
    metadata = args.metadata or voice_dir / "origin" / "metadata.csv"
    if not metadata.exists():
        sys.exit(f"metadata not found: {metadata}")
    entry = load_entry(metadata, args.audio)
    audio_path = metadata.parent / entry["audio"]
    if not audio_path.exists():
        sys.exit(f"audio file not found: {audio_path}")
    m = re.search(r"(\d+)$", Path(entry["audio"]).stem)
    prefix = "".join(w[0] for w in re.split(r"[_\-\s]+", args.voice) if w).upper() or "AU"
    source_id = args.source_id or (f"{prefix}{int(m.group(1)):04d}" if m else Path(entry["audio"]).stem)
    out = args.out or voice_dir / "voice" / source_id

    audio = decode_audio(audio_path)
    print(f"{audio_path.name}: {len(audio) / SR:.2f}s -> {out}")
    segs = segment(audio, entry["script"], args.min_sec, args.max_sec, args.min_pause, args.silence_db)

    rows = []
    for i, (text, a, b) in enumerate(segs, 1):
        a, b = trim_bounds(audio, a, b, pad=CONFIG["pad_sec"])
        a = max(0.0, a - args.overlap)
        text = clean_for_training(text)
        name = f"{source_id}_SG{i:03d}.wav"
        rows.append({
            "id": f"{source_id}_{i:03d}", "filename": name, "text": text,
            "start_sec": round(a, 3), "end_sec": round(b, 3), "duration_sec": round(b - a, 3),
            "sample_rate": SR, "channels": 1, "source_id": source_id, "source_filename": name,
        })
        print(f"  {name}  {a:7.2f} - {b:7.2f}  ({b - a:5.2f}s)  {text[:60]}")
        if not args.dry_run:
            out.mkdir(parents=True, exist_ok=True)
            write_wav(out / name, audio[int(a * SR): int(b * SR)])
    if not args.dry_run:
        # remove stale clips from a previous run with different segmentation
        keep = {r["filename"] for r in rows}
        for old in out.glob(f"{source_id}_SG*.wav"):
            if old.name not in keep:
                old.unlink()
        write_metadata(out, rows)
        print(f"Wrote {len(rows)} clips + metadata.csv to {out}")


if __name__ == "__main__":
    main()
