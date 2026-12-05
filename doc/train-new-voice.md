# VoxLab - Write. Direct. Generate. — A desktop TTS authoring application

## Kokoro TTS (Docker)

Kokoro runs as a Docker container defined in [kokoro/compose.yaml](kokoro/compose.yaml).

Build the image (first time only) and start the container:

```bash
cd kokoro
docker compose build
docker compose up -d
```


The API is then available at http://localhost:8880.

Useful commands:

```bash
docker compose logs -f   # follow logs
docker compose down      # stop and remove the container
```

---

## Training a New Vietnamese Voice

Voice training lives in the repo root (`C:\data\work\projects\Kokoro-Vietnamese`).
See [TRAINING.md](../TRAINING.md) for the full reference.

### Dataset layout

Prepared voice data lives under `data/<voice-name>/`. The `minh-thu`
dataset is pre-split into short clips with the following structure:

```
data/minh-thu/
├── audio/              # 24 kHz mono WAV clips (already split), e.g. MT0001_SG001.wav
└── metadata.csv        # columns: id,filename,text,start_sec,end_sec,...
```

### Step 0 — Set up the environment

From the repo root (`Kokoro-Vietnamese/`):

```bash
# MAC/Linux
source .venv/bin/activate
hash -r   # clear shell command cache so venv binaries take precedence

# Windows (PowerShell, Python 3.12)
# py -3.12 -m venv .venv                  # first time only: create the venv
# .\.venv\Scripts\Activate.ps1
# If blocked by execution policy, run once: Set-ExecutionPolicy -Scope CurrentUser RemoteSigned
# Install torch first (GPU example, CUDA 12.4; for CPU only: pip install torch torchaudio):
# python -m pip install torch torchaudio --index-url https://download.pytorch.org/whl/cu124
# Needs git (monotonic-align is installed from git) and, if the build fails,
# Visual Studio Build Tools ("Desktop development with C++").

# First time only — install training dependencies into the venv
python -m pip install -e ".[training]"
```

### Step 1 — Convert metadata to pipe format

```bash
python scripts/convert_csv_metadata.py \
  --source-root data/minh-thu \
  --metadata data/minh-thu/metadata.csv \
  --speaker minh-thu \
  --output data/minh-thu/metadata_pipe.txt
```

PowerShell (multi-line uses backtick, not `\`):

```powershell
python scripts/convert_csv_metadata.py `
  --source-root data/minh-thu `
  --metadata data/minh-thu/metadata.csv `
  --speaker minh-thu `
  --output data/minh-thu/metadata_pipe.txt
```

One-liner (PowerShell / cmd / bash):

```
python scripts/convert_csv_metadata.py --source-root data/minh-thu --metadata data/minh-thu/metadata.csv --speaker minh-thu --output data/minh-thu/metadata_pipe.txt
```

The script auto-detects the CSV format. Since `minh-thu` audio is already 24 kHz
mono WAV, no conversion is performed — only the pipe-separated metadata is written.

### Step 2 — Audit phoneme coverage (optional)

```bash
python scripts/audit_vietnamese_frontend.py \
  --metadata data/minh-thu/metadata_pipe.txt
```

PowerShell:

```powershell
python scripts/audit_vietnamese_frontend.py `
  --metadata data/minh-thu/metadata_pipe.txt
```

One-liner:

```
python scripts/audit_vietnamese_frontend.py --metadata data/minh-thu/metadata_pipe.txt
```

### Step 3 — Preprocess dataset

```bash
python scripts/prepare_vietnamese_dataset.py \
  --source-root data/minh-thu \
  --metadata data/minh-thu/metadata_pipe.txt \
  --output-dataset dataset_vi_minh_thu \
  --output-training training/vi_minh_thu \
  --clean
```

PowerShell:

```powershell
python scripts/prepare_vietnamese_dataset.py `
  --source-root data/minh-thu `
  --metadata data/minh-thu/metadata_pipe.txt `
  --output-dataset dataset_vi_minh_thu `
  --output-training training/vi_minh_thu `
  --clean
```

One-liner:

```
python scripts/prepare_vietnamese_dataset.py --source-root data/minh-thu --metadata data/minh-thu/metadata_pipe.txt --output-dataset dataset_vi_minh_thu --output-training training/vi_minh_thu --clean
```

Outputs written to:

| Path | Contents |
|------|---------|
| `dataset_vi_minh_thu/` | Processed WAV files, `metadata.csv`, `phonemes.csv`, `stats.json` |
| `training/vi_minh_thu/` | `train_list.txt`, `val_list.txt`, `OOD_texts.txt`, `speakers.json` |

### Step 4 — Stage 1 training

The **base (pretrained) model** is declared in the config file under the `pretrained_model` key.
Two config variants are available:

| Config | Base model | Recommended |
|--------|-----------|-------------|
| `configs/config_minh_thu_stage1.yml` | `kokoro_base.pth` (English) | — |
| `configs/config_minh_thu_v2_stage1.yml` | `kokoro_vi.pth` (Vietnamese) | ✓ |

Use the **v2 config** to start from the official Vietnamese voice weights instead of the English base:

```bash
cd StyleTTS2
$VIRTUAL_ENV/bin/accelerate launch train_first.py \
  --config_path ../configs/config_minh_thu_v2_stage1.yml
```

PowerShell one-liner:

```powershell
cd StyleTTS2; & "$env:VIRTUAL_ENV\Scripts\accelerate.exe" launch train_first.py --config_path ../configs/config_minh_thu_v2_stage1.yml
```

The `pretrained_model` line inside that file points to:
```
~/.cache/huggingface/hub/models--contextboxai--Kokoro-Vietnamese/
  snapshots/<hash>/kokoro_vi.pth
```

### Step 5 — Stage 2 training

```bash
$VIRTUAL_ENV/bin/accelerate launch train_second.py \
  --config_path ../configs/config_minh_thu_v2_stage2.yml
```

PowerShell one-liner (from `StyleTTS2/`):

```powershell
& "$env:VIRTUAL_ENV\Scripts\accelerate.exe" launch train_second.py --config_path ../configs/config_minh_thu_v2_stage2.yml
```

Checkpoints are written to `StyleTTS2/logs/kokoro-vi-minh-thu-v2/` (git-ignored).

### Step 6 — Test a checkpoint

```bash
python scripts/gradio_vietnamese_checkpoint.py \
  --log-dir StyleTTS2/logs/kokoro-vi-minh-thu-v2 \
  --cache-dir gradio_cache/minh-thu-v2 \
  --audio-dir dataset_vi_minh_thu/audio \
  --speakers training/vi_minh_thu/speakers.json \
  --device cpu
```

PowerShell one-liner (from repo root):

```powershell
python scripts/gradio_vietnamese_checkpoint.py --log-dir StyleTTS2/logs/kokoro-vi-minh-thu-v2 --cache-dir gradio_cache/minh-thu-v2 --audio-dir dataset_vi_minh_thu/audio --speakers training/vi_minh_thu/speakers.json --device cpu
```

Open http://localhost:7860 — select a Stage 2 checkpoint and speaker from the dropdowns.

> **Known issue (batch_size=1):** `batch_percentage` must be `1.0` in
> `config_minh_thu_v2_stage2.yml` for the SLM adversarial loss to run. The
> default `0.5` causes every Stage 2 step to be skipped silently, leaving the
> decoder undertrained and producing garbled audio. This is already fixed in
> the v2 config.

### Step 7 — Extract voicepack and add to Gradio app

After Stage 2, extract a voicepack from the trained style encoder:

```bash
python scripts/extract_voicepack.py \
  --model StyleTTS2/logs/kokoro-vi-minh-thu-v2/first_stage.pth \
  --audio-dir dataset_vi_minh_thu/audio \
  --output voices/minh_thu.pt \
  --device cpu
```

PowerShell one-liner:

```powershell
python scripts/extract_voicepack.py --model StyleTTS2/logs/kokoro-vi-minh-thu-v2/first_stage.pth --audio-dir dataset_vi_minh_thu/audio --output voices/minh_thu.pt --device cpu
```

Then launch the official Gradio app (voice is already registered in `core.py`):

```bash
HF_HUB_OFFLINE=1 python -m kokoro_vietnamese.gradio_app --device cpu
```

### Preparing long recordings for a new voice

If your source recordings are long (> 20 s), use the split script first:

```bash
# Install forced-alignment tool
python -m pip install stable-ts

python scripts/split_audio_chunks.py \
  --source-root data/my-voice \
  --metadata data/my-voice/metadata.csv \
  --output-dir data/my-voice-v2 \
  --max-duration 20 \
  --model medium
```

PowerShell one-liner:

```powershell
python scripts/split_audio_chunks.py --source-root data/my-voice --metadata data/my-voice/metadata.csv --output-dir data/my-voice-v2 --max-duration 20 --model medium
```

Then continue from Step 1 using the split output directory.

### Adding a new voice

Copy the v2 configs and update `log_dir`, `train_data`, `val_data`, `root_path`,
and `OOD_data` for the new voice:

```bash
cp configs/config_minh_thu_v2_stage1.yml configs/config_<voice>_stage1.yml
cp configs/config_minh_thu_v2_stage2.yml configs/config_<voice>_stage2.yml
```

The `pretrained_model` key already points to `kokoro_vi.pth` — no change needed
unless switching base model.

After training, register the new voice in
`src/kokoro_vietnamese/core.py` → `VOICES` dict with an absolute path to the
extracted `.pt` file.