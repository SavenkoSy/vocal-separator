# Vocal Separator (Apple Silicon)

A production CLI for extracting a clean **vocal stem** from a track, optimised
for Apple Silicon (M-series). It runs a two-model Roformer ensemble followed by
a de-echo / de-reverb cleanup pass — consistently cleaner than Serato-style
single-model separation.

## Pipeline

1. **BS-Roformer ViperX** (`model_bs_roformer_ep_317_sdr_12.9755.ckpt`) → vocal estimate A
2. **MelBand Roformer Kim** (`vocals_mel_band_roformer.ckpt`) → vocal estimate B *(`--no-ensemble` to skip)*
3. **Ensemble**: time-domain average of A and B (averages out model-specific artifacts)
4. **VR cleanup**: `UVR-DeEcho-DeReverb.pth` removes reverb tails and echo "bubbling" *(`--no-cleanup` to skip)*
5. **Encode** → `separated_vocal.wav` at **44.1 kHz / 24-bit**

Model filenames are not hardcoded blindly — on every run the script reads the
live model catalogue (`list_supported_model_files()`), validates the preferred
filename exists, and falls back to a pattern match otherwise.

## Acceleration

Roformer (`.ckpt`) and VR (`.pth`) models run on **PyTorch MPS**; ONNX models
would use **CoreML**. Both are detected and reported at startup. If neither is
available the run falls back to CPU (slow) rather than failing. Verify your
install with:

```sh
./.venv/bin/audio-separator --env_info
```

You should see `CoreMLExecutionProvider available` and `setting Torch device to MPS`.

## Setup

Requires macOS on Apple Silicon, Python 3, and FFmpeg (`brew install ffmpeg`).

```sh
python3 -m venv .venv
./.venv/bin/python -m pip install --upgrade pip
./.venv/bin/python -m pip install -r requirements.txt
```

## Usage

Put your source file in a per-track folder as `original.wav` (or `.flac`, etc.):

```
data/my_new_track/
└── original.wav        # or original.flac
```

Run the script, passing the **folder** (not the file):

```sh
./.venv/bin/python separate_vocal.py data/my_new_track
```

Result appears in the same folder:

```
data/my_new_track/
├── original.wav
└── separated_vocal.wav   # 44.1 kHz / 24-bit
```

Re-running simply overwrites `separated_vocal.wav`.

### Options

| Flag | Effect |
|------|--------|
| `--no-ensemble` | Use only BS-Roformer (faster, single model) |
| `--no-cleanup` | Skip the de-echo / de-reverb pass |
| `--keep-tmp` | Keep the `_tmp/` working folder for debugging |
| `--cpu` | Force CPU execution (disables MPS) |
| `--quiet` | Reduce library logging to warnings |
| `--models-dir DIR` | Override the model cache (default `./models`) |

Models are cached in `./models/` after the first download (~1 GB total), so
subsequent runs start immediately.

## Layout

```
separate_vocal.py    # the tool
requirements.txt     # pinned dependencies
models/              # local model cache (auto-created)
data/<track>/        # one folder per track: original.* in, separated_vocal.wav out
```
