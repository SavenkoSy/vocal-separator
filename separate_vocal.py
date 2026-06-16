#!/usr/bin/env python3
"""Production vocal-stem extractor optimised for Apple Silicon.

Pipeline (each stage is optional via flags):

  1. BS-Roformer ViperX  -> vocal estimate A
  2. MelBand Roformer Kim -> vocal estimate B           (--no-ensemble to skip)
  3. Ensemble: time-domain average of A and B            (fewer model-specific artifacts)
  4. VR de-echo / de-reverb cleanup pass                 (--no-cleanup to skip)
  5. Encode the result to 44.1 kHz / 24-bit -> <track_dir>/separated_vocal.wav

Roformer (.ckpt) and VR (.pth) models run on PyTorch, which uses the Apple
Silicon MPS backend; ONNX models would use CoreML. Both accelerators are
detected and reported at startup. If neither is present the run falls back to
CPU (slow) instead of failing.

Usage:
    python separate_vocal.py path/to/track_folder

The folder must contain a single source file named original.* (wav/flac/...).
The result is written next to it as separated_vocal.wav.
"""

from __future__ import annotations

import argparse
import logging
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

# --------------------------------------------------------------------------- #
# Configuration
# --------------------------------------------------------------------------- #

SCRIPT_DIR = Path(__file__).resolve().parent

# Source file is auto-discovered as original.<ext>, lossless preferred first.
INPUT_EXTENSIONS = ["wav", "flac", "aiff", "aif", "m4a", "mp3", "ogg", "opus"]

OUTPUT_NAME = "separated_vocal.wav"
TMP_DIRNAME = "_tmp"

# Model selection. Each role lists preferred exact filenames (best first) plus a
# regex fallback. The filename is always validated against the live model
# catalogue before use -- nothing is trusted blindly.
MODEL_ROLES = {
    "bs_roformer": {
        "arch": "MDXC",
        "label": "BS-Roformer ViperX (vocals)",
        "preferred": [
            "model_bs_roformer_ep_317_sdr_12.9755.ckpt",  # ViperX 1297
            "model_bs_roformer_ep_368_sdr_12.9628.ckpt",  # ViperX 1296
        ],
        "fallback": r"^model_bs_roformer_ep_\d+_sdr_12\.9.*\.ckpt$",
        "want_target": "vocals",
        "stem": "Vocals",
    },
    "melband": {
        "arch": "MDXC",
        "label": "MelBand Roformer Kim (vocals)",
        "preferred": [
            "vocals_mel_band_roformer.ckpt",  # Kim / Kimberley Jensen
            "mel_band_roformer_kim_ft_unwa.ckpt",
            "melband_roformer_big_beta5e.ckpt",
        ],
        "fallback": r"mel.?band.?roformer.*\.ckpt$",
        "want_target": "vocals",
        "stem": "Vocals",
    },
    "cleanup": {
        "arch": "VR",
        "label": "VR de-echo / de-reverb cleanup",
        "preferred": [
            "UVR-DeEcho-DeReverb.pth",  # removes echo AND reverb tails
            "UVR-De-Echo-Normal.pth",
        ],
        "fallback": r"UVR-?De-?Echo.*\.pth$",
        "want_target": None,  # taken from model metadata (e.g. "no reverb")
        "stem": None,
    },
}

log = logging.getLogger("vocal")


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #

def fmt_duration(seconds: float) -> str:
    m, s = divmod(int(round(seconds)), 60)
    return f"{m}m{s:02d}s" if m else f"{s}s"


def norm(text: str) -> str:
    """Lowercase and strip non-alphanumerics for tolerant stem matching."""
    return re.sub(r"[^a-z0-9]", "", text.lower())


def stem_label(path: Path) -> str:
    """audio-separator names files '<input>_(StemName)_<model>.<ext>'."""
    m = re.search(r"\(([^)]*)\)", path.name)
    return m.group(1) if m else ""


def pick_stem(paths: list[Path], wanted: str) -> Path:
    """Choose the output file whose stem label matches `wanted`."""
    w = norm(wanted)
    for p in paths:
        if norm(stem_label(p)) == w:
            return p
    for p in paths:  # tolerant fallback (e.g. "No Reverb" vs "noreverb")
        if w and w in norm(stem_label(p)):
            return p
    if len(paths) == 1:
        return paths[0]
    raise RuntimeError(
        f"Could not find stem '{wanted}' among outputs: {[p.name for p in paths]}"
    )


def find_source(track_dir: Path) -> Path:
    candidates: list[Path] = []
    for ext in INPUT_EXTENSIONS:
        candidates += sorted(track_dir.glob(f"original.{ext}"))
        candidates += sorted(track_dir.glob(f"original.{ext.upper()}"))
    # de-duplicate by inode identity (preserves lossless-first ordering and
    # collapses case-variant globs of the same file on case-insensitive macOS).
    seen, ordered = set(), []
    for c in candidates:
        try:
            st = c.stat()
            key: object = (st.st_dev, st.st_ino)
        except OSError:
            key = str(c.resolve())
        if key not in seen:
            seen.add(key)
            ordered.append(c)
    if not ordered:
        raise SystemExit(
            f"error: no source file found in {track_dir}\n"
            f"       expected one of: original.{{{','.join(INPUT_EXTENSIONS)}}}"
        )
    chosen = ordered[0]
    if len(ordered) > 1:
        log.warning(
            "multiple source files found %s -- using %s (lossless preferred)",
            [p.name for p in ordered], chosen.name,
        )
    return chosen


# --------------------------------------------------------------------------- #
# Acceleration detection
# --------------------------------------------------------------------------- #

def detect_acceleration(force_cpu: bool) -> dict:
    import torch
    import onnxruntime

    if force_cpu:
        torch.backends.mps.is_available = lambda: False  # type: ignore[assignment]
        if hasattr(torch.backends.mps, "is_built"):
            torch.backends.mps.is_built = lambda: False  # type: ignore[assignment]

    mps = bool(torch.backends.mps.is_available())
    providers = list(onnxruntime.get_available_providers())
    coreml = "CoreMLExecutionProvider" in providers

    log.info("Acceleration check:")
    log.info("  PyTorch MPS (Roformer/VR models): %s",
             "AVAILABLE" if mps else "not available")
    log.info("  CoreMLExecutionProvider (ONNX models): %s",
             "AVAILABLE" if coreml else "not available")

    if force_cpu:
        log.warning("  --cpu requested: forcing CPU execution (slow).")
    elif not mps and not coreml:
        log.warning("  No hardware acceleration detected -- falling back to CPU "
                    "(this will be slow, but the run will still complete).")
    elif not coreml:
        log.warning("  CoreMLExecutionProvider is NOT available. The Roformer/VR "
                    "pipeline still runs accelerated on MPS, so this is harmless "
                    "here, but reinstall 'audio-separator[cpu]' if you expect it.")

    return {"mps": mps, "coreml": coreml, "force_cpu": force_cpu}


# --------------------------------------------------------------------------- #
# Model catalogue / resolution
# --------------------------------------------------------------------------- #

def resolve_models(separator, roles: dict) -> dict:
    catalog = separator.list_supported_model_files()
    resolved = {}
    for key, role in roles.items():
        arch = role["arch"]
        by_file = {meta["filename"]: meta for meta in catalog.get(arch, {}).values()}

        chosen = next((fn for fn in role["preferred"] if fn in by_file), None)
        if chosen is None:
            rx = re.compile(role["fallback"], re.I)
            for fn, meta in by_file.items():
                if rx.search(fn) and (
                    role["want_target"] is None
                    or meta.get("target_stem") == role["want_target"]
                ):
                    chosen = fn
                    break
        if chosen is None:
            raise SystemExit(
                f"error: no model found for role '{role['label']}' in arch {arch}.\n"
                f"       tried: {role['preferred']} and /{role['fallback']}/"
            )

        meta = by_file[chosen]
        resolved[key] = {
            "filename": chosen,
            "meta": meta,
            "label": role["label"],
            "stem": role["stem"] or meta.get("target_stem") or "vocals",
        }
        log.info("Resolved %-32s -> %s", role["label"], chosen)
    return resolved


# --------------------------------------------------------------------------- #
# Separation
# --------------------------------------------------------------------------- #

def make_separator(models_dir: Path, tmp_dir: Path, log_level: int, single_stem):
    from audio_separator.separator import Separator
    return Separator(
        log_level=log_level,
        model_file_dir=str(models_dir),
        output_dir=str(tmp_dir),
        output_format="WAV",
        sample_rate=44100,
        normalization_threshold=0.9,
        output_single_stem=single_stem,
    )


def resolve_outputs(raw_outputs, tmp_dir: Path) -> list[Path]:
    out = []
    for name in raw_outputs:
        p = Path(name)
        for cand in (p, tmp_dir / p.name, Path.cwd() / p.name):
            if cand.exists():
                out.append(cand.resolve())
                break
        else:
            out.append((tmp_dir / p.name).resolve())
    return out


def run_model(model, input_path: Path, models_dir: Path, tmp_dir: Path,
              log_level: int, single_stem) -> Path:
    label, filename, want = model["label"], model["filename"], model["stem"]
    log.info("--> %s", label)
    log.info("    model: %s", filename)
    log.info("    input: %s", input_path.name)
    t0 = time.perf_counter()

    sep = make_separator(models_dir, tmp_dir, log_level, single_stem)
    sep.load_model(model_filename=filename)
    raw = sep.separate(str(input_path))
    outputs = resolve_outputs(raw, tmp_dir)
    chosen = pick_stem(outputs, want)

    log.info("    done in %s -> %s", fmt_duration(time.perf_counter() - t0), chosen.name)
    return chosen


def ensemble_average(paths: list[Path], out_path: Path) -> Path:
    import numpy as np
    import soundfile as sf

    log.info("--> Ensemble: averaging %d vocal estimates", len(paths))
    t0 = time.perf_counter()

    arrays, sr = [], None
    for p in paths:
        data, this_sr = sf.read(str(p), always_2d=True, dtype="float64")
        sr = sr or this_sr
        if this_sr != sr:
            raise RuntimeError(f"sample-rate mismatch: {sr} vs {this_sr} ({p.name})")
        arrays.append(data)

    channels = max(a.shape[1] for a in arrays)
    length = min(a.shape[0] for a in arrays)
    acc = np.zeros((length, channels), dtype="float64")
    for a in arrays:
        a = a[:length]
        if a.shape[1] == 1 and channels > 1:
            a = np.repeat(a, channels, axis=1)
        acc += a
    mix = acc / len(arrays)

    peak = float(np.max(np.abs(mix))) if mix.size else 0.0
    if peak > 1.0:  # guard against inter-sample clipping after averaging
        mix /= peak

    # PCM_24 (not FLOAT): audio-separator misdetects float input as 16-bit and
    # would downgrade the cleanup pass. 24-bit keeps the whole chain lossless.
    sf.write(str(out_path), mix, sr, subtype="PCM_24")
    log.info("    done in %s -> %s", fmt_duration(time.perf_counter() - t0), out_path.name)
    return out_path


def encode_final(src: Path, dst: Path) -> None:
    log.info("--> Encoding final output (44.1 kHz / 24-bit WAV)")
    t0 = time.perf_counter()
    cmd = [
        "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
        "-i", str(src),
        "-ar", "44100", "-c:a", "pcm_s24le",
        str(dst),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(f"ffmpeg failed:\n{proc.stderr.strip()}")
    log.info("    done in %s -> %s", fmt_duration(time.perf_counter() - t0), dst)


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #

def parse_args(argv=None):
    p = argparse.ArgumentParser(
        description="Extract a clean vocal stem from a track (Apple Silicon optimised).",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("track_dir", type=Path,
                   help="folder containing the source file 'original.<ext>'")
    p.add_argument("--no-ensemble", dest="ensemble", action="store_false",
                   help="use only BS-Roformer instead of the two-model ensemble")
    p.add_argument("--no-cleanup", dest="cleanup", action="store_false",
                   help="skip the VR de-echo / de-reverb cleanup pass")
    p.add_argument("--keep-tmp", action="store_true",
                   help="keep the _tmp/ working folder for debugging")
    p.add_argument("--models-dir", type=Path, default=SCRIPT_DIR / "models",
                   help="local model cache directory")
    p.add_argument("--cpu", action="store_true",
                   help="force CPU execution (disables MPS); useful for debugging")
    p.add_argument("--quiet", action="store_true",
                   help="reduce audio-separator logging to warnings")
    return p.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(name)s] %(message)s",
        datefmt="%H:%M:%S",
    )
    lib_log_level = logging.WARNING if args.quiet else logging.INFO

    track_dir: Path = args.track_dir.expanduser().resolve()
    if not track_dir.is_dir():
        raise SystemExit(f"error: not a directory: {track_dir}")

    source = find_source(track_dir)
    final_out = track_dir / OUTPUT_NAME
    tmp_dir = track_dir / TMP_DIRNAME
    models_dir: Path = args.models_dir.expanduser().resolve()
    models_dir.mkdir(parents=True, exist_ok=True)
    tmp_dir.mkdir(parents=True, exist_ok=True)

    run_t0 = time.perf_counter()
    log.info("=" * 64)
    log.info("Track folder : %s", track_dir)
    log.info("Source file  : %s", source.name)
    log.info("Output       : %s%s", final_out,
             "  (will overwrite)" if final_out.exists() else "")
    log.info("Model cache  : %s", models_dir)
    log.info("Ensemble: %s | Cleanup: %s", args.ensemble, args.cleanup)
    log.info("=" * 64)

    detect_acceleration(args.cpu)

    try:
        probe = make_separator(models_dir, tmp_dir, lib_log_level, None)
        models = resolve_models(probe, MODEL_ROLES)

        # Stage 1-2: vocal extraction
        bs_vocal = run_model(models["bs_roformer"], source, models_dir, tmp_dir,
                             lib_log_level, single_stem="Vocals")
        stage_out = bs_vocal

        if args.ensemble:
            mb_vocal = run_model(models["melband"], source, models_dir, tmp_dir,
                                 lib_log_level, single_stem="Vocals")
            stage_out = ensemble_average([bs_vocal, mb_vocal],
                                         tmp_dir / "ensemble_vocal.wav")
        else:
            log.info("--> Ensemble disabled (BS-Roformer only)")

        # Stage 3: cleanup
        if args.cleanup:
            stage_out = run_model(models["cleanup"], stage_out, models_dir, tmp_dir,
                                  lib_log_level, single_stem=None)
        else:
            log.info("--> Cleanup disabled")

        # Stage 4: final encode
        encode_final(stage_out, final_out)

    except Exception as exc:  # noqa: BLE001 -- top-level guard, never crash silently
        log.error("FAILED: %s", exc)
        log.error("Working files kept for inspection: %s", tmp_dir)
        return 1

    if not args.keep_tmp:
        shutil.rmtree(tmp_dir, ignore_errors=True)
        log.info("Removed working folder %s (use --keep-tmp to retain)", tmp_dir.name)

    log.info("=" * 64)
    log.info("SUCCESS in %s", fmt_duration(time.perf_counter() - run_t0))
    log.info("Vocal stem: %s", final_out)
    log.info("=" * 64)
    return 0


if __name__ == "__main__":
    sys.exit(main())
