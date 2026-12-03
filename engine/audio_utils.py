import os
import subprocess
import tempfile
import wave
from pathlib import Path
import numpy as np
import soundfile as sf


def get_project_root() -> Path:
    return Path(__file__).resolve().parent.parent


def get_ffmpeg_path() -> str:
    root = get_project_root()
    candidates = [
        root / "backends" / "ffmpeg" / "ffmpeg.exe",
        root / "backends" / "ffmpeg" / "bin" / "ffmpeg.exe",
    ]
    for candidate in candidates:
        if candidate.exists():
            return str(candidate)
    return "ffmpeg"


def convert_to_wav(input_path: str, output_path: str, sample_rate: int = 44100, channels: int = 1) -> str:
    ffmpeg = get_ffmpeg_path()
    cmd = [
        ffmpeg,
        "-y",
        "-i", str(input_path),
        "-ar", str(sample_rate),
        "-ac", str(channels),
        "-c:a", "pcm_s16le",
        str(output_path),
    ]
    proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    if proc.returncode != 0:
        raise RuntimeError(f"FFmpeg error convirtiendo audio: {proc.stderr[-400:]}")
    return str(output_path)


def save_wav(audio_np: np.ndarray, sample_rate: int, output_path: str) -> str:
    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
    audio = np.asarray(audio_np, dtype=np.float32)
    if audio.ndim > 1:
        audio = np.squeeze(audio)
    peak = np.max(np.abs(audio)) if audio.size > 0 else 0.0
    if peak > 0.99:
        audio = audio * (0.98 / peak)
    sf.write(str(output_path), audio, sample_rate, subtype="PCM_16")
    return str(output_path)


def get_audio_duration(file_path: str) -> float:
    try:
        info = sf.info(str(file_path))
        return float(info.duration)
    except Exception:
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
            tmp_path = tmp.name
        try:
            convert_to_wav(file_path, tmp_path, sample_rate=22050, channels=1)
            with wave.open(tmp_path, "rb") as wf:
                frames = wf.getnframes()
                rate = wf.getframerate()
                return float(frames / max(rate, 1))
        finally:
            if os.path.exists(tmp_path):
                os.remove(tmp_path)


def mix_vocals_and_instrumental(
    vocals_wav: str,
    instrumental_wav: str,
    output_wav: str,
    vocals_gain: float = 1.0,
    inst_gain: float = 0.92,
) -> str:
    v_audio, v_sr = sf.read(vocals_wav, dtype="float32")
    i_audio, i_sr = sf.read(instrumental_wav, dtype="float32")

    if v_audio.ndim == 1:
        v_audio = np.stack([v_audio, v_audio], axis=-1)
    if i_audio.ndim == 1:
        i_audio = np.stack([i_audio, i_audio], axis=-1)

    if v_sr != i_sr:
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
            tmp_path = tmp.name
        try:
            convert_to_wav(vocals_wav, tmp_path, sample_rate=i_sr, channels=2)
            v_audio, v_sr = sf.read(tmp_path, dtype="float32")
        finally:
            if os.path.exists(tmp_path):
                os.remove(tmp_path)

    max_len = max(len(v_audio), len(i_audio))
    if len(v_audio) < max_len:
        v_audio = np.pad(v_audio, ((0, max_len - len(v_audio)), (0, 0)))
    if len(i_audio) < max_len:
        i_audio = np.pad(i_audio, ((0, max_len - len(i_audio)), (0, 0)))

    mixed = v_audio * vocals_gain + i_audio * inst_gain
    peak = np.max(np.abs(mixed)) if mixed.size > 0 else 0.0
    if peak > 0.98:
        mixed = mixed * (0.96 / peak)

    sf.write(str(output_wav), mixed, i_sr, subtype="PCM_16")
    return str(output_wav)
