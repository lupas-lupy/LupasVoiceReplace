import argparse
import os
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
MODELS_DIR = ROOT_DIR / "models"
HUB_DIR = MODELS_DIR / "hub"
TORCH_DIR = MODELS_DIR / "torch"

os.environ["HF_HUB_CACHE"] = str(HUB_DIR)
os.environ["HUGGINGFACE_HUB_CACHE"] = str(HUB_DIR)
os.environ["TRANSFORMERS_CACHE"] = str(HUB_DIR)
os.environ["TORCH_HOME"] = str(TORCH_DIR)
os.environ["HF_HUB_OFFLINE"] = "0"

from huggingface_hub import hf_hub_download, snapshot_download


def download_fast_models():
    print("[1/4] Descargando Seed-VC Ligero (22kHz)...")
    hf_hub_download(
        repo_id="Plachta/Seed-VC",
        filename="DiT_seed_v2_uvit_whisper_small_wavenet_bigvgan_pruned.pth",
        cache_dir=str(HUB_DIR),
    )
    hf_hub_download(
        repo_id="Plachta/Seed-VC",
        filename="config_dit_mel_seed_uvit_whisper_small_wavenet.yml",
        cache_dir=str(HUB_DIR),
    )

    print("[2/4] Descargando BigVGAN 22kHz...")
    snapshot_download(
        repo_id="nvidia/bigvgan_v2_22khz_80band_256x",
        cache_dir=str(HUB_DIR),
    )


def download_quality_models():
    print("[3/4] Descargando Seed-VC Alta Calidad / Canto (44.1kHz F0)...")
    hf_hub_download(
        repo_id="Plachta/Seed-VC",
        filename="DiT_seed_v2_uvit_whisper_base_f0_44k_bigvgan_pruned_ft_ema_v2.pth",
        cache_dir=str(HUB_DIR),
    )
    hf_hub_download(
        repo_id="Plachta/Seed-VC",
        filename="config_dit_mel_seed_uvit_whisper_base_f0_44k.yml",
        cache_dir=str(HUB_DIR),
    )

    print("      Descargando BigVGAN 44.1kHz...")
    snapshot_download(
        repo_id="nvidia/bigvgan_v2_44khz_128band_512x",
        cache_dir=str(HUB_DIR),
    )

    print("      Descargando extractor F0 RMVPE...")
    hf_hub_download(
        repo_id="lj1995/VoiceConversionWebUI",
        filename="rmvpe.pt",
        cache_dir=str(HUB_DIR),
    )


def download_shared_models():
    print("[4/4] Descargando Whisper-small y CAMPPlus compartidos...")
    snapshot_download(
        repo_id="openai/whisper-small",
        cache_dir=str(HUB_DIR),
        ignore_patterns=["*.msgpack", "*.h5", "*.ot"],
    )
    hf_hub_download(
        repo_id="funasr/campplus",
        filename="campplus_cn_common.bin",
        cache_dir=str(HUB_DIR),
    )


def download_demucs_model():
    print("[+] Descargando Demucs (htdemucs) para separacion opcional de voz/musica...")
    try:
        from demucs.pretrained import get_model
        get_model("htdemucs")
        print("    Demucs (htdemucs) descargado en models/torch.")
    except Exception as exc:
        print(f"    [AVISO] No se pudo descargar Demucs: {exc}")


def main():
    parser = argparse.ArgumentParser(description="Descarga modelos offline para Lupa's Voice Replace")
    parser.add_argument("--with-demucs", action="store_true", help="Descargar también el modelo Demucs (htdemucs)")
    parser.add_argument("--only-fast", action="store_true", help="Descargar solo el modelo ligero")
    args = parser.parse_args()

    HUB_DIR.mkdir(parents=True, exist_ok=True)
    TORCH_DIR.mkdir(parents=True, exist_ok=True)

    download_shared_models()
    download_fast_models()
    if not args.only_fast:
        download_quality_models()
    if args.with_demucs:
        download_demucs_model()

    print("\nTodos los modelos han sido descargados en:", MODELS_DIR)


if __name__ == "__main__":
    main()
