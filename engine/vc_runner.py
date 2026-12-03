import contextlib
import os
import sys
import tempfile
import threading
import time
from pathlib import Path
from typing import Callable, Dict, Optional

ROOT_DIR = Path(__file__).resolve().parent.parent
SEED_VC_DIR = ROOT_DIR / "engine" / "seed_vc"
MODELS_DIR = ROOT_DIR / "models"
HUB_DIR = MODELS_DIR / "hub"
TORCH_DIR = MODELS_DIR / "torch"

# Force 100% offline local model resolution before importing HF/Transformers
os.environ["HF_HUB_CACHE"] = str(HUB_DIR)
os.environ["HUGGINGFACE_HUB_CACHE"] = str(HUB_DIR)
os.environ["TRANSFORMERS_CACHE"] = str(HUB_DIR)
os.environ["TORCH_HOME"] = str(TORCH_DIR)
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

if str(SEED_VC_DIR) not in sys.path:
    sys.path.insert(0, str(SEED_VC_DIR))
if str(ROOT_DIR / "engine") not in sys.path:
    sys.path.insert(0, str(ROOT_DIR / "engine"))

import librosa
import numpy as np
import soundfile as sf
import torch
import torchaudio
import yaml
from huggingface_hub import hf_hub_download
from transformers import AutoFeatureExtractor, WhisperModel

from audio_utils import convert_to_wav, mix_vocals_and_instrumental, save_wav
from modules.audio import mel_spectrogram
from modules.bigvgan import bigvgan
from modules.campplus.DTDNN import CAMPPlus
from modules.commons import build_model, load_checkpoint, recursive_munch
from modules.rmvpe import RMVPE


MODEL_SPECS = {
    "fast": {
        "label": "Ligero / Rápido (22kHz)",
        "repo_id": "Plachta/Seed-VC",
        "checkpoint": "DiT_seed_v2_uvit_whisper_small_wavenet_bigvgan_pruned.pth",
        "config": "config_dit_mel_seed_uvit_whisper_small_wavenet.yml",
        "vocoder": "nvidia/bigvgan_v2_22khz_80band_256x",
        "supports_f0": False,
    },
    "quality": {
        "label": "Alta Calidad / Canto (44.1kHz F0)",
        "repo_id": "Plachta/Seed-VC",
        "checkpoint": "DiT_seed_v2_uvit_whisper_base_f0_44k_bigvgan_pruned_ft_ema_v2.pth",
        "config": "config_dit_mel_seed_uvit_whisper_base_f0_44k.yml",
        "vocoder": "nvidia/bigvgan_v2_44khz_128band_512x",
        "supports_f0": True,
    },
}


class ConversionCancelled(Exception):
    pass


def _resolve_hf_file(repo_id: str, filename: str) -> str:
    return hf_hub_download(
        repo_id=repo_id,
        filename=filename,
        cache_dir=str(HUB_DIR),
        local_files_only=True,
    )


def _check_hf_file_exists(repo_id: str, filename: str) -> bool:
    try:
        _resolve_hf_file(repo_id, filename)
        return True
    except Exception:
        return False


def check_models_availability() -> Dict[str, bool]:
    whisper_ok = _check_hf_file_exists("openai/whisper-small", "config.json")
    campplus_ok = _check_hf_file_exists("funasr/campplus", "campplus_cn_common.bin")

    fast_ok = (
        whisper_ok
        and campplus_ok
        and _check_hf_file_exists(MODEL_SPECS["fast"]["repo_id"], MODEL_SPECS["fast"]["checkpoint"])
        and _check_hf_file_exists(MODEL_SPECS["fast"]["repo_id"], MODEL_SPECS["fast"]["config"])
        and _check_hf_file_exists(MODEL_SPECS["fast"]["vocoder"], "config.json")
    )
    quality_ok = (
        whisper_ok
        and campplus_ok
        and _check_hf_file_exists(MODEL_SPECS["quality"]["repo_id"], MODEL_SPECS["quality"]["checkpoint"])
        and _check_hf_file_exists(MODEL_SPECS["quality"]["repo_id"], MODEL_SPECS["quality"]["config"])
        and _check_hf_file_exists(MODEL_SPECS["quality"]["vocoder"], "config.json")
        and _check_hf_file_exists("lj1995/VoiceConversionWebUI", "rmvpe.pt")
    )
    demucs_ok = (HUB_DIR / "models--adefossez--HTDemucs").exists() or (
        any((TORCH_DIR / "hub" / "checkpoints").glob("*.th")) if (TORCH_DIR / "hub" / "checkpoints").exists() else False
    )
    return {
        "fast": fast_ok,
        "quality": quality_ok,
        "demucs": demucs_ok,
    }


def resolve_torch_device(preferred_backend: str = "auto"):
    backend = (preferred_backend or "auto").lower()
    if backend in ("nvidia", "cuda") or (backend == "auto" and torch.cuda.is_available()):
        if torch.cuda.is_available():
            return torch.device("cuda"), "nvidia", torch.cuda.get_device_name(0)
    if backend == "directml" or backend == "auto":
        try:
            import torch_directml  # type: ignore
            if torch_directml.is_available():
                return torch_directml.device(), "directml", torch_directml.device_name(0)
        except Exception:
            pass
    return torch.device("cpu"), "cpu", "CPU"


def _adjust_f0_semitones(f0_sequence: torch.Tensor, n_semitones: int) -> torch.Tensor:
    factor = 2 ** (n_semitones / 12.0)
    return f0_sequence * factor


def _crossfade(chunk1: np.ndarray, chunk2: np.ndarray, overlap: int) -> np.ndarray:
    fade_out = np.cos(np.linspace(0, np.pi / 2, overlap)) ** 2
    fade_in = np.cos(np.linspace(np.pi / 2, 0, overlap)) ** 2
    if len(chunk2) < overlap:
        chunk2[:overlap] = chunk2[:overlap] * fade_in[: len(chunk2)] + (chunk1[-overlap:] * fade_out)[: len(chunk2)]
    else:
        chunk2[:overlap] = chunk2[:overlap] * fade_in + chunk1[-overlap:] * fade_out
    return chunk2


class SeedVCEngine:
    def __init__(self, backend: str = "auto"):
        self.device, self.active_backend, self.device_name = resolve_torch_device(backend)
        self.is_cuda = self.active_backend == "nvidia"
        self.is_directml = self.active_backend == "directml"
        self._lock = threading.Lock()
        self._loaded_model_key: Optional[str] = None
        self._cache: Dict[str, object] = {}
        self._cpu_fallback_engine: Optional["SeedVCEngine"] = None

    def _load_shared(self):
        if "whisper" not in self._cache:
            whisper_dtype = torch.float16 if self.is_cuda else torch.float32
            whisper_model = WhisperModel.from_pretrained(
                "openai/whisper-small",
                cache_dir=str(HUB_DIR),
                local_files_only=True,
                torch_dtype=whisper_dtype,
            ).to(self.device)
            del whisper_model.decoder
            whisper_fe = AutoFeatureExtractor.from_pretrained(
                "openai/whisper-small",
                cache_dir=str(HUB_DIR),
                local_files_only=True,
            )
            self._cache["whisper"] = (whisper_model, whisper_fe)

        if "campplus" not in self._cache:
            campplus_ckpt = _resolve_hf_file("funasr/campplus", "campplus_cn_common.bin")
            campplus = CAMPPlus(feat_dim=80, embedding_size=192)
            campplus.load_state_dict(torch.load(campplus_ckpt, map_location="cpu"))
            campplus.eval()
            campplus.to(self.device)
            self._cache["campplus"] = campplus

    def _load_vc_model(self, model_key: str):
        if model_key not in MODEL_SPECS:
            raise ValueError(f"Modelo desconocido: {model_key}")
        if self._loaded_model_key == model_key and "dit" in self._cache:
            return

        self._load_shared()
        spec = MODEL_SPECS[model_key]
        ckpt_path = _resolve_hf_file(spec["repo_id"], spec["checkpoint"])
        cfg_path = _resolve_hf_file(spec["repo_id"], spec["config"])

        with open(cfg_path, "r", encoding="utf-8") as fh:
            config = yaml.safe_load(fh)

        model_params = recursive_munch(config["model_params"])
        model_params.dit_type = "DiT"
        dit_model = build_model(model_params, stage="DiT")
        dit_model, _, _, _ = load_checkpoint(
            dit_model,
            None,
            ckpt_path,
            load_only_params=True,
            ignore_modules=[],
            is_distributed=False,
        )
        for key in dit_model:
            dit_model[key].eval()
            if self.is_directml and key == "length_regulator":
                dit_model[key].to("cpu")
            else:
                dit_model[key].to(self.device)
        dit_model.cfm.estimator.setup_caches(max_batch_size=1, max_seq_length=8192)

        vocoder_name = model_params.vocoder.name
        vocoder = bigvgan.BigVGAN.from_pretrained(
            vocoder_name,
            cache_dir=str(HUB_DIR),
            local_files_only=True,
            use_cuda_kernel=False,
        )
        vocoder.remove_weight_norm()
        vocoder = vocoder.eval().to("cpu" if self.is_directml else self.device)

        sr = int(config["preprocess_params"]["sr"])
        spect_params = config["preprocess_params"]["spect_params"]
        hop_length = int(spect_params["hop_length"])
        mel_fn_args = {
            "n_fft": int(spect_params["n_fft"]),
            "win_size": int(spect_params["win_length"]),
            "hop_size": hop_length,
            "num_mels": int(spect_params["n_mels"]),
            "sampling_rate": sr,
            "fmin": spect_params.get("fmin", 0),
            "fmax": None if spect_params.get("fmax", "None") == "None" else 8000,
            "center": False,
        }

        def to_mel(x: torch.Tensor) -> torch.Tensor:
            # torch.stft with complex tensors can fail on DirectML; run STFT on CPU safely
            if self.is_directml:
                return mel_spectrogram(x.cpu(), **mel_fn_args).to(self.device)
            return mel_spectrogram(x, **mel_fn_args)

        f0_extractor = None
        if spec["supports_f0"]:
            rmvpe_path = _resolve_hf_file("lj1995/VoiceConversionWebUI", "rmvpe.pt")
            rmvpe_dev = torch.device("cpu") if self.is_directml else self.device
            f0_extractor = RMVPE(rmvpe_path, is_half=False, device=rmvpe_dev)

        self._cache["dit"] = dit_model
        self._cache["vocoder"] = vocoder
        self._cache["sr"] = sr
        self._cache["hop_length"] = hop_length
        self._cache["to_mel"] = to_mel
        self._cache["f0_extractor"] = f0_extractor
        self._cache["supports_f0"] = spec["supports_f0"]
        self._loaded_model_key = model_key

    def _semantic_fn(self, waves_16k: torch.Tensor) -> torch.Tensor:
        whisper_model, whisper_fe = self._cache["whisper"]
        ori_inputs = whisper_fe(
            [waves_16k.squeeze(0).cpu().numpy()],
            return_tensors="pt",
            return_attention_mask=True,
        )
        ori_input_features = whisper_model._mask_input_features(
            ori_inputs.input_features,
            attention_mask=ori_inputs.attention_mask,
        ).to(self.device)
        with torch.no_grad():
            ori_outputs = whisper_model.encoder(
                ori_input_features.to(whisper_model.encoder.dtype),
                head_mask=None,
                output_attentions=False,
                output_hidden_states=False,
                return_dict=True,
            )
        s_ori = ori_outputs.last_hidden_state.to(torch.float32)
        return s_ori[:, : waves_16k.size(-1) // 320 + 1]

    def _separate_vocals_demucs(self, source_wav: str, work_dir: str):
        from demucs.apply import apply_model
        from demucs.pretrained import get_model

        model = get_model("htdemucs")
        sep_device = torch.device("cuda") if self.is_cuda else torch.device("cpu")
        model.to(sep_device)
        model.eval()

        audio, sr = sf.read(source_wav, dtype="float32")
        if audio.ndim == 1:
            audio = np.stack([audio, audio], axis=-1)
        wav_tensor = torch.from_numpy(audio.T).unsqueeze(0)
        if sr != model.samplerate:
            wav_tensor = torchaudio.functional.resample(wav_tensor, sr, model.samplerate)
        wav_tensor = wav_tensor.to(sep_device)

        with torch.no_grad():
            sources = apply_model(model, wav_tensor, shifts=1, split=True, overlap=0.25, progress=False)[0]

        names = model.sources
        vocals_idx = names.index("vocals")
        vocals = sources[vocals_idx].cpu().numpy().T
        instrumental = sum(sources[i] for i in range(len(names)) if i != vocals_idx).cpu().numpy().T

        vocals_path = os.path.join(work_dir, "sep_vocals.wav")
        inst_path = os.path.join(work_dir, "sep_instrumental.wav")
        sf.write(vocals_path, vocals, model.samplerate, subtype="PCM_16")
        sf.write(inst_path, instrumental, model.samplerate, subtype="PCM_16")
        return vocals_path, inst_path

    def _solve_euler_streaming(
        self,
        cfm,
        z: torch.Tensor,
        x_lens: torch.Tensor,
        prompt: torch.Tensor,
        mu: torch.Tensor,
        style: torch.Tensor,
        t_span: torch.Tensor,
        inference_cfg_rate: float = 0.7,
        split_cfg_batch: bool = False,
        step_cb: Optional[Callable[[int, int], None]] = None,
    ) -> torch.Tensor:
        x = z
        t = t_span[0]
        prompt_len = prompt.size(-1)
        prompt_x = torch.zeros_like(x)
        prompt_x[..., :prompt_len] = prompt[..., :prompt_len]
        x[..., :prompt_len] = 0
        if getattr(cfm, "zero_prompt_speech_token", False):
            mu[..., :prompt_len] = 0

        total_steps = len(t_span) - 1
        zeros_prompt = torch.zeros_like(prompt_x) if inference_cfg_rate > 0 else None
        zeros_style = torch.zeros_like(style) if inference_cfg_rate > 0 else None
        zeros_mu = torch.zeros_like(mu) if inference_cfg_rate > 0 else None

        for step in range(1, len(t_span)):
            dt = t_span[step] - t_span[step - 1]
            if inference_cfg_rate > 0:
                if split_cfg_batch:
                    dphi_dt = cfm.estimator(x, prompt_x, x_lens, t.unsqueeze(0), style, mu)
                    cfg_dphi_dt = cfm.estimator(x, zeros_prompt, x_lens, t.unsqueeze(0), zeros_style, zeros_mu)
                else:
                    stacked_prompt_x = torch.cat([prompt_x, zeros_prompt], dim=0)
                    stacked_style = torch.cat([style, zeros_style], dim=0)
                    stacked_mu = torch.cat([mu, zeros_mu], dim=0)
                    stacked_x = torch.cat([x, x], dim=0)
                    stacked_t = torch.cat([t.unsqueeze(0), t.unsqueeze(0)], dim=0)
                    stacked_dphi_dt = cfm.estimator(
                        stacked_x, stacked_prompt_x, x_lens, stacked_t, stacked_style, stacked_mu
                    )
                    dphi_dt, cfg_dphi_dt = stacked_dphi_dt.chunk(2, dim=0)
                dphi_dt = (1.0 + inference_cfg_rate) * dphi_dt - inference_cfg_rate * cfg_dphi_dt
            else:
                dphi_dt = cfm.estimator(x, prompt_x, x_lens, t.unsqueeze(0), style, mu)

            x = x + dt * dphi_dt
            t = t + dt
            x[:, :, :prompt_len] = 0
            if step_cb:
                step_cb(step, total_steps)

        return x

    @torch.no_grad()
    def convert(
        self,
        source_path: str,
        target_voice_path: str,
        output_path: str,
        model_key: str = "quality",
        mode: str = "speech",
        diffusion_steps: int = 20,
        semi_tone_shift: int = 0,
        separate_vocals: bool = False,
        progress_cb: Optional[Callable[[int, str], None]] = None,
        cancel_event: Optional[threading.Event] = None,
        log_cb: Optional[Callable[[str], None]] = None,
    ) -> str:
        def log(msg: str):
            if log_cb:
                log_cb(msg)

        def report(pct: int, stage: str):
            if cancel_event and cancel_event.is_set():
                raise ConversionCancelled("Conversión cancelada por el usuario.")
            if progress_cb:
                progress_cb(pct, stage)

        diffusion_steps = max(10, min(40, int(diffusion_steps)))
        semi_tone_shift = max(-12, min(12, int(semi_tone_shift)))
        is_singing = (mode == "singing")

        if self.is_directml and model_key == "quality":
            log("AVISO: El modelo Alta Calidad (44.1kHz) supera la estabilidad/VRAM de DirectML; cambiando automáticamente a CPU para esta conversión.")
            if self._cpu_fallback_engine is None:
                self._cpu_fallback_engine = SeedVCEngine(backend="cpu")
            return self._cpu_fallback_engine.convert(
                source_path=source_path,
                target_voice_path=target_voice_path,
                output_path=output_path,
                model_key=model_key,
                mode=mode,
                diffusion_steps=diffusion_steps,
                semi_tone_shift=semi_tone_shift,
                separate_vocals=separate_vocals,
                progress_cb=progress_cb,
                cancel_event=cancel_event,
                log_cb=log_cb,
            )

        with self._lock:
            log(f"Motor: {self.active_backend.upper()} ({self.device_name}) | Modelo: {model_key} | Modo: {mode}")
            report(5, "Cargando modelo de IA en local...")
            log("Cargando pesos del modelo desde models/ (offline)...")
            self._load_vc_model(model_key)

            dit_model = self._cache["dit"]
            vocoder_fn = self._cache["vocoder"]
            campplus_model = self._cache["campplus"]
            to_mel = self._cache["to_mel"]
            sr = self._cache["sr"]
            hop_length = self._cache["hop_length"]
            supports_f0 = self._cache["supports_f0"]
            f0_extractor = self._cache["f0_extractor"]

            with tempfile.TemporaryDirectory() as tmpdir:
                src_wav = os.path.join(tmpdir, "source.wav")
                ref_wav = os.path.join(tmpdir, "reference.wav")
                convert_to_wav(source_path, src_wav, sample_rate=sr, channels=1)
                convert_to_wav(target_voice_path, ref_wav, sample_rate=sr, channels=1)

                instrumental_path = None
                if separate_vocals:
                    report(15, "Separando voz y música (Demucs)...")
                    full_src = os.path.join(tmpdir, "source_full.wav")
                    convert_to_wav(source_path, full_src, sample_rate=44100, channels=2)
                    vocals_sep, instrumental_path = self._separate_vocals_demucs(full_src, tmpdir)
                    convert_to_wav(vocals_sep, src_wav, sample_rate=sr, channels=1)

                report(28, "Analizando audio de entrada y voz objetivo...")
                source_audio, _ = librosa.load(src_wav, sr=sr)
                ref_audio, _ = librosa.load(ref_wav, sr=sr)

                if not supports_f0 and semi_tone_shift != 0:
                    source_audio = librosa.effects.pitch_shift(source_audio, sr=sr, n_steps=float(semi_tone_shift))

                max_ref_sec = (8 if model_key == "quality" else 10) if self.is_directml else 25
                source_tensor = torch.tensor(source_audio).unsqueeze(0).float().to(self.device)
                ref_tensor = torch.tensor(ref_audio[: sr * max_ref_sec]).unsqueeze(0).float().to(self.device)
                log(f"Audio cargado: origen={len(source_audio)/sr:.1f}s, referencia={min(len(ref_audio)/sr, max_ref_sec):.1f}s @ {sr}Hz")

                # Resample to 16k on CPU for stability across backends
                src_16k = torchaudio.functional.resample(source_tensor.cpu(), sr, 16000).to(self.device)
                if src_16k.size(-1) <= 16000 * 30:
                    s_alt = self._semantic_fn(src_16k)
                else:
                    overlapping_time = 5
                    s_alt_list = []
                    buffer = None
                    traversed_time = 0
                    while traversed_time < src_16k.size(-1):
                        if cancel_event and cancel_event.is_set():
                            raise ConversionCancelled("Conversión cancelada.")
                        if buffer is None:
                            chunk = src_16k[:, traversed_time : traversed_time + 16000 * 30]
                        else:
                            chunk = torch.cat(
                                [buffer, src_16k[:, traversed_time : traversed_time + 16000 * (30 - overlapping_time)]],
                                dim=-1,
                            )
                        s_chunk = self._semantic_fn(chunk)
                        if traversed_time == 0:
                            s_alt_list.append(s_chunk)
                        else:
                            s_alt_list.append(s_chunk[:, 50 * overlapping_time :])
                        buffer = chunk[:, -16000 * overlapping_time :]
                        traversed_time += 30 * 16000 if traversed_time == 0 else chunk.size(-1) - 16000 * overlapping_time
                    s_alt = torch.cat(s_alt_list, dim=1)

                ref_16k = torchaudio.functional.resample(ref_tensor.cpu(), sr, 16000).to(self.device)
                s_ori = self._semantic_fn(ref_16k)

                mel = to_mel(source_tensor)
                mel2 = to_mel(ref_tensor)

                target_lengths = torch.LongTensor([int(mel.size(2))]).to(self.device)
                target2_lengths = torch.LongTensor([int(mel2.size(2))]).to(self.device)

                feat2 = torchaudio.compliance.kaldi.fbank(
                    ref_16k.cpu(),
                    num_mel_bins=80,
                    dither=0,
                    sample_frequency=16000,
                ).to(self.device)
                feat2 = feat2 - feat2.mean(dim=0, keepdim=True)
                style2 = campplus_model(feat2.unsqueeze(0))

                if supports_f0:
                    report(42, "Extrayendo melodía y tono (F0)...")
                    f0_ori_np = f0_extractor.infer_from_audio(ref_16k[0].cpu(), thred=0.03)
                    f0_alt_np = f0_extractor.infer_from_audio(src_16k[0].cpu(), thred=0.03)

                    # Compute F0 log/median/semitone shift on CPU for full DirectML/CPU compatibility
                    f0_ori_cpu = torch.from_numpy(f0_ori_np).float()[None]
                    f0_alt_cpu = torch.from_numpy(f0_alt_np).float()[None]

                    voiced_f0_ori = f0_ori_cpu[f0_ori_cpu > 1]
                    voiced_f0_alt = f0_alt_cpu[f0_alt_cpu > 1]

                    log_f0_alt = torch.log(f0_alt_cpu + 1e-5)
                    shifted_log_f0_alt = log_f0_alt.clone()

                    if not is_singing and voiced_f0_ori.numel() > 0 and voiced_f0_alt.numel() > 0:
                        median_ori = torch.median(torch.log(voiced_f0_ori + 1e-5))
                        median_alt = torch.median(torch.log(voiced_f0_alt + 1e-5))
                        shifted_log_f0_alt[f0_alt_cpu > 1] = log_f0_alt[f0_alt_cpu > 1] - median_alt + median_ori

                    shifted_f0_cpu = torch.exp(shifted_log_f0_alt)
                    if semi_tone_shift != 0:
                        shifted_f0_cpu[f0_alt_cpu > 1] = _adjust_f0_semitones(
                            shifted_f0_cpu[f0_alt_cpu > 1], semi_tone_shift
                        )

                    f0_ori = f0_ori_cpu.to(self.device)
                    shifted_f0_alt = shifted_f0_cpu.to(self.device)
                else:
                    f0_ori = None
                    shifted_f0_alt = None

                report(52, f"Ejecutando difusión ({diffusion_steps} pasos)...")
                lr_dev = torch.device("cpu") if self.is_directml else self.device
                cond, _, _, _, _ = dit_model.length_regulator(
                    s_alt.to(lr_dev),
                    ylens=target_lengths.to(lr_dev),
                    n_quantizers=3,
                    f0=shifted_f0_alt.to(lr_dev) if shifted_f0_alt is not None else None,
                )
                prompt_condition, _, _, _, _ = dit_model.length_regulator(
                    s_ori.to(lr_dev),
                    ylens=target2_lengths.to(lr_dev),
                    n_quantizers=3,
                    f0=f0_ori.to(lr_dev) if f0_ori is not None else None,
                )
                cond = cond.to(self.device)
                prompt_condition = prompt_condition.to(self.device)

                window_sec = (12 if model_key == "quality" else 16) if self.is_directml else 30
                max_context_window = (sr // hop_length) * window_sec
                overlap_frame_len = 16
                overlap_wave_len = overlap_frame_len * hop_length
                max_source_window = max(64, max_context_window - mel2.size(2))

                processed_frames = 0
                generated_wave_chunks = []
                previous_chunk = None
                total_frames = max(1, cond.size(1))
                chunk_idx = 0

                autocast_ctx = (
                    torch.autocast(device_type="cuda", dtype=torch.float16)
                    if self.is_cuda
                    else contextlib.nullcontext()
                )

                while processed_frames < cond.size(1):
                    chunk_idx += 1
                    base_pct = 55 + int(35 * min(1.0, processed_frames / total_frames))
                    report(base_pct, f"Fragmento {chunk_idx} · Sintetizando voz ({diffusion_steps} pasos)...")
                    log(f"Procesando fragmento {chunk_idx} ({processed_frames}/{total_frames} frames)...")

                    chunk_cond = cond[:, processed_frames : processed_frames + max_source_window]
                    is_last_chunk = processed_frames + max_source_window >= cond.size(1)
                    cat_condition = torch.cat([prompt_condition, chunk_cond], dim=1)

                    def on_diff_step(step_i: int, total_s: int):
                        frac = (processed_frames + (step_i / total_s) * chunk_cond.size(1)) / total_frames
                        pct = 55 + int(35 * min(1.0, frac))
                        report(pct, f"Fragmento {chunk_idx} · Difusión paso {step_i}/{total_s}")
                        if step_i == 1 or step_i == total_s or step_i % 5 == 0:
                            log(f"  Fragmento {chunk_idx}: difusión {step_i}/{total_s}")

                    try:
                        with autocast_ctx:
                            cfm = dit_model.cfm
                            z = torch.randn(
                                [cat_condition.size(0), cfm.in_channels, cat_condition.size(1)],
                                device=self.device,
                            )
                            t_span = torch.linspace(0, 1, diffusion_steps + 1, device=self.device)
                            vc_target = self._solve_euler_streaming(
                                cfm,
                                z,
                                torch.LongTensor([cat_condition.size(1)]).to(self.device),
                                mel2,
                                cat_condition,
                                style2,
                                t_span,
                                inference_cfg_rate=0.7,
                                split_cfg_batch=self.is_directml,
                                step_cb=on_diff_step,
                            )
                            vc_target = vc_target[:, :, mel2.size(-1) :]
                    except RuntimeError as exc:
                        if self.is_directml:
                            msg = (
                                f"DirectML sin suficiente VRAM o error en difusión ({exc}). "
                                "Prueba cambiar el motor a CPU en Configuración IA o usar el modelo Ligero."
                            )
                            log(f"ERROR: {msg}")
                            raise RuntimeError(msg) from exc
                        raise

                    voc_input = vc_target.float().cpu() if self.is_directml else vc_target.float()
                    vc_wave = vocoder_fn(voc_input).squeeze()
                    if vc_wave.ndim == 1:
                        vc_wave = vc_wave[None, :]

                    if processed_frames == 0:
                        if is_last_chunk:
                            generated_wave_chunks.append(vc_wave[0].cpu().numpy())
                            break
                        generated_wave_chunks.append(vc_wave[0, :-overlap_wave_len].cpu().numpy())
                        previous_chunk = vc_wave[0, -overlap_wave_len:]
                        processed_frames += vc_target.size(2) - overlap_frame_len
                    elif is_last_chunk:
                        output_wave = _crossfade(
                            previous_chunk.cpu().numpy(),
                            vc_wave[0].cpu().numpy(),
                            overlap_wave_len,
                        )
                        generated_wave_chunks.append(output_wave)
                        break
                    else:
                        output_wave = _crossfade(
                            previous_chunk.cpu().numpy(),
                            vc_wave[0, :-overlap_wave_len].cpu().numpy(),
                            overlap_wave_len,
                        )
                        generated_wave_chunks.append(output_wave)
                        previous_chunk = vc_wave[0, -overlap_wave_len:]
                        processed_frames += vc_target.size(2) - overlap_frame_len

                report(94, "Guardando audio final...")
                final_wave = np.concatenate(generated_wave_chunks)

                if instrumental_path is not None:
                    vocals_out = os.path.join(tmpdir, "vc_vocals.wav")
                    save_wav(final_wave, sr, vocals_out)
                    mix_vocals_and_instrumental(vocals_out, instrumental_path, output_path)
                else:
                    save_wav(final_wave, sr, output_path)

                report(100, "Conversión completada")
                return output_path
