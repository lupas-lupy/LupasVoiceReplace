import argparse
import datetime
import os
import sys
import threading
import traceback
import uuid
from pathlib import Path
from typing import Dict, Optional

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
import uvicorn

ENGINE_DIR = Path(__file__).resolve().parent
if str(ENGINE_DIR) not in sys.path:
    sys.path.insert(0, str(ENGINE_DIR))

from vc_runner import ConversionCancelled, SeedVCEngine, check_models_availability

app = FastAPI(title="Lupa's Voice Replace Engine", version="1.0.0")

engine_instance: Optional[SeedVCEngine] = None
jobs: Dict[str, dict] = {}
jobs_lock = threading.Lock()


class ConvertRequest(BaseModel):
    source_path: str
    target_voice_path: str
    output_path: str
    model_key: str = Field(default="quality", pattern="^(fast|quality)$")
    mode: str = Field(default="speech", pattern="^(speech|singing)$")
    diffusion_steps: int = Field(default=20, ge=10, le=40)
    semi_tone_shift: int = Field(default=0, ge=-12, le=12)
    separate_vocals: bool = False


@app.get("/health")
def health():
    return {"ok": True}


@app.get("/status")
def status():
    if engine_instance is None:
        raise HTTPException(status_code=503, detail="Motor no inicializado")
    return {
        "ok": True,
        "backend": engine_instance.active_backend,
        "device_name": engine_instance.device_name,
        "models": check_models_availability(),
    }


@app.post("/convert")
def start_convert(req: ConvertRequest):
    if engine_instance is None:
        raise HTTPException(status_code=503, detail="Motor no inicializado")
    if not os.path.exists(req.source_path):
        raise HTTPException(status_code=400, detail="El archivo de audio de entrada no existe.")
    if not os.path.exists(req.target_voice_path):
        raise HTTPException(status_code=400, detail="La voz de referencia seleccionada no existe.")

    job_id = uuid.uuid4().hex[:12]
    cancel_event = threading.Event()

    with jobs_lock:
        jobs[job_id] = {
            "job_id": job_id,
            "status": "queued",
            "progress": 0,
            "stage": "En cola...",
            "output_path": req.output_path,
            "error": None,
            "logs": [],
            "cancel_event": cancel_event,
        }

    def append_log(msg: str):
        ts = datetime.datetime.now().strftime("%H:%M:%S")
        line = f"[{ts}] {msg}"
        with jobs_lock:
            if job_id in jobs:
                jobs[job_id]["logs"].append(line)
                if len(jobs[job_id]["logs"]) > 200:
                    jobs[job_id]["logs"] = jobs[job_id]["logs"][-200:]

    def worker():
        def on_progress(pct: int, stage: str):
            with jobs_lock:
                if job_id in jobs:
                    jobs[job_id]["status"] = "running"
                    jobs[job_id]["progress"] = pct
                    jobs[job_id]["stage"] = stage

        try:
            append_log("Iniciando trabajo de conversión...")
            engine_instance.convert(
                source_path=req.source_path,
                target_voice_path=req.target_voice_path,
                output_path=req.output_path,
                model_key=req.model_key,
                mode=req.mode,
                diffusion_steps=req.diffusion_steps,
                semi_tone_shift=req.semi_tone_shift,
                separate_vocals=req.separate_vocals,
                progress_cb=on_progress,
                cancel_event=cancel_event,
                log_cb=append_log,
            )
            append_log("Conversión finalizada correctamente.")
            with jobs_lock:
                jobs[job_id]["status"] = "done"
                jobs[job_id]["progress"] = 100
                jobs[job_id]["stage"] = "Completado"
        except ConversionCancelled as exc:
            append_log(f"Cancelado: {exc}")
            with jobs_lock:
                jobs[job_id]["status"] = "cancelled"
                jobs[job_id]["stage"] = str(exc)
        except Exception as exc:
            append_log(f"ERROR: {exc}")
            append_log(traceback.format_exc().strip())
            with jobs_lock:
                jobs[job_id]["status"] = "error"
                jobs[job_id]["error"] = str(exc)
                jobs[job_id]["stage"] = "Error en la conversión"

    thread = threading.Thread(target=worker, daemon=True)
    thread.start()
    return {"job_id": job_id}


@app.get("/jobs/{job_id}")
def get_job(job_id: str):
    with jobs_lock:
        job = jobs.get(job_id)
        if not job:
            raise HTTPException(status_code=404, detail="Trabajo no encontrado")
        return {
            "job_id": job["job_id"],
            "status": job["status"],
            "progress": job["progress"],
            "stage": job["stage"],
            "output_path": job["output_path"],
            "error": job["error"],
            "logs": job["logs"],
        }


@app.post("/jobs/{job_id}/cancel")
def cancel_job(job_id: str):
    with jobs_lock:
        job = jobs.get(job_id)
        if not job:
            raise HTTPException(status_code=404, detail="Trabajo no encontrado")
        job["cancel_event"].set()
    return {"ok": True}


def main():
    global engine_instance
    parser = argparse.ArgumentParser()
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--backend", default="auto", choices=["auto", "cpu", "nvidia", "directml"])
    args = parser.parse_args()

    engine_instance = SeedVCEngine(backend=args.backend)
    uvicorn.run(app, host=args.host, port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
