# Lupa's Voice Replace (Offline Standalone)

Aplicación de escritorio para Windows **100% offline** para clonar voces y convertir voz/canto usando **Seed-VC** en local.

## Estructura del proyecto

- `backends/`
  - `cpu/` — Python 3.10.11 embebido + PyTorch CPU
  - `directml/` — Python 3.10.11 embebido + `torch-directml` (GPUs AMD/Intel en Windows)
  - `nvidia/` — Python 3.10.11 embebido + PyTorch CUDA (GPUs NVIDIA)
  - `ffmpeg/` — FFmpeg portable para conversión y exportación de audio
- `models/` — Modelos locales offline de Seed-VC, Whisper, CAMPPlus, BigVGAN, RMVPE y Demucs
- `engine/` — Motor de inferencia offline (`vc_runner.py`, `server.py`, `download_models.py`, `seed_vc/`)
- `app/` — Aplicación de escritorio Electron + React (`app/dist/win-unpacked/LupasVoiceReplace.exe`)
- `data/` — Voces clonadas (`voices/`), historial de conversiones (`history/`) y configuración (`config.json`)

## Instalación / Descarga inicial (con internet)

Ejecuta `download_assets.bat` o `download_assets.ps1` por PowerShell:

```powershell
# Descarga automática (FFmpeg + CPU + DirectML o NVIDIA según hardware + modelos)
.\download_assets.ps1

# Descargar los 3 motores (cpu, directml y nvidia) aunque el PC no tenga GPU NVIDIA
.\download_assets.ps1 -AllBackends
# (o desde CMD: download_assets.bat -AllBackends)

# Añadir solo un motor concreto sin volver a descargar modelos
.\download_assets.ps1 -Backends nvidia -SkipModels
```

### Qué descarga exactamente en un entorno limpio

1. **Modelos y herramientas (siempre):**
   - Todos los modelos offline en `models/`: Seed-VC **Ligero (22 kHz)**, **Alta Calidad / Canto (44.1 kHz F0)**, Whisper-small, CAMPPlus, BigVGAN 22k/44k, RMVPE y Demucs (`htdemucs`).
   - **FFmpeg** portable en `backends/ffmpeg/`.
   - El repositorio `Plachtaa/seed-vc` en `engine/seed_vc/` *(si esa carpeta no existe ya)*.
2. **Motores (`backends/`):**
   - **Sin parámetros** (`download_assets.bat`): si detecta GPU NVIDIA (`nvidia-smi`) instala **`cpu` y `nvidia`**; si no hay NVIDIA, instala **`cpu` y `directml`**.
   - **Con `-AllBackends`**: instala **`cpu`, `directml` y `nvidia`** juntos para llevar la carpeta portable a cualquier equipo.
3. **Notas para entornos limpios:**
   - Si no incluyes `engine/seed_vc/` en tu copia limpia, el script usará `git clone`, por lo que ese equipo debe tener **Git** instalado.
   - Si `engine/seed_vc/` se clona de cero desde GitHub y vas a usar **DirectML** con el modelo Ligero, asegúrate de añadir `x_mask = x_mask.to(x.dtype)` al inicio de `WN.forward` en `engine/seed_vc/modules/wavenet.py` (en este proyecto ya viene aplicado).

Una vez completado, la aplicación funciona **sin conexión a internet**.

## Uso

Haz doble clic en `start_app.bat` o directamente en `app\dist\win-unpacked\LupasVoiceReplace.exe`.

1. **Clonar Voz**: Sube un archivo de audio o graba 5–15 segundos con el micrófono y guarda tu voz.
2. **Convertir Voz**: Selecciona el audio origen, la voz objetivo, modo **Habla** o **Canto (melodía)**, pasos de difusión (`10–40`), semitonos (`-12` a `+12`) y opcionalmente la separación de música con Demucs.
3. **Mis Voces** y **Historial**: Reproduce, renombra, exporta externamente o elimina tus voces y resultados.
4. **Configuración IA**: Cambia entre `Automático`, `NVIDIA`, `DirectML` o `CPU`, y entre el modelo **Ligero (22kHz)** o **Alta Calidad / Canto (44.1kHz F0)**.

## Compilación del ejecutable standalone (Windows)

Requisitos: **Node.js** y **npm**.

Desde la carpeta `app/`:

```powershell
cd app
npm install

# Si npm omite los scripts postinstall (allowScripts), ejecuta manualmente:
node node_modules/esbuild/install.js
node node_modules/electron/install.js

# Compilar solo la interfaz React (opcional)
npm run build:ui

# Compilar la interfaz y generar el ejecutable standalone de Windows
npm run build:exe
```

Esto genera la carpeta lista para ejecutar en `app/dist/win-unpacked/LupasVoiceReplace.exe`.

## Estructura de carpetas funcional desde el `.exe`

Al arrancar, `LupasVoiceReplace.exe` (mediante `resolveProjectRoot()` en `app/electron/main.js`) busca hacia arriba desde la ubicación del ejecutable —hasta **3 niveles** de carpetas padre— la primera carpeta raíz que contenga simultáneamente `engine/server.py` y `models/`.

A partir de esa raíz detectada, todo cuelga de las siguientes rutas relativas:

```text
<Raiz>/
├── backends/
│   ├── cpu/python.exe
│   ├── directml/python.exe
│   ├── nvidia/python.exe
│   └── ffmpeg/ffmpeg.exe
├── engine/
│   ├── server.py
│   ├── vc_runner.py
│   ├── audio_utils.py
│   └── seed_vc/
├── models/
│   ├── hub/                 (HF_HUB_CACHE offline)
│   └── torch/               (TORCH_HOME offline)
├── data/                    (se crea automáticamente si no existe)
│   ├── config.json
│   ├── voices.json / voices/
│   └── history.json / history/
└── app/dist/win-unpacked/
    └── LupasVoiceReplace.exe
```

### Despliegue portable mínimo (para copiar a otro PC)

Si quieres distribuir solo lo necesario sin el código fuente de `app/src` ni `node_modules`, puedes copiar el contenido de `app/dist/win-unpacked/` a una subcarpeta (por ejemplo `bin/` o `app/`, de 1 a 3 niveles por debajo de `<Raiz>`) manteniendo `backends/`, `engine/` y `models/` en `<Raiz>`:

```text
LupasVoiceReplace_Portable/
├── backends/
├── engine/
├── models/
└── bin/                     (contenido de app/dist/win-unpacked/)
    ├── LupasVoiceReplace.exe
    ├── resources/
    └── ...
```

## Consejos para obtener mejores resultados (idiomas y dicción en castellano)

La clonación de voz en Seed-VC es **multilingüe (*cross-lingual*)**: una voz clonada en un idioma puede hablar o cantar en cualquier otro idioma compatible con Whisper.

Sin embargo, como los modelos base de Seed-VC fueron entrenados mayoritariamente con corpus en inglés y chino, en canciones o locuciones en castellano puede percibirse un ligero matiz de acento extranjero. Para minimizarlo y lograr la mejor naturalidad:

1. **Muestra de referencia limpia (8–12 segundos):** graba o sube un audio sin ruido de fondo, sin ecos ni música, con dicción clara en castellano. Para convertir **canciones (modo Canto)**, el resultado mejora notablemente si la voz clonada de referencia incluye **voz cantada en castellano (*acapella*)** en lugar de solo habla.
2. **Pasos de difusión (25–35) y modelo Alta Calidad:** usa el modelo **Alta Calidad / Canto (44.1kHz F0)** con **25 a 35 pasos de difusión** para definir mejor las consonantes (*r*, *j*, *ñ*) y evitar vocales arrastradas.
3. **Ajuste de tesitura (semitonos):** si la voz original de la canción es mucho más aguda o grave que tu voz clonada, compensa la diferencia con el deslizador de **semitonos** (`-12` a `+12`) para evitar que el modelo deforme las vocales al forzar el timbre.
