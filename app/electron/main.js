const { app, BrowserWindow, ipcMain, dialog, shell, protocol, net } = require('electron');
const path = require('path');
const fs = require('fs');
const { spawn, execFileSync } = require('child_process');
const crypto = require('crypto');
const { pathToFileURL } = require('url');

function resolveProjectRoot() {
  const candidates = [
    path.resolve(__dirname, '..', '..'),
    path.resolve(process.resourcesPath || '', '..', '..'),
    path.resolve(path.dirname(app.getPath('exe')), '..'),
    path.resolve(path.dirname(app.getPath('exe')), '..', '..'),
    path.resolve(path.dirname(app.getPath('exe')), '..', '..', '..'),
  ];
  for (const dir of candidates) {
    if (fs.existsSync(path.join(dir, 'engine', 'server.py')) && fs.existsSync(path.join(dir, 'models'))) {
      return dir;
    }
  }
  return path.resolve(__dirname, '..', '..');
}

const ROOT_DIR = resolveProjectRoot();
const BACKENDS_DIR = path.join(ROOT_DIR, 'backends');
const MODELS_DIR = path.join(ROOT_DIR, 'models');
const ENGINE_DIR = path.join(ROOT_DIR, 'engine');
const DATA_DIR = path.join(ROOT_DIR, 'data');
const VOICES_DIR = path.join(DATA_DIR, 'voices');
const HISTORY_DIR = path.join(DATA_DIR, 'history');
const CONFIG_PATH = path.join(DATA_DIR, 'config.json');
const VOICES_META_PATH = path.join(DATA_DIR, 'voices.json');
const HISTORY_META_PATH = path.join(DATA_DIR, 'history.json');

fs.mkdirSync(VOICES_DIR, { recursive: true });
fs.mkdirSync(HISTORY_DIR, { recursive: true });

function readJson(filePath, fallback) {
  try {
    if (fs.existsSync(filePath)) {
      return JSON.parse(fs.readFileSync(filePath, 'utf-8'));
    }
  } catch {}
  return fallback;
}

function writeJson(filePath, data) {
  fs.mkdirSync(path.dirname(filePath), { recursive: true });
  fs.writeFileSync(filePath, JSON.stringify(data, null, 2), 'utf-8');
}

function getDefaultConfig() {
  return {
    backend: 'auto',
    model_key: 'quality',
  };
}

function getInstalledBackends() {
  const result = {};
  for (const name of ['cpu', 'nvidia', 'directml']) {
    result[name] = fs.existsSync(path.join(BACKENDS_DIR, name, 'python.exe'));
  }
  return result;
}

function hasNvidiaGpu() {
  try {
    execFileSync('nvidia-smi', ['-L'], { stdio: 'ignore', timeout: 2000 });
    return true;
  } catch {
    return false;
  }
}

function pickPythonBackend(preferred) {
  const installed = getInstalledBackends();
  const pref = (preferred || 'auto').toLowerCase();
  if (pref !== 'auto' && installed[pref]) {
    return pref;
  }
  if (installed.nvidia && hasNvidiaGpu()) return 'nvidia';
  if (installed.cpu) return 'cpu';
  if (installed.directml) return 'directml';
  if (installed.nvidia) return 'nvidia';
  return null;
}

function getFfmpegPath() {
  const p1 = path.join(BACKENDS_DIR, 'ffmpeg', 'ffmpeg.exe');
  if (fs.existsSync(p1)) return p1;
  return 'ffmpeg';
}

function convertAudioToWav(inputPath, outputPath) {
  const ffmpeg = getFfmpegPath();
  execFileSync(
    ffmpeg,
    ['-y', '-i', inputPath, '-ar', '44100', '-ac', '1', '-c:a', 'pcm_s16le', outputPath],
    { stdio: 'ignore' }
  );
}

let mainWindow = null;
let engineProc = null;
let enginePort = 8765;
let engineStatusCache = { ok: false, backend: null, device_name: 'Desconectado', models: { fast: false, quality: false, demucs: false } };
let engineRecentLogs = [];

function pushEngineLog(msg) {
  const lines = String(msg || '').split(/\r?\n/).map((l) => l.trim()).filter(Boolean);
  for (const line of lines) {
    engineRecentLogs.push(line);
  }
  if (engineRecentLogs.length > 60) {
    engineRecentLogs = engineRecentLogs.slice(-60);
  }
}

async function fetchJson(url, options = {}) {
  const res = await fetch(url, options);
  if (!res.ok) {
    const text = await res.text();
    throw new Error(text || `HTTP ${res.status}`);
  }
  return res.json();
}

async function stopEngine() {
  if (engineProc) {
    try {
      engineProc.kill();
    } catch {}
    engineProc = null;
  }
}

async function startEngine() {
  await stopEngine();
  const cfg = readJson(CONFIG_PATH, getDefaultConfig());
  const chosenBackend = pickPythonBackend(cfg.backend);

  if (!chosenBackend) {
    engineStatusCache = {
      ok: false,
      backend: null,
      device_name: 'Sin backends instalados (ejecuta download_assets.bat)',
      models: { fast: false, quality: false, demucs: false },
    };
    return engineStatusCache;
  }

  const pyExe = path.join(BACKENDS_DIR, chosenBackend, 'python.exe');
  const serverPy = path.join(ENGINE_DIR, 'server.py');

  engineRecentLogs = [];
  engineProc = spawn(
    pyExe,
    [serverPy, '--host', '127.0.0.1', '--port', String(enginePort), '--backend', chosenBackend],
    {
      cwd: ENGINE_DIR,
      env: {
        ...process.env,
        PYTHONUNBUFFERED: '1',
        HF_HUB_OFFLINE: '1',
        TRANSFORMERS_OFFLINE: '1',
      },
      windowsHide: true,
    }
  );

  engineProc.stdout.on('data', (chunk) => {
    pushEngineLog(chunk.toString());
  });
  engineProc.stderr.on('data', (chunk) => {
    const msg = chunk.toString();
    if (msg.trim()) {
      console.error('[Engine]', msg.trim());
      pushEngineLog(msg);
    }
  });
  engineProc.on('exit', (code) => {
    console.log('[Engine] exited with code', code);
    pushEngineLog(`[Engine] Proceso finalizado (código ${code})`);
    engineProc = null;
  });

  // Wait up to 25 seconds for FastAPI server to be ready
  for (let i = 0; i < 50; i++) {
    await new Promise((r) => setTimeout(r, 500));
    try {
      const st = await fetchJson(`http://127.0.0.1:${enginePort}/status`);
      engineStatusCache = st;
      return st;
    } catch {}
  }

  engineStatusCache = {
    ok: false,
    backend: chosenBackend,
    device_name: 'Error iniciando el motor Python',
    models: { fast: false, quality: false, demucs: false },
  };
  return engineStatusCache;
}

function createWindow() {
  mainWindow = new BrowserWindow({
    width: 1180,
    height: 780,
    minWidth: 960,
    minHeight: 640,
    backgroundColor: '#0c0d10',
    title: "Lupa's Voice Replace",
    autoHideMenuBar: true,
    webPreferences: {
      preload: path.join(__dirname, 'preload.js'),
      contextIsolation: true,
      nodeIntegration: false,
    },
  });

  const devUrl = process.env.VITE_DEV_SERVER_URL;
  if (devUrl) {
    mainWindow.loadURL(devUrl);
  } else {
    mainWindow.loadFile(path.join(__dirname, '..', 'dist-ui', 'index.html'));
  }
}

protocol.registerSchemesAsPrivileged([
  { scheme: 'media', privileges: { standard: true, secure: true, supportFetchAPI: true, stream: true } },
]);

app.whenReady().then(async () => {
  protocol.handle('media', (request) => {
    const urlObj = new URL(request.url);
    const decodedPath = decodeURIComponent(urlObj.searchParams.get('path') || '');
    return net.fetch(pathToFileURL(decodedPath).toString());
  });

  createWindow();
  await startEngine();
});

app.on('window-all-closed', async () => {
  await stopEngine();
  if (process.platform !== 'darwin') app.quit();
});

// ---------------- IPC Handlers ----------------

ipcMain.handle('app:get-state', async () => {
  const cfg = readJson(CONFIG_PATH, getDefaultConfig());
  const installed = getInstalledBackends();
  let status = engineStatusCache;
  try {
    status = await fetchJson(`http://127.0.0.1:${enginePort}/status`);
    engineStatusCache = status;
  } catch {}
  return {
    config: cfg,
    installedBackends: installed,
    engineStatus: status,
    rootDir: ROOT_DIR,
  };
});

ipcMain.handle('app:set-config', async (_ev, partial) => {
  const current = readJson(CONFIG_PATH, getDefaultConfig());
  const next = { ...current, ...partial };
  writeJson(CONFIG_PATH, next);
  if (partial.backend && partial.backend !== current.backend) {
    await startEngine();
  }
  return next;
});

ipcMain.handle('engine:restart', async () => {
  return startEngine();
});

ipcMain.handle('audio:to-file-url', async (_ev, filePath) => {
  if (!filePath || !fs.existsSync(filePath)) return null;
  return `media://local/?path=${encodeURIComponent(filePath)}`;
});

ipcMain.handle('voices:list', async () => {
  const items = readJson(VOICES_META_PATH, []);
  return items.filter((v) => fs.existsSync(v.path));
});

ipcMain.handle('voices:create-from-file', async (_ev, { name, sourcePath }) => {
  const id = crypto.randomUUID().slice(0, 8);
  const outPath = path.join(VOICES_DIR, `voice_${id}.wav`);
  convertAudioToWav(sourcePath, outPath);
  const list = readJson(VOICES_META_PATH, []);
  const entry = {
    id,
    name: (name || 'Voz sin nombre').trim(),
    path: outPath,
    createdAt: new Date().toISOString(),
    sourceType: 'file',
  };
  list.unshift(entry);
  writeJson(VOICES_META_PATH, list);
  return entry;
});

ipcMain.handle('voices:create-from-buffer', async (_ev, { name, wavArrayBuffer }) => {
  const id = crypto.randomUUID().slice(0, 8);
  const outPath = path.join(VOICES_DIR, `voice_${id}.wav`);
  fs.writeFileSync(outPath, Buffer.from(wavArrayBuffer));
  const list = readJson(VOICES_META_PATH, []);
  const entry = {
    id,
    name: (name || 'Grabación de voz').trim(),
    path: outPath,
    createdAt: new Date().toISOString(),
    sourceType: 'mic',
  };
  list.unshift(entry);
  writeJson(VOICES_META_PATH, list);
  return entry;
});

ipcMain.handle('voices:rename', async (_ev, { id, name }) => {
  const list = readJson(VOICES_META_PATH, []);
  const updated = list.map((v) => (v.id === id ? { ...v, name: name.trim() || v.name } : v));
  writeJson(VOICES_META_PATH, updated);
  return updated;
});

ipcMain.handle('voices:delete', async (_ev, id) => {
  const list = readJson(VOICES_META_PATH, []);
  const target = list.find((v) => v.id === id);
  if (target && fs.existsSync(target.path)) {
    fs.unlinkSync(target.path);
  }
  const updated = list.filter((v) => v.id !== id);
  writeJson(VOICES_META_PATH, updated);
  return updated;
});

ipcMain.handle('dialog:pick-audio', async () => {
  const res = await dialog.showOpenDialog(mainWindow, {
    title: 'Seleccionar archivo de audio',
    properties: ['openFile'],
    filters: [
      { name: 'Archivos de audio', extensions: ['wav', 'mp3', 'flac', 'm4a', 'ogg', 'aac', 'opus'] },
    ],
  });
  if (res.canceled || !res.filePaths.length) return null;
  return res.filePaths[0];
});

ipcMain.handle('convert:start', async (_ev, payload) => {
  const cfg = readJson(CONFIG_PATH, getDefaultConfig());
  const id = crypto.randomUUID().slice(0, 8);
  const outPath = path.join(HISTORY_DIR, `conv_${id}.wav`);

  const res = await fetchJson(`http://127.0.0.1:${enginePort}/convert`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({
      source_path: payload.sourcePath,
      target_voice_path: payload.voicePath,
      output_path: outPath,
      model_key: cfg.model_key || 'quality',
      mode: payload.mode || 'speech',
      diffusion_steps: Number(payload.diffusionSteps ?? 20),
      semi_tone_shift: Number(payload.semitones ?? 0),
      separate_vocals: Boolean(payload.separateVocals),
    }),
  });

  // Store pending metadata to save on completion
  pendingJobsMeta.set(res.job_id, {
    id,
    sourceName: path.basename(payload.sourcePath),
    voiceId: payload.voiceId,
    voiceName: payload.voiceName,
    modelKey: cfg.model_key || 'quality',
    mode: payload.mode || 'speech',
    diffusionSteps: Number(payload.diffusionSteps ?? 20),
    semitones: Number(payload.semitones ?? 0),
    separateVocals: Boolean(payload.separateVocals),
    outputPath: outPath,
  });

  return res;
});

const pendingJobsMeta = new Map();
const jobFetchFailCounts = new Map();

ipcMain.handle('convert:status', async (_ev, jobId) => {
  try {
    const st = await fetchJson(`http://127.0.0.1:${enginePort}/jobs/${jobId}`);
    jobFetchFailCounts.delete(jobId);
    if (st.status === 'done' && pendingJobsMeta.has(jobId)) {
      const meta = pendingJobsMeta.get(jobId);
      pendingJobsMeta.delete(jobId);
      const history = readJson(HISTORY_META_PATH, []);
      history.unshift({
        ...meta,
        createdAt: new Date().toISOString(),
      });
      writeJson(HISTORY_META_PATH, history);
    }
    return st;
  } catch (err) {
    if (!engineProc) {
      pendingJobsMeta.delete(jobId);
      jobFetchFailCounts.delete(jobId);
      return {
        job_id: jobId,
        status: 'error',
        progress: 0,
        stage: 'El motor de IA se detuvo inesperadamente',
        error:
          'El proceso Python del motor se cerró durante la conversión (posible falta de memoria VRAM en DirectML). Prueba cambiar el motor a CPU en Configuración IA o reiniciar el motor.',
        logs: [...engineRecentLogs, `[IPC] ${err.message}`],
      };
    }
    const fails = (jobFetchFailCounts.get(jobId) || 0) + 1;
    jobFetchFailCounts.set(jobId, fails);
    if (fails > 20) {
      pendingJobsMeta.delete(jobId);
      jobFetchFailCounts.delete(jobId);
      return {
        job_id: jobId,
        status: 'error',
        progress: 0,
        stage: 'Sin respuesta del motor de IA',
        error: `No se pudo contactar con el motor tras varios intentos (${err.message}).`,
        logs: [...engineRecentLogs, `[IPC] ${err.message}`],
      };
    }
    return {
      job_id: jobId,
      status: 'running',
      transientDisconnect: true,
      stage: 'Procesando (motor ocupado, esperando respuesta)...',
      logs: engineRecentLogs,
    };
  }
});

ipcMain.handle('convert:cancel', async (_ev, jobId) => {
  pendingJobsMeta.delete(jobId);
  return fetchJson(`http://127.0.0.1:${enginePort}/jobs/${jobId}/cancel`, { method: 'POST' });
});

ipcMain.handle('history:list', async () => {
  const list = readJson(HISTORY_META_PATH, []);
  return list.filter((item) => fs.existsSync(item.outputPath));
});

ipcMain.handle('history:delete', async (_ev, id) => {
  const list = readJson(HISTORY_META_PATH, []);
  const target = list.find((item) => item.id === id);
  if (target && fs.existsSync(target.outputPath)) {
    fs.unlinkSync(target.outputPath);
  }
  const updated = list.filter((item) => item.id !== id);
  writeJson(HISTORY_META_PATH, updated);
  return updated;
});

ipcMain.handle('dialog:export-audio', async (_ev, { sourcePath, suggestedName }) => {
  if (!sourcePath || !fs.existsSync(sourcePath)) {
    throw new Error('El archivo convertido no existe.');
  }
  const res = await dialog.showSaveDialog(mainWindow, {
    title: 'Guardar audio convertido',
    defaultPath: suggestedName || 'voz_convertida.wav',
    filters: [
      { name: 'Audio WAV (Sin pérdida)', extensions: ['wav'] },
      { name: 'Audio MP3', extensions: ['mp3'] },
      { name: 'Audio FLAC', extensions: ['flac'] },
    ],
  });
  if (res.canceled || !res.filePath) return null;

  const ext = path.extname(res.filePath).toLowerCase();
  if (ext === '.wav') {
    fs.copyFileSync(sourcePath, res.filePath);
  } else {
    const ffmpeg = getFfmpegPath();
    execFileSync(ffmpeg, ['-y', '-i', sourcePath, res.filePath], { stdio: 'ignore' });
  }
  return res.filePath;
});

ipcMain.handle('app:open-data-folder', async () => {
  await shell.openPath(DATA_DIR);
});
