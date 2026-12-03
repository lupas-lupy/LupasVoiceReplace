import React, { useEffect, useRef, useState } from 'react';
import {
  AudioWaveform,
  Check,
  Clock,
  Download,
  FolderOpen,
  History,
  Mic,
  MicOff,
  Music,
  Pencil,
  RefreshCw,
  Settings,
  Sliders,
  Sparkles,
  Square,
  Trash2,
  Upload,
  UserCheck,
  Volume2,
  X,
} from 'lucide-react';
import { MicWavRecorder } from './utils/wavRecorder.js';

function formatSeconds(sec) {
  const m = Math.floor(sec / 60);
  const s = sec % 60;
  return `${String(m).padStart(2, '0')}:${String(s).padStart(2, '0')}`;
}

function formatDate(iso) {
  try {
    return new Date(iso).toLocaleString('es-ES', {
      day: '2-digit',
      month: 'short',
      hour: '2-digit',
      minute: '2-digit',
    });
  } catch {
    return iso;
  }
}

export default function App() {
  const [tab, setTab] = useState('convert');
  const [appState, setAppState] = useState(null);
  const [voices, setVoices] = useState([]);
  const [history, setHistory] = useState([]);
  const [banner, setBanner] = useState(null);

  // Clone voice state
  const [cloneSourceType, setCloneSourceType] = useState('file'); // file | mic
  const [cloneFilePath, setCloneFilePath] = useState('');
  const [clonePreviewUrl, setClonePreviewUrl] = useState(null);
  const [cloneName, setCloneName] = useState('');
  const [isRecording, setIsRecording] = useState(false);
  const [recSeconds, setRecSeconds] = useState(0);
  const [recLevel, setRecLevel] = useState(0);
  const [recordedBuffer, setRecordedBuffer] = useState(null);
  const recorderRef = useRef(null);
  const timerRef = useRef(null);
  const [savingVoice, setSavingVoice] = useState(false);

  // Convert voice state
  const [convSourcePath, setConvSourcePath] = useState('');
  const [convSourceUrl, setConvSourceUrl] = useState(null);
  const [selectedVoiceId, setSelectedVoiceId] = useState('');
  const [convMode, setConvMode] = useState('speech'); // speech | singing
  const [diffusionSteps, setDiffusionSteps] = useState(20);
  const [semitones, setSemitones] = useState(0);
  const [separateVocals, setSeparateVocals] = useState(false);
  const [activeJob, setActiveJob] = useState(null);
  const [convertLogs, setConvertLogs] = useState([]);
  const [convertedPath, setConvertedPath] = useState('');
  const [convertedUrl, setConvertedUrl] = useState(null);
  const logBoxRef = useRef(null);

  // Rename voice state
  const [editingVoiceId, setEditingVoiceId] = useState(null);
  const [editingVoiceName, setEditingVoiceName] = useState('');

  // Inline audio player URLs cache
  const [mediaUrls, setMediaUrls] = useState({});

  const showBanner = (type, text) => {
    setBanner({ type, text });
    setTimeout(() => setBanner(null), 5000);
  };

  const refreshAll = async () => {
    const [st, vList, hList] = await Promise.all([
      window.api.getAppState(),
      window.api.listVoices(),
      window.api.listHistory(),
    ]);
    setAppState(st);
    setVoices(vList);
    setHistory(hList);
    if (!selectedVoiceId && vList.length > 0) {
      setSelectedVoiceId(vList[0].id);
    }

    const urlMap = {};
    for (const v of vList) {
      urlMap[v.path] = await window.api.readAudioUrl(v.path);
    }
    for (const h of hList) {
      urlMap[h.outputPath] = await window.api.readAudioUrl(h.outputPath);
    }
    setMediaUrls(urlMap);
  };

  useEffect(() => {
    refreshAll();
  }, []);

  useEffect(() => {
    if (logBoxRef.current) {
      logBoxRef.current.scrollTop = logBoxRef.current.scrollHeight;
    }
  }, [convertLogs]);

  // Poll conversion job
  useEffect(() => {
    if (!activeJob || ['done', 'error', 'cancelled'].includes(activeJob.status)) return;
    const id = setInterval(async () => {
      try {
        const st = await window.api.getJobStatus(activeJob.job_id);
        if (Array.isArray(st.logs) && st.logs.length > 0) {
          setConvertLogs(st.logs);
        }
        if (st.transientDisconnect) {
          setActiveJob((prev) => (prev ? { ...prev, stage: st.stage } : st));
          return;
        }
        setActiveJob(st);
        if (st.status === 'done') {
          setConvertedPath(st.output_path);
          const url = await window.api.readAudioUrl(st.output_path);
          setConvertedUrl(url);
          await refreshAll();
          showBanner('ok', 'Audio convertido correctamente.');
        } else if (st.status === 'error') {
          if (st.error) {
            setConvertLogs((prev) =>
              prev[prev.length - 1]?.includes(st.error) ? prev : [...prev, `[ERROR] ${st.error}`]
            );
          }
          showBanner('error', st.error || 'Error durante la conversión.');
        }
      } catch (err) {
        setConvertLogs((prev) => [...prev, `[ERROR IPC] ${err.message}`]);
        setActiveJob((prev) => (prev ? { ...prev, status: 'error', stage: err.message } : null));
        showBanner('error', err.message);
      }
    }, 600);
    return () => clearInterval(id);
  }, [activeJob]);

  // ---------------- Clone handlers ----------------
  const handlePickCloneFile = async () => {
    const file = await window.api.pickAudioFile();
    if (!file) return;
    setCloneSourceType('file');
    setCloneFilePath(file);
    setRecordedBuffer(null);
    setClonePreviewUrl(await window.api.readAudioUrl(file));
    if (!cloneName) {
      const base = file.split(/[\\/]/).pop().replace(/\.[^.]+$/, '');
      setCloneName(base);
    }
  };

  const handleToggleRecord = async () => {
    if (isRecording) {
      clearInterval(timerRef.current);
      const wavBuf = await recorderRef.current.stop();
      setIsRecording(false);
      setRecordedBuffer(wavBuf);
      setCloneSourceType('mic');
      setCloneFilePath('');
      const blob = new Blob([wavBuf], { type: 'audio/wav' });
      setClonePreviewUrl(URL.createObjectURL(blob));
    } else {
      try {
        const rec = new MicWavRecorder((lvl) => setRecLevel(lvl));
        await rec.start();
        recorderRef.current = rec;
        setRecordedBuffer(null);
        setClonePreviewUrl(null);
        setRecSeconds(0);
        setIsRecording(true);
        timerRef.current = setInterval(() => setRecSeconds((s) => s + 1), 1000);
      } catch (err) {
        showBanner('error', 'No se pudo acceder al micrófono: ' + err.message);
      }
    }
  };

  const handleSaveClonedVoice = async () => {
    if (!cloneName.trim()) {
      showBanner('error', 'Introduce un nombre para la voz.');
      return;
    }
    setSavingVoice(true);
    try {
      let created;
      if (cloneSourceType === 'mic' && recordedBuffer) {
        created = await window.api.createVoiceFromBuffer({
          name: cloneName.trim(),
          wavArrayBuffer: recordedBuffer,
        });
      } else if (cloneFilePath) {
        created = await window.api.createVoiceFromFile({
          name: cloneName.trim(),
          sourcePath: cloneFilePath,
        });
      } else {
        showBanner('error', 'Selecciona un audio o graba con el micrófono primero.');
        setSavingVoice(false);
        return;
      }
      setCloneName('');
      setCloneFilePath('');
      setRecordedBuffer(null);
      setClonePreviewUrl(null);
      await refreshAll();
      setSelectedVoiceId(created.id);
      showBanner('ok', `Voz "${created.name}" guardada en Mis Voces.`);
    } catch (err) {
      showBanner('error', err.message);
    } finally {
      setSavingVoice(false);
    }
  };

  // ---------------- Convert handlers ----------------
  const handlePickConvertSource = async () => {
    const file = await window.api.pickAudioFile();
    if (!file) return;
    setConvSourcePath(file);
    setConvSourceUrl(await window.api.readAudioUrl(file));
  };

  const handleStartConvert = async () => {
    const voice = voices.find((v) => v.id === selectedVoiceId);
    if (!convSourcePath) {
      showBanner('error', 'Selecciona el audio de entrada que quieres convertir.');
      return;
    }
    if (!voice) {
      showBanner('error', 'Selecciona una voz clonada (crea una primero en Clonar Voz).');
      return;
    }
    setConvertedPath('');
    setConvertedUrl(null);
    setConvertLogs([`[Inicio] Enviando conversión (${convMode}, ${diffusionSteps} pasos, ${semitones} st)...`]);
    try {
      const res = await window.api.startConvert({
        sourcePath: convSourcePath,
        voiceId: voice.id,
        voiceName: voice.name,
        voicePath: voice.path,
        mode: convMode,
        diffusionSteps,
        semitones,
        separateVocals,
      });
      setActiveJob({ job_id: res.job_id, status: 'queued', progress: 0, stage: 'Iniciando...' });
    } catch (err) {
      showBanner('error', err.message);
    }
  };

  const handleCancelConvert = async () => {
    if (!activeJob?.job_id) return;
    await window.api.cancelJob(activeJob.job_id);
  };

  // ---------------- Settings handlers ----------------
  const handleUpdateConfig = async (partial) => {
    await window.api.setConfig(partial);
    await refreshAll();
    showBanner('ok', 'Configuración actualizada.');
  };

  const engineOk = appState?.engineStatus?.ok;
  const backendLabel = appState?.engineStatus?.backend
    ? appState.engineStatus.backend.toUpperCase()
    : 'Sin motor';
  const modelLabel =
    appState?.config?.model_key === 'fast' ? 'Ligero (22kHz)' : 'Alta Calidad (44kHz F0)';
  const isConverting = activeJob && ['queued', 'running'].includes(activeJob.status);

  return (
    <div className="layout">
      <aside className="sidebar">
        <div>
          <div className="brand">
            <div className="brand-icon">
              <AudioWaveform size={18} />
            </div>
            <div className="brand-text">
              <h1>Lupa's Voice</h1>
              <span>Offline Studio</span>
            </div>
          </div>

          <nav className="nav">
            <button
              className={`nav-btn ${tab === 'clone' ? 'active' : ''}`}
              onClick={() => setTab('clone')}
            >
              <Mic size={17} /> Clonar Voz
            </button>
            <button
              className={`nav-btn ${tab === 'convert' ? 'active' : ''}`}
              onClick={() => setTab('convert')}
            >
              <Sparkles size={17} /> Convertir Voz
            </button>
            <button
              className={`nav-btn ${tab === 'voices' ? 'active' : ''}`}
              onClick={() => setTab('voices')}
            >
              <UserCheck size={17} /> Mis Voces ({voices.length})
            </button>
            <button
              className={`nav-btn ${tab === 'history' ? 'active' : ''}`}
              onClick={() => setTab('history')}
            >
              <History size={17} /> Historial ({history.length})
            </button>
          </nav>
        </div>

        <div className="sidebar-footer">
          <button
            className={`nav-btn ${tab === 'settings' ? 'active' : ''}`}
            onClick={() => setTab('settings')}
          >
            <Settings size={17} /> Configuración IA
          </button>

          <div className="status-pill">
            <div className="status-row">
              <span className={`dot ${engineOk ? 'ok' : 'err'}`} />
              <span>{backendLabel}</span>
            </div>
            <div className="status-sub" title={appState?.engineStatus?.device_name}>
              {modelLabel}
            </div>
          </div>
        </div>
      </aside>

      <main className="main">
        {banner && (
          <div className={`alert ${banner.type === 'error' ? 'alert-error' : 'alert-ok'}`}>
            {banner.text}
          </div>
        )}

        {/* ---------------- CLONAR VOZ ---------------- */}
        {tab === 'clone' && (
          <div>
            <div className="page-header">
              <h2>Clonar Voz</h2>
              <p>Crea un perfil de voz 100% local desde un archivo de audio o grabando con tu micrófono.</p>
            </div>

            <div className="grid-2">
              <div className="card">
                <span className="label">Opción 1 · Desde archivo</span>
                <div
                  className="dropzone"
                  onClick={handlePickCloneFile}
                  onDragOver={(e) => e.preventDefault()}
                  onDrop={async (e) => {
                    e.preventDefault();
                    const file = e.dataTransfer.files?.[0];
                    if (file) {
                      const p = window.api.getPathForFile(file);
                      setCloneSourceType('file');
                      setCloneFilePath(p);
                      setRecordedBuffer(null);
                      setClonePreviewUrl(await window.api.readAudioUrl(p));
                      if (!cloneName) setCloneName(file.name.replace(/\.[^.]+$/, ''));
                    }
                  }}
                >
                  <Upload size={22} color="#9ca3af" />
                  <div className="dropzone-title">
                    {cloneFilePath ? cloneFilePath.split(/[\\/]/).pop() : 'Haz clic o arrastra un audio'}
                  </div>
                  <div className="dropzone-sub">WAV, MP3, FLAC, M4A, OGG (ideal 5–15 s sin ruido)</div>
                </div>
              </div>

              <div className="card">
                <span className="label">Opción 2 · Grabar con micrófono</span>
                <div style={{ display: 'flex', flexDirection: 'column', gap: 12, paddingTop: 6 }}>
                  <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between' }}>
                    <button
                      className={`btn ${isRecording ? 'btn-danger' : 'btn-secondary'}`}
                      onClick={handleToggleRecord}
                    >
                      {isRecording ? <Square size={15} /> : <Mic size={16} />}
                      {isRecording ? 'Detener grabación' : 'Iniciar grabación'}
                    </button>
                    <span style={{ fontVariantNumeric: 'tabular-nums', fontSize: 15, fontWeight: 600 }}>
                      {formatSeconds(recSeconds)}
                    </span>
                  </div>
                  <div className="meter">
                    <div className="meter-fill" style={{ width: `${Math.round(recLevel * 100)}%` }} />
                  </div>
                  <div className="dropzone-sub">
                    Habla con claridad durante 5 a 15 segundos en un entorno silencioso.
                  </div>
                </div>
              </div>
            </div>

            {clonePreviewUrl && (
              <div className="card">
                <span className="label">Vista previa de la muestra</span>
                <audio controls src={clonePreviewUrl} />
              </div>
            )}

            <div className="card">
              <label className="label">Nombre de la voz clonada</label>
              <div style={{ display: 'flex', gap: 10 }}>
                <input
                  className="input"
                  placeholder="Ej. Mi Voz, Narrador Grave, Voz Canto..."
                  value={cloneName}
                  onChange={(e) => setCloneName(e.target.value)}
                />
                <button
                  className="btn btn-primary"
                  disabled={savingVoice || (!cloneFilePath && !recordedBuffer)}
                  onClick={handleSaveClonedVoice}
                >
                  <Check size={16} />
                  {savingVoice ? 'Guardando...' : 'Guardar Voz'}
                </button>
              </div>
            </div>
          </div>
        )}

        {/* ---------------- CONVERTIR VOZ ---------------- */}
        {tab === 'convert' && (
          <div>
            <div className="page-header">
              <h2>Convertir Voz</h2>
              <p>Reemplaza la voz de cualquier audio manteniendo su entonación o melodía.</p>
            </div>

            <div className="grid-2">
              <div className="card">
                <span className="label">1. Audio de origen</span>
                <div
                  className="dropzone"
                  onClick={handlePickConvertSource}
                  onDragOver={(e) => e.preventDefault()}
                  onDrop={async (e) => {
                    e.preventDefault();
                    const file = e.dataTransfer.files?.[0];
                    if (file) {
                      const p = window.api.getPathForFile(file);
                      setConvSourcePath(p);
                      setConvSourceUrl(await window.api.readAudioUrl(p));
                    }
                  }}
                >
                  <Volume2 size={22} color="#9ca3af" />
                  <div className="dropzone-title">
                    {convSourcePath ? convSourcePath.split(/[\\/]/).pop() : 'Seleccionar audio a convertir'}
                  </div>
                  <div className="dropzone-sub">Arrastra o haz clic para elegir WAV, MP3, FLAC...</div>
                </div>
                {convSourceUrl && (
                  <div style={{ marginTop: 12 }}>
                    <audio controls src={convSourceUrl} />
                  </div>
                )}
              </div>

              <div className="card" style={{ display: 'flex', flexDirection: 'column', gap: 16 }}>
                <div>
                  <label className="label">2. Voz clonada objetivo</label>
                  <select
                    className="select"
                    value={selectedVoiceId}
                    onChange={(e) => setSelectedVoiceId(e.target.value)}
                  >
                    {voices.length === 0 && <option value="">No hay voces clonadas aún</option>}
                    {voices.map((v) => (
                      <option key={v.id} value={v.id}>
                        {v.name}
                      </option>
                    ))}
                  </select>
                </div>

                <div>
                  <label className="label">3. Modo de conversión</label>
                  <div className="segmented">
                    <button
                      className={`seg-btn ${convMode === 'speech' ? 'active' : ''}`}
                      onClick={() => setConvMode('speech')}
                    >
                      <Mic size={15} /> Habla
                    </button>
                    <button
                      className={`seg-btn ${convMode === 'singing' ? 'active' : ''}`}
                      onClick={() => setConvMode('singing')}
                    >
                      <Music size={15} /> Canto (Melodía)
                    </button>
                  </div>
                </div>

                <label className="checkbox-row">
                  <input
                    type="checkbox"
                    checked={separateVocals}
                    onChange={(e) => setSeparateVocals(e.target.checked)}
                    disabled={!appState?.engineStatus?.models?.demucs}
                  />
                  <span>
                    Separar voz de la música y volver a mezclar
                    {!appState?.engineStatus?.models?.demucs && ' (Demucs no descargado)'}
                  </span>
                </label>
              </div>
            </div>

            <div className="card">
              <div className="grid-2">
                <div className="slider-row">
                  <div className="slider-head">
                    <span>Pasos de difusión</span>
                    <span className="slider-val">{diffusionSteps}</span>
                  </div>
                  <input
                    type="range"
                    min={10}
                    max={40}
                    step={1}
                    value={diffusionSteps}
                    onChange={(e) => setDiffusionSteps(Number(e.target.value))}
                  />
                  <div className="dropzone-sub">10 (más rápido) — 20 (equilibrado) — 40 (máxima fidelidad)</div>
                </div>

                <div className="slider-row">
                  <div className="slider-head">
                    <span>Desplazamiento de tono (semitonos)</span>
                    <div style={{ display: 'flex', gap: 6, alignItems: 'center' }}>
                      <span className="slider-val">
                        {semitones > 0 ? `+${semitones}` : semitones} st
                      </span>
                      {semitones !== 0 && (
                        <button className="btn btn-secondary btn-sm" onClick={() => setSemitones(0)}>
                          Reset
                        </button>
                      )}
                    </div>
                  </div>
                  <input
                    type="range"
                    min={-12}
                    max={12}
                    step={1}
                    value={semitones}
                    onChange={(e) => setSemitones(Number(e.target.value))}
                  />
                  <div className="dropzone-sub">-12 (una octava más grave) a +12 (una octava más aguda)</div>
                </div>
              </div>

              <div style={{ marginTop: 20, display: 'flex', gap: 10 }}>
                <button
                  className="btn btn-primary"
                  disabled={isConverting || !engineOk}
                  onClick={handleStartConvert}
                >
                  <Sparkles size={16} />
                  {isConverting ? 'Convirtiendo...' : 'Convertir Audio'}
                </button>
                {isConverting && (
                  <button className="btn btn-danger" onClick={handleCancelConvert}>
                    <X size={16} /> Cancelar
                  </button>
                )}
              </div>

              {activeJob && ['queued', 'running'].includes(activeJob.status) && (
                <div className="progress-wrap">
                  <div style={{ display: 'flex', justifyContent: 'space-between', fontSize: 13 }}>
                    <span>{activeJob.stage}</span>
                    <span>{activeJob.progress}%</span>
                  </div>
                  <div className="progress-bar">
                    <div className="progress-bar-fill" style={{ width: `${activeJob.progress}%` }} />
                  </div>
                </div>
              )}

              {(convertLogs.length > 0 || activeJob) && (
                <div className="log-box-wrap">
                  <div className="log-box-header">
                    <span>Registro de actividad y errores</span>
                    <div style={{ display: 'flex', gap: 6 }}>
                      <button
                        className="btn btn-secondary btn-sm"
                        onClick={() => navigator.clipboard?.writeText(convertLogs.join('\n'))}
                      >
                        Copiar
                      </button>
                      <button
                        className="btn btn-secondary btn-sm"
                        onClick={() => setConvertLogs([])}
                        disabled={isConverting}
                      >
                        Limpiar
                      </button>
                    </div>
                  </div>
                  <textarea
                    ref={logBoxRef}
                    className="log-box"
                    readOnly
                    value={convertLogs.join('\n')}
                  />
                </div>
              )}
            </div>

            {convertedUrl && (
              <div className="card">
                <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: 12 }}>
                  <span className="label" style={{ margin: 0 }}>Resultado convertido</span>
                  <button
                    className="btn btn-primary btn-sm"
                    onClick={() => window.api.exportAudio(convertedPath, 'voz_convertida.wav')}
                  >
                    <Download size={15} /> Guardar externamente
                  </button>
                </div>
                <audio controls src={convertedUrl} />
              </div>
            )}
          </div>
        )}

        {/* ---------------- MIS VOCES ---------------- */}
        {tab === 'voices' && (
          <div>
            <div className="page-header">
              <h2>Mis Voces</h2>
              <p>Administra, escucha, renombra o elimina tus voces clonadas locales.</p>
            </div>

            {voices.length === 0 ? (
              <div className="card">
                <p style={{ color: 'var(--text-muted)', fontSize: 13.5 }}>
                  Todavía no tienes voces clonadas. Ve a <strong>Clonar Voz</strong> para añadir la primera.
                </p>
              </div>
            ) : (
              <div className="list">
                {voices.map((v) => (
                  <div className="list-item" key={v.id}>
                    <div className="list-item-info">
                      {editingVoiceId === v.id ? (
                        <div style={{ display: 'flex', gap: 8 }}>
                          <input
                            className="input"
                            value={editingVoiceName}
                            onChange={(e) => setEditingVoiceName(e.target.value)}
                          />
                          <button
                            className="btn btn-primary btn-sm"
                            onClick={async () => {
                              await window.api.renameVoice(v.id, editingVoiceName);
                              setEditingVoiceId(null);
                              refreshAll();
                            }}
                          >
                            <Check size={14} />
                          </button>
                          <button
                            className="btn btn-secondary btn-sm"
                            onClick={() => setEditingVoiceId(null)}
                          >
                            <X size={14} />
                          </button>
                        </div>
                      ) : (
                        <>
                          <div className="list-item-title">{v.name}</div>
                          <div className="list-item-meta">
                            {v.sourceType === 'mic' ? 'Micrófono' : 'Archivo'} · {formatDate(v.createdAt)}
                          </div>
                        </>
                      )}
                      {mediaUrls[v.path] && (
                        <div style={{ marginTop: 8 }}>
                          <audio controls src={mediaUrls[v.path]} />
                        </div>
                      )}
                    </div>

                    <div className="list-item-actions">
                      <button
                        className="btn btn-secondary btn-sm"
                        onClick={() => {
                          setEditingVoiceId(v.id);
                          setEditingVoiceName(v.name);
                        }}
                        title="Renombrar"
                      >
                        <Pencil size={14} />
                      </button>
                      <button
                        className="btn btn-danger btn-sm"
                        onClick={async () => {
                          await window.api.deleteVoice(v.id);
                          refreshAll();
                        }}
                        title="Eliminar"
                      >
                        <Trash2 size={14} />
                      </button>
                    </div>
                  </div>
                ))}
              </div>
            )}
          </div>
        )}

        {/* ---------------- HISTORIAL ---------------- */}
        {tab === 'history' && (
          <div>
            <div className="page-header">
              <h2>Historial de Conversiones</h2>
              <p>Todos los audios procesados localmente listos para reproducir o exportar.</p>
            </div>

            {history.length === 0 ? (
              <div className="card">
                <p style={{ color: 'var(--text-muted)', fontSize: 13.5 }}>
                  Aún no hay audios convertidos en el historial.
                </p>
              </div>
            ) : (
              <div className="list">
                {history.map((item) => (
                  <div className="list-item" key={item.id}>
                    <div className="list-item-info">
                      <div className="list-item-title">
                        {item.sourceName} → {item.voiceName}
                      </div>
                      <div className="list-item-meta">
                        {item.mode === 'singing' ? 'Canto' : 'Habla'} · {item.diffusionSteps} pasos ·{' '}
                        {item.semitones > 0 ? `+${item.semitones}` : item.semitones} st ·{' '}
                        {formatDate(item.createdAt)}
                      </div>
                      {mediaUrls[item.outputPath] && (
                        <div style={{ marginTop: 8 }}>
                          <audio controls src={mediaUrls[item.outputPath]} />
                        </div>
                      )}
                    </div>

                    <div className="list-item-actions">
                      <button
                        className="btn btn-secondary btn-sm"
                        onClick={() =>
                          window.api.exportAudio(
                            item.outputPath,
                            `${item.voiceName}_${item.sourceName.replace(/\.[^.]+$/, '')}.wav`
                          )
                        }
                        title="Guardar externamente"
                      >
                        <Download size={14} /> Guardar
                      </button>
                      <button
                        className="btn btn-danger btn-sm"
                        onClick={async () => {
                          await window.api.deleteHistoryItem(item.id);
                          refreshAll();
                        }}
                        title="Eliminar"
                      >
                        <Trash2 size={14} />
                      </button>
                    </div>
                  </div>
                ))}
              </div>
            )}
          </div>
        )}

        {/* ---------------- CONFIGURACIÓN ---------------- */}
        {tab === 'settings' && (
          <div>
            <div className="page-header">
              <h2>Configuración de IA Local</h2>
              <p>Selecciona el motor de hardware y el modelo de Seed-VC descargados en tu equipo.</p>
            </div>

            <div className="card" style={{ display: 'flex', flexDirection: 'column', gap: 18 }}>
              <div>
                <label className="label">Motor de ejecución (backends/)</label>
                <select
                  className="select"
                  value={appState?.config?.backend || 'auto'}
                  onChange={(e) => handleUpdateConfig({ backend: e.target.value })}
                >
                  <option value="auto">Automático (Mejor detectado en esta máquina)</option>
                  <option value="nvidia" disabled={!appState?.installedBackends?.nvidia}>
                    NVIDIA (CUDA) {appState?.installedBackends?.nvidia ? '✓ Instalado' : '— No instalado'}
                  </option>
                  <option value="directml" disabled={!appState?.installedBackends?.directml}>
                    DirectML (AMD / Intel GPU) {appState?.installedBackends?.directml ? '✓ Instalado' : '— No instalado'}
                  </option>
                  <option value="cpu" disabled={!appState?.installedBackends?.cpu}>
                    CPU {appState?.installedBackends?.cpu ? '✓ Instalado' : '— No instalado'}
                  </option>
                </select>
                <div className="dropzone-sub" style={{ marginTop: 6 }}>
                  Motor activo: <strong>{appState?.engineStatus?.device_name || 'Desconocido'}</strong>
                </div>
              </div>

              <div>
                <label className="label">Modelo de IA (models/)</label>
                <select
                  className="select"
                  value={appState?.config?.model_key || 'quality'}
                  onChange={(e) => handleUpdateConfig({ model_key: e.target.value })}
                >
                  <option value="fast" disabled={!appState?.engineStatus?.models?.fast}>
                    Ligero / Rápido (Seed-VC 22kHz){' '}
                    {appState?.engineStatus?.models?.fast ? '✓ Listo' : '— No descargado'}
                  </option>
                  <option value="quality" disabled={!appState?.engineStatus?.models?.quality}>
                    Alta Calidad / Canto (Seed-VC 44.1kHz F0){' '}
                    {appState?.engineStatus?.models?.quality ? '✓ Listo' : '— No descargado'}
                  </option>
                </select>
                <div className="dropzone-sub" style={{ marginTop: 6 }}>
                  El modelo de Alta Calidad incluye extracción de tono F0 (RMVPE) para canto y semitonos naturales.
                </div>
              </div>

              <div style={{ display: 'flex', gap: 10 }}>
                <button
                  className="btn btn-secondary"
                  onClick={async () => {
                    await window.api.restartEngine();
                    await refreshAll();
                    showBanner('ok', 'Motor reiniciado.');
                  }}
                >
                  <RefreshCw size={15} /> Reiniciar motor
                </button>
                <button className="btn btn-secondary" onClick={() => window.api.openDataFolder()}>
                  <FolderOpen size={15} /> Abrir carpeta de datos
                </button>
              </div>
            </div>
          </div>
        )}
      </main>
    </div>
  );
}
