const { contextBridge, ipcRenderer, webUtils } = require('electron');

contextBridge.exposeInMainWorld('api', {
  getPathForFile: (file) => webUtils.getPathForFile(file),
  getAppState: () => ipcRenderer.invoke('app:get-state'),
  setConfig: (partial) => ipcRenderer.invoke('app:set-config', partial),
  restartEngine: () => ipcRenderer.invoke('engine:restart'),

  // Voices
  listVoices: () => ipcRenderer.invoke('voices:list'),
  createVoiceFromFile: (payload) => ipcRenderer.invoke('voices:create-from-file', payload),
  createVoiceFromBuffer: (payload) => ipcRenderer.invoke('voices:create-from-buffer', payload),
  renameVoice: (id, name) => ipcRenderer.invoke('voices:rename', { id, name }),
  deleteVoice: (id) => ipcRenderer.invoke('voices:delete', id),

  // Convert
  pickAudioFile: () => ipcRenderer.invoke('dialog:pick-audio'),
  startConvert: (payload) => ipcRenderer.invoke('convert:start', payload),
  getJobStatus: (jobId) => ipcRenderer.invoke('convert:status', jobId),
  cancelJob: (jobId) => ipcRenderer.invoke('convert:cancel', jobId),

  // History
  listHistory: () => ipcRenderer.invoke('history:list'),
  deleteHistoryItem: (id) => ipcRenderer.invoke('history:delete', id),
  exportAudio: (sourcePath, suggestedName) => ipcRenderer.invoke('dialog:export-audio', { sourcePath, suggestedName }),
  openDataFolder: () => ipcRenderer.invoke('app:open-data-folder'),
  readAudioUrl: (filePath) => ipcRenderer.invoke('audio:to-file-url', filePath),
});
