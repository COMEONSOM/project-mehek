import { contextBridge, ipcRenderer } from "electron";

export interface MehekBridgeAPI {
  sendCommand: (command: Record<string, unknown>) => Promise<{ ok: boolean; error?: string }>;
  restartBackend: () => Promise<{ ok: boolean }>;
  onEvent: (callback: (event: Record<string, unknown>) => void) => () => void;
}

contextBridge.exposeInMainWorld("mehekAPI", {
  sendCommand: (command: Record<string, unknown>) => ipcRenderer.invoke("mehek:send", command),
  restartBackend: () => ipcRenderer.invoke("mehek:restart"),
  onEvent: (callback: (event: Record<string, unknown>) => void) => {
    const listener = (_event: Electron.IpcRendererEvent, payload: Record<string, unknown>) => {
      callback(payload);
    };
    ipcRenderer.on("mehek:event", listener);
    return () => {
      ipcRenderer.removeListener("mehek:event", listener);
    };
  },
} satisfies MehekBridgeAPI);
