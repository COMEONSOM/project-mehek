import { contextBridge, ipcRenderer } from "electron";

export interface MehekAppInfo {
  productName: string;
  company: string;
  appVersion: string;
  electronVersion: string;
  chromeVersion: string;
  nodeVersion: string;
  platform: string;
  arch: string;
}

export interface MehekBridgeAPI {
  sendCommand: (command: Record<string, unknown>) => Promise<{ ok: boolean; error?: string }>;
  restartBackend: () => Promise<{ ok: boolean }>;
  windowAction: (action: string) => Promise<{ ok: boolean; zoom?: number; fullscreen?: boolean; maximized?: boolean }>;
  getAppInfo: () => Promise<MehekAppInfo>;
  onEvent: (callback: (event: Record<string, unknown>) => void) => () => void;
}

contextBridge.exposeInMainWorld("mehekAPI", {
  sendCommand: (command: Record<string, unknown>) => ipcRenderer.invoke("mehek:send", command),
  restartBackend: () => ipcRenderer.invoke("mehek:restart"),
  windowAction: (action: string) => ipcRenderer.invoke("mehek:windowAction", action),
  getAppInfo: () => ipcRenderer.invoke("mehek:appInfo"),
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
