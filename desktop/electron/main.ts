import { app, BrowserWindow, ipcMain, Menu } from "electron";
import { ChildProcessWithoutNullStreams, spawn } from "child_process";
import * as fs from "fs";
import * as path from "path";

let mainWindow: BrowserWindow | null = null;
let pythonProc: ChildProcessWithoutNullStreams | null = null;
let stdoutBuffer = "";
let rendererReady = false;
let backendReady = false;
let startupTimer: NodeJS.Timeout | null = null;
let eventQueue: Record<string, unknown>[] = [];

function getLogDir(): string {
  const dir = path.join(app.getPath("userData"), "logs");
  fs.mkdirSync(dir, { recursive: true });
  return dir;
}

function redactSecrets(text: string): string {
  return text.replace(/(AIza[0-9A-Za-z_-]{20,}|(api[_-]?key|password|token|secret)\s*[:=]\s*\S+)/gi, "[REDACTED]");
}

function writeLog(filename: string, line: string): void {
  try {
    const logPath = path.join(getLogDir(), filename);
    const stamp = new Date().toISOString();
    fs.appendFileSync(logPath, `${stamp} ${redactSecrets(line)}\n`, "utf-8");
  } catch {
    // ignore logging failure
  }
}

function logInfo(msg: string): void {
  writeLog("electron-main.log", `[INFO] ${msg}`);
}

function logError(msg: string): void {
  writeLog("electron-main.log", `[ERROR] ${msg}`);
  writeLog("application-errors.log", `[ERROR] ${msg}`);
}

function resolveBackendRoot(): string {
  if (app.isPackaged) {
    const packaged = path.join(process.resourcesPath, "backend");
    if (fs.existsSync(path.join(packaged, "services", "bridge", "electron_bridge.py"))) {
      return packaged;
    }
  }
  const devRoot = path.resolve(__dirname, "..", "..");
  if (fs.existsSync(path.join(devRoot, "services", "bridge", "electron_bridge.py"))) {
    return devRoot;
  }
  if (process.env.MEHEK_ROOT && fs.existsSync(process.env.MEHEK_ROOT)) {
    return process.env.MEHEK_ROOT;
  }
  return devRoot;
}

function resolvePythonExecutable(backendRoot: string): string {
  if (process.env.MEHEK_PYTHON && fs.existsSync(process.env.MEHEK_PYTHON)) {
    return process.env.MEHEK_PYTHON;
  }
  const venvPython = path.join(backendRoot, ".venv", "Scripts", "python.exe");
  if (fs.existsSync(venvPython)) {
    return venvPython;
  }
  return "python";
}

function sendEventToRenderer(event: Record<string, unknown>): void {
  if (rendererReady && mainWindow && !mainWindow.isDestroyed()) {
    mainWindow.webContents.send("mehek:event", event);
  } else {
    eventQueue.push(event);
  }
}

function flushEventQueue(): void {
  if (!rendererReady || !mainWindow || mainWindow.isDestroyed()) {
    return;
  }
  while (eventQueue.length > 0) {
    const evt = eventQueue.shift();
    if (evt) {
      mainWindow.webContents.send("mehek:event", evt);
    }
  }
}

function clearStartupTimer(): void {
  if (startupTimer) {
    clearTimeout(startupTimer);
    startupTimer = null;
  }
}

function startPythonBridge(): void {
  stopPythonBridge();
  backendReady = false;
  clearStartupTimer();

  const backendRoot = resolveBackendRoot();
  const pythonExe = resolvePythonExecutable(backendRoot);
  const bridgeScript = path.join(backendRoot, "services", "bridge", "electron_bridge.py");
  const logDir = getLogDir();

  logInfo(`Starting Python backend. isPackaged=${app.isPackaged} backendRoot=${backendRoot} pythonExe=${pythonExe}`);

  if (!fs.existsSync(bridgeScript)) {
    const errMsg = `Python bridge script not found at ${bridgeScript}`;
    logError(errMsg);
    sendEventToRenderer({
      type: "backend_status",
      status: "error",
      message: errMsg,
    });
    return;
  }

  const sitePackages = path.join(backendRoot, "site-packages");
  const pythonPathParts = [backendRoot];
  if (fs.existsSync(sitePackages)) {
    pythonPathParts.push(sitePackages);
  }
  if (process.env.PYTHONPATH) {
    pythonPathParts.push(process.env.PYTHONPATH);
  }

  const env: NodeJS.ProcessEnv = {
    ...process.env,
    PYTHONIOENCODING: "utf-8",
    PYTHONUNBUFFERED: "1",
    PYTHONPATH: pythonPathParts.join(path.delimiter),
    MEHEK_LOG_DIR: logDir,
  };

  if (app.isPackaged) {
    const userDataDir = path.join(app.getPath("userData"), "data");
    fs.mkdirSync(userDataDir, { recursive: true });
    env.MEHEK_DATA_DIR = userDataDir;

    const appDataEnv = path.join(app.getPath("userData"), ".env");
    const mehekEnv = path.join(app.getPath("appData"), "Mehek", ".env");
    if (fs.existsSync(appDataEnv)) {
      env.MEHEK_ENV_FILE = appDataEnv;
    } else if (fs.existsSync(mehekEnv)) {
      env.MEHEK_ENV_FILE = mehekEnv;
    }
  }

  try {
    const spawned = spawn(pythonExe, ["-u", "-m", "services.bridge.electron_bridge"], {
      cwd: backendRoot,
      env,
      stdio: ["pipe", "pipe", "pipe"],
    });
    pythonProc = spawned;
  } catch (err) {
    const msg = `Failed to spawn Python backend: ${String(err)}`;
    logError(msg);
    sendEventToRenderer({ type: "backend_status", status: "error", message: msg });
    return;
  }

  const proc = pythonProc;
  logInfo(`Spawned Python backend PID=${proc.pid ?? "unknown"}`);
  sendEventToRenderer({ type: "backend_status", status: "starting" });

  startupTimer = setTimeout(() => {
    if (proc !== pythonProc) return;
    if (!backendReady) {
      const msg = `Backend startup timed out after 60s. Check logs at ${logDir}`;
      logError(msg);
      sendEventToRenderer({ type: "backend_status", status: "error", message: msg });
    }
  }, 60000);

  proc.on("error", (err) => {
    if (proc !== pythonProc) return;
    clearStartupTimer();
    const msg = `Python process error: ${err.message}`;
    logError(msg);
    sendEventToRenderer({ type: "backend_status", status: "error", message: msg });
  });

  proc.stdout.on("data", (chunk: Buffer) => {
    if (proc !== pythonProc) return;
    stdoutBuffer += chunk.toString("utf-8");
    const lines = stdoutBuffer.split(/\r?\n/);
    stdoutBuffer = lines.pop() ?? "";
    for (const line of lines) {
      const trimmed = line.trim();
      if (!trimmed) continue;
      try {
        const parsed = JSON.parse(trimmed) as Record<string, unknown>;
        if (parsed.type === "ready") {
          backendReady = true;
          clearStartupTimer();
          logInfo(`Received READY event from Python backend (pid=${String(parsed.pid ?? "")})`);
        } else if (parsed.type === "assistant_response" || parsed.type === "error") {
          logInfo(`IPC Response: type=${String(parsed.type)} id=${String(parsed.id ?? "none")}`);
        }
        sendEventToRenderer(parsed);
      } catch {
        logError(`Malformed non-JSON line on Python stdout: ${trimmed}`);
      }
    }
  });

  proc.stderr.on("data", (chunk: Buffer) => {
    if (proc !== pythonProc) return;
    const msg = chunk.toString("utf-8").trim();
    if (msg) {
      writeLog("python-bridge.log", `[STDERR] ${msg}`);
    }
  });

  proc.on("exit", (code) => {
    if (proc !== pythonProc) return;
    clearStartupTimer();
    backendReady = false;
    const msg = `Python backend exited (code ${code ?? -1}).`;
    logError(msg);
    sendEventToRenderer({
      type: "backend_status",
      status: "crashed",
      code: code ?? -1,
      message: msg,
    });
    pythonProc = null;
  });
}

function stopPythonBridge(): void {
  clearStartupTimer();
  if (pythonProc) {
    logInfo(`Stopping Python backend PID=${pythonProc.pid ?? "unknown"}`);
    try {
      pythonProc.kill();
    } catch {
      // ignore
    }
    pythonProc = null;
  }
}

function resolveBrandingIcon(): string | undefined {
  const icoPath = path.join(__dirname, "..", "assets", "branding", "mehek-icon.ico");
  if (fs.existsSync(icoPath)) {
    return icoPath;
  }
  const pngPath = path.join(__dirname, "..", "assets", "branding", "mehek-icon-256.png");
  if (fs.existsSync(pngPath)) {
    return pngPath;
  }
  return undefined;
}

function createWindow(): void {
  rendererReady = false;
  const windowIcon = resolveBrandingIcon();
  mainWindow = new BrowserWindow({
    width: 1180,
    height: 780,
    minWidth: 860,
    minHeight: 600,
    backgroundColor: "#101319",
    title: " ",
    icon: windowIcon,
    autoHideMenuBar: true,
    webPreferences: {
      preload: path.join(__dirname, "preload.js"),
      contextIsolation: true,
      nodeIntegration: false,
      sandbox: true,
    },
  });
  mainWindow.setTitle(" ");
  mainWindow.on("page-title-updated", (event) => {
    event.preventDefault();
    if (mainWindow && !mainWindow.isDestroyed()) {
      mainWindow.setTitle(" ");
    }
  });
  mainWindow.setMenuBarVisibility(false);
  mainWindow.removeMenu();

  mainWindow.webContents.once("did-finish-load", () => {
    rendererReady = true;
    flushEventQueue();
    if (backendReady) {
      sendEventToRenderer({ type: "ready", voice_state: "idle" });
    }
  });

  if (process.env.VITE_DEV_SERVER_URL) {
    void mainWindow.loadURL(process.env.VITE_DEV_SERVER_URL);
  } else {
    void mainWindow.loadFile(path.join(__dirname, "..", "dist", "index.html"));
  }

  mainWindow.on("closed", () => {
    rendererReady = false;
    mainWindow = null;
  });
}

ipcMain.handle("mehek:send", (_event, command: Record<string, unknown>) => {
  if (!pythonProc || pythonProc.killed) {
    return { ok: false, error: "Python backend is not running." };
  }
  logInfo(`IPC Request: type=${String(command.type ?? "")} id=${String(command.id ?? "none")}`);
  pythonProc.stdin.write(JSON.stringify(command) + "\n", "utf-8");
  return { ok: true };
});

ipcMain.handle("mehek:restart", () => {
  logInfo("Restarting Python backend on user request.");
  startPythonBridge();
  return { ok: true };
});

ipcMain.handle("mehek:windowAction", (_event, action: string) => {
  if (!mainWindow || mainWindow.isDestroyed()) {
    return { ok: false };
  }
  const wc = mainWindow.webContents;
  switch (action) {
    case "edit_undo":
      wc.undo();
      return { ok: true };
    case "edit_redo":
      wc.redo();
      return { ok: true };
    case "edit_cut":
      wc.cut();
      return { ok: true };
    case "edit_copy":
      wc.copy();
      return { ok: true };
    case "edit_paste":
      wc.paste();
      return { ok: true };
    case "edit_select_all":
      wc.selectAll();
      return { ok: true };
    case "zoom_in": {
      const next = Math.min(1.6, Number((wc.getZoomFactor() + 0.1).toFixed(2)));
      wc.setZoomFactor(next);
      return { ok: true, zoom: next };
    }
    case "zoom_out": {
      const next = Math.max(0.7, Number((wc.getZoomFactor() - 0.1).toFixed(2)));
      wc.setZoomFactor(next);
      return { ok: true, zoom: next };
    }
    case "zoom_reset":
      wc.setZoomFactor(1.0);
      return { ok: true, zoom: 1.0 };
    case "toggle_fullscreen":
      mainWindow.setFullScreen(!mainWindow.isFullScreen());
      return { ok: true, fullscreen: mainWindow.isFullScreen() };
    case "minimize":
      mainWindow.minimize();
      return { ok: true };
    case "maximize_restore":
      if (mainWindow.isMaximized()) {
        mainWindow.unmaximize();
      } else {
        mainWindow.maximize();
      }
      return { ok: true, maximized: mainWindow.isMaximized() };
    case "exit":
      app.quit();
      return { ok: true };
    default:
      return { ok: false };
  }
});

ipcMain.handle("mehek:appInfo", () => ({
  productName: "Only Mehek",
  company: "Openroot Systems",
  appVersion: app.getVersion(),
  electronVersion: process.versions.electron,
  chromeVersion: process.versions.chrome,
  nodeVersion: process.versions.node,
  platform: process.platform,
  arch: process.arch,
}));

app.whenReady().then(() => {
  Menu.setApplicationMenu(null);
  logInfo("Only Mehek application starting.");
  createWindow();
  startPythonBridge();

  app.on("activate", () => {
    if (BrowserWindow.getAllWindows().length === 0) {
      createWindow();
    }
  });
});

app.on("before-quit", () => {
  logInfo("Only Mehek shutting down.");
  stopPythonBridge();
});

app.on("window-all-closed", () => {
  stopPythonBridge();
  if (process.platform !== "darwin") {
    app.quit();
  }
});
