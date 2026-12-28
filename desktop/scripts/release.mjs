import fs from "node:fs";
import path from "node:path";
import { spawnSync } from "node:child_process";
import { fileURLToPath } from "node:url";

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);
const DESKTOP_ROOT = path.resolve(__dirname, "..");

/**
 * Parse a MAJOR.MINOR.0 version strictly as separate integers (never floats).
 */
export function parseVersion(versionStr) {
  if (typeof versionStr !== "string") {
    throw new Error(`Invalid version: ${String(versionStr)}`);
  }
  const m = /^(\d+)\.(\d+)\.(\d+)$/.exec(versionStr.trim());
  if (!m) {
    throw new Error(`Invalid version format '${versionStr}'. Expected MAJOR.MINOR.0.`);
  }
  const major = Number.parseInt(m[1], 10);
  const minor = Number.parseInt(m[2], 10);
  const patch = Number.parseInt(m[3], 10);

  if (patch !== 0) {
    throw new Error(`Only PATCH=0 is supported (got '${versionStr}').`);
  }
  if (minor < 0 || minor > 10) {
    throw new Error(`Invalid MINOR version '${minor}' in '${versionStr}'. Must be 0..10.`);
  }
  if (major < 0) {
    throw new Error(`Invalid MAJOR version '${major}'.`);
  }
  return { major, minor, patch };
}

/**
 * Custom progression:
 * 1.0.0 -> 1.1.0 -> ... -> 1.9.0 -> 1.10.0 -> 2.0.0 -> ...
 */
export function nextVersion(versionStr) {
  let { major, minor, patch } = parseVersion(versionStr);
  if (patch !== 0) {
    throw new Error("Only PATCH=0 is supported");
  }
  if (minor < 10) {
    minor += 1;
  } else {
    major += 1;
    minor = 0;
  }
  return `${major}.${minor}.0`;
}

function readJson(filePath) {
  return JSON.parse(fs.readFileSync(filePath, "utf-8"));
}

function writeJson(filePath, data) {
  fs.mkdirSync(path.dirname(filePath), { recursive: true });
  fs.writeFileSync(filePath, JSON.stringify(data, null, 2) + "\n", "utf-8");
}

export function resolveDirectToolInvocations(cmd, args, cwd) {
  const nodeExe = process.execPath;
  const nodeDir = path.dirname(nodeExe);

  if (cmd === "npm" && args.length === 2 && args[0] === "run" && args[1] === "build") {
    const viteBin = path.join(cwd, "node_modules", "vite", "bin", "vite.js");
    const tscBin = path.join(cwd, "node_modules", "typescript", "bin", "tsc");
    if (fs.existsSync(viteBin) && fs.existsSync(tscBin)) {
      return [
        { command: nodeExe, args: [viteBin, "build"] },
        { command: nodeExe, args: [tscBin, "-p", "tsconfig.electron.json"] },
      ];
    }
    const npmCli = path.join(nodeDir, "node_modules", "npm", "bin", "npm-cli.js");
    if (fs.existsSync(npmCli)) {
      return [{ command: nodeExe, args: [npmCli, ...args] }];
    }
  }

  if (cmd === "npx" && args[0] === "electron-builder") {
    const ebBin = path.join(cwd, "node_modules", "electron-builder", "cli.js");
    if (fs.existsSync(ebBin)) {
      return [{ command: nodeExe, args: [ebBin, ...args.slice(1)] }];
    }
    const npxCli = path.join(nodeDir, "node_modules", "npm", "bin", "npx-cli.js");
    if (fs.existsSync(npxCli)) {
      return [{ command: nodeExe, args: [npxCli, ...args] }];
    }
  }

  if (cmd === "npm" || cmd === "npx") {
    const cliName = cmd === "npm" ? "npm-cli.js" : "npx-cli.js";
    const cliPath = path.join(nodeDir, "node_modules", "npm", "bin", cliName);
    if (fs.existsSync(cliPath)) {
      return [{ command: nodeExe, args: [cliPath, ...args] }];
    }
  }

  return [{ command: cmd, args }];
}

function defaultRunner(cmd, args, cwd) {
  if (!cwd || !fs.existsSync(cwd)) {
    throw new Error(`Invalid working directory: ${cwd}`);
  }
  const invocations = resolveDirectToolInvocations(cmd, args, cwd);
  for (const step of invocations) {
    const res = spawnSync(step.command, step.args, {
      cwd,
      stdio: "inherit",
      shell: false,
    });
    if (res.error) {
      throw res.error;
    }
    if (res.status !== 0) {
      return false;
    }
  }
  return true;
}

/**
 * Execute a guarded production release build with atomic lock, rollback on
 * failure, artifact verification, and release manifest generation.
 */
export function runReleaseBuild({
  desktopRoot = DESKTOP_ROOT,
  execBuild = defaultRunner,
  allowRetrySameVersion = false,
} = {}) {
  const pkgPath = path.join(desktopRoot, "package.json");
  const releaseDir = path.join(desktopRoot, "release");
  const manifestsDir = path.join(releaseDir, "manifests");
  const lockPath = path.join(releaseDir, ".build.lock");
  const statePath = path.join(releaseDir, ".release-state.json");

  fs.mkdirSync(releaseDir, { recursive: true });

  // Acquire exclusive build lock to prevent parallel version collisions
  let lockFd = null;
  try {
    lockFd = fs.openSync(lockPath, "wx");
    fs.writeSync(lockFd, `${process.pid}\n`);
  } catch {
    throw new Error("Another release build is already in progress (.build.lock exists).");
  }

  const pkg = readJson(pkgPath);
  const previousVersion = String(pkg.version || "").trim();
  const targetVersion = nextVersion(previousVersion);
  const installerName = `Only Mehek Setup ${targetVersion}.exe`;
  const installerPath = path.join(releaseDir, installerName);
  const exePath = path.join(releaseDir, "win-unpacked", "Only Mehek.exe");

  try {
    // Check existing artifact conflict
    let prevState = null;
    if (fs.existsSync(statePath)) {
      try {
        prevState = readJson(statePath);
      } catch {
        prevState = null;
      }
    }
    const isControlledRetry =
      allowRetrySameVersion ||
      (prevState && prevState.status === "failed" && prevState.targetVersion === targetVersion);

    if (fs.existsSync(installerPath) && !isControlledRetry) {
      throw new Error(
        `Artifact conflict: '${installerName}' already exists. Refusing to overwrite.`
      );
    }

    writeJson(statePath, {
      previousVersion,
      targetVersion,
      status: "in_progress",
      startedAt: new Date().toISOString(),
    });

    // Synchronize authoritative version in package.json before packaging
    pkg.version = targetVersion;
    writeJson(pkgPath, pkg);

    const buildOk = execBuild("npm", ["run", "build"], desktopRoot);
    if (!buildOk) {
      throw new Error("Renderer / Electron TypeScript build failed.");
    }

    const packOk = execBuild("npx", ["electron-builder", "--win"], desktopRoot);
    if (!packOk) {
      throw new Error("electron-builder Windows packaging failed.");
    }

    if (!fs.existsSync(installerPath)) {
      throw new Error(`Expected installer not found after packaging: ${installerPath}`);
    }
    if (!fs.existsSync(exePath)) {
      throw new Error(`Expected executable not found after packaging: ${exePath}`);
    }

    const manifest = {
      product: "Only Mehek",
      publisher: "Openroot Systems",
      version: targetVersion,
      previous_version: previousVersion,
      build_type: "production",
      platform: process.platform,
      architecture: "x64",
      build_status: "success",
      timestamp: new Date().toISOString(),
      artifacts: [installerName, "win-unpacked/Only Mehek.exe"],
    };

    const manifestPath = path.join(manifestsDir, `release-${targetVersion}.json`);
    writeJson(manifestPath, manifest);
    writeJson(statePath, {
      previousVersion,
      targetVersion,
      status: "success",
      completedAt: new Date().toISOString(),
    });

    return {
      ok: true,
      previousVersion,
      version: targetVersion,
      installerPath,
      exePath,
      manifestPath,
    };
  } catch (err) {
    // Rollback package.json version on any failure so failed build never consumes a version
    const rollbackPkg = readJson(pkgPath);
    rollbackPkg.version = previousVersion;
    writeJson(pkgPath, rollbackPkg);

    writeJson(statePath, {
      previousVersion,
      targetVersion,
      status: "failed",
      error: err instanceof Error ? err.message : String(err),
      failedAt: new Date().toISOString(),
    });
    throw err;
  } finally {
    if (lockFd !== null) {
      try {
        fs.closeSync(lockFd);
      } catch {
        // ignore
      }
    }
    if (fs.existsSync(lockPath)) {
      try {
        fs.unlinkSync(lockPath);
      } catch {
        // ignore
      }
    }
  }
}

// Run directly when invoked as CLI: `node scripts/release.mjs`
if (process.argv[1] && path.resolve(process.argv[1]) === __filename) {
  const result = runReleaseBuild();
  console.log(
    `Release build succeeded: ${result.previousVersion} -> ${result.version}\n` +
      `Installer: ${result.installerPath}\n` +
      `Executable: ${result.exePath}\n` +
      `Manifest: ${result.manifestPath}`
  );
}
