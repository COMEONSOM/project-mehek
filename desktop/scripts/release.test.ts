import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { describe, expect, it } from "vitest";
import { nextVersion, parseVersion, resolveDirectToolInvocations, runReleaseBuild } from "./release.mjs";

function makeTempDesktop(initialVersion = "1.0.0"): string {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), "mehek-ver-"));
  fs.writeFileSync(
    path.join(dir, "package.json"),
    JSON.stringify({ name: "mehek-desktop", version: initialVersion }, null, 2),
    "utf-8"
  );
  return dir;
}

describe("Only Mehek Automatic Build Versioning System", () => {
  it("implements exact custom MAJOR.MINOR.0 progression including X.10.0 -> (X+1).0.0", () => {
    expect(nextVersion("1.0.0")).toBe("1.1.0");
    expect(nextVersion("1.1.0")).toBe("1.2.0");
    expect(nextVersion("1.8.0")).toBe("1.9.0");
    expect(nextVersion("1.9.0")).toBe("1.10.0");
    expect(nextVersion("1.10.0")).toBe("2.0.0");
    expect(nextVersion("2.9.0")).toBe("2.10.0");
    expect(nextVersion("2.10.0")).toBe("3.0.0");
  });

  it("rejects invalid version strings, non-zero patch, and minor > 10", () => {
    expect(() => parseVersion("1.0.1")).toThrow(/PATCH=0/);
    expect(() => parseVersion("1.11.0")).toThrow(/Invalid MINOR/);
    expect(() => parseVersion("1.0")).toThrow(/Invalid version format/);
    expect(() => parseVersion("v1.0.0")).toThrow(/Invalid version format/);
  });

  it("rolls back package.json on build failure and reuses the same next version on retry", () => {
    const tmp = makeTempDesktop("1.0.0");
    try {
      // Simulate packaging failure
      expect(() =>
        runReleaseBuild({
          desktopRoot: tmp,
          execBuild: (cmd) => {
            if (cmd === "npx") return false;
            return true;
          },
        })
      ).toThrow(/packaging failed/);

      // Must roll back to 1.0.0
      const afterFail = JSON.parse(fs.readFileSync(path.join(tmp, "package.json"), "utf-8"));
      expect(afterFail.version).toBe("1.0.0");

      // Retry succeeds and produces 1.1.0
      const res = runReleaseBuild({
        desktopRoot: tmp,
        execBuild: (cmd) => {
          if (cmd === "npx") {
            const rel = path.join(tmp, "release");
            fs.mkdirSync(path.join(rel, "win-unpacked"), { recursive: true });
            fs.writeFileSync(path.join(rel, "Only Mehek Setup 1.1.0.exe"), "stub");
            fs.writeFileSync(path.join(rel, "win-unpacked", "Only Mehek.exe"), "stub");
          }
          return true;
        },
      });
      expect(res.version).toBe("1.1.0");
      const afterOk = JSON.parse(fs.readFileSync(path.join(tmp, "package.json"), "utf-8"));
      expect(afterOk.version).toBe("1.1.0");

      const manifest = JSON.parse(fs.readFileSync(res.manifestPath, "utf-8"));
      expect(manifest.product).toBe("Only Mehek");
      expect(manifest.publisher).toBe("Openroot Systems");
      expect(manifest.version).toBe("1.1.0");
      expect(manifest.build_status).toBe("success");
    } finally {
      fs.rmSync(tmp, { recursive: true, force: true });
    }
  });

  it("prevents concurrent builds via lockfile and prevents silent overwrite of existing artifacts", () => {
    const tmp = makeTempDesktop("1.9.0");
    try {
      const rel = path.join(tmp, "release");
      fs.mkdirSync(rel, { recursive: true });
      fs.writeFileSync(path.join(rel, "Only Mehek Setup 1.10.0.exe"), "existing");

      expect(() => runReleaseBuild({ desktopRoot: tmp, execBuild: () => true })).toThrow(
        /Artifact conflict/
      );

      // Lockfile conflict
      fs.writeFileSync(path.join(rel, ".build.lock"), "9999");
      expect(() => runReleaseBuild({ desktopRoot: tmp, execBuild: () => true })).toThrow(
        /already in progress/
      );
    } finally {
      fs.rmSync(tmp, { recursive: true, force: true });
    }
  });

  it("resolves direct Node CLI invocations without shell:true for build and electron-builder", () => {
    const desktopRoot = path.resolve(__dirname, "..");
    const buildSteps = resolveDirectToolInvocations("npm", ["run", "build"], desktopRoot);
    expect(buildSteps).toHaveLength(2);
    expect(buildSteps[0].command).toBe(process.execPath);
    expect(buildSteps[0].args[0]).toMatch(/vite[\\/]bin[\\/]vite\.js$/);
    expect(buildSteps[1].command).toBe(process.execPath);
    expect(buildSteps[1].args[0]).toMatch(/typescript[\\/]bin[\\/]tsc$/);

    const packSteps = resolveDirectToolInvocations("npx", ["electron-builder", "--win"], desktopRoot);
    expect(packSteps).toHaveLength(1);
    expect(packSteps[0].command).toBe(process.execPath);
    expect(packSteps[0].args[0]).toMatch(/electron-builder[\\/]cli\.js$/);
    expect(packSteps[0].args.slice(1)).toEqual(["--win"]);
  });
});
