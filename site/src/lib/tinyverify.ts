import "server-only";
import { execFile, spawn, type ChildProcessWithoutNullStreams } from "node:child_process";
import { existsSync } from "node:fs";
import { mkdtemp, readdir, rm, writeFile } from "node:fs/promises";
import os from "node:os";
import path from "node:path";
import { parseLog, type RunResult } from "./parse-log";

// The binary resolves data/ and models/ relative to its working directory. Prefer the optimized build.
const buildRoot = path.resolve(process.cwd(), "..", "out", "build");
export const BUILD_DIR =
  process.env.TINYVERIFY_BUILD_DIR ??
  (existsSync(path.join(buildRoot, "x64-Release")) ? path.join(buildRoot, "x64-Release") : path.join(buildRoot, "x64-Debug"));
const EXE = path.join(BUILD_DIR, process.platform === "win32" ? "TinyVerify.exe" : "TinyVerify");

export const ARTIFACTS = [
  "person_a_detected_face.jpg",
  "person_a_cropped_face.jpg",
  "person_b_detected_face.jpg",
  "person_b_cropped_face.jpg",
] as const;

export type { RunResult } from "./parse-log";

function exec(args: string[]): Promise<RunResult> {
  return new Promise((resolve) => {
    const start = Date.now();
    execFile(EXE, args, { cwd: BUILD_DIR, timeout: 60_000, windowsHide: true }, (err, stdout, stderr) => {
      const log = `${stdout}${stderr ? `\n${stderr}` : ""}`;
      const code = err ? (typeof err.code === "number" ? err.code : -1) : 0;
      resolve({ ok: code === 0, exitCode: code, ms: Date.now() - start, log: log || String(err?.message ?? ""), ...parseLog(log) });
    });
  });
}

let demoRun: Promise<RunResult> | null = null;

// Bundled demo pair: concurrent callers share one run since inputs and output/ are fixed.
export function runTinyVerify(): Promise<RunResult> {
  demoRun ??= exec([]).finally(() => {
    demoRun = null;
  });
  return demoRun;
}

/**
 * One long-lived `TinyVerify --serve` process: the model loads once, so a check
 * costs only detection + two inferences. Restarts itself after a crash or timeout.
 * Callers must send one request at a time (verifyPair's queue does that).
 */
class Worker {
  private proc: ChildProcessWithoutNullStreams | null = null;
  private ready: Promise<void> | null = null;
  private pending: { resolve: (block: string) => void; reject: (e: Error) => void } | null = null;
  private buf = "";

  private start(): Promise<void> {
    if (this.ready) return this.ready;
    // Outside the promise: if spawn throws, nothing is stored and the next call tries again.
    const p = spawn(EXE, ["--serve"], {
      cwd: BUILD_DIR,
      windowsHide: true,
      // A small file can decode to gigabytes; OpenCV refuses images above this many pixels.
      // 1024 x 1024: try-it.tsx shrinks every photo to MAX_SIDE = 1024 first. Raise both together.
      env: { ...process.env, OPENCV_IO_MAX_IMAGE_PIXELS: String(1024 * 1024) },
    });
    this.proc = p;
    this.ready = new Promise<void>((resolve, reject) => {
      let up = false;
      const startTimer = setTimeout(() => {
        p.kill();
        fail(new Error("TinyVerify worker did not start in time"));
      }, 60_000);
      p.stdout.setEncoding("utf8");
      p.stdout.on("data", (chunk: string) => {
        if (this.proc !== p) return; // late output of a dead worker must not reach the next one
        this.buf += chunk;
        let m: RegExpMatchArray | null;
        while ((m = this.buf.match(/^(READY|<<END>>)\r?\n/m))) {
          const block = this.buf.slice(0, m.index);
          this.buf = this.buf.slice(m.index! + m[0].length);
          if (m[1] === "READY") {
            up = true;
            clearTimeout(startTimer);
            resolve();
          } else {
            const done = this.pending;
            this.pending = null;
            done?.resolve(block);
          }
        }
      });
      p.stderr.resume(); // serve mode writes errors to stdout; drain anything else
      const fail = (err: Error) => {
        clearTimeout(startTimer);
        if (this.proc !== p) return;
        this.proc = null;
        this.ready = null;
        this.buf = "";
        if (!up) reject(err);
        const done = this.pending;
        this.pending = null;
        done?.reject(err);
      };
      p.stdin.on("error", () => p.kill()); // write to a dying worker (EPIPE): the exit handler rejects
      p.on("error", fail);
      p.on("exit", (code) => fail(new Error(`TinyVerify worker exited (${code})`)));
    });
    return this.ready;
  }

  async ask(line: string, timeoutMs = 20_000): Promise<string> {
    if (/[\r\n]/.test(line)) throw new Error("Request line must not contain newlines");
    await this.start();
    const proc = this.proc!;
    return new Promise((resolve, reject) => {
      const timer = setTimeout(() => proc.kill(), timeoutMs); // the exit handler rejects
      this.pending = {
        resolve: (b) => (clearTimeout(timer), resolve(b)),
        reject: (e) => (clearTimeout(timer), reject(e)),
      };
      proc.stdin.write(`${line}\n`);
    });
  }
}

// Worker and queue live on globalThis: instrumentation and route bundles may load separate
// copies of this module, and they must share one process and one queue. Also survives dev reloads.
type Shared = { worker: Worker; queued: number; tail: Promise<unknown> };
const g = globalThis as { __tinyverify?: Shared };
const shared = (g.__tinyverify ??= { worker: new Worker(), queued: 0, tail: Promise.resolve() });
const worker = shared.worker;

// Checks run one at a time on the single worker; each takes well under a second.
const MAX_QUEUE = 8;

export class BusyError extends Error {}

function enqueue<T>(job: () => Promise<T>): Promise<T> {
  if (shared.queued >= MAX_QUEUE) return Promise.reject(new BusyError());
  shared.queued++;
  const p = shared.tail.then(job);
  shared.tail = p.catch(() => {});
  return p.finally(() => {
    shared.queued--;
  });
}

// Windows refuses the delete while a just-killed worker or a virus scanner still holds a photo open,
// so retry for about 5 s. Never throws: a failed delete is logged and tried again at the next server start.
function removeDir(dir: string): Promise<void> {
  return rm(dir, { recursive: true, force: true, maxRetries: 10, retryDelay: 100 }).catch((e) =>
    console.error("Could not delete photo folder", dir, e),
  );
}

// Photo folders left behind by a crash or power loss. Only names that mkdtemp below can produce.
// shortcut: a second server on this PC would lose its running check, add the process id to the name if two run at once.
async function removeLeftovers() {
  const names = await readdir(os.tmpdir());
  await Promise.all(
    names.filter((n) => /^tinyverify-[A-Za-z0-9]{6}$/.test(n)).map((n) => removeDir(path.join(os.tmpdir(), n))),
  );
}

// Start the worker and run one check so the first customer skips model load and first-inference cost.
// The cleanup runs inside the queue, where no request of this server can have a folder open.
export function warmUp(): Promise<unknown> {
  return enqueue(async () => {
    await removeLeftovers().catch((e) => console.error("Could not look for leftover photo folders:", e));
    await worker.ask("data/person_a.jpg\tdata/person_b.jpg");
  }).catch((e) => console.error("TinyVerify warm-up failed:", e));
}

export type Upload = { bytes: Uint8Array; ext: "jpg" | "png" | "webp" };
export type VerifyResult = RunResult;

export function verifyPair(a: Upload, b: Upload): Promise<VerifyResult> {
  return enqueue(async () => {
    // Per-request folder, deleted afterwards: customer photos are never kept or shared between runs.
    const dir = await mkdtemp(path.join(os.tmpdir(), "tinyverify-"));
    try {
      const fa = path.join(dir, `a.${a.ext}`);
      const fb = path.join(dir, `b.${b.ext}`);
      await Promise.all([writeFile(fa, a.bytes), writeFile(fb, b.bytes)]);
      const start = Date.now();
      const parsed = parseLog(await worker.ask(`${fa}\t${fb}`)); // no output dir: skip debug images
      const ok = !parsed.failure && parsed.similarity != null;
      return { ...parsed, ok, exitCode: ok ? 0 : 1, ms: Date.now() - start, log: "" };
    } finally {
      await removeDir(dir);
    }
  });
}
