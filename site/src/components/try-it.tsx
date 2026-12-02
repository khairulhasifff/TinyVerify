"use client";

import { useEffect, useRef, useState } from "react";
import type { RunResult } from "@/lib/parse-log";

type Verify = RunResult;
type Photo = { file: File; url: string };
type Slot = "a" | "b";

const LABEL: Record<Slot, string> = { a: "ID photo", b: "Selfie" };
const NOUN: Record<Slot, string> = { a: "ID photo", b: "selfie" }; // mid-sentence form keeps "ID" capitalized
// 1024 px keeps face detection reliable (640 px broke it in tests) while staying fast.
// The worker refuses more than 1024 x 1024 pixels (tinyverify.ts): raise both together.
const MAX_SIDE = 1024;

// Downscale big phone photos before upload; createImageBitmap applies EXIF rotation.
async function prepare(blob: Blob): Promise<File> {
  const bmp = await createImageBitmap(blob);
  const k = Math.min(1, MAX_SIDE / Math.max(bmp.width, bmp.height));
  const c = document.createElement("canvas");
  c.width = Math.round(bmp.width * k);
  c.height = Math.round(bmp.height * k);
  c.getContext("2d")!.drawImage(bmp, 0, 0, c.width, c.height);
  bmp.close();
  const out = await new Promise<Blob>((res, rej) => c.toBlob((b) => (b ? res(b) : rej(new Error("encode"))), "image/jpeg", 0.92));
  return new File([out], "photo.jpg", { type: "image/jpeg" });
}

function failureText(r: Verify): string {
  const which = r.failure?.image === "A" ? "ID photo" : r.failure?.image === "B" ? "selfie" : "photo";
  if (r.failure?.reason === "no-face")
    return `We couldn't find a face in the ${which}. Use a clear photo facing the camera, in good light.`;
  if (r.failure?.reason === "unreadable") return `We couldn't open the ${which}. Try another photo.`;
  return "Something went wrong. Try other photos.";
}

function Camera({ onShot, onClose }: { onShot: (f: File) => void; onClose: () => void }) {
  const video = useRef<HTMLVideoElement>(null);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    let stream: MediaStream | null = null;
    let closed = false;
    const stop = () => stream?.getTracks().forEach((t) => t.stop());
    const md = navigator.mediaDevices; // undefined outside a secure context
    (md ? md.getUserMedia({ video: { facingMode: "user", width: { ideal: 1280 } } }) : Promise.reject())
      .then((s) => {
        stream = s;
        if (closed) stop(); // permission was granted after Cancel
        else if (video.current) video.current.srcObject = s;
      })
      .catch(() => {
        if (!closed) setError("Camera not available. Allow camera access, or add a photo instead.");
      });
    return () => {
      closed = true;
      stop();
    };
  }, []);

  async function shoot() {
    const v = video.current;
    if (!v || !v.videoWidth) return;
    const c = document.createElement("canvas");
    c.width = v.videoWidth;
    c.height = v.videoHeight;
    c.getContext("2d")!.drawImage(v, 0, 0);
    const blob = await new Promise<Blob | null>((r) => c.toBlob(r, "image/jpeg", 0.92));
    // React clears the ref when the camera closes, so a photo that arrives after Cancel is dropped.
    if (blob && video.current) onShot(new File([blob], "selfie.jpg", { type: "image/jpeg" }));
  }

  return (
    <div>
      {error ? (
        <p className="flex aspect-square w-full items-center justify-center rounded-2xl border border-rule bg-panel p-4 text-center text-sm text-fail">{error}</p>
      ) : (
        // Mirrored preview feels natural; the captured photo is not mirrored.
        <video ref={video} autoPlay playsInline muted className="aspect-square w-full -scale-x-100 rounded-2xl bg-ink object-cover" />
      )}
      <div className="mt-3 flex items-baseline justify-between gap-3">
        {!error ? (
          <button onClick={shoot} className="font-medium text-id-blue hover:underline hover:underline-offset-4">
            Take photo
          </button>
        ) : <span />}
        <button onClick={onClose} className="text-sm text-slate hover:underline hover:underline-offset-4">
          Cancel
        </button>
      </div>
    </div>
  );
}

function PhotoSlot({ slot, photo, onPick, disabled }: { slot: Slot; photo: Photo | null; onPick: (f: File) => void; disabled: boolean }) {
  const input = useRef<HTMLInputElement>(null);
  const [camera, setCamera] = useState(false);

  return (
    <div>
      {camera ? (
        <Camera
          onShot={(f) => {
            setCamera(false);
            onPick(f);
          }}
          onClose={() => setCamera(false)}
        />
      ) : (
        <button
          onClick={() => input.current?.click()}
          disabled={disabled}
          aria-label={photo ? `Replace ${LABEL[slot]}` : `Add ${LABEL[slot]}`}
          className="group relative flex aspect-square w-full items-center justify-center overflow-hidden rounded-2xl border border-dashed border-rule bg-panel transition-colors hover:border-id-blue disabled:opacity-60"
        >
          {photo ? (
            // eslint-disable-next-line @next/next/no-img-element -- local blob preview
            <img src={photo.url} alt="" className="h-full w-full object-cover" />
          ) : (
            <span className="text-slate group-hover:text-id-blue">
              <span aria-hidden className="block text-4xl font-light">+</span>
              <span className="mt-1 block">Add {NOUN[slot]}</span>
            </span>
          )}
        </button>
      )}
      {!camera && (
        <div className="mt-3 flex items-baseline justify-between gap-3">
          <span className="font-medium">{LABEL[slot]}</span>
          <button onClick={() => setCamera(true)} disabled={disabled} className="text-sm text-id-blue hover:underline hover:underline-offset-4 disabled:opacity-50">
            Use camera
          </button>
          <input
            ref={input}
            type="file"
            accept="image/jpeg,image/png,image/webp"
            className="sr-only"
            aria-label={`Upload ${LABEL[slot]}`}
            onChange={(e) => {
              const f = e.target.files?.[0];
              if (f) onPick(f);
              e.target.value = "";
            }}
          />
        </div>
      )}
    </div>
  );
}

export function TryIt() {
  const [photos, setPhotos] = useState<Record<Slot, Photo | null>>({ a: null, b: null });
  const [busy, setBusy] = useState(false);
  const [result, setResult] = useState<Verify | null>(null);
  const [error, setError] = useState<string | null>(null);

  // Revoke preview URLs when a photo is replaced or the section unmounts.
  const urls = useRef<string[]>([]);
  useEffect(() => () => urls.current.forEach((u) => URL.revokeObjectURL(u)), []);

  // Latest pick per slot and latest check; anything that finishes with an older number is ignored.
  const latest = useRef({ a: 0, b: 0, check: 0 });

  async function pick(slot: Slot, raw: File) {
    const id = ++latest.current[slot];
    latest.current.check++; // a check still running is about the old photo
    setBusy(false);
    setError(null);
    setResult(null);
    // Functional updates: two photos picked close together must not overwrite each other.
    setPhotos((p) => {
      if (p[slot]) URL.revokeObjectURL(p[slot]!.url);
      return { ...p, [slot]: null };
    });
    let file: File;
    try {
      file = await prepare(raw);
    } catch {
      if (id === latest.current[slot]) setError(`We couldn't open that ${NOUN[slot]}. Try another photo.`);
      return;
    }
    if (id !== latest.current[slot]) return;
    const url = URL.createObjectURL(file);
    urls.current.push(url);
    setPhotos((p) => ({ ...p, [slot]: { file, url } }));
  }

  async function verify() {
    const { a, b } = photos;
    if (!a || !b) return;
    const id = ++latest.current.check;
    setBusy(true);
    setError(null);
    setResult(null);
    const body = new FormData();
    body.append("a", a.file);
    body.append("b", b.file);
    try {
      const res = await fetch("/api/verify", { method: "POST", body });
      const json = await res.json();
      if (id !== latest.current.check) return;
      if ("error" in json) setError(json.error);
      else setResult(json as Verify);
    } catch {
      if (id === latest.current.check) setError("We couldn't reach the service. Try again in a moment.");
    } finally {
      if (id === latest.current.check) setBusy(false); // otherwise pick() already did
    }
  }

  function reset() {
    Object.values(photos).forEach((p) => p && URL.revokeObjectURL(p.url));
    setPhotos({ a: null, b: null });
    setResult(null);
    setError(null);
  }

  const matched = result?.ok ? result.same : null;

  return (
    <div className="grid gap-8">
      <div className="grid grid-cols-2 gap-4 sm:gap-6">
        <PhotoSlot slot="a" photo={photos.a} onPick={(f) => pick("a", f)} disabled={busy} />
        <PhotoSlot slot="b" photo={photos.b} onPick={(f) => pick("b", f)} disabled={busy} />
      </div>

      {matched == null && (
        <button
          onClick={verify}
          disabled={!photos.a || !photos.b || busy}
          className="h-14 w-full rounded-2xl bg-id-blue text-lg font-medium text-white transition-[transform,opacity] active:translate-y-px disabled:opacity-40"
        >
          {busy ? "Checking…" : "Compare"}
        </button>
      )}

      <div role="status" aria-live="polite" className="flex min-h-16 flex-col items-center justify-center">
        {error && <p className="text-center text-fail">{error}</p>}
        {result && !result.ok && <p className="text-center text-fail">{failureText(result)}</p>}
        {matched != null && (
          <div className="text-center">
            <p className={`text-4xl font-semibold sm:text-5xl ${matched ? "text-pass" : "text-fail"}`}>
              {matched ? "Same person" : "Not the same person"}
            </p>
            <button onClick={reset} className="mt-6 text-id-blue hover:underline hover:underline-offset-4">
              Try other photos
            </button>
          </div>
        )}
      </div>

      <p className="text-center text-sm text-slate">
        Your photos are deleted right after the check. This is a demo, so don&apos;t rely on it for real identity checks.
      </p>
    </div>
  );
}

