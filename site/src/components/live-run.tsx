"use client";

import { useState } from "react";
import type { RunResult } from "@/lib/parse-log";

type State = { kind: "idle" } | { kind: "running" } | { kind: "done"; r: RunResult; stamp: number } | { kind: "error"; message: string };

const images = [
  { label: "Image A, detected", name: "person_a_detected_face.jpg" },
  { label: "Image A, cropped", name: "person_a_cropped_face.jpg" },
  { label: "Image B, detected", name: "person_b_detected_face.jpg" },
  { label: "Image B, cropped", name: "person_b_cropped_face.jpg" },
];

export function LiveRun() {
  const [state, setState] = useState<State>({ kind: "idle" });
  const [threshold, setThreshold] = useState(0.6);

  async function run() {
    setState({ kind: "running" });
    try {
      const res = await fetch("/api/run", { method: "POST" });
      const r = (await res.json()) as RunResult;
      setState({ kind: "done", r, stamp: Date.now() });
      if (r.threshold != null) setThreshold(r.threshold);
    } catch {
      setState({ kind: "error", message: "Could not reach the site server. Check that npm run dev is running." });
    }
  }

  const r = state.kind === "done" ? state.r : null;
  const sim = r?.similarity ?? null;

  return (
    <div className="grid gap-6">
      <div className="flex flex-wrap items-center gap-4">
        <button
          onClick={run}
          disabled={state.kind === "running"}
          className="h-11 rounded-md bg-id-blue px-5 font-medium text-white transition-[transform,opacity] active:translate-y-px disabled:opacity-60"
        >
          {state.kind === "running" ? "Running TinyVerify.exe…" : "Run TinyVerify.exe"}
        </button>
        <p className="text-sm text-slate">
          Runs the compiled binary on <code className="font-mono text-[13px]">data/person_a.jpg</code> and{" "}
          <code className="font-mono text-[13px]">data/person_b.jpg</code>. Takes a few seconds.
        </p>
      </div>

      <p role="status" aria-live="polite" className="sr-only">
        {state.kind === "done" && (r?.ok ? `Finished. Similarity ${sim}. ${r.same ? "Same" : "Different"} identity.` : "The run failed.")}
        {state.kind === "error" && state.message}
      </p>
      {state.kind === "error" && <p className="text-fail">{state.message}</p>}

      {r && (
        <>
          <dl className="grid grid-cols-2 gap-px overflow-hidden rounded-md border border-rule bg-rule sm:grid-cols-4">
            {[
              ["Exit code", String(r.exitCode)],
              ["Wall time", `${(r.ms / 1000).toFixed(2)} s`],
              ["Cosine similarity", sim?.toString() ?? "n/a"],
              [`Result at ${r.threshold ?? "?"}`, r.same == null ? "n/a" : r.same ? "SAME" : "DIFFERENT"],
            ].map(([k, v]) => (
              <div key={k} className="bg-panel px-4 py-3">
                <dt className="text-xs text-slate">{k}</dt>
                <dd className="mt-1 font-mono text-lg">{v}</dd>
              </div>
            ))}
          </dl>

          {sim != null && (
            <div className="rounded-md border border-rule bg-panel p-5">
              <label htmlFor="thr" className="flex flex-wrap items-baseline justify-between gap-2 text-sm">
                <span>Try another threshold</span>
                <span className="font-mono">
                  {sim.toFixed(4)} {sim >= threshold ? "≥" : "<"} {threshold.toFixed(2)} →{" "}
                  <strong className={sim >= threshold ? "text-pass" : "text-fail"}>{sim >= threshold ? "SAME" : "DIFFERENT"}</strong>
                </span>
              </label>
              <input
                id="thr"
                type="range"
                min={-1}
                max={1}
                step={0.01}
                value={threshold}
                onChange={(e) => setThreshold(Number(e.target.value))}
                className="mt-4 w-full accent-id-blue"
              />
              <div className="relative mt-1 h-4 font-mono text-[11px] text-slate">
                <span className="absolute left-0">−1</span>
                <span className="absolute -translate-x-1/2" style={{ left: `${((sim + 1) / 2) * 100}%` }}>▲ score</span>
                <span className="absolute right-0">1</span>
              </div>
              <p className="mt-3 text-sm text-slate">
                The decision in <code className="font-mono text-[13px]">verify_pair()</code> is <code className="font-mono text-[13px]">similarity &gt;= threshold</code>. The default 0.60 is not calibrated yet.
              </p>
            </div>
          )}

          <ul className="grid grid-cols-2 gap-4 lg:grid-cols-4">
            {images.map((img) => (
              <li key={img.name}>
                {/* eslint-disable-next-line @next/next/no-img-element -- artifact written by the C++ run */}
                <img
                  src={`/api/artifact/${img.name}?t=${state.kind === "done" ? state.stamp : 0}`}
                  alt={img.label}
                  className="aspect-square w-full rounded-md border border-rule bg-panel object-contain"
                />
                <p className="mt-1.5 text-sm text-slate">{img.label}</p>
              </li>
            ))}
          </ul>

          <details className="rounded-md border border-rule bg-ink text-[#d6dde6]" open={!r.ok}>
            <summary className="cursor-pointer px-4 py-3 text-sm">Console output ({r.log.split("\n").length} lines)</summary>
            <pre className="max-h-96 overflow-auto border-t border-white/10 px-4 py-3 font-mono text-[12.5px] leading-relaxed">{r.log}</pre>
          </details>
        </>
      )}
    </div>
  );
}
