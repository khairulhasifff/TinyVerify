"use client";

import { useEffect, useRef, useState } from "react";

const S = 112;
const PLANE = S * S; // 12,544 floats per channel
const norm = (v: number) => v / 127.5 - 1; // same as convertTo(CV_32FC3, 1/127.5, -1.0)

const sources = [
  { id: "a", label: "Image A crop", src: "/api/artifact/person_a_cropped_face.jpg" },
  { id: "b", label: "Image B crop", src: "/api/artifact/person_b_cropped_face.jpg" },
];
const channels = [
  { c: 0, name: "R", tint: [255, 80, 80] },
  { c: 1, name: "G", tint: [60, 200, 120] },
  { c: 2, name: "B", tint: [80, 140, 255] },
];

export function TensorExplorer() {
  const [source, setSource] = useState(sources[0]);
  const [px, setPx] = useState<Uint8ClampedArray | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [pos, setPos] = useState({ x: 56, y: 56 });
  const rgbRef = useRef<HTMLCanvasElement>(null);
  const planeRefs = useRef<(HTMLCanvasElement | null)[]>([]);

  useEffect(() => {
    let cancelled = false;
    const img = new Image();
    img.onload = () => {
      if (cancelled) return;
      // shortcut: browser bilinear resampling approximates cv::resize INTER_LINEAR, not bit-exact.
      const c = document.createElement("canvas");
      c.width = c.height = S;
      const ctx = c.getContext("2d")!;
      ctx.imageSmoothingQuality = "high";
      ctx.drawImage(img, 0, 0, S, S);
      setPx(ctx.getImageData(0, 0, S, S).data);
      setError(null);
    };
    img.onerror = () => !cancelled && setError("No crop found. Run TinyVerify.exe above first.");
    img.src = `${source.src}?t=${Date.now()}`;
    return () => {
      cancelled = true;
    };
  }, [source]);

  useEffect(() => {
    if (!px) return;
    rgbRef.current?.getContext("2d")!.putImageData(new ImageData(new Uint8ClampedArray(px), S, S), 0, 0);
    channels.forEach(({ c, tint }, i) => {
      const out = new Uint8ClampedArray(PLANE * 4);
      for (let p = 0; p < PLANE; p++) {
        const v = px[p * 4 + c] / 255;
        out.set([tint[0] * v, tint[1] * v, tint[2] * v, 255], p * 4);
      }
      planeRefs.current[i]?.getContext("2d")!.putImageData(new ImageData(out, S, S), 0, 0);
    });
  }, [px]);

  const pick = (e: React.PointerEvent<HTMLCanvasElement>) => {
    const r = e.currentTarget.getBoundingClientRect();
    const x = Math.min(S - 1, Math.max(0, Math.floor(((e.clientX - r.left) / r.width) * S)));
    const y = Math.min(S - 1, Math.max(0, Math.floor(((e.clientY - r.top) / r.height) * S)));
    setPos({ x, y });
  };
  const keys = (e: React.KeyboardEvent) => {
    const d = { ArrowLeft: [-1, 0], ArrowRight: [1, 0], ArrowUp: [0, -1], ArrowDown: [0, 1] }[e.key];
    if (!d) return;
    e.preventDefault();
    setPos((p) => ({ x: Math.min(S - 1, Math.max(0, p.x + d[0])), y: Math.min(S - 1, Math.max(0, p.y + d[1])) }));
  };

  const i = pos.y * S + pos.x;
  const bytes = px ? [px[i * 4], px[i * 4 + 1], px[i * 4 + 2]] : [0, 0, 0];
  const marker = { left: `${((pos.x + 0.5) / S) * 100}%`, top: `${((pos.y + 0.5) / S) * 100}%` };
  const canvasProps = {
    width: S,
    height: S,
    onPointerMove: pick,
    onPointerDown: pick,
    className: "block w-full cursor-crosshair touch-none [image-rendering:pixelated]",
  };

  return (
    <div className="grid gap-6">
      <div className="flex flex-wrap gap-2" role="radiogroup" aria-label="Source image">
        {sources.map((s) => (
          <button
            key={s.id}
            role="radio"
            aria-checked={s.id === source.id}
            onClick={() => setSource(s)}
            className="rounded-md border border-rule px-3 py-1.5 text-sm aria-checked:border-id-blue aria-checked:bg-id-blue aria-checked:text-white"
          >
            {s.label}
          </button>
        ))}
      </div>

      {error ? (
        <p className="text-fail">{error}</p>
      ) : (
        <div className="grid gap-6 lg:grid-cols-[minmax(0,1fr)_minmax(0,1.6fr)]">
          <figure>
            <div
              className="relative overflow-hidden rounded-md border border-rule"
              tabIndex={0}
              onKeyDown={keys}
              aria-label={`Resized 112 by 112 RGB image. Selected pixel x ${pos.x}, y ${pos.y}. Use arrow keys to move.`}
            >
              <canvas ref={rgbRef} {...canvasProps} />
              <span aria-hidden className="pointer-events-none absolute size-3 -translate-x-1/2 -translate-y-1/2 rounded-full border-2 border-white shadow-[0_0_0_1px_#0e1726]" style={marker} />
            </div>
            <figcaption className="mt-2 text-sm text-slate">112 × 112 after resize and BGR → RGB (HWC view)</figcaption>
          </figure>

          <div>
            <div className="grid grid-cols-3 gap-3">
              {channels.map(({ c, name }, k) => (
                <figure key={name}>
                  <div className="relative overflow-hidden rounded-md border border-rule bg-ink">
                    <canvas ref={(el) => { planeRefs.current[k] = el; }} {...canvasProps} />
                    <span aria-hidden className="pointer-events-none absolute size-2.5 -translate-x-1/2 -translate-y-1/2 rounded-full border-2 border-white" style={marker} />
                  </div>
                  <figcaption className="mt-2 font-mono text-xs text-slate">
                    c={c} {name}, offset {(c * PLANE).toLocaleString()}
                  </figcaption>
                </figure>
              ))}
            </div>

            <table className="mt-5 w-full border-collapse font-mono text-sm">
              <caption className="mb-2 text-left font-sans text-sm text-slate">
                Pixel (x={pos.x}, y={pos.y}) in <code>tensor_buffer[c·12544 + y·112 + x]</code>
              </caption>
              <thead>
                <tr className="border-b border-rule text-left text-xs text-slate">
                  <th className="py-2 pr-3 font-normal">c</th>
                  <th className="py-2 pr-3 font-normal">byte</th>
                  <th className="py-2 pr-3 font-normal">float = byte/127.5 − 1</th>
                  <th className="py-2 font-normal">index</th>
                </tr>
              </thead>
              <tbody>
                {channels.map(({ c, name }) => (
                  <tr key={name} className="border-b border-rule">
                    <td className="py-2 pr-3">{c} {name}</td>
                    <td className="py-2 pr-3">{bytes[c]}</td>
                    <td className="py-2 pr-3">{norm(bytes[c]).toFixed(4)}</td>
                    <td className="py-2">{(c * PLANE + i).toLocaleString()}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      )}
    </div>
  );
}
