// Parses TinyVerify.exe console output (format from src/main.cpp and src/face_verifier.cpp).
export type Box = { x: number; y: number; width: number; height: number };

export type Failure = { image: "A" | "B" | null; reason: "no-face" | "unreadable" | "other" };

export type RunResult = {
  ok: boolean;
  exitCode: number;
  ms: number;
  log: string;
  similarity: number | null;
  threshold: number | null;
  same: boolean | null;
  boxes: Box[];
  inputName: string | null;
  outputName: string | null;
  validationPassed: boolean;
  failure: Failure | null;
};

export function parseLog(log: string): Omit<RunResult, "ok" | "exitCode" | "ms" | "log"> {
  const num = (re: RegExp) => {
    const m = log.match(re);
    return m ? Number(m[1]) : null;
  };
  const verdict = log.match(/Verification result: (SAME|DIFFERENT) identity/);
  const boxes = [...log.matchAll(/Bounding box: x=(\d+), y=(\d+), width=(\d+), height=(\d+)/g)].map(
    (m) => ({ x: +m[1], y: +m[2], width: +m[3], height: +m[4] }),
  );
  const failedOn = log.match(/Failed to generate embedding (A|B)./)?.[1] as "A" | "B" | undefined;
  const failure: Failure | null = log.includes("[SYSTEM-ERROR]")
    ? {
        image: failedOn ?? null,
        reason: log.includes("No face detected") ? "no-face" : log.includes("Could not read image") ? "unreadable" : "other",
      }
    : null;
  return {
    failure,
    similarity: num(/Two-image cosine similarity: (-?[\d.]+(?:e-?\d+)?)/),
    threshold: num(/Verification threshold: ([\d.]+)/),
    same: verdict ? verdict[1] === "SAME" : null,
    boxes,
    inputName: log.match(/ONNX Input Name: (\S+)/)?.[1] ?? null,
    outputName: log.match(/ONNX Output Name: (\S+)/)?.[1] ?? null,
    validationPassed: log.includes("Preprocessing color/layout validation: PASSED"),
  };
}
