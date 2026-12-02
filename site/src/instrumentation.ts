export async function register() {
  // Warm the TinyVerify worker at server start (not during `next build`).
  if (process.env.NEXT_RUNTIME === "nodejs" && process.env.NEXT_PHASE !== "phase-production-build") {
    const { warmUp } = await import("./lib/tinyverify");
    void warmUp(); // don't block startup on model load
  }
}
