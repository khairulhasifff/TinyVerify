import { runTinyVerify } from "@/lib/tinyverify";

// Runs the compiled C++ binary with fixed arguments; no request data reaches the process.
export async function POST() {
  const result = await runTinyVerify();
  return Response.json(result, { status: result.ok ? 200 : 500 });
}
