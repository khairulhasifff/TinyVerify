import { readFile } from "node:fs/promises";
import path from "node:path";
import { ARTIFACTS, BUILD_DIR } from "@/lib/tinyverify";

export async function GET(_req: Request, ctx: RouteContext<"/api/artifact/[name]">) {
  const { name } = await ctx.params;
  // Allowlist only: the name never builds an arbitrary path.
  if (!(ARTIFACTS as readonly string[]).includes(name)) {
    return Response.json({ error: "Unknown artifact." }, { status: 404 });
  }
  try {
    const file = await readFile(path.join(BUILD_DIR, "output", name));
    return new Response(new Uint8Array(file), {
      headers: { "Content-Type": "image/jpeg", "Cache-Control": "no-store" },
    });
  } catch {
    return Response.json({ error: "Artifact not found. Run the pipeline first." }, { status: 404 });
  }
}
