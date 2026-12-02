import { after } from "next/server";
import { BusyError, verifyPair, type Upload } from "@/lib/tinyverify";

const MAX_ACTIVE = 32; // requests being received or checked, all visitors together
const MAX_PER_VISITOR = 2;
const MAX_BYTES = 3 * 1024 * 1024; // the page sends JPEGs of at most 1024 x 1024, which is 3 MB even uncompressed
const MAX_BODY = 2 * MAX_BYTES + 64 * 1024; // two photos plus form overhead
const RECEIVE_MS = 30_000; // for the whole body, so a stalled upload cannot keep its slot
const TOO_LARGE = "The photos are too large. Use smaller photos.";
const NOT_A_FORM = "Send two photos as form fields a and b.";
const BUSY = "It's busy right now. Try again in a few seconds.";

// Trust the file's magic bytes, not its name or declared type.
function sniff(b: Uint8Array): Upload["ext"] | null {
  if (b[0] === 0xff && b[1] === 0xd8 && b[2] === 0xff) return "jpg";
  if (b[0] === 0x89 && b[1] === 0x50 && b[2] === 0x4e && b[3] === 0x47) return "png";
  const ascii = (s: number, e: number) => String.fromCharCode(...b.subarray(s, e));
  if (ascii(0, 4) === "RIFF" && ascii(8, 12) === "WEBP") return "webp";
  return null;
}

const bad = (status: number, error: string) => Response.json({ error }, { status });

// Bodies sit in memory before the check queue sees them, so requests are counted here too.
let active = 0;
// shortcut: counts per address, so one IPv6 visitor with many addresses gets more, key on the /64 if that is abused.
const perVisitor = new Map<string, number>();

export async function POST(req: Request) {
  // Refuse wrong or oversized bodies before buffering them.
  if (Number(req.headers.get("content-length") ?? 0) > MAX_BODY) return bad(413, TOO_LARGE);
  if (!/^multipart\/form-data/i.test(req.headers.get("content-type") ?? "")) return bad(400, NOT_A_FORM);
  const ip = req.headers.get("cf-connecting-ip"); // set by Cloudflare; local requests have none
  const mine = ip ? (perVisitor.get(ip) ?? 0) : 0;
  if (active >= MAX_ACTIVE || mine >= MAX_PER_VISITOR) return bad(503, BUSY);
  active++;
  if (ip) perVisitor.set(ip, mine + 1);
  try {
    return await check(req);
  } finally {
    active--;
    if (ip) {
      const left = perVisitor.get(ip)! - 1; // read again: it may have changed during the check
      if (left) perVisitor.set(ip, left);
      else perVisitor.delete(ip);
    }
  }
}

// formData() runs JavaScript per part and per header byte, so thousands of parts or a huge header block freeze the site.
// The page sends 3 delimiters (two photos and the end) and short headers.
function slowToParse(body: Buffer, boundary: string) {
  const delimiter = `--${boundary}`;
  let count = 0;
  for (let at = body.indexOf(delimiter); at >= 0; at = body.indexOf(delimiter, at + 1)) {
    if (++count > 8) return true;
    // The parser never reads headers past the first blank line.
    if (at + 4096 < body.length && !body.subarray(at, at + 4096).includes("\r\n\r\n")) return true;
  }
  return false;
}

async function check(req: Request) {
  let form: FormData;
  try {
    // A chunked body has no Content-Length, so count the bytes as they arrive too.
    const reader = req.body!.getReader(); // no body: throws, answered with the 400 below
    const receive = async () => {
      const chunks: Uint8Array[] = [];
      let size = 0;
      for (;;) {
        const { done, value } = await reader.read();
        if (done) return Buffer.concat(chunks);
        size += value.byteLength;
        if (size > MAX_BODY) return null;
        chunks.push(value);
      }
    };
    const body = await new Promise<Buffer<ArrayBuffer> | null | "late">((resolve, reject) => {
      const timer = setTimeout(() => resolve("late"), RECEIVE_MS);
      receive().then(resolve, reject).finally(() => clearTimeout(timer));
    });
    if (body === "late") {
      // Not reader.cancel(): on a stalled upload it waits for the next byte. This header makes Node close the socket.
      const headers = { Connection: "close" };
      return Response.json({ error: "The photos took too long to arrive. Try again." }, { status: 408, headers });
    }
    if (!body) {
      after(() => reader.cancel()); // cancelling closes the connection, so let the answer out first
      return bad(413, TOO_LARGE);
    }
    const type = req.headers.get("content-type") ?? "";
    const boundary = /;\s*boundary="?([\w'-]{1,70})"?\s*(?:;|$)/i.exec(type)?.[1];
    if (!boundary || slowToParse(body, boundary)) return bad(400, NOT_A_FORM);
    // A rebuilt header, not the visitor's: the parser must use the same boundary that was just checked.
    const headers = { "Content-Type": `multipart/form-data; boundary=${boundary}` };
    form = await new Response(body, { headers }).formData();
  } catch {
    return bad(400, NOT_A_FORM);
  }
  const uploads: Upload[] = [];
  for (const [field, label] of [["a", "ID photo"], ["b", "Selfie"]] as const) {
    const f = form.get(field);
    if (!(f instanceof File) || f.size === 0) return bad(400, `Add the ${label}.`);
    if (f.size > MAX_BYTES) return bad(413, `The ${label} is too large. Use a smaller photo.`);
    const bytes = new Uint8Array(await f.arrayBuffer());
    const ext = sniff(bytes);
    if (!ext) return bad(415, `The ${label} isn't a photo we can read. Try another one.`);
    uploads.push({ bytes, ext });
  }

  try {
    const r = await verifyPair(uploads[0], uploads[1]);
    return Response.json(r, { status: r.ok ? 200 : 422, headers: { "Cache-Control": "no-store" } });
  } catch (e) {
    if (e instanceof BusyError) return bad(503, BUSY);
    console.error("verify failed (is TinyVerify.exe built?)", e);
    return bad(500, "The check isn't available right now. Try again later.");
  }
}
