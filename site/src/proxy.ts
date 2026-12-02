import { NextResponse, type NextRequest } from "next/server";

const LOCAL_HOSTS = new Set(["localhost", "127.0.0.1", "[::1]"]);
const PUBLIC_PATHS = new Set(["/try", "/favicon.ico"]);

// Visitors through the public tunnel may only use the Try page and its check.
// The rest (reference run, debug images of the bundled photos) is for this machine.
// The Host header can be faked, so this does not keep out LAN devices: binding to 127.0.0.1 (package.json) does.
export function proxy(req: NextRequest) {
  const host = (req.headers.get("host") ?? "").replace(/:\d+$/, "");
  const isPublic = req.headers.has("cf-ray") || !LOCAL_HOSTS.has(host);
  if (!isPublic) return NextResponse.next();

  const { pathname } = req.nextUrl;
  if (PUBLIC_PATHS.has(pathname) || pathname.startsWith("/_next/")) return NextResponse.next();
  // Send the bare link to the Try page. Not a rewrite: with -H 127.0.0.1 Next treats its own "localhost" rewrite URL
  // as another site. A redirect is sent as a relative path, so it needs no knowledge of the public hostname.
  if (pathname === "/") return NextResponse.redirect(new URL("/try", req.url));
  return new NextResponse("Not found", { status: 404 });
}

export const config = {
  // /api/verify is public and validates itself. Keep it out of this matcher: Next cuts every body that passes
  // through the proxy to proxyClientMaxBodySize (1 KB, next.config.ts), so photo uploads would arrive broken.
  matcher: ["/((?!api/verify|_next/static|_next/image).*)"],
};
