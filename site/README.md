# TinyVerify site

Technical demo site for TinyVerify. Runs the real compiled binary and explains the pipeline.

```bash
npm install
npm run dev      # http://127.0.0.1:3000 (this PC only)
npm test         # log parser self-check
```

Needs a built `TinyVerify.exe` in `../out/build/x64-Release` (used first, much faster) or `../out/build/x64-Debug`, or set `TINYVERIFY_BUILD_DIR`.

| Path | What it does |
|---|---|
| `src/instrumentation.ts` | On server start, launches one `TinyVerify.exe --serve` worker and runs a warm-up check, so the model is loaded before the first visitor. |
| `POST /api/verify` | Form fields `a` (ID photo) and `b` (selfie), JPEG/PNG/WebP by magic bytes, 3 MB and 1024 × 1024 pixels each (the page shrinks photos to fit). The upload must arrive within 30 s (408 after that). Forms with more than a few parts or over 4 KB of headers in a part get 400 before parsing. Writes them to a fresh temp folder, sends one line to the warm worker, returns only the parsed result (no images), then deletes the folder. If Windows blocks the delete it retries for about 5 s, then logs it; leftover folders are deleted at the next server start, so run one server at a time. About 0.7 s per check. One check at a time, at most 8 running or queued, 32 requests in total and 2 per tunnel visitor (by IP address), uploads included (503 after that). The worker restarts itself on the next check after a crash, a 20 s check timeout or a 60 s startup timeout. |
| `POST /api/run` | Runs `TinyVerify.exe` with fixed arguments, one run at a time, 60 s timeout. Returns the parsed result and the full log. |
| `GET /api/artifact/[name]` | Serves one of the four debug JPEGs from `output/`. Allowlist only. |
| `src/lib/parse-log.ts` | Parses the binary's console output (similarity, threshold, verdict, boxes, ONNX names). |
| `src/components/tensor-explorer.tsx` | Rebuilds the 112×112 CHW tensor in the browser. Browser resampling approximates `cv::resize`, so values may differ slightly from the C++ ones. |

It executes a Windows binary on the server, so it runs on this PC rather than a hosting service.

## Share the Try page

```powershell
npm run build
npx.cmd next start -H 127.0.0.1 -p 3230
cloudflared tunnel --no-autoupdate --url http://127.0.0.1:3230   # second terminal; prints the public https link
```

Keep `-H 127.0.0.1`: without it, any device on the same network can reach the server and fake the header that `src/proxy.ts` checks.
`src/proxy.ts` limits tunnel visitors to `/try` and `/api/verify` (plus the page's own static files); `/` redirects to `/try`.
The quick-tunnel link changes every time cloudflared starts and only works while both commands run.
