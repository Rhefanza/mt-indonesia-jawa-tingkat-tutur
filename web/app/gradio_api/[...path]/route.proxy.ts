/**
 * Proxy `/gradio_api/*` ke server Gradio di Kaggle (hanya untuk deploy Vercel dan `npm run dev`).
 *
 * Link `xxxx.gradio.live` berubah setiap kali kernel Kaggle dijalankan, jadi alamat tujuan dicari saat ada
 * permintaan (runtime), bukan saat build:
 * 1. `GRADIO_URL` jika diisi (dipakai di lokal, atau untuk memaksa satu link tertentu);
 * 2. jika kosong, pesan terakhir di topik ntfy `NTFY_TOPIC` yang dikirim kernel `demo_gradio_live`.
 *
 * File ini berakhiran `.proxy.ts` supaya diabaikan oleh `npm run build:kaggle` (static export tidak bisa memuat
 * route dinamis); `next.config.ts` hanya menambahkan ekstensi ini di mode non-export.
 */
import type { NextRequest } from "next/server";

export const runtime = "nodejs";
export const dynamic = "force-dynamic";
export const maxDuration = 60;

const GRADIO_RE = /https:\/\/[a-z0-9-]+\.gradio\.live/i;
const CACHE_MS = 60_000;
let cached: { url: string; at: number } | null = null;

async function resolveBase(): Promise<string | null> {
  const fixed = process.env.GRADIO_URL?.trim().replace(/\/+$/, "");
  if (fixed) return fixed;
  if (cached && Date.now() - cached.at < CACHE_MS) return cached.url;

  const topic = process.env.NTFY_TOPIC?.trim();
  if (!topic) return null;
  try {
    const res = await fetch(`https://ntfy.sh/${encodeURIComponent(topic)}/json?poll=1&since=12h`, { cache: "no-store" });
    if (!res.ok) return null;
    const lines = (await res.text()).split("\n").filter(Boolean);
    for (let i = lines.length - 1; i >= 0; i--) {
      try {
        const ev = JSON.parse(lines[i]) as { event?: string; message?: string };
        const m = ev.event === "message" && typeof ev.message === "string" ? GRADIO_RE.exec(ev.message) : null;
        if (m) {
          cached = { url: m[0], at: Date.now() };
          return m[0];
        }
      } catch {}
    }
  } catch {}
  return null;
}

const inactive = () =>
  Response.json({ error: "inactive" }, { status: 503, headers: { "Cache-Control": "no-store" } });

async function proxy(req: NextRequest, ctx: { params: Promise<{ path: string[] }> }) {
  const base = await resolveBase();
  if (!base) return inactive();

  const { path } = await ctx.params;
  const target = `${base}/gradio_api/${path.map(encodeURIComponent).join("/")}${req.nextUrl.search}`;
  let upstream: Response;
  try {
    upstream = await fetch(target, {
      method: req.method,
      headers: { "Content-Type": req.headers.get("content-type") ?? "application/json" },
      body: req.method === "GET" ? undefined : await req.text(),
      cache: "no-store",
    });
  } catch {
    cached = null;
    return inactive();
  }
  // Link gradio.live yang sudah mati menjawab 404/5xx; anggap demo tidak aktif dan cari ulang link berikutnya.
  if (upstream.status === 404 || upstream.status >= 500) {
    cached = null;
    return inactive();
  }
  return new Response(upstream.body, {
    status: upstream.status,
    headers: {
      "Content-Type": upstream.headers.get("content-type") ?? "application/json",
      "Cache-Control": "no-store",
    },
  });
}

export { proxy as GET, proxy as POST };
