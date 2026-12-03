import { NextResponse } from "next/server";

/**
 * Proxy ke demo Gradio di Kaggle.
 * Dipanggil di server, jadi tidak ada masalah CORS dan link gradio.live cukup diganti di .env.local.
 *
 * Body: { text, from, to } dengan kode locale dari lib/levels.ts.
 * Indonesia → Jawa memakai endpoint `translate_one` (tag tingkat + rerank),
 * Jawa → Indonesia memakai `translate_rev`.
 */

const LEVEL_LABEL: Record<string, string> = {
  "jv-x-ngoko": "Ngoko",
  "jv-x-krama": "Krama",
  "jv-x-kramaalus": "Krama Alus",
};

async function callGradio(base: string, fn: string, data: unknown[]) {
  const start = await fetch(`${base}/gradio_api/call/${fn}`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ data }),
    cache: "no-store",
  });
  if (!start.ok) throw new Error(`Gradio menolak permintaan (${start.status}).`);
  const { event_id } = (await start.json()) as { event_id: string };

  // Hasil dikirim sebagai server-sent events; ambil event "complete" atau "error".
  const stream = await fetch(`${base}/gradio_api/call/${fn}/${event_id}`, { cache: "no-store" });
  const body = await stream.text();
  const events = body.split("\n\n").filter(Boolean);
  for (const ev of events) {
    const type = /^event: (\w+)/m.exec(ev)?.[1];
    const payload = /^data: (.*)$/m.exec(ev)?.[1];
    if (type === "complete" && payload) return JSON.parse(payload) as unknown[];
    if (type === "error") {
      let msg = "Terjemahan gagal.";
      try {
        const parsed = payload ? JSON.parse(payload) : null;
        if (typeof parsed === "string") msg = parsed;
      } catch {}
      throw new Error(msg);
    }
  }
  throw new Error("Gradio tidak mengembalikan hasil.");
}

export async function POST(req: Request) {
  const base = process.env.GRADIO_URL?.replace(/\/+$/, "");
  if (!base) {
    return NextResponse.json(
      { error: "GRADIO_URL belum diisi di web/.env.local." },
      { status: 500 },
    );
  }

  const { text, from, to } = (await req.json()) as { text?: string; from?: string; to?: string };
  const clean = (text ?? "").trim();
  if (!clean) return NextResponse.json({ text: "", info: "" });

  try {
    if (from === "id" && to && LEVEL_LABEL[to]) {
      const [out, info] = (await callGradio(base, "translate_one", [clean, LEVEL_LABEL[to]])) as [string, string];
      return NextResponse.json({ text: out, info });
    }
    if (from && LEVEL_LABEL[from] && to === "id") {
      const [out, info] = (await callGradio(base, "translate_rev", [clean])) as [string, string];
      return NextResponse.json({ text: out, info });
    }
    return NextResponse.json({ error: "Pasangan bahasa tidak didukung." }, { status: 400 });
  } catch (e) {
    const msg = e instanceof Error ? e.message : "Terjemahan gagal.";
    const offline = /fetch failed|ENOTFOUND|404/.test(msg);
    return NextResponse.json(
      { error: offline ? "Demo Gradio tidak bisa dihubungi. Link gradio.live mungkin sudah mati." : msg },
      { status: 502 },
    );
  }
}
