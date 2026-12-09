/**
 * Memanggil endpoint demo Gradio (`translate_one`, `translate_rev`) lewat REST API-nya.
 * Path relatif: di Kaggle halaman disajikan oleh server Gradio sendiri (origin sama),
 * di Vercel dan localhost diteruskan oleh app/gradio_api/[...path]/route.proxy.ts.
 */

const LEVEL_LABEL: Record<string, string> = {
  "jv-x-ngoko": "Ngoko",
  "jv-x-krama": "Krama",
  "jv-x-kramaalus": "Krama Alus",
};

async function callGradio(fn: string, data: unknown[], signal?: AbortSignal): Promise<unknown[]> {
  let start: Response;
  try {
    start = await fetch(`/gradio_api/call/${fn}`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ data }),
      signal,
    });
  } catch (e) {
    if ((e as Error).name === "AbortError") throw e;
    throw new Error("Server demo tidak bisa dihubungi.");
  }
  if (!start.ok) {
    throw new Error(
      start.status === 503
        ? "Demo sedang tidak aktif. Model dijalankan di Kaggle hanya saat demo berlangsung."
        : start.status === 404
          ? "Server demo tidak ditemukan. Link mungkin sudah mati."
          : `Server menolak permintaan (${start.status}).`,
    );
  }
  const { event_id } = (await start.json()) as { event_id: string };

  // Hasil dikirim sebagai server-sent events; ambil event "complete" atau "error".
  const res = await fetch(`/gradio_api/call/${fn}/${event_id}`, { signal });
  if (res.status === 503) throw new Error("Demo sedang tidak aktif. Model dijalankan di Kaggle hanya saat demo berlangsung.");
  const body = await res.text();
  for (const ev of body.split("\n\n")) {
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
  throw new Error("Server demo tidak mengembalikan hasil.");
}

/** Indonesia → Jawa (tingkat dari kode locale) atau Jawa → Indonesia. Mengembalikan [terjemahan, info]. */
export async function translate(text: string, from: string, to: string, signal?: AbortSignal) {
  if (from === "id" && LEVEL_LABEL[to]) {
    return (await callGradio("translate_one", [text, LEVEL_LABEL[to]], signal)) as [string, string];
  }
  if (LEVEL_LABEL[from] && to === "id") {
    return (await callGradio("translate_rev", [text], signal)) as [string, string];
  }
  throw new Error("Pasangan bahasa tidak didukung.");
}
