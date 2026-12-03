# Frontend demo (Next.js + shadcn)

UI alternatif untuk demo Gradio. Model tetap berjalan di kernel Kaggle `mdevian/unggah-ungguh-demo-gradio-live`;
halaman ini memanggil REST API Gradio (`/gradio_api/call/translate_one` dan `translate_rev`).

## Di Kaggle (link publik)
Build statis disajikan oleh server Gradio di path `/web/`, jadi halaman dan API berada di origin yang sama
(tanpa proxy, tanpa CORS, tanpa mengisi URL).

1. Build: `npm run build:kaggle` → folder `out/` (basePath `/web`).
2. Unggah `out/` sebagai dataset privat `mdevian/unggah-ungguh-web-ui` (folder bernama `web_ui`, lalu
   `kaggle datasets version -p . --dir-mode zip -m "..."` untuk versi baru).
3. Push kernel `kaggle/demo_gradio_live/` (isi `NTFY_TOPIC` hanya di salinan scratchpad).
   Kernel me-mount `out/` di `/web/` dan mengirim link `https://xxxx.gradio.live/web/` ke ntfy.

## Lokal (pengembangan)
1. Buat `web/.env.local` (di-gitignore) berisi link demo yang sedang hidup:
   ```
   GRADIO_URL=https://xxxx.gradio.live
   ```
2. `npm install`, lalu `npm run dev`, dan buka http://localhost:3000.
   Permintaan `/gradio_api/*` diteruskan ke `GRADIO_URL` oleh rewrite di `next.config.ts`.

## Struktur
- `components/ui/translation-widget.tsx`: widget terjemahan (shadcn, `motion`, `lucide-react`), tidak diubah.
- `components/ui/animated-hero.tsx`: judul "Indonesia ⇄ Jawa" yang kedua katanya bertukar (`framer-motion`).
- `components/translator.tsx`: state, debounce 900 ms, aturan arah (Indonesia → Jawa per tingkat, Jawa → Indonesia).
- `lib/gradio.ts`: pemanggil API Gradio (server-sent events).
- `lib/levels.ts`: daftar locale. Tingkat tutur memakai kode private-use BCP 47 (`jv-x-ngoko`, `jv-x-krama`, `jv-x-kramaalus`).
