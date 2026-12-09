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

## Di Vercel (link tetap untuk laporan)
Halaman di Vercel, model tetap di Kaggle. Route `app/gradio_api/[...path]/route.proxy.ts` meneruskan setiap
permintaan ke link `xxxx.gradio.live` terbaru, yang dibaca saat itu juga dari topik ntfy yang dikirim kernel
`demo_gradio_live`. Jadi link Vercel tidak perlu diubah atau di-redeploy setiap kali kernel dijalankan ulang.

Sekali saja (oleh pemilik akun Vercel):
1. Di vercel.com: **Add New → Project**, impor repo GitHub ini, lalu set **Root Directory** = `web`.
   Framework terdeteksi otomatis (Next.js); build command biarkan default (`npm run build`).
2. **Settings → Environment Variables**: tambahkan `NTFY_TOPIC` berisi topik yang sama dengan
   `kaggle/demo/ntfy_topic.txt` (jangan isi `GRADIO_URL`). Topik ini hanya dibaca di server, tidak terlihat di browser.
3. Deploy. Link `https://<nama-proyek>.vercel.app` inilah yang dicantumkan di laporan.

Setiap kali demo:
1. Jalankan kernel `demo_gradio_live` di Kaggle dengan `NTFY_TOPIC` terisi (di sel launch).
2. Tunggu sampai ntfy menerima link, lalu buka link Vercel. Maksimal 1 menit kemudian link baru terbaca.
3. Saat kernel mati, halaman tetap terbuka dan menampilkan "Demo sedang tidak aktif".

Batasan: ntfy.sh menyimpan pesan sekitar 12 jam, kira-kira sama dengan umur satu run kernel. Satu permintaan
dibatasi 60 detik (paket gratis Vercel), cukup untuk satu kalimat pada CPU Kaggle.

## Lokal (pengembangan)
1. Buat `web/.env.local` (di-gitignore) berisi link demo yang sedang hidup, atau `NTFY_TOPIC`:
   ```
   GRADIO_URL=https://xxxx.gradio.live
   ```
2. `npm install`, lalu `npm run dev`, dan buka http://localhost:3000.
   Permintaan `/gradio_api/*` diteruskan oleh `route.proxy.ts` (urutan: `GRADIO_URL`, lalu `NTFY_TOPIC`).

## Struktur
- `components/ui/translation-widget.tsx`: widget terjemahan (shadcn, `motion`, `lucide-react`), tidak diubah.
- `components/ui/animated-hero.tsx`: judul "Indonesia ⇄ Jawa" yang kedua katanya bertukar (`framer-motion`).
- `components/translator.tsx`: state, debounce 900 ms, aturan arah (Indonesia → Jawa per tingkat, Jawa → Indonesia).
- `lib/gradio.ts`: pemanggil API Gradio (server-sent events).
- `app/gradio_api/[...path]/route.proxy.ts`: proxy ke Kaggle untuk Vercel dan lokal. Ekstensi `.proxy.ts` hanya dikenali
  di mode non-export (`next.config.ts`), jadi `npm run build:kaggle` tidak ikut membangunnya.
- `lib/levels.ts`: daftar locale. Tingkat tutur memakai kode private-use BCP 47 (`jv-x-ngoko`, `jv-x-krama`, `jv-x-kramaalus`).
