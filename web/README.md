# Frontend demo (Next.js + shadcn)

UI alternatif untuk demo Gradio di Kaggle. Model tetap berjalan di kernel `mdevian/unggah-ungguh-demo-gradio-live`.
Halaman ini hanya meneruskan permintaan ke API Gradio lewat `app/api/translate/route.ts` (di server, jadi tanpa masalah CORS).

## Menjalankan
1. Jalankan demo Gradio di Kaggle (lihat `../demo/README.md`) dan ambil link `*.gradio.live`.
2. Buat `web/.env.local` (di-gitignore):
   ```
   GRADIO_URL=https://xxxx.gradio.live
   ```
3. `npm install`, lalu `npm run dev`, dan buka http://localhost:3000.

Link gradio.live berganti setiap kernel dijalankan ulang, jadi perbarui `GRADIO_URL` lalu restart `npm run dev`.

## Struktur
- `components/ui/translation-widget.tsx`: komponen widget (shadcn, `motion`, `lucide-react`), tidak diubah.
- `components/translator.tsx`: state, debounce 900 ms, aturan arah (Indonesia → Jawa per tingkat, Jawa → Indonesia).
- `lib/levels.ts`: daftar locale. Tingkat tutur memakai kode private-use BCP 47 (`jv-x-ngoko`, `jv-x-krama`, `jv-x-kramaalus`).
- `app/api/translate/route.ts`: proxy ke endpoint Gradio `translate_one` dan `translate_rev`.
