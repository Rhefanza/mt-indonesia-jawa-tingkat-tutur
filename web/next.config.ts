import type { NextConfig } from "next";

/**
 * Dua mode:
 * - Vercel dan `npm run dev`: permintaan `/gradio_api/*` ditangani `app/gradio_api/[...path]/route.proxy.ts`,
 *   yang meneruskannya ke GRADIO_URL atau ke link gradio.live terbaru dari topik ntfy (NTFY_TOPIC).
 *   Ekstensi `proxy.ts` hanya dikenali di mode ini.
 * - `npm run build:kaggle` (STATIC_EXPORT=1): HTML statis di `out/`, disajikan oleh server Gradio di path `/web/`.
 *   Halaman dan API Gradio berada di origin yang sama, jadi route proxy tidak ikut dibangun.
 */
const isExport = process.env.STATIC_EXPORT === "1";

const nextConfig: NextConfig = isExport
  ? {
      output: "export",
      basePath: "/web",
      trailingSlash: true,
      images: { unoptimized: true },
    }
  : {
      pageExtensions: ["tsx", "ts", "jsx", "js", "proxy.ts"],
    };

export default nextConfig;
