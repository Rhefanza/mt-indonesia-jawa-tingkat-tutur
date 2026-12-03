import type { NextConfig } from "next";

/**
 * Dua mode:
 * - `npm run dev`: halaman di localhost, permintaan `/gradio_api/*` diteruskan (rewrite) ke GRADIO_URL di .env.local.
 * - `npm run build:kaggle` (STATIC_EXPORT=1): HTML statis di `out/`, disajikan oleh server Gradio di path `/web/`.
 *   Halaman dan API Gradio berada di origin yang sama, jadi tidak perlu proxy maupun CORS.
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
      async rewrites() {
        const base = process.env.GRADIO_URL?.replace(/\/+$/, "");
        return base ? [{ source: "/gradio_api/:path*", destination: `${base}/gradio_api/:path*` }] : [];
      },
    };

export default nextConfig;
