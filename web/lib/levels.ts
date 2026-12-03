import type { Locale } from "@/components/ui/translation-widget";

/**
 * Kode locale memakai subtag private-use BCP 47 (`jv-x-...`), jadi atribut `lang`
 * di textarea tetap valid ("jv") sementara tingkat tutur tetap terbawa.
 */
export const LOCALES: Locale[] = [
  { code: "id", label: "Indonesia" },
  { code: "jv-x-ngoko", label: "Jawa · Ngoko" },
  { code: "jv-x-krama", label: "Jawa · Krama" },
  { code: "jv-x-kramaalus", label: "Jawa · Krama Alus" },
];

export const LEVEL_NOTE: Record<string, string> = {
  "jv-x-ngoko": "akrab, sebaya, atau ke yang lebih muda",
  "jv-x-krama": "sopan ke orang yang belum akrab atau lebih tua",
  "jv-x-kramaalus": "paling halus, ke orang yang sangat dihormati",
};

export const isJavanese = (code: string) => code.startsWith("jv");

export const MAX_CHARS = 300;
