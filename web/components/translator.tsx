"use client";

import * as React from "react";
import { TranslationWidget } from "@/components/ui/translation-widget";
import { LEVEL_NOTE, LOCALES, MAX_CHARS, isJavanese } from "@/lib/levels";

// Model berjalan di CPU (beberapa detik per kalimat), jadi tunggu pengguna berhenti mengetik.
const DEBOUNCE_MS = 900;

export function Translator() {
  const [from, setFrom] = React.useState("id");
  const [to, setTo] = React.useState("jv-x-kramaalus");
  const [source, setSource] = React.useState("");
  const [target, setTarget] = React.useState("");
  const [loading, setLoading] = React.useState(false);
  const [info, setInfo] = React.useState("");
  const [error, setError] = React.useState("");

  const request = React.useRef(0);
  const timer = React.useRef<ReturnType<typeof setTimeout> | undefined>(undefined);
  React.useEffect(() => () => clearTimeout(timer.current), []);

  const cancel = () => {
    clearTimeout(timer.current);
    request.current++;
    setLoading(false);
  };

  const run = React.useCallback(async (text: string, src: string, tgt: string) => {
    const id = ++request.current;
    if (!text.trim()) {
      setTarget("");
      setInfo("");
      setError("");
      setLoading(false);
      return;
    }
    setLoading(true);
    setError("");
    try {
      const res = await fetch("/api/translate", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ text, from: src, to: tgt }),
      });
      const json = (await res.json()) as { text?: string; info?: string; error?: string };
      if (id !== request.current) return; // sudah ada permintaan yang lebih baru
      if (!res.ok || json.error) throw new Error(json.error ?? "Terjemahan gagal.");
      setTarget(json.text ?? "");
      setInfo(json.info ?? "");
    } catch (e) {
      if (id !== request.current) return;
      setTarget("");
      setInfo("");
      setError(e instanceof Error ? e.message : "Terjemahan gagal.");
    } finally {
      if (id === request.current) setLoading(false);
    }
  }, []);

  const schedule = (text: string, src: string, tgt: string, delay = DEBOUNCE_MS) => {
    clearTimeout(timer.current);
    request.current++;
    timer.current = setTimeout(() => run(text, src, tgt), delay);
  };

  // Tombol tukar memanggil kedua handler di bawah dalam satu klik, sebelum state sempat diperbarui.
  // Ref menyimpan pasangan bahasa terbaru supaya handler kedua tidak membaca nilai lama.
  const pair = React.useRef({ from, to });

  const setPair = (nextFrom: string, nextTo: string) => {
    pair.current = { from: nextFrom, to: nextTo };
    setFrom(nextFrom);
    setTo(nextTo);
  };

  // Hanya dua arah yang didukung model: Indonesia → Jawa (per tingkat) dan Jawa → Indonesia.
  const handleSourceLocale = (code: string) => {
    const cur = pair.current.to;
    const nextTo = isJavanese(code) ? "id" : isJavanese(cur) ? cur : "jv-x-kramaalus";
    setPair(code, nextTo);
    schedule(source, code, nextTo, 0);
  };

  const handleTargetLocale = (code: string) => {
    const cur = pair.current.from;
    const nextFrom = isJavanese(code) ? "id" : isJavanese(cur) ? cur : "jv-x-kramaalus";
    setPair(nextFrom, code);
    schedule(source, nextFrom, code, 0);
  };

  const handleSource = (text: string) => {
    setSource(text);
    schedule(text, pair.current.from, pair.current.to);
  };

  const levelCode = isJavanese(to) ? to : from;

  return (
    <div className="space-y-4">
      <TranslationWidget
        locales={LOCALES}
        sourceLocale={from}
        onSourceLocaleChange={handleSourceLocale}
        targetLocale={to}
        onTargetLocaleChange={handleTargetLocale}
        sourceText={source}
        onSourceChange={handleSource}
        targetText={target}
        onTargetChange={setTarget}
        onSwap={() => {
          // Widget sudah menukar teks dan bahasa; batalkan permintaan yang sedang berjalan.
          cancel();
          setInfo("");
          setError("");
        }}
        loading={loading}
        maxLength={MAX_CHARS}
        sourcePlaceholder={isJavanese(from) ? "Ketik kalimat bahasa Jawa" : "Ketik kalimat bahasa Indonesia"}
        targetPlaceholder="Terjemahan"
      />

      <div className="flex min-h-5 flex-wrap items-center justify-between gap-x-4 gap-y-1 text-sm">
        <p className="text-muted-foreground">
          {isJavanese(levelCode) && (
            <>
              <span className="font-medium text-foreground">
                {LOCALES.find((l) => l.code === levelCode)?.label?.replace("Jawa · ", "")}
              </span>
              : {LEVEL_NOTE[levelCode]}
            </>
          )}
        </p>
        {error ? (
          <p role="alert" className="text-destructive">
            {error}
          </p>
        ) : (
          info && <p className="tabular-nums text-muted-foreground">{info.split("·").pop()?.trim()}</p>
        )}
      </div>
    </div>
  );
}
