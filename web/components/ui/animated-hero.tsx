"use client";

import { useEffect, useState } from "react";
import { motion } from "framer-motion";
import { ArrowLeftRight } from "lucide-react";
import { buttonVariants } from "@/components/ui/button";
import { cn } from "@/lib/utils";

/**
 * Hero dengan judul "Indonesia ⇄ Jawa" yang kedua katanya bergantian tempat setiap 2 detik,
 * menggambarkan demo dua arah. Diadaptasi dari komponen animated-hero (rotasi kata bergulir).
 */

const WORDS = ["Indonesia", "Jawa"] as const;
const INTERVAL_MS = 2000;

/** Satu slot kata. Kata tak terlihat "Indonesia" menahan lebar supaya judul tidak bergeser. */
function RollingWord({ active }: { active: number }) {
  return (
    <span className="relative inline-flex justify-center overflow-hidden md:pb-4 md:pt-1">
      <span aria-hidden="true" className="invisible font-semibold">
        Indonesia
      </span>
      {WORDS.map((word, index) => (
        <motion.span
          key={word}
          aria-hidden="true"
          className="absolute font-semibold"
          initial={{ opacity: 0, y: "-100" }}
          transition={{ type: "spring", stiffness: 50 }}
          animate={
            active === index
              ? { y: 0, opacity: 1 }
              : { y: active > index ? -150 : 150, opacity: 0 }
          }
        >
          {word}
        </motion.span>
      ))}
    </span>
  );
}

function Hero() {
  const [step, setStep] = useState(0);

  useEffect(() => {
    // Tanpa animasi untuk pengguna yang memilih reduced motion.
    if (window.matchMedia("(prefers-reduced-motion: reduce)").matches) return;
    const timeoutId = setTimeout(() => setStep((s) => s + 1), INTERVAL_MS);
    return () => clearTimeout(timeoutId);
  }, [step]);

  const left = step % 2;
  const right = 1 - left;

  return (
    <div className="w-full">
      <div className="container mx-auto">
        <div className="flex flex-col items-center justify-center gap-8 py-12 lg:py-20">
          <div>
            <span className={cn(buttonVariants({ variant: "secondary", size: "sm" }), "pointer-events-none")}>
              Machine Translation
            </span>
          </div>
          <div className="flex flex-col gap-4">
            <h1 className="flex max-w-3xl flex-col items-center justify-center gap-x-4 text-center text-5xl font-normal tracking-tighter sm:flex-row md:text-7xl">
              <span className="sr-only">Indonesia ⇄ Jawa</span>
              <RollingWord active={left} />
              <motion.span
                aria-hidden="true"
                className="inline-flex text-muted-foreground"
                animate={{ rotate: step * 180 }}
                transition={{ type: "spring", stiffness: 50 }}
              >
                <ArrowLeftRight className="h-10 w-10 rotate-90 sm:rotate-0 md:h-14 md:w-14" />
              </motion.span>
              <RollingWord active={right} />
            </h1>

            <p className="max-w-2xl text-center text-lg leading-relaxed tracking-tight text-muted-foreground md:text-xl">
              Pilih Ngoko, Krama, atau Krama Alus di sisi kanan.
            </p>
          </div>
        </div>
      </div>
    </div>
  );
}

export { Hero };
