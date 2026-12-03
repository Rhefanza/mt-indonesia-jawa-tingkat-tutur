import { Hero } from "@/components/ui/animated-hero";
import { Translator } from "@/components/translator";

export default function Home() {
  return (
    <main className="mx-auto flex min-h-svh w-full max-w-3xl flex-col px-4 py-6 sm:py-10">
      <header className="mb-4">
        <Hero />
      </header>

      <Translator />
    </main>
  );
}
