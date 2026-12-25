import { useEffect, useState } from "react";
import ChatInterface from "./components/ChatInterface";
import AlignmentVisualizer from "./components/AlignmentVisualizer";
import ExamplePrompts from "./components/ExamplePrompts";
import { health, type Health } from "./api";

interface LastResult {
  prompt: string;
  base: string;
  aligned: string;
}

export default function App() {
  const [input, setInput] = useState("");
  const [maxTokens, setMaxTokens] = useState(384);
  const [last, setLast] = useState<LastResult | null>(null);
  const [hp, setHp] = useState<Health | null>(null);
  const [hErr, setHErr] = useState(false);

  useEffect(() => {
    health().then(setHp).catch(() => setHErr(true));
  }, []);

  const dot = (ok: boolean) => (ok ? "text-good" : "text-muted");

  return (
    <div className="flex h-screen flex-col">
      {/* Header */}
      <header className="flex items-center justify-between border-b border-border px-6 py-3">
        <div className="flex items-center gap-3">
          <span className="font-mono text-lg font-bold">
            rlhf<span className="text-accent">·</span>dpo
          </span>
          <span className="hidden font-mono text-xs text-muted sm:inline">
            base vs aligned · career assistant
          </span>
        </div>
        <div className="flex items-center gap-4 font-mono text-[11px]">
          {hErr ? (
            <span className="text-bad">● backend offline</span>
          ) : hp ? (
            <>
              <span className="text-muted">{hp.device.toUpperCase()}</span>
              <span className={dot(hp.base_loaded)}>● base</span>
              <span className={dot(hp.aligned_loaded)}>● aligned</span>
              <span className={dot(hp.reward_loaded)}>● reward</span>
            </>
          ) : (
            <span className="text-muted">● connecting…</span>
          )}
          <label className="flex items-center gap-2 text-muted">
            max tok
            <input
              type="range"
              min={64}
              max={1024}
              step={32}
              value={maxTokens}
              onChange={(e) => setMaxTokens(Number(e.target.value))}
              className="accent-accent"
            />
            <span className="w-8 text-text">{maxTokens}</span>
          </label>
        </div>
      </header>

      {/* Body */}
      <main className="grid min-h-0 flex-1 grid-cols-1 gap-4 p-4 lg:grid-cols-[1fr_340px]">
        <div className="flex min-h-0 flex-col gap-3">
          <ChatInterface
            input={input}
            setInput={setInput}
            maxTokens={maxTokens}
            onResult={(prompt, base, aligned) => setLast({ prompt, base, aligned })}
          />
        </div>

        <aside className="flex min-h-0 flex-col gap-4 overflow-y-auto">
          <ExamplePrompts onPick={setInput} />
          {last ? (
            <AlignmentVisualizer
              prompt={last.prompt}
              baseResponse={last.base}
              alignedResponse={last.aligned}
            />
          ) : (
            <div className="rounded-xl border border-dashed border-border bg-bg-2 p-4 text-xs text-muted">
              Run a <span className="text-accent">Compare</span> to see reward scores and an
              alignment breakdown here.
            </div>
          )}
        </aside>
      </main>
    </div>
  );
}
