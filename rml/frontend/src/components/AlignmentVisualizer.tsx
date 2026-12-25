// Shows reward scores + heuristic differences between a base and aligned answer.
import { useEffect, useState } from "react";
import { reward } from "../api";

interface Props {
  prompt: string;
  baseResponse: string;
  alignedResponse: string;
}

const HEDGES = [
  "it depends",
  "just be",
  "just do",
  "maybe",
  "good luck",
  "figure it out",
  "you'll do great",
  "try your best",
];

function analyze(text: string) {
  const words = text.trim().split(/\s+/).filter(Boolean).length;
  const steps = (text.match(/(^|\n)\s*(\d+[.)]|[-*•])/g) ?? []).length;
  const lower = text.toLowerCase();
  const hedges = HEDGES.filter((h) => lower.includes(h)).length;
  return { words, steps, hedges };
}

function Bar({ label, value, max, color }: { label: string; value: number; max: number; color: string }) {
  const pct = max > 0 ? Math.min(100, (value / max) * 100) : 0;
  return (
    <div className="mb-2">
      <div className="mb-1 flex justify-between font-mono text-[11px] text-muted">
        <span>{label}</span>
        <span>{value.toFixed(2)}</span>
      </div>
      <div className="h-1.5 overflow-hidden rounded bg-bg-3">
        <div className="h-full rounded" style={{ width: `${pct}%`, background: color }} />
      </div>
    </div>
  );
}

export default function AlignmentVisualizer({ prompt, baseResponse, alignedResponse }: Props) {
  const [baseR, setBaseR] = useState<number | null>(null);
  const [alignedR, setAlignedR] = useState<number | null>(null);
  const [err, setErr] = useState<string | null>(null);
  const [loading, setLoading] = useState(false);

  useEffect(() => {
    if (!baseResponse || !alignedResponse) return;
    let cancelled = false;
    setLoading(true);
    setErr(null);
    Promise.all([reward(prompt, baseResponse), reward(prompt, alignedResponse)])
      .then(([b, a]) => {
        if (cancelled) return;
        setBaseR(b.reward);
        setAlignedR(a.reward);
      })
      .catch((e) => !cancelled && setErr(String(e.message ?? e)))
      .finally(() => !cancelled && setLoading(false));
    return () => {
      cancelled = true;
    };
  }, [prompt, baseResponse, alignedResponse]);

  if (!baseResponse || !alignedResponse) return null;

  const a = analyze(baseResponse);
  const b = analyze(alignedResponse);
  // Normalize the two reward scores against each other for the bars.
  const rewardMax =
    baseR !== null && alignedR !== null ? Math.max(Math.abs(baseR), Math.abs(alignedR), 1) : 1;
  const norm = (x: number | null) => (x === null ? 0 : ((x + rewardMax) / (2 * rewardMax)) * 100);

  return (
    <div className="rounded-xl border border-border bg-bg-2 p-4">
      <div className="mb-3 font-mono text-xs uppercase tracking-wider text-muted">
        Alignment analysis
      </div>

      {err && <div className="mb-3 text-xs text-bad">reward model unavailable: {err}</div>}

      {/* Reward score bars */}
      <div className="mb-4">
        <div className="mb-1 flex items-center justify-between text-xs">
          <span className="font-mono text-bad">● base</span>
          <span className="font-mono text-muted">
            {loading ? "scoring…" : baseR !== null ? baseR.toFixed(2) : "—"}
          </span>
        </div>
        <div className="mb-3 h-2 overflow-hidden rounded bg-bg-3">
          <div className="h-full rounded bg-bad transition-all" style={{ width: `${norm(baseR)}%` }} />
        </div>
        <div className="mb-1 flex items-center justify-between text-xs">
          <span className="font-mono text-accent">● aligned</span>
          <span className="font-mono text-muted">
            {loading ? "scoring…" : alignedR !== null ? alignedR.toFixed(2) : "—"}
          </span>
        </div>
        <div className="h-2 overflow-hidden rounded bg-bg-3">
          <div className="h-full rounded bg-accent transition-all" style={{ width: `${norm(alignedR)}%` }} />
        </div>
      </div>

      {/* Heuristic difference panel */}
      <div className="grid grid-cols-2 gap-4 text-xs">
        <div>
          <div className="mb-2 font-mono text-bad">BASE</div>
          <Bar label="specificity (words)" value={a.words} max={Math.max(a.words, b.words)} color="#F85149" />
          <Bar label="structure (steps)" value={a.steps} max={Math.max(a.steps, b.steps, 1)} color="#F85149" />
          <Bar label="hedging (lower=better)" value={a.hedges} max={Math.max(a.hedges, b.hedges, 1)} color="#F85149" />
        </div>
        <div>
          <div className="mb-2 font-mono text-accent">ALIGNED</div>
          <Bar label="specificity (words)" value={b.words} max={Math.max(a.words, b.words)} color="#3B82F6" />
          <Bar label="structure (steps)" value={b.steps} max={Math.max(a.steps, b.steps, 1)} color="#3B82F6" />
          <Bar label="hedging (lower=better)" value={b.hedges} max={Math.max(a.hedges, b.hedges, 1)} color="#3B82F6" />
        </div>
      </div>
    </div>
  );
}
